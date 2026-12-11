"""Quality-control columns of the spine readout and its default image.

window_motion
    How much a source's window moves between trials beyond the trial's
    overall shift: per trial, the footprint-weighted mean of the trial map's
    displacement over the window, minus the median displacement over the
    pixels read out; the column is the spread of that across trials (the
    root of the summed variances of rows and columns, in pixels). It is 0
    for rigid alignment and grows with the non-rigid (patchwise) motion at
    the window. On 780125 it tracks the distance between the windows of
    patchwise and rigid runs (Spearman 0.64 and 0.95 on the two paths) and,
    like it, the size difference between them (0.35 and 0.53): a size
    change at a source with a large value depends more on the alignment.
structural_change
    The change beyond the shared trend that a structural channel (a
    channel other than the activity channel) shows at the split where an
    image found its change beyond the trend: a real change of a spine's
    volume shows in both, a change of the indicator's brightness only in
    the activity channel. A change of focus also shows in both.
primary_image
    The image whose tests make the calls: f0_gain (the network's F0
    rescaled by SILo's per-pixel gains), else f0_net, else the run's
    own F0 (f0_silo_ch<a>), else the mean (mean_ch<a>) of the
    activity channel a. On a GFP control with injected events,
    f0_gain took up about 0.1 of the injected activity and did not
    follow its trial-to-trial changes, while f0_net read strongly
    active sources 2-4% small.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .rois import RoiSet
from .trends import shared_mode, step_at

if TYPE_CHECKING:
    from .summary_io import TrialMap

PRIMARY_ORDER = ("f0_gain", "f0_net", "f0_silo_ch{a}", "mean_ch{a}")


def primary_image(names: Iterable[str], activity_channel: int) -> str | None:
    """Pick the default image among names (see the module's notes).

    None when none of them is one of the candidates.

    Returns
    -------
    str | None
        The name of the default image, or None when none of the candidates is present.
    """
    names = list(names)
    for pat in PRIMARY_ORDER:
        name = pat.format(a=int(activity_channel))
        if name in names:
            return name
    return None


def structural_image(names: Iterable[str], activity_channel: int) -> str | None:
    """Pick the first mean image of a channel other than the activity channel, or None.

    The image is mean_ch<c>, lowest c.

    Returns
    -------
    str | None
        The name mean_ch<c> of the lowest-c mean image of a channel other than the
        activity channel, or None when there is none.
    """
    chans = []
    for name in names:
        if name.startswith("mean_ch") and name[7:].isdigit():
            c = int(name[7:])
            if c != int(activity_channel):
                chans.append(c)
    return f"mean_ch{min(chans)}" if chans else None


def window_motion(
    tmap: TrialMap,
    rois: RoiSet,
    valid: np.ndarray,
    trials: npt.ArrayLike,
    shape: Sequence[int],
) -> np.ndarray:
    """Each window's movement beyond its trial's overall shift.

    Given as a spread across trials (pixels; see the module's notes).

    Parameters
    ----------
    tmap : TrialMap
        The run's trial maps
        (:meth:`~giant_python.spine.summary_io.RunSummary.trial_map`). An
        affine map's index base only changes its translation, which the
        per-trial median removes, so either base gives the same column.
    rois : RoiSet
        The windows.
    valid : ndarray of bool, shape (rows, cols)
        Pixels read out (the windows are restricted to them, and the
        trial's overall shift is their median displacement).
    trials : array_like of int
        Zero-based trials used.
    shape : tuple of int
        (rows, cols) of the consensus frame.

    Returns
    -------
    ndarray of float64, shape (rois,)
        NaN for a window without valid pixels or with fewer than two
        aligned trials.
    """
    shape = tuple(int(x) for x in shape)
    vflat = np.asarray(valid, bool).ravel()
    n = len(rois)
    out = np.full(n, np.nan)
    if n == 0 or not vflat.any():
        return out
    weights = []
    for k in range(n):
        idx, w = rois.pixels(k)
        keep = vflat[idx] & (w > 0)
        idx, w = idx[keep], w[keep]
        weights.append((idx, w / w.sum()) if idx.size and w.sum() > 0 else None)
    rr = np.arange(shape[0], dtype=np.float64)[:, None]
    cc = np.arange(shape[1], dtype=np.float64)[None, :]
    rr, cc = np.broadcast_arrays(rr, cc)
    rr, cc = rr.ravel(), cc.ravel()
    pos = []
    for t in np.asarray(trials, np.int64).ravel():
        r_t, c_t = tmap.grid_coords(int(t), shape)
        dr, dc = r_t.ravel() - rr, c_t.ravel() - cc
        ok = vflat & np.isfinite(dr) & np.isfinite(dc)
        if not ok.any():
            continue
        mr, mc = np.median(dr[ok]), np.median(dc[ok])
        p = np.full((n, 2), np.nan)
        for k, rec in enumerate(weights):
            if rec is None:
                continue
            idx, w = rec
            p[k] = (dr[idx] @ w - mr, dc[idx] @ w - mc)
        pos.append(p)
    if len(pos) < 2:
        return out
    pos = np.stack(pos)  # (trials, rois, 2)
    fin = np.isfinite(pos).all(axis=2)
    for k in range(n):
        x = pos[fin[:, k], k]
        if x.shape[0] >= 2:
            out[k] = float(np.sqrt(x.var(axis=0, ddof=1).sum()))
    return out


def structural_change(norm: npt.ArrayLike, ok: npt.ArrayLike, k: npt.ArrayLike) -> np.ndarray:
    """Measure a structural channel's change beyond its shared trend at given splits.

    Parameters
    ----------
    norm : ndarray of shape (trials, sources)
        The structural image's normalized sizes over the trials of the
        image whose splits are given (each source is centred over them).
    ok : array_like of bool, shape (sources,)
        Sources that set the shared trend (and get a value).
    k : array_like of int, shape (sources,)
        Trials before each source's split (1 to trials - 1; other
        values give NaN).

    Returns
    -------
    ndarray of float64, shape (sources,)
        The mean after the split minus the mean before it, in log units
        (as resid_d); NaN where a source is not in ok, has a
        non-finite size or has no split.
    """
    L = np.asarray(norm, dtype=np.float64).T  # (sources, trials)
    n_src, T = L.shape
    use = np.asarray(ok, bool).ravel() & np.isfinite(L).all(axis=1)
    out = np.full(n_src, np.nan)
    idx = np.flatnonzero(use)
    if idx.size == 0 or T < 3:
        return out
    # centred over the trials given: the normalized sizes are centred over
    # all of the image's trials, and over a subset an offset per source
    # would otherwise take the place of the shared trend
    x = L[idx] - L[idx].mean(axis=1, keepdims=True)
    v, _ = shared_mode(x)
    resid = x - (x @ v)[:, None] * v[None, :]
    _, d = step_at(resid, np.asarray(k, np.int64).ravel()[idx])
    out[idx] = d
    return out
