"""The F0 network's baseline on the data of source extraction.

slap2-f0 predict-registered writes one <trial>_BASELINE-80Hz.h5 per
trial-path: the baseline of the trial's registered 80 Hz movie, in movie
counts, on the trial's registered frame. Source extraction works at 200 Hz,
at the selected pixels of the path's consensus frame, in counts /
photon_scale
(:class:`~giant_python.extraction.raster.trial_data.TrialData`).
:func:`map_baseline` carries the one to the other:

1. **Space.** Each selected pixel is sampled at its position in the trial's
   registered frame (TrialData.trial_rc: the across-trial map that the
   data were read through), bilinearly on the registered frame's pixel
   grid (pixel centres at whole numbers, zero-based).
2. **Time.** Linear interpolation in line number, from the lines of the
   registered frames (DSframes of the alignment file) to the lines of
   the extraction's frames (TrialData.frame_lines). Extraction frames
   before the first or after the last registered frame take that frame's
   value.
3. **Units.** Division by photon_scale.

Where the network gives no value:

- **Pixels.** The network's baseline is NaN outside the trial's valid
  pixels (those imaged in at least 1 - nanThresh of the frames). A
  selected pixel is sampled from those of its four neighbours that have a
  value, the bilinear weights renormalized, if they carry at least
  min_weight of the weight (a neighbour outside the registered frame
  has none). Otherwise the pixel has no network baseline: it is flagged in
  :attr:`MappedBaseline.missing`, and gets the data's own starting baseline
  (splitFreq, as MATLAB's solver starts from) when the data are given,
  or NaN.
- **Frames.** The network gives a value at every registered frame,
  including those that SiLo discards for motion (its input is NaN there,
  so the value comes from the neighbouring frames). Those values are kept
  unless drop_frames names the frames. A registered frame at which a
  pixel has no value (NaN, or dropped) is left out of that pixel's time
  interpolation. The extraction's discarded frames hold filled-in data
  with a large variance multiplier, so their baseline barely enters the
  fits.

The pipeline (prepare and the streaming run of giant silo) does the
same in two steps: :func:`read_trial_baseline` (space and units, stored in
the container at the registration's frames) and :func:`subproblem_baseline`
(time and the fallback, per subproblem).

The baseline file's ``/sd`` (the network's noise SD) serves the solver in
two optional ways: :func:`apply_trial_sd_finv` scales the variance
multiplier by it (``solver_sd``), and :func:`trial_noise_slope` fits the
slope of the network's variance against the baseline in the trial, the
level from which the calibrated event penalty predicts its noise
(``lam_level='law'``); both from :func:`trial_sd_scale`.

What the mapping cannot carry (measured by the WP6 test of the SILo port):
brightness changes shared across pixels that are faster than the 80 Hz
frames resolve, the slight blur of interpolating the registered movie once
more than the data, and the network's own errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import h5py
import numpy as np

from .solver_baseline import initial_baseline
from .solver_setup import SolverParams

if TYPE_CHECKING:
    from .trial_data import TrialData

BASELINE_SUFFIX = "_BASELINE-80Hz.h5"
_REGISTERED = "_REGISTERED"


def baseline_file(baseline_dir: str | Path, movie_or_stem: str) -> Path:
    """Return the network baseline file of a trial.

    Parameters
    ----------
    baseline_dir : str or Path
        Folder of slap2-f0 predict-registered's outputs.
    movie_or_stem : str
        The registered movie's file name
        (<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5) or the trial's stem
        (E1T1DMD1).

    Returns
    -------
    Path
        <baseline_dir>/<stem>_BASELINE-80Hz.h5.
    """
    name = Path(movie_or_stem).name
    stem = name[: name.index(_REGISTERED)] if _REGISTERED in name else name
    return Path(baseline_dir) / f"{stem}{BASELINE_SUFFIX}"


def read_network_baseline(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read a network baseline file as (frames, rows, cols) float32 counts.

    slap2-f0 writes /baseline as (frame, MATLAB column, MATLAB
    row), so that MATLAB's h5read gives SiLo's rows x cols x frames;
    here it is transposed to (frame, row, col), the orientation of
    :func:`~giant_python.extraction.raster.trial.load_registered_trial`'s
    movie. NaN outside the trial's valid pixels.

    Returns
    -------
    values : ndarray of float32, shape (frames, rows, cols)
    attrs : dict
        The file's attributes (checkpoint, gain, ...).

    Raises
    ------
    ValueError
        If /baseline is not three-dimensional.
    """
    with h5py.File(path, "r") as f:
        values = np.asarray(f["baseline"][()], dtype=np.float32)
        attrs = {k: f.attrs[k] for k in f.attrs}
    if values.ndim != 3:
        raise ValueError(f"{path}: /baseline must be (frame, col, row), not {values.shape}")
    return np.ascontiguousarray(values.transpose(0, 2, 1)), attrs


def read_network_sd(path: str | Path) -> np.ndarray | None:
    """Read the optional /sd dataset of a network baseline file.

    The dataset is returned as (frames, rows, cols) float32 counts, or
    None when absent.

    Parameters
    ----------
    path : str or Path
        The trial's ``*_BASELINE-80Hz.h5``.

    Returns
    -------
    ndarray of float32, shape (frames, rows, cols), or None

    Raises
    ------
    ValueError
        If /sd is not three-dimensional.
    """
    with h5py.File(path, "r") as f:
        if "sd" not in f:
            return None
        values = np.asarray(f["sd"][()], dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"{path}: /sd must be (frame, col, row), not {values.shape}")
    return np.ascontiguousarray(values.transpose(0, 2, 1))


@dataclass
class MappedBaseline:
    """The network's baseline at a trial's selected pixels and frames.

    Attributes
    ----------
    values : ndarray of float64, shape (pixels, frames)
        Baseline in counts / photon_scale (the data's units), at the
        extraction's frames. Pixels without a network baseline hold the
        fallback (or NaN without one).
    missing : ndarray of bool, shape (pixels,)
        Pixels without a network baseline.
    weight : ndarray of float64, shape (pixels,)
        Share of each pixel's bilinear weight that fell on neighbours with
        a value (the smallest over frames).
    """

    values: np.ndarray
    missing: np.ndarray
    weight: np.ndarray


def sample_bilinear(
    stack: np.ndarray,
    rc: np.ndarray,
    min_weight: float = 0.5,
    block: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a (frames, rows, cols) stack at sub-pixel positions.

    Bilinear on the stack's pixel grid; per frame, the neighbours without
    a value (NaN, or outside the stack) are left out and the others'
    weights renormalized. A sample whose neighbours with a value carry
    less than min_weight of the weight is NaN.

    Parameters
    ----------
    stack : ndarray of shape (frames, rows, cols)
    rc : ndarray of shape (n, 2)
        Zero-based (row, col) positions.
    min_weight : float
        Least share of the bilinear weight that must have a value.
    block : int
        Positions sampled at a time (memory).

    Returns
    -------
    values : ndarray of float64, shape (n, frames)
    weight : ndarray of float64, shape (n,)
        Share of the weight with a value, smallest over frames.

    Raises
    ------
    ValueError
        If min_weight is outside (0, 1], stack is not
        (frames, rows, cols), or the positions are not finite.
    """
    if not 0 < min_weight <= 1:
        raise ValueError("min_weight must lie in (0, 1]")
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError("stack must be (frames, rows, cols)")
    rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(rc).all():
        raise ValueError("positions must be finite")
    n_t, n_r, n_c = stack.shape
    n = rc.shape[0]
    out = np.full((n, n_t), np.nan)
    weight = np.zeros(n)
    r0 = np.floor(rc[:, 0]).astype(np.int64)
    c0 = np.floor(rc[:, 1]).astype(np.int64)
    fr = rc[:, 0] - r0
    fc = rc[:, 1] - c0
    corners = (
        (0, 0, (1 - fr) * (1 - fc)),
        (1, 0, fr * (1 - fc)),
        (0, 1, (1 - fr) * fc),
        (1, 1, fr * fc),
    )
    flat = stack.reshape(n_t, -1)
    for a in range(0, n, block):
        b = min(a + block, n)
        num = np.zeros((b - a, n_t))
        den = np.zeros((b - a, n_t))
        for dr, dc, w in corners:
            r, c, w = r0[a:b] + dr, c0[a:b] + dc, w[a:b]
            inside = (r >= 0) & (r < n_r) & (c >= 0) & (c < n_c) & (w > 0)
            if not inside.any():
                continue
            k = np.flatnonzero(inside)
            v = flat[:, r[k] * n_c + c[k]].T.astype(np.float64)
            ok = np.isfinite(v)
            num[k] += np.where(ok, v, 0.0) * w[k, None]
            den[k] += ok * w[k, None]
        good = den >= min_weight - 1e-12
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:b] = np.where(good, num / den, np.nan)
        weight[a:b] = den.min(1) if n_t else 0.0
    return out, weight


def sample_spatial(
    stack: np.ndarray,
    rc: np.ndarray,
    min_weight: float = 0.5,
    block: int = 2048,
    method: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a (frames, rows, cols) stack at sub-pixel positions.

    The interpolation is 'linear', 'cubic', or monotonicity-clamped
    'cubic_clamped' Keys' bicubic interpolation (falling back to
    :func:`sample_bilinear` where any of the 16 bicubic neighbours is NaN
    or outside the frame).

    Parameters
    ----------
    stack : np.ndarray
        Stack of shape (frames, rows, cols).
    rc : np.ndarray
        Zero-based (row, col) positions, shape (n, 2).
    min_weight : float
        See :func:`sample_bilinear`.
    block : int
        Positions sampled at a time (memory).
    method : str
        'linear', 'cubic', or 'cubic_clamped'.

    Returns
    -------
    values : np.ndarray
        Samples, shape (n, frames).
    weight : np.ndarray
        Share of the bilinear weight with a value, smallest over frames,
        shape (n,).

    Raises
    ------
    ValueError
        If method is not one of the three, or from
        :func:`sample_bilinear`.
    """
    if method not in ("linear", "cubic", "cubic_clamped"):
        raise ValueError(f"method must be 'linear', 'cubic', or 'cubic_clamped', not {method!r}")
    lin, weight = sample_bilinear(stack, rc, min_weight=min_weight, block=block)
    if method == "linear":
        return lin, weight
    stack = np.asarray(stack)
    n_t, n_r, n_c = stack.shape
    if n_r < 4 or n_c < 4 or n_t == 0:
        return lin, weight
    from .alignment import _keys_weights

    rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
    r0 = np.floor(rc[:, 0]).astype(np.int64)
    c0 = np.floor(rc[:, 1]).astype(np.int64)
    # Interior points whose 4 x 4 stencil lies inside the frame
    in4 = (r0 >= 1) & (r0 + 2 < n_r) & (c0 >= 1) & (c0 + 2 < n_c)
    idx_in = np.flatnonzero(in4)
    if idx_in.size == 0:
        return lin, weight
    out = lin.copy()
    flat = stack.reshape(n_t, -1)
    clamp = method == "cubic_clamped"
    for a in range(0, idx_in.size, block):
        sel = idx_in[a : a + block]
        ri, ci = r0[sel], c0[sel]
        wr = _keys_weights(rc[sel, 0] - ri)
        wc = _keys_weights(rc[sel, 1] - ci)
        acc = np.zeros((sel.size, n_t), dtype=np.float64)
        all_ok = np.ones((sel.size, n_t), dtype=bool)
        lo2 = np.full((sel.size, n_t), np.inf, dtype=np.float64)
        for ia, dr in enumerate((-1, 0, 1, 2)):
            for ib, dc in enumerate((-1, 0, 1, 2)):
                v = flat[:, (ri + dr) * n_c + (ci + dc)].T.astype(np.float64)
                fin = np.isfinite(v)
                all_ok &= fin
                w_ab = (wr[ia] * wc[ib])[:, None]
                acc += np.where(fin, v, 0.0) * w_ab
                if clamp and dr in (0, 1) and dc in (0, 1):
                    lo2 = np.where(fin, np.minimum(lo2, v), lo2)
        if clamp:
            acc = np.maximum(acc, np.minimum(0.0, lo2))
        out[sel] = np.where(all_ok, acc, out[sel])
    return out, weight


def interp_frames(
    values: np.ndarray,
    src_lines: np.ndarray,
    dst_lines: np.ndarray,
    block: int = 512,
) -> np.ndarray:
    """Interpolate linearly in line number, per row of values.

    NaN samples are left out of their row's interpolation; destinations
    beyond the first or last source line with a value take that value. A
    row without any value stays NaN.

    Parameters
    ----------
    values : ndarray of shape (n, sources)
    src_lines : ndarray of shape (sources,)
        Increasing lines of the source frames.
    dst_lines : ndarray of shape (frames,)
    block : int
        Rows interpolated at a time (bounds the temporaries).

    Returns
    -------
    ndarray of float64, shape (n, frames)

    Raises
    ------
    ValueError
        If values is not (n, sources), or the source lines are not
        increasing and not empty.
    """
    values = np.asarray(values, dtype=np.float64)
    src = np.asarray(src_lines, dtype=np.float64).ravel()
    dst = np.asarray(dst_lines, dtype=np.float64).ravel()
    if values.ndim != 2 or values.shape[1] != src.size:
        raise ValueError(f"values are {values.shape}; {src.size} source lines need (n, sources)")
    if src.size == 0 or np.any(np.diff(src) <= 0):
        raise ValueError("source lines must be increasing and not empty")
    out = np.full((values.shape[0], dst.size), np.nan)
    ok = np.isfinite(values)
    full = ok.all(1)
    if full.any():
        if src.size == 1:
            out[full] = values[full, :1]
        else:
            j = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, None)
            j = np.minimum(j, src.size - 2)
            f = np.clip((dst - src[j]) / (src[j + 1] - src[j]), 0.0, 1.0)
            rows = np.flatnonzero(full)
            for a in range(0, rows.size, block):
                k = rows[a : a + block]
                v = values[k]
                out[k] = v[:, j] * (1 - f) + v[:, j + 1] * f
    for i in np.flatnonzero(~full & ok.any(1)):
        out[i] = np.interp(dst, src[ok[i]], values[i, ok[i]])
    return out


def map_baseline(
    baseline: np.ndarray,
    trial_rc: np.ndarray,
    ds_lines: np.ndarray,
    frame_lines: np.ndarray,
    photon_scale: float,
    *,
    min_weight: float = 0.5,
    drop_frames: np.ndarray | None = None,
    fallback_data: np.ndarray | None = None,
    solver_params: SolverParams | None = None,
    spatial_interp: str = "linear",
) -> MappedBaseline:
    """Map the network's baseline to a trial's selected pixels and frames.

    Parameters
    ----------
    baseline : ndarray of shape (registered frames, rows, cols)
        The network's baseline in movie counts
        (:func:`read_network_baseline`).
    trial_rc : ndarray of shape (pixels, 2)
        Zero-based positions of the selected pixels in the trial's
        registered frame (TrialData.trial_rc).
    ds_lines : ndarray of shape (registered frames,)
        One-based line of each registered frame (DSframes,
        TrialAlignment.ds_frames).
    frame_lines : ndarray of shape (frames,)
        One-based line of each extraction frame (TrialData.frame_lines).
    photon_scale : float
        Counts per unit of the data (TrialData.photon_scale).
    min_weight : float
        Least share of a pixel's bilinear weight that must fall on pixels
        with a network value (see :func:`sample_bilinear`).
    drop_frames : ndarray of bool, shape (registered frames,), optional
        Registered frames whose network values are not used (they are
        interpolated over instead).
    fallback_data : ndarray of shape (pixels, frames), optional
        The activity channel's data (TrialData.y[0]). Pixels without a
        network baseline get its starting baseline
        (:func:`~giant_python.extraction.raster.solver_baseline.initial_baseline`).
    solver_params : SolverParams, optional
        Parameters of that starting baseline (default: SILo's).

    Returns
    -------
    MappedBaseline
        The baseline at the selected pixels and extraction frames, the
        pixels without a network baseline, and the weight of each pixel.

    Raises
    ------
    ValueError
        If the baseline does not match the registration's frames,
        photon_scale is not positive and finite, drop_frames does
        not match or drops every registered frame, or fallback_data
        does not match the baseline.
    """
    baseline = np.asarray(baseline)
    ds_lines = np.asarray(ds_lines, dtype=np.float64).ravel()
    if baseline.ndim != 3 or baseline.shape[0] != ds_lines.size:
        raise ValueError(
            f"the baseline is {baseline.shape}; the registration has {ds_lines.size} frames"
        )
    if not (photon_scale > 0 and np.isfinite(photon_scale)):
        raise ValueError("photon_scale must be positive and finite")
    trial_rc = np.asarray(trial_rc, dtype=np.float64).reshape(-1, 2)
    frame_lines = np.asarray(frame_lines, dtype=np.float64).ravel()
    keep = np.ones(ds_lines.size, dtype=bool)
    if drop_frames is not None:
        drop = np.asarray(drop_frames, dtype=bool).ravel()
        if drop.size != ds_lines.size:
            raise ValueError(
                f"drop_frames has {drop.size} frames; the registration has {ds_lines.size}"
            )
        keep = ~drop
    if not keep.any():
        raise ValueError("every registered frame is dropped")
    if keep.all():  # no copy of the whole movie
        sampled, weight = sample_spatial(baseline, trial_rc, min_weight, method=spatial_interp)
    else:
        sampled, weight = sample_spatial(
            baseline[keep], trial_rc, min_weight, method=spatial_interp
        )
    values = interp_frames(sampled, ds_lines[keep], frame_lines)
    values /= photon_scale
    missing = ~np.isfinite(values).any(1)
    if fallback_data is not None and missing.any():
        data = np.asarray(fallback_data, dtype=np.float64)
        if data.shape != values.shape:
            raise ValueError(f"fallback_data is {data.shape}; the baseline is {values.shape}")
        params = solver_params or SolverParams()
        values[missing] = initial_baseline(data[missing], params)
    return MappedBaseline(values=values, missing=missing, weight=weight)


# ------------------------------------------------- the pipeline's two steps
#
# The pipeline maps in two steps, so that a container stores the baseline
# at the registration's frames (80 Hz, 2.5 times fewer than the
# extraction's) and a streamed run computes exactly what a staged one reads
# back: space and units when a trial is loaded (read_trial_baseline, kept
# as float32, as the container stores it), time and the fallback when a
# subproblem is made (subproblem_baseline).

MIN_WEIGHT = 0.5
"""Least share of a pixel's bilinear weight on pixels with a network value
(:func:`sample_bilinear`) in the pipeline."""

_IDENTITY_ATTRS = ("checkpoint", "step", "gain", "n_frames", "source")


@dataclass
class TrialBaseline:
    """The network's baseline at a trial's selected pixels, at the registration's frames.

    This is what a container stores in /baseline.

    Attributes
    ----------
    values : ndarray of float32, shape (pixels, registered frames)
        Space and units mapped (bilinear at TrialData.trial_rc, divided
        by photon_scale); NaN where a pixel has no network value.
    lines : ndarray of float64, shape (registered frames,)
        One-based line of each registered frame (DSframes).
    weight : ndarray of float64, shape (pixels,)
        Share of each pixel's bilinear weight on pixels with a value.
    identity : dict
        The baseline file (name, size, modification time) and its record of
        the network (checkpoint, step, gain, ...); with the noise law, its
        fit (``noise_law``: slope, method, pixels, and the reason when
        there is no slope; see :func:`trial_noise_slope`).
    noise_slope : float or None
        The slope of the network's noise law in the trial
        (:func:`trial_noise_slope`), when it was computed and gave one;
        None otherwise.
    noise_intercept : float or None
        The additive variance floor ``c`` of the network's noise law
        ``y = a b + c`` in the trial (:func:`trial_noise_slope`), when it
        was computed and gave one; None otherwise.
    """

    values: np.ndarray
    lines: np.ndarray
    weight: np.ndarray
    identity: dict
    noise_slope: float | None = None
    noise_intercept: float | None = None


def _attr_value(v: object) -> object:
    """Convert an HDF5 attribute to a JSON type.

    Returns
    -------
    object
        A str for bytes, a list for an array, a Python scalar for a NumPy
        scalar; anything else unchanged.
    """
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def read_trial_baseline(
    path: str | Path,
    trial_rc: np.ndarray,
    ds_lines: np.ndarray,
    photon_scale: float,
    *,
    min_weight: float = MIN_WEIGHT,
    spatial_interp: str = "linear",
) -> TrialBaseline:
    """Read the space and units of :func:`map_baseline` from a baseline file.

    Only the part of the file around the pixels is read (every pixel's
    four neighbours), so a trial's baseline is not held whole.

    Parameters
    ----------
    path : str or Path
        The trial's ``*_BASELINE-80Hz.h5``.
    trial_rc : ndarray of shape (pixels, 2)
        Zero-based positions of the selected pixels in the trial's
        registered frame (TrialData.trial_rc).
    ds_lines : ndarray of shape (registered frames,)
        One-based line of each registered frame (DSframes).
    photon_scale : float
        Counts per unit of the data.
    min_weight : float
        See :func:`sample_bilinear`.

    Returns
    -------
    TrialBaseline

    Raises
    ------
    ValueError
        If photon_scale is not positive and finite, the registered
        frames' lines do not increase, the baseline does not match the
        registration's frames, or the positions are not finite.
    """
    path = Path(path)
    trial_rc = np.asarray(trial_rc, dtype=np.float64).reshape(-1, 2)
    ds_lines = np.asarray(ds_lines, dtype=np.float64).ravel()
    if not (photon_scale > 0 and np.isfinite(photon_scale)):
        raise ValueError("photon_scale must be positive and finite")
    if ds_lines.size == 0 or np.any(np.diff(ds_lines) <= 0):
        raise ValueError("the registered frames' lines must increase")
    st = path.stat()
    with h5py.File(path, "r") as f:
        ds = f["baseline"]  # (frame, col, row), see read_network_baseline
        if ds.ndim != 3 or ds.shape[0] != ds_lines.size:
            raise ValueError(
                f"{path}: the baseline is {ds.shape}; the registration has {ds_lines.size} frames"
            )
        attrs = {k: _attr_value(f.attrs[k]) for k in _IDENTITY_ATTRS if k in f.attrs}
        n_t, n_c, n_r = ds.shape
        if trial_rc.shape[0] == 0:
            values = np.zeros((0, n_t), dtype=np.float32)
            weight = np.zeros(0)
        else:
            if not np.isfinite(trial_rc).all():
                raise ValueError("positions must be finite")
            lo = np.floor(trial_rc.min(0)).astype(np.int64) - 1
            hi = np.floor(trial_rc.max(0)).astype(np.int64) + 2
            r0, c0 = (int(v) for v in np.clip(lo, 0, [n_r - 1, n_c - 1]))
            r1, c1 = (int(v) for v in np.clip(hi, 0, [n_r - 1, n_c - 1]))
            # every 4 x 4 neighbour inside the frame is inside the box
            stack = ds[:, c0 : c1 + 1, r0 : r1 + 1].transpose(0, 2, 1)
            sampled, weight = sample_spatial(
                stack,
                trial_rc - np.array([r0, c0]),
                min_weight,
                method=spatial_interp,
            )
            del stack
            values = (sampled / photon_scale).astype(np.float32)
    identity = {
        "file": {
            "name": path.name,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        },
        "network": attrs,
        "min_weight": float(min_weight),
        "spatial_interp": spatial_interp,
        "missing_pixels": int((~np.isfinite(values).any(1)).sum()),
    }
    return TrialBaseline(values, ds_lines.copy(), weight, identity)


def subproblem_baseline(
    values: np.ndarray,
    lines: np.ndarray,
    frame_lines: np.ndarray,
    data: np.ndarray,
    solver_params: SolverParams | None = None,
) -> np.ndarray:
    """Time and the fallback of :func:`map_baseline`, for some pixels.

    Parameters
    ----------
    values : ndarray of shape (pixels, registered frames)
        Rows of :attr:`TrialBaseline.values`.
    lines : ndarray of shape (registered frames,)
        :attr:`TrialBaseline.lines`.
    frame_lines : ndarray of shape (frames,)
        One-based line of each extraction frame.
    data : ndarray of shape (pixels, frames)
        The activity channel's data at the same pixels; a pixel without a
        network value gets its starting baseline
        (:func:`~giant_python.extraction.raster.solver_baseline.initial_baseline`).
    solver_params : SolverParams, optional
        Parameters of that starting baseline (default: SILo's).

    Returns
    -------
    ndarray of float32, shape (pixels, frames)
        The baseline in the data's units (Subproblem.baseline).

    Raises
    ------
    ValueError
        If data does not match the baseline.
    """
    out = interp_frames(values, lines, frame_lines)
    missing = ~np.isfinite(out).any(1)
    if missing.any():
        data = np.asarray(data, dtype=np.float64)
        if data.shape != out.shape:
            raise ValueError(f"the data are {data.shape}; the baseline is {out.shape}")
        out[missing] = initial_baseline(data[missing], solver_params or SolverParams())
    return out.astype(np.float32)


def _alignment_pooling_stats(
    alignment_path: Path,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    n_t: int,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> tuple[np.ndarray, float, float, np.ndarray | None]:
    """Read the pooling statistics of an alignment file.

    These are the retained-frame mask keep80, 80 Hz spatial attenuation
    q80, kappa80, and cropped mean varFacDS from
    alignment_path.

    Returns
    -------
    keep80 : np.ndarray
        Boolean mask of the retained 80 Hz frames, shape (n_t,).
    q80 : float
        The 80 Hz spatial attenuation (at least 0.25).
    kappa80 : float
        The 80 Hz kappa.
    vf_box : np.ndarray or None
        Mean varFacDS over the retained frames, cropped to the box;
        None if the alignment file has no three-dimensional varFacDS.
    """
    from .trial import discard_frames

    q80 = 4.0 / 9.0
    vf_box = None
    kappa80 = 1.0 / (2.0 * (1.0 - np.exp(-3.0)))
    keep80 = np.ones(n_t, dtype=bool)
    with h5py.File(alignment_path, "r") as af:
        if "recNegErr" in af and "alignHz" in af:
            rne = np.asarray(af["recNegErr"], np.float64).ravel()[:n_t]
            hz = float(np.asarray(af["alignHz"]).ravel()[0])
            disc = discard_frames(rne, hz, motion_thresh, discard_initial_s)
            if (~disc).any():
                keep80 = ~disc
        if "motionDSr" in af and "motionDSc" in af:
            mr = np.asarray(af["motionDSr"], np.float64).ravel()[:n_t]
            mc = np.asarray(af["motionDSc"], np.float64).ravel()[:n_t]
            ok_m = keep80 & np.isfinite(mr) & np.isfinite(mc)
            if ok_m.any():
                fr = np.mod(mr[ok_m], 1.0)
                fc = np.mod(mc[ok_m], 1.0)
                q80 = float(np.mean(((1 - fr) ** 2 + fr**2) * ((1 - fc) ** 2 + fc**2)))
        if "slap2" in af and "varFacDS" in af["slap2"]:
            ds_vf = af["slap2/varFacDS"]
            if ds_vf.ndim == 3:
                shape2 = (r1 - r0 + 1, c1 - c0 + 1)
                tot_vf = np.zeros(shape2, dtype=np.float64)
                cnt_vf = np.zeros(shape2, dtype=np.int64)
                for t0 in range(0, n_t, 256):
                    t1 = min(t0 + 256, n_t)
                    km = keep80[t0:t1]
                    if not km.any():
                        continue
                    blk = np.asarray(ds_vf[t0:t1, c0 : c1 + 1, r0 : r1 + 1], np.float64).transpose(
                        0, 2, 1
                    )[km]
                    fin = np.isfinite(blk)
                    tot_vf += np.where(fin, blk, 0.0).sum(0)
                    cnt_vf += fin.sum(0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    vf_box = np.where(cnt_vf > 0, tot_vf / cnt_vf, np.nan)
    return keep80, max(q80, 0.25), kappa80, vf_box


class TrialSdScale(NamedTuple):
    """The factor of :func:`trial_sd_scale` and what it was made of.

    Attributes
    ----------
    scale : ndarray of shape (pixels,)
        The factor, after the fill and the clipping.
    b_mean : ndarray of shape (pixels,)
        The pixel's mean network baseline over the kept frames.
    good : ndarray of bool, shape (pixels,)
        Whether the pixel's own factor was finite and positive.
    varfac_from_file : bool
        Whether the variance multiplier came from the alignment file's
        ``varFacDS``. Without it, the per-pixel median of ``trial.finv``
        stands in, which the samples filled in for discarded or missing
        frames (with a very large multiplier) can dominate.
    """

    scale: np.ndarray
    b_mean: np.ndarray
    good: np.ndarray
    varfac_from_file: bool


def trial_sd_scale(
    trial: TrialData,
    base_path: str | Path,
    alignment_path: str | Path,
    tb: TrialBaseline,
    *,
    min_weight: float = MIN_WEIGHT,
    spatial_interp: str = "linear",
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> TrialSdScale | None:
    """The network's variance per pixel over the solver's variance model.

    The pooling-deattenuated network ``/sd`` squared (in units of
    ``photon_scale``, averaged over the frames the trial keeps) over
    ``(b + 1) * varFacDS * kappa80``, ``b`` the pixel's mean network
    baseline over those frames: the factor by which
    :func:`apply_trial_sd_finv` scales ``trial.finv``, and the data of
    the noise law's slope (:func:`trial_noise_slope`). Factors that are
    not finite and positive (``good`` False) are filled with the median
    of the others, and all are clipped to 0.05 to 20 times it. Without
    ``/slap2/varFacDS`` in the alignment file the per-pixel median of
    ``trial.finv`` stands in for it (``varfac_from_file`` False).

    Parameters
    ----------
    trial : TrialData
        The loaded trial (``trial_rc``, ``photon_scale``, ``finv``).
    base_path : str or Path
        The trial's ``*_BASELINE-80Hz.h5``.
    alignment_path : str or Path
        The trial's alignment file (discarded frames, motion,
        ``varFacDS``).
    tb : TrialBaseline
        The network's baseline at the trial's pixels.
    min_weight, spatial_interp
        Sampling of ``/sd`` at the pixels (:func:`sample_spatial`).
    motion_thresh, discard_initial_s : float
        The frames the trial discards (they are left out of the means).

    Returns
    -------
    TrialSdScale or None
        ``(scale, b_mean, good, varfac_from_file)``. None when the trial
        has no pixels, the file has no ``/sd`` or no pixel gives a
        factor.
    """
    base_path = Path(base_path)
    n_px = trial.trial_rc.shape[0]
    if n_px == 0:
        return None
    with h5py.File(base_path, "r") as f:
        if "sd" not in f:
            return None
        n_t, n_c, n_r = f["sd"].shape
    lo = np.floor(trial.trial_rc.min(0)).astype(np.int64) - 1
    hi = np.floor(trial.trial_rc.max(0)).astype(np.int64) + 2
    r0, c0 = (int(v) for v in np.clip(lo, 0, [n_r - 1, n_c - 1]))
    r1, c1 = (int(v) for v in np.clip(hi, 0, [n_r - 1, n_c - 1]))
    rel_rc = trial.trial_rc - np.array([r0, c0])
    keep80, q80, kappa80, vf_box = _alignment_pooling_stats(
        Path(alignment_path),
        r0,
        r1,
        c0,
        c1,
        n_t,
        motion_thresh,
        discard_initial_s,
    )
    tot_sd2 = np.zeros(n_px, dtype=np.float64)
    cnt_sd2 = np.zeros(n_px, dtype=np.int64)
    inv_ps2 = 1.0 / (float(trial.photon_scale) ** 2)
    with h5py.File(base_path, "r") as f:
        ds_sd = f["sd"]
        for t0 in range(0, n_t, 256):
            t1 = min(t0 + 256, n_t)
            km = keep80[t0:t1]
            if not km.any():
                continue
            blk = ds_sd[t0:t1, c0 : c1 + 1, r0 : r1 + 1].transpose(0, 2, 1)[km]
            sd_b, _ = sample_spatial(blk, rel_rc, min_weight=min_weight, method=spatial_interp)
            fin = np.isfinite(sd_b)
            tot_sd2 += np.where(fin, (sd_b**2) * inv_ps2, 0.0).sum(1)
            cnt_sd2 += fin.sum(1)
    b_keep = tb.values[:, keep80[: tb.values.shape[1]]].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        var_pool = np.where(cnt_sd2 > 0, tot_sd2 / cnt_sd2, np.nan) / q80
        b_mean = np.nanmean(np.maximum(0.0, b_keep), 1)
        if vf_box is not None:
            vf_px, _ = sample_bilinear(vf_box[None], rel_rc, min_weight=min_weight)
            vf_m = vf_px[:, 0]
        else:
            vf_m = np.nanmedian(trial.finv, axis=1)
        denom = (b_mean + 1.0) * vf_m * kappa80
        scale = np.where(denom > 0, var_pool / denom, np.nan)
    good = np.isfinite(scale) & (scale > 0)
    if not good.any():
        return None
    fill = float(np.median(scale[good]))
    scale = np.where(good, np.clip(scale, 0.05 * fill, 20.0 * fill), fill)
    return TrialSdScale(scale, b_mean, good, vf_box is not None)


def apply_trial_sd_finv(
    trial,
    base_path,
    alignment_path,
    tb: TrialBaseline,
    *,
    min_weight: float = MIN_WEIGHT,
    spatial_interp: str = "linear",
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> bool:
    """Scale ``trial.finv`` in place by pooling-deattenuated network ``/sd``
    relative to ``(b + 1) * varFacDS * kappa80`` when ``/sd`` is present
    (the factor of :func:`trial_sd_scale`; ``solver_sd``).

    Returns
    -------
    bool
        Whether ``finv`` was scaled (``tb.identity['has_sd']`` is then
        set).
    """
    out = trial_sd_scale(
        trial,
        base_path,
        alignment_path,
        tb,
        min_weight=min_weight,
        spatial_interp=spatial_interp,
        motion_thresh=motion_thresh,
        discard_initial_s=discard_initial_s,
    )
    if out is None:
        return False
    # with varFacDS or its stand-in from finv alike (solver_sd as before)
    trial.finv = (trial.finv * out.scale[:, None]).astype(trial.finv.dtype)
    tb.identity["has_sd"] = True
    return True


NOISE_LAW_MIN_BINS = 3
"""Least number of baseline bins the noise law's slope is fitted to
(:func:`noise_law_slope`); with fewer, the median ratio is used."""

NOISE_LAW_BIN_PIXELS = 50
"""Least number of pixels of a bin of :func:`noise_law_slope`."""


def noise_law_fit(b, y) -> tuple[float, float, str] | None:
    """The slope and intercept of the network's variance against baseline.

    The network's variance at a pixel (``y``, in the data's units: the
    factor of :func:`trial_sd_scale` times ``b + 1``) grows with its
    baseline ``b``, close to ``y = a b + c`` with a small ``c``. Pixels
    with finite values and positive ``b`` and ``y`` are binned in 14
    bins equally spaced in ``log b`` between its 1st and 99th
    percentiles; for the bins with at least ``NOISE_LAW_BIN_PIXELS``
    pixels, ``(a, c)`` is fitted to the bins' medians of ``b`` and ``y``
    by least squares in ``log(a b + c)`` (``a`` in 0.01 to 100, ``c`` in
    1e-6 to 10, starting from 5 and 0.05). With fewer than
    ``NOISE_LAW_MIN_BINS`` such bins the slope is the median of ``y / b``
    and the intercept is ``0.0``.

    Parameters
    ----------
    b, y : array_like of shape (pixels,)
        Mean baseline and the network's variance per pixel.

    Returns
    -------
    (float, float, str) or None
        ``(slope_a, intercept_c, method)`` where ``method`` is ``'bins'``
        or ``'ratio'``; None when no pixel is usable or the ratio is not
        a finite positive number.
    """
    from scipy.optimize import least_squares

    b = np.asarray(b, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if b.shape != y.shape:
        raise ValueError(f"b has {b.size} pixels and y {y.size}")
    fin = np.isfinite(b) & np.isfinite(y) & (b > 0) & (y > 0)
    b, y = b[fin], y[fin]
    if b.size == 0:
        return None
    edges = np.exp(
        np.linspace(
            np.log(np.percentile(b, 1)), np.log(np.percentile(b, 99)), 15
        )
    )
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (b >= lo) & (b < hi)
        if inside.sum() >= NOISE_LAW_BIN_PIXELS:
            bins.append((np.median(b[inside]), np.median(y[inside])))
    if len(bins) >= NOISE_LAW_MIN_BINS:
        bins = np.array(bins)
        fit = least_squares(
            lambda p: np.log(p[0] * bins[:, 0] + p[1]) - np.log(bins[:, 1]),
            [5.0, 0.05],
            bounds=([0.01, 1e-6], [100, 10]),
        )
        return float(fit.x[0]), float(fit.x[1]), "bins"
    ratio = float(np.median(y / b))
    if np.isfinite(ratio) and ratio > 0:
        return ratio, 0.0, "ratio"
    return None


def noise_law_slope(b, y) -> tuple[float, str] | None:
    """The slope of the network's variance against the baseline.

    Thin wrapper around :func:`noise_law_fit` returning ``(slope, method)``
    or None when no pixel is usable.

    Parameters
    ----------
    b, y : array_like of shape (pixels,)
        Mean baseline and the network's variance per pixel.

    Returns
    -------
    (float, str) or None
        The slope ``a`` and how it was found ('bins' or 'ratio'); None
        when no pixel is usable or the ratio is not a finite positive
        number.
    """
    res = noise_law_fit(b, y)
    return None if res is None else (res[0], res[2])


def trial_noise_slope(
    trial,
    base_path,
    alignment_path,
    tb: TrialBaseline,
    *,
    min_weight: float = MIN_WEIGHT,
    spatial_interp: str = "linear",
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> float | None:
    """The slope of the network's noise law in a loaded trial.

    The network's variance per pixel (:func:`trial_sd_scale`'s factor
    times ``b + 1``, in the data's units) against the pixel's mean
    baseline ``b``, over the pixels whose own factor is finite and
    positive, fitted by :func:`noise_law_fit`. The calibrated event
    penalty with ``lam_level='law'`` predicts the noise of its fit
    statistic from it (``Subproblem.noise_slope``). ``trial.finv`` is
    not changed. The factor must have been made with the alignment
    file's ``varFacDS`` (the law was validated so): the stand-in that
    :func:`trial_sd_scale` takes without it, the median of
    ``trial.finv``, is the fill value at pixels missing in most frames,
    and the slope would come out far too low. Without ``varFacDS`` there
    is no slope.

    The result is recorded in ``tb.noise_slope``, ``tb.noise_intercept``,
    and in ``tb.identity['noise_law']``: ``slope`` (or None),
    ``intercept`` (or None), ``method`` ('bins', 'ratio' or None),
    ``pixels`` (the pixels fitted) and ``reason`` (None with a slope,
    otherwise why there is none: 'no pixels', 'no /sd', 'no pixel gives
    a factor', 'no varFacDS' or 'no usable pixel').

    Parameters
    ----------
    trial, base_path, alignment_path, tb, min_weight, spatial_interp,
    motion_thresh, discard_initial_s
        As for :func:`trial_sd_scale`.

    Returns
    -------
    float or None
        The slope; None (with the reason recorded) when the file has no
        ``/sd``, the alignment file no ``varFacDS``, or no pixel gives a
        value.
    """
    out = trial_sd_scale(
        trial,
        base_path,
        alignment_path,
        tb,
        min_weight=min_weight,
        spatial_interp=spatial_interp,
        motion_thresh=motion_thresh,
        discard_initial_s=discard_initial_s,
    )
    record = {
        "slope": None,
        "method": None,
        "pixels": 0,
        "reason": None,
    }
    if out is None:
        record["reason"] = _no_factor_reason(trial, base_path)
    elif not out.varfac_from_file:
        record["reason"] = "no varFacDS"
    else:
        b = out.b_mean[out.good]
        y = (out.scale * (out.b_mean + 1.0))[out.good]
        usable = np.isfinite(b) & np.isfinite(y) & (b > 0) & (y > 0)
        record["pixels"] = int(usable.sum())
        fit = noise_law_fit(b, y)
        if fit is None:
            record["reason"] = "no usable pixel"
        else:
            record["slope"] = float(fit[0])
            record["intercept"] = float(fit[1])
            record["method"] = fit[2]
    tb.identity["noise_law"] = record
    tb.noise_slope = record["slope"]
    tb.noise_intercept = record.get("intercept")
    return tb.noise_slope


def _no_factor_reason(trial, base_path) -> str:
    """Why :func:`trial_sd_scale` gave no factor for a trial."""
    if trial.trial_rc.shape[0] == 0:
        return "no pixels"
    with h5py.File(base_path, "r") as f:
        if "sd" not in f:
            return "no /sd"
    return "no pixel gives a factor"
