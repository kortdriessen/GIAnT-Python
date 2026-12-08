"""Activity mask of an F0 training trial.

Where the fine-tuning loss on a recording is zeroed because a source may be
active.

The mask comes from SILo's source-level fit, not from the pixel's own
samples (a cut on the samples, such as movie > baseline + 2 SD, keeps
the samples whose noise happened to be low and biases the kept mean and
variance):

* **When.** 200 Hz frames where a source's dF_denoised exceeds k
  times its noise, the robust SD of dF_ls - dF_denoised over the path's
  kept frames; widened forward by widen_tau decay constants of the
  activity channel (SILo's tau_s, 24 ms for iGluSnFR4f), moved to the
  nearest 80 Hz frame and widened on both sides by
  share_frames 80 Hz frames (frames formed from shared samples).
* **Where.** The source's footprint support in the trial (as the activity
  is placed) dilated by a disk of margin_px.
* **Spots without a source** (spots='seeds'). Seeds SILo kept no source
  for (its plan's seeds without a source, and sources the kinetics test
  rejected): a disk of margin_px + 1.5 px in every frame.

The numbers were chosen on the GFP control 847983 with injected events
(GIAnT-Python export docs, f0_export.rst).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage, sparse

SPOT_MODES = ("none", "seeds")


@dataclass(frozen=True)
class MaskRule:
    """The activity mask's rule.

    Attributes
    ----------
    k : float
        Threshold on dF_denoised in units of the source's noise.
    margin_px : float
        Disk dilation of each footprint's support (px).
    widen_tau : float
        Forward widening after each crossing, in decay constants of the
        activity channel (2: 48 ms for iGluSnFR4f's 24 ms).
    share_frames : int
        80 Hz frames added on both sides (samples shared by neighbouring
        frames).
    spots : str
        'seeds' (mask seeds without a source in every frame) or
        'none'.
    """

    k: float = 3.0
    margin_px: float = 1.0
    widen_tau: float = 2.0
    share_frames: int = 6
    spots: str = "none"

    def check(self) -> None:
        """Refuse an invalid rule.

        Raises
        ------
        ValueError
            If k, margin_px or widen_tau is not finite and >= 0 (k also > 0),
            share_frames is not an integer >= 0, or spots is not a known mode.
        """
        for name in ("k", "margin_px", "widen_tau"):
            v = float(getattr(self, name))
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"mask {name} {v!r} is not finite and >= 0")
        if self.k <= 0:
            raise ValueError("mask k must be > 0")
        if int(self.share_frames) != self.share_frames or self.share_frames < 0:
            raise ValueError("mask share_frames must be an integer >= 0")
        if self.spots not in SPOT_MODES:
            raise ValueError(f"mask spots must be one of {SPOT_MODES}")

    def attrs(self) -> dict:
        """Return the rule as trial-file attributes.

        Returns
        -------
        dict
            The activityMask* attributes (K, MarginPx, WidenTau, ShareFrames
            and Spots) holding the rule's fields.
        """
        return {
            "activityMaskK": float(self.k),
            "activityMaskMarginPx": float(self.margin_px),
            "activityMaskWidenTau": float(self.widen_tau),
            "activityMaskShareFrames": int(self.share_frames),
            "activityMaskSpots": self.spots,
        }


def robust_sd(x: np.ndarray) -> float:
    """1.4826 times the median absolute deviation (NaN ignored).

    Returns
    -------
    float
        The robust standard deviation of the finite values, or NaN when there are none.
    """
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def source_noise(ls: np.ndarray, den: np.ndarray, discard: ArrayLike) -> np.ndarray:
    """Each source's noise.

    The robust SD of dF_ls - dF_denoised over the kept 200 Hz frames of
    the path ((frames, sources) inputs).

    Returns
    -------
    np.ndarray
        The robust noise SD of each source, shape (sources,).
    """
    ok = ~np.asarray(discard, bool)
    r = np.asarray(ls, np.float64)[ok] - np.asarray(den, np.float64)[ok]
    return np.array([robust_sd(r[:, j]) for j in range(r.shape[1])])


def nearest_frames(ds_lines: ArrayLike, lines200: ArrayLike) -> np.ndarray:
    """Find the nearest 80 Hz frame of each 200 Hz frame line.

    Returns
    -------
    np.ndarray
        The index of the nearest 80 Hz frame for each 200 Hz frame line, int64.
    """
    ds = np.asarray(ds_lines, np.float64)
    x = np.asarray(lines200, np.float64)
    if ds.size == 1:
        return np.zeros(x.size, np.int64)
    i = np.clip(np.searchsorted(ds, x), 1, ds.size - 1)
    left = x - ds[i - 1] < ds[i] - x
    return np.where(left, i - 1, i).astype(np.int64)


def temporal_mask(
    den: ArrayLike,
    sigma: np.ndarray,
    lines200: ArrayLike,
    discard200: ArrayLike,
    ds_lines: ArrayLike,
    rule: MaskRule,
    tau200: float,
) -> np.ndarray:
    """Mask each source's 80 Hz frames, (sources, frames80) bool.

    Parameters
    ----------
    den : ndarray (frames200, sources)
        dF_denoised of the trial.
    sigma : ndarray (sources,)
        :func:`source_noise`.
    lines200, discard200 : ndarray (frames200,)
        SILo's frame lines and discarded frames of the trial.
    ds_lines : ndarray (frames80,)
        The movie's frame lines (DSframes).
    rule : MaskRule
    tau200 : float
        The activity channel's decay constant in 200 Hz frames (SILo's
        tau_full, tau_s times the frame rate).

    Returns
    -------
    np.ndarray
        The (sources, frames80) bool mask, True where a source's 80 Hz frame is masked.
    """
    den = np.nan_to_num(np.asarray(den, np.float64))
    n = den.shape[1] if den.ndim == 2 else 0
    T = np.asarray(ds_lines).size
    out = np.zeros((n, T), bool)
    if n == 0 or den.shape[0] == 0:
        return out
    L = int(round(rule.widen_tau * float(tau200)))
    near = nearest_frames(ds_lines, lines200)
    keep = ~np.asarray(discard200, bool)
    share = np.ones(2 * int(rule.share_frames) + 1, bool)
    sig = np.where(np.isfinite(sigma), sigma, np.inf)
    i = np.arange(den.shape[0])
    for s in range(n):
        above = (den[:, s] > rule.k * sig[s]) & keep
        if not above.any():
            continue
        if L > 0:  # forward: any crossing in the last L frames
            c = np.concatenate([[0], np.cumsum(above)])
            above = (c[i + 1] - c[np.maximum(0, i - L)]) > 0
        f = np.zeros(T, bool)
        f[near[above]] = True
        out[s] = ndimage.binary_dilation(f, share) if share.size > 1 else f
    return out


def _disk(r: float) -> np.ndarray:
    """Build a disk structuring element of radius r px.

    Returns
    -------
    np.ndarray
        The (2n + 1, 2n + 1) bool disk, with n = ceil(r).
    """
    n = int(np.ceil(r))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    return (x * x + y * y) <= r * r + 1e-9


def activity_mask(
    H: sparse.spmatrix | None,
    tm: np.ndarray | None,
    shape: tuple,
    crop: tuple,
    rule: MaskRule,
    spots_rc: np.ndarray | None = None,
    n_frames: int = 0,
) -> np.ndarray:
    """Build the trial's activity mask in the crop.

    (frames, rows, cols) uint8 (1: the loss is zeroed).

    Parameters
    ----------
    H : sparse (pixels, sources) or None
        The footprints in the trial frame (as the activity is placed).
    tm : ndarray (sources, frames) or None
        :func:`temporal_mask`.
    shape : tuple
        (rows, cols) of the trial frame.
    crop : tuple
        (r0, r1, c0, c1) of the written arrays.
    rule : MaskRule
    spots_rc : ndarray (m, 2), optional
        Seeds without a source in the trial frame (NaN rows ignored).
    n_frames : int
        Frames when there is no temporal mask.

    Returns
    -------
    np.ndarray
        The (frames, rows, cols) uint8 mask in the crop (1: the loss is zeroed).
    """
    R, C = shape
    r0, r1, c0, c1 = crop
    T = tm.shape[1] if tm is not None else int(n_frames)
    out = np.zeros((T, r1 - r0, c1 - c0), np.uint8)
    m = float(rule.margin_px)
    se = _disk(m) if m > 0 else None
    pad = int(np.ceil(m))
    if H is not None and tm is not None and tm.size:
        Hc = H.tocsc()
        for j in range(Hc.shape[1]):
            fr = np.flatnonzero(tm[j])
            pix = Hc.indices[Hc.indptr[j] : Hc.indptr[j + 1]]
            if fr.size == 0 or pix.size == 0:
                continue
            rr, cc = np.divmod(pix, C)
            if se is not None:  # dilate in the footprint's own box
                a0, a1 = max(0, rr.min() - pad), min(R, rr.max() + pad + 1)
                b0, b1 = max(0, cc.min() - pad), min(C, cc.max() + pad + 1)
                box = np.zeros((a1 - a0, b1 - b0), bool)
                box[rr - a0, cc - b0] = True
                box = ndimage.binary_dilation(box, se)
                rr, cc = np.nonzero(box)
                rr, cc = rr + a0, cc + b0
            ok = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
            if ok.any():  # every masked frame x every pixel of the disk
                out[fr[:, None], (rr[ok] - r0)[None, :], (cc[ok] - c0)[None, :]] = 1
    if rule.spots == "seeds" and spots_rc is not None and len(spots_rc):
        qr, qc = np.mgrid[r0:r1, c0:c1]
        hit = np.zeros(qr.shape, bool)
        for q in np.asarray(spots_rc, np.float64).reshape(-1, 2):
            if np.all(np.isfinite(q)):
                hit |= np.hypot(qr - q[0], qc - q[1]) <= m + 1.5
        out[:, hit] = 1
    return out
