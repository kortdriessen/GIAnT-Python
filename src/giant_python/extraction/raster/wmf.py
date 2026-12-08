"""Source seeds from whitened matched filtering of aligned raster trials.

Port of GIAnT-MATLAB's findSourcesWMF.m at e61873b. The input is
(trials, rows, columns) with NaN outside each trial's imaged area. All
positions, including anchors, are zero-based [row, column]. Ties in peak
strength follow MATLAB's column-major search order.

The filter matches the shape of isolated sources and whitens the measured
background. Nearby maxima need a dip in the full image and in both trial
halves. Additional seeds must have a reproducible peak in the fit residual.
With fewer than four imaged trials the direct function uses the full-image
dip only, skips the fit and accepts activity in a single trial.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import ndimage, sparse
from scipy.fft import fft2, ifft2
from scipy.sparse.linalg import spsolve

from .alignment import CubicInterpolant, interp2_linear, matlab_round
from .localization import nanmedfilt2
from .peaks import _MAD_SCALE, ordfilt3x3
from .seeding import disk_strel

_MERGE_PX = 6
_Z_PRES = 4
_MIN_TRIALS = 2
_MIN_HALF = 2


@dataclass
class _Filter:
    """Padded FFT filter and the median and scale of its reference image."""

    ks: np.ndarray
    nf: tuple[int, int]
    med: float
    sc: float


def find_sources_wmf(
    act_t: np.ndarray,
    wmf_peak_th: float,
    wmf_dip: float,
    wmf_deblend_th: float,
    nan_thresh: float,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Return subpixel seeds and matched-filter diagnostics for aligned trials.

    Parameters
    ----------
    act_t : array-like
        Trial images (trials, rows, columns), NaN where unmeasured.
    wmf_peak_th, wmf_dip, wmf_deblend_th : float
        Minimum filtered maximum, intervening dip and residual maximum,
        respectively. Infinite deblending threshold skips the fit.
    nan_thresh : float
        Maximum allowed fraction of missing trials at a pixel.
    exclude_mask : array-like of bool, optional
        Pixels in the common frame excluded from seeding.

    Returns
    -------
    seeds : ndarray
        Zero-based [row, column] positions, strongest first, shape (n, 2).
    info : dict
        Full-data images Z and F, source kernel K, noise autocorrelation R
        and per-seed value, n_trials and added (by deblending).

    Raises
    ------
    ValueError
        If act_t is not three-dimensional, a threshold is NaN or negative,
        or exclude_mask does not match the trial image shape.
    """
    act_t = np.asarray(act_t)
    if act_t.ndim != 3:
        raise ValueError("act_t must have shape (trials, rows, columns)")
    # a NaN threshold compares false everywhere and would silently switch
    # a test off; only wmf_deblend_th may be infinite (no deblending)
    given = {
        "wmf_peak_th": wmf_peak_th,
        "wmf_dip": wmf_dip,
        "wmf_deblend_th": wmf_deblend_th,
        "nan_thresh": nan_thresh,
    }
    for name, value in given.items():
        if not value >= 0:
            raise ValueError(f"{name} must be nonnegative, not {value!r}")
    shape = act_t.shape[1:]
    mask = (
        np.zeros(shape, dtype=bool)
        if exclude_mask is None or np.size(exclude_mask) == 0
        else np.asarray(exclude_mask, dtype=bool)
    )
    if mask.shape != shape:
        raise ValueError("exclude_mask must match the trial image shape")
    if not act_t.size or np.isnan(act_t).all():
        info = {key: np.empty((0, 0)) for key in ("Z", "F", "K", "R")}
        info.update(
            value=np.empty(0),
            n_trials=np.empty(0, int),
            added=np.empty(0, bool),
        )
        return np.empty((0, 2)), info

    z_t, z_a = _trial_images(act_t)
    imaged = np.flatnonzero(~np.isnan(z_t).all(axis=(1, 2)))
    use_halves = imaged.size >= 2 * _MIN_HALF
    min_trials = _MIN_TRIALS if use_halves else 1
    z = _combine_trials(z_t, nan_thresh)
    f, k, r, flt = _wmf_image(z)
    zh = (
        tuple(_combine_trials(z_t[ids], nan_thresh) for ids in (imaged[::2], imaged[1::2]))
        if use_halves
        else ()
    )
    del z_t
    # Each half estimates its own kernel for the dip test. Deblending
    # instead normalizes the full-data filter on each half.
    fh = tuple(_wmf_image(half)[0] for half in zh)
    cand = _candidates(f, z_a, mask, wmf_peak_th, min_trials)
    kept = _keep_candidates(cand, f, fh, wmf_dip)
    seeds = _centroids(z, kept)
    anchors = kept[:, :2].astype(int)
    values = kept[:, 2]
    added = np.zeros(values.size, dtype=bool)
    if use_halves and np.isfinite(wmf_deblend_th) and len(seeds):
        seeds, values, added, anchors = _deblend(
            z,
            zh,
            seeds,
            values,
            k,
            flt,
            max(wmf_deblend_th, wmf_peak_th),
            _MERGE_PX,
            mask,
            anchors,
        )
    seeds, values, counts, added = _finish_seeds(
        seeds, values, added, anchors, z, z_a, mask, min_trials
    )
    return seeds, {
        "Z": z,
        "F": f,
        "K": k,
        "R": r,
        "value": values,
        "n_trials": counts,
        "added": added,
    }


def _trial_images(act_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-trial robust z images and neighbourhood activity (zT, zA).

    Returns
    -------
    z_t : np.ndarray
        Per-trial robust z images, NaN for unmeasured trials.
    z_a : np.ndarray
        Per-trial maximum over the 3 x 3 neighbourhood of the smoothed z image.
    """
    z_t = np.full(act_t.shape, np.nan)
    z_a = np.full(act_t.shape, -np.inf)
    dy, dx = np.mgrid[-3:4, -3:4]
    g = np.exp(-(dx**2 + dy**2) / 2)
    g /= g.sum()
    for t, trial in enumerate(act_t):
        a = np.asarray(trial, dtype=np.float64)
        if np.isnan(a).all():
            continue
        z_t[t] = _robust_z(a - nanmedfilt2(a, size=5))
        z = _robust_z(_filt_nan(z_t[t], g))
        z[np.isnan(z)] = -np.inf
        # ordfilt2(z, 9, ones(3)): z is NaN-free, and padding is zero.
        z_a[t] = ndimage.maximum_filter(z, size=3, mode="constant", cval=0)
    return z_t, z_a


def _combine_trials(z_t: np.ndarray, nan_thresh: float) -> np.ndarray:
    """Robustly standardize the trial mean after the missing-coverage cut.

    Returns
    -------
    np.ndarray
        Standardized trial-mean image, NaN where too many trials are missing.
    """
    measured = ~np.isnan(z_t)
    n = measured.sum(axis=0)
    sums = np.sum(z_t, axis=0, where=measured, initial=0.0)
    mean = np.full(n.shape, np.nan)
    np.divide(sums, n, out=mean, where=n > 0)
    mean[(len(z_t) - n) / len(z_t) > nan_thresh] = np.nan
    return _robust_z(mean)


def _robust_z(a: np.ndarray) -> np.ndarray:
    """Standardize the measured pixels by their median and robust scale.

    Returns
    -------
    np.ndarray
        The image minus its median, divided by its robust scale.
    """
    v = a[~np.isnan(a)]
    med = np.median(v) if v.size else np.nan
    return (a - med) / _robust_scale(v)


def _robust_scale(v: np.ndarray) -> float:
    """Return the MAD scale with sample SD and unit-scale fallbacks.

    Returns
    -------
    float
        The scaled median absolute deviation, or the sample SD, or 1.0.
    """
    if v.size < 2:
        return 1.0
    s = np.median(np.abs(v - np.median(v))) / _MAD_SCALE
    if not s > 0:
        s = v.std(ddof=1)
    return s if s > 0 else 1.0


def _filt_nan(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Correlate with zero padding, normalizing by the measured weights.

    Returns
    -------
    np.ndarray
        The filtered image, NaN where a is unmeasured.
    """
    measured = ~np.isnan(a)
    weights = ndimage.correlate(measured.astype(float), k, mode="constant")
    values = ndimage.correlate(np.where(measured, a, 0), k, mode="constant")
    out = np.full(a.shape, np.nan)
    return np.divide(values, weights, out=out, where=measured)


def _wmf_image(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, _Filter]:
    """Return F, K, R and the normalized frequency-domain filter for Z.

    Returns
    -------
    f : np.ndarray
        Normalized matched-filter image.
    k : np.ndarray
        Source kernel.
    r : np.ndarray
        Noise autocorrelation.
    flt : _Filter
        Normalized frequency-domain filter.
    """
    khw, ahw = 4, 7
    k = _source_kernel(z, khw)
    active = ndimage.binary_dilation(z > 3, structure=disk_strel(3))
    background = ~np.isnan(z) & ~active
    nf = tuple(2 ** (n + ahw).bit_length() for n in z.shape)
    power = np.abs(fft2(np.where(background, z, 0), s=nf)) ** 2
    pairs = np.abs(fft2(background.astype(float), s=nf)) ** 2
    acf = ifft2(power).real / np.maximum(ifft2(pairs).real, 1)

    lag = np.arange(-ahw, ahw + 1)
    lag_idx = np.ix_(lag % nf[0], lag % nf[1])
    radius = np.hypot(lag[:, None], lag)
    r = acf[lag_idx]
    if r[ahw, ahw] > 0:
        r /= r[ahw, ahw]
    else:
        r = (radius == 0).astype(float)
    r *= np.cos(np.pi / 2 * np.minimum(radius / (ahw + 1), 1)) ** 2
    rp = np.zeros(nf)
    rp[lag_idx] = r
    spectrum = fft2(rp).real
    spectrum = np.maximum(spectrum, 0.02 * spectrum.max())

    kl = np.arange(-khw, khw + 1)
    kp = np.zeros(nf)
    kp[np.ix_(kl % nf[0], kl % nf[1])] = k
    flt = _Filter(fft2(kp).conj() / spectrum, nf, 0.0, 1.0)
    f = _apply_filt(flt, z)
    values = f[~np.isnan(f)]
    flt.med = np.median(values) if values.size else np.nan
    flt.sc = _robust_scale(values)
    return (f - flt.med) / flt.sc, k, r, flt


def _patch_centroid(
    weights: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """Return the weighted patch centre, or the fallback for zero mass.

    Returns
    -------
    tuple[float, float]
        Zero-based (row, column) centroid, or fallback when the weights sum
        to zero.
    """
    # MATLAB sums these at most nine terms in column-major sequence, in
    # one-based coordinates. NumPy sum may use a different reduction tree.
    moments = (weights, weights * (rows[:, None] + 1), weights * (cols + 1))
    mass, row, col = (np.cumsum(m.ravel(order="F"))[-1] for m in moments)
    if mass > 0:
        return row / mass - 1, col / mass - 1
    return fallback


def _kernel_patch(z: np.ndarray, row: int, col: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample the patch around a strong maximum at its weighted centroid.

    Returns
    -------
    np.ndarray
        The interpolated patch on the (y, x) offset grid.
    """
    rr = np.arange(row - 1, row + 2)
    cc = np.arange(col - 1, col + 2)
    w = z[np.ix_(rr, cc)]
    weights = np.fmax(w - np.nanmin(w), 0)
    cy, cx = _patch_centroid(weights, rr, cc, (np.nan, np.nan))
    return interp2_linear(z, y + cy, x + cx)


def _source_kernel(z: np.ndarray, hw: int) -> np.ndarray:
    """Estimate a source patch from isolated maxima or Gaussian widths.

    Returns
    -------
    np.ndarray
        The kernel, normalized to unit sum, of shape (2 * hw + 1, 2 * hw + 1).
    """
    h, w = z.shape
    axis = np.arange(-hw, hw + 1)
    x, y = np.meshgrid(axis, axis)
    e = np.where(np.isnan(z), -np.inf, z)
    is_max = (e == ordfilt3x3(e, 9)) & (e > 5)
    cols, rows = np.nonzero(is_max.T)
    v = e[rows, cols]
    dy, dx = np.mgrid[-6:7, -6:7]
    near = ndimage.correlate(is_max.astype(np.uint8), np.hypot(dx, dy) <= 6, mode="constant")
    # MATLAB's strict 1-based interval (hw + 1, H - hw - 1).
    use = (
        (near[rows, cols] == 1)
        & (rows > hw)
        & (rows < h - hw - 2)
        & (cols > hw)
        & (cols < w - hw - 2)
    )
    ordered = np.argsort(-v, kind="stable")
    for z_min in (15, 10, 8):
        acc = np.zeros(x.shape)
        n = 0
        for q in ordered[use[ordered] & (v[ordered] > z_min)][:60]:
            patch = _kernel_patch(z, rows[q], cols[q], x, y)
            if not np.isnan(patch).any():
                acc += patch / patch[hw, hw]
                n += 1
        if n >= 5:
            k = _finish_kernel(acc / n, x, y, hw)
            if k.sum() > 0.25 * np.abs(k).sum():
                return k / k.sum()
            break
    sy, sx = _peak_widths(z)
    k = np.exp(-(y**2 / (2 * sy**2) + x**2 / (2 * sx**2)))
    k = _finish_kernel(k, x, y, hw)
    return k / k.sum()


def _finish_kernel(k: np.ndarray, x: np.ndarray, y: np.ndarray, hw: int) -> np.ndarray:
    """Subtract the border median, impose half-turn symmetry and truncate.

    Returns
    -------
    np.ndarray
        The symmetrized kernel, zero outside radius hw + 0.5.
    """
    # Concatenating all four edges counts each corner twice.
    k = k - np.median(np.r_[k[0], k[-1], k[:, 0], k[:, -1]])
    return (k + k[::-1, ::-1]) / 2 * (np.hypot(x, y) <= hw + 0.5)


def _peak_widths(z: np.ndarray) -> tuple[float, float] | np.ndarray:
    """Estimate Gaussian row and column widths from strong peak curvature.

    Returns
    -------
    tuple[float, float] or np.ndarray
        Row and column widths, clipped to [0.4, 3]; (1.0, 1.0) when fewer than
        five valid peaks are found.
    """
    e = np.where(np.isnan(z), -np.inf, z)
    is_max = (e == ordfilt3x3(e, 9)) & (e > 10)
    r, c = np.nonzero(is_max[1:-1, 1:-1])
    r += 1
    c += 1
    p = np.array([z[r, c], z[r - 1, c], z[r + 1, c], z[r, c - 1], z[r, c + 1]])
    log_p = np.log(p[:, (p > 0).all(axis=0)])
    ay = log_p[1] + log_p[2] - 2 * log_p[0]
    ax = log_p[3] + log_p[4] - 2 * log_p[0]
    valid = (ay < 0) & (ax < 0)
    if valid.sum() < 5:
        return 1.0, 1.0
    widths = np.sqrt(-1 / np.array([ay[valid], ax[valid]]))
    return np.clip(np.median(widths, axis=1), 0.4, 3)


def _apply_filt(flt: _Filter, z: np.ndarray) -> np.ndarray:
    """Apply an existing whitened matched filter and its normalization.

    Returns
    -------
    np.ndarray
        The normalized filtered image, NaN where z is unmeasured.
    """
    measured = ~np.isnan(z)
    transformed = fft2(np.where(measured, z, 0), s=flt.nf)
    f = ifft2(transformed * flt.ks).real[: z.shape[0], : z.shape[1]]
    return np.where(measured, (f - flt.med) / flt.sc, np.nan)


def _half_norm(flt: _Filter, zh: np.ndarray) -> _Filter:
    """Normalize the full-data filter on a half's combined image.

    Returns
    -------
    _Filter
        A copy of the filter with the half image's median and scale.
    """
    fl = _Filter(flt.ks, flt.nf, 0.0, 1.0)
    f = _apply_filt(fl, zh)
    values = f[~np.isnan(f)]
    fl.med = np.median(values) if values.size else np.nan
    fl.sc = _robust_scale(values)
    return fl


def _candidates(
    f: np.ndarray,
    z_a: np.ndarray,
    exclude_mask: np.ndarray,
    peak_th: float,
    min_trials: int,
) -> np.ndarray:
    """Return eligible maxima as sorted zero-based [row, column, value].

    Returns
    -------
    np.ndarray
        Array of shape (n, 3), strongest first.
    """
    e = np.where(np.isnan(f), -np.inf, f)
    maxima = (e == ordfilt3x3(e, 9)) & (e > peak_th)
    cols, rows = np.nonzero(maxima.T)  # MATLAB find visits columns first.
    active = np.count_nonzero(z_a[:, rows, cols] > _Z_PRES, axis=0)
    ok = ~exclude_mask[rows, cols] & (active >= min_trials)
    rows, cols = rows[ok], cols[ok]
    values = e[rows, cols]
    return np.column_stack((rows, cols, values))[np.argsort(-values, kind="stable")]


def _resolved(
    weak: np.ndarray,
    strong: np.ndarray,
    distance: float,
    f: np.ndarray,
    fh: tuple[np.ndarray, ...],
    dip: float,
) -> bool:
    """Check the dip between two maxima in the full image and both halves.

    Returns
    -------
    bool
        True if the dip is deep enough in every available image.
    """
    t = np.linspace(0, 1, max(3, int(np.ceil(4 * distance))))
    rows = weak[0] + t * (strong[0] - weak[0])
    cols = weak[1] + t * (strong[1] - weak[1])
    # MATLAB min omits NaNs. The full-image reference is the candidate's
    # height; the halves use their own smaller endpoint and require both.
    if not (weak[2] - np.fmin.reduce(interp2_linear(f, rows, cols)) >= dip):
        return False
    for half in fh:
        line = interp2_linear(half, rows, cols)
        ends = line[[0, -1]]
        if not np.isfinite(ends).all():
            return False
        if not (ends.min() - np.fmin.reduce(line) >= dip / np.sqrt(2)):
            return False
    return True


def _keep_candidates(
    cand: np.ndarray, f: np.ndarray, fh: tuple[np.ndarray, ...], dip: float
) -> np.ndarray:
    """Keep separate maxima only if every available image resolves them.

    Returns
    -------
    np.ndarray
        The retained rows of cand.
    """
    keep = np.ones(len(cand), dtype=bool)
    for i, weak in enumerate(cand):
        distances = np.hypot(cand[:i, 0] - weak[0], cand[:i, 1] - weak[1])
        for j in np.flatnonzero(keep[:i] & (distances <= _MERGE_PX)):
            if not _resolved(weak, cand[j], distances[j], f, fh, dip):
                keep[i] = False
                break
    return cand[keep]


def _centroids(z: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Return the positive-Z centroids around the retained integer maxima.

    Returns
    -------
    np.ndarray
        Zero-based [row, column] centroids, shape (n, 2).
    """
    seeds = kept[:, :2].copy()
    height, width = z.shape
    for p, (r, c) in zip(seeds, seeds.astype(np.intp)):
        rows = np.arange(max(r - 1, 0), min(r + 2, height))
        cols = np.arange(max(c - 1, 0), min(c + 2, width))
        w = np.fmax(z[np.ix_(rows, cols)], 0.0)
        p[:] = _patch_centroid(w, rows, cols, (r, c))
    return seeds


def _finish_seeds(
    seeds: np.ndarray,
    values: np.ndarray,
    added: np.ndarray,
    anchors: np.ndarray,
    z: np.ndarray,
    z_a: np.ndarray,
    mask: np.ndarray,
    min_trials: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Restore gap anchors, then check final activity and soma exclusion.

    Returns
    -------
    seeds : np.ndarray
        Surviving seed positions.
    values : np.ndarray
        Their peak values.
    n_trials : np.ndarray
        Number of trials with activity at each surviving seed.
    added : np.ndarray
        Boolean flags for seeds added by deblending.
    """
    rounded = matlab_round(seeds + 1).astype(np.intp) - 1
    gap = np.isnan(z[tuple(rounded.T)])
    seeds = seeds.copy()
    seeds[gap] = anchors[gap]
    rounded[gap] = anchors[gap]
    rows, cols = rounded.T
    n_trials = np.count_nonzero(z_a[:, rows, cols] > _Z_PRES, axis=0)
    ok = (n_trials >= min_trials) & ~mask[rows, cols]
    return seeds[ok], values[ok], n_trials[ok], added[ok]


def _deblend(
    z: np.ndarray,
    zh: tuple[np.ndarray, ...],
    seeds: np.ndarray,
    values: np.ndarray,
    k: np.ndarray,
    flt: _Filter,
    th: float,
    merge_px: float,
    mask: np.ndarray,
    anchors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit source positions and add reproducible nearby residual maxima.

    Returns
    -------
    p : np.ndarray
        Fitted seed positions, strongest first.
    values : np.ndarray
        Their peak values.
    added : np.ndarray
        Boolean flags for seeds added by deblending.
    anchors : np.ndarray
        Integer anchor positions of the seeds.
    """
    max_shift, min_sep = 1.5, 1.0
    hw = (k.shape[0] - 1) // 2
    kg = CubicInterpolant(k)
    valid = ~np.isnan(z)
    initial = seeds
    p, _, residual = _fit_seeds(z, seeds, initial, kg, hw, valid, max_shift)
    half_filters = [_half_norm(flt, half) for half in zh]
    rejected = mask.copy()
    # An unmeasured half has a NaN filter median and cannot confirm a peak.
    attempts = max(20, len(seeds))
    if any(np.isnan(h.med) for h in half_filters):
        attempts = 0
    for _ in range(attempts):
        point, value = _residual_peak(_apply_filt(flt, residual), p, merge_px, min_sep, rejected)
        if value < th:
            break
        if not all(
            _peak_near(_apply_filt(hflt, _residual_fixed(half, p, kg, hw)), point)
            >= th / np.sqrt(2)
            for half, hflt in zip(zh, half_filters)
        ):
            rejected[_window3(point, z.shape)] = True
            continue
        trial_initial = np.vstack((initial, point))
        trial_p, amp, trial_residual = _fit_seeds(
            z, np.vstack((p, point)), trial_initial, kg, hw, valid, max_shift
        )
        dr, dc = (trial_p[:-1] - trial_p[-1]).T
        if amp[-1] <= 0 or np.any(np.hypot(dr, dc) < min_sep):
            rejected[_window3(point, z.shape)] = True
            continue
        p, initial, residual = trial_p, trial_initial, trial_residual
        values = np.append(values, value)
        anchors = np.vstack((anchors, point))

    p = np.clip(p, 0, np.array(z.shape) - 1)
    added = np.arange(len(p)) >= len(seeds)
    order = np.argsort(-values, kind="stable")
    return p[order], values[order], added[order], anchors[order]


def _residual_peak(
    f: np.ndarray,
    p: np.ndarray,
    merge_px: float,
    min_sep: float,
    rejected: np.ndarray,
) -> tuple[tuple[int, ...], float]:
    """Find the strongest residual maximum in the allowed annular region.

    Returns
    -------
    point : tuple[int, ...]
        Zero-based (row, column) of the maximum.
    value : float
        Filtered residual value at that point.
    """
    f = np.where(np.isnan(f), -np.inf, f)
    f[f < ordfilt3x3(f, 9)] = -np.inf
    distance = np.full(f.shape, np.inf)
    for row, col in p:
        r0 = max(int(np.floor(row - merge_px)), 0)
        r1 = min(int(np.ceil(row + merge_px)) + 1, f.shape[0])
        c0 = max(int(np.floor(col - merge_px)), 0)
        c1 = min(int(np.ceil(col + merge_px)) + 1, f.shape[1])
        rr, cc = np.ogrid[r0:r1, c0:c1]
        patch = distance[r0:r1, c0:c1]
        np.minimum(patch, np.hypot(rr - row, cc - col), out=patch)
    f[(distance > merge_px) | (distance < min_sep) | rejected] = -np.inf
    point = np.unravel_index(np.argmax(f.T), f.shape, order="F")
    return point, f[point]


def _fit_seeds(
    z: np.ndarray,
    p: np.ndarray,
    p0: np.ndarray,
    kg: CubicInterpolant,
    hw: int,
    valid: np.ndarray,
    max_shift: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit amplitudes and bounded positions, then return the image residual.

    Returns
    -------
    p : np.ndarray
        Fitted positions.
    amp : np.ndarray
        Fitted amplitudes.
    residual : np.ndarray
        The image minus the fitted sources.
    """
    for _ in range(6):
        a, pix = _design(p, kg, hw, *z.shape, valid, deriv=True)
        x = _ridge_ls(a, z.T.flat[pix]).reshape(-1, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = -x[:, 1:] / x[:, :1]
        step[x[:, 0] <= 0] = 0
        step = np.fmax(np.fmin(step, 0.5), -0.5)
        p = p0 + np.clip(p + step - p0, -max_shift, max_shift)
        if np.max(np.abs(step)) < 0.02:
            break
    amp, residual = _fit_amplitudes(z, p, kg, hw, valid)
    return p, amp, residual


def _residual_fixed(z: np.ndarray, p: np.ndarray, kg: CubicInterpolant, hw: int) -> np.ndarray:
    """Fit amplitudes at fixed positions and return the residual.

    Returns
    -------
    np.ndarray
        The image minus the fitted sources.
    """
    return _fit_amplitudes(z, p, kg, hw, ~np.isnan(z))[1]


def _fit_amplitudes(
    z: np.ndarray, p: np.ndarray, kg: CubicInterpolant, hw: int, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ridge amplitudes and the image minus the fitted sources.

    Returns
    -------
    amp : np.ndarray
        Ridge-regularized source amplitudes.
    residual : np.ndarray
        The image minus the fitted sources.
    """
    a, pix = _design(p, kg, hw, *z.shape, valid, deriv=False)
    obs = z.T.flat[pix]
    amp = _ridge_ls(a, obs)
    residual = z.copy()
    residual.T.flat[pix] = obs - a @ amp
    return amp, residual


def _ridge_ls(a: sparse.csc_matrix, z: np.ndarray) -> np.ndarray:
    """Solve the ridge-regularized sparse normal equations.

    Returns
    -------
    np.ndarray
        The least-squares solution, one value per column of a.
    """
    if not a.nnz:
        return np.zeros(a.shape[1])
    gram = (a.T @ a).tocsc()
    ridge = 1e-6 * np.max(gram.diagonal())
    gram.setdiag(gram.diagonal() + ridge)
    return spsolve(gram, a.T @ z)


def _design(
    p: np.ndarray,
    kg: CubicInterpolant,
    hw: int,
    height: int,
    width: int,
    valid: np.ndarray,
    deriv: bool,
) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Build the sparse source design and its column-major pixel list.

    Returns
    -------
    a : scipy.sparse.csc_matrix
        Sparse design matrix, one column per source (and per derivative).
    pix : np.ndarray
        Sorted column-major linear indices of the pixels in the fitted patches.
    """
    # List the pixels in each fitted patch in MATLAB's column-major order.
    offsets = np.arange(-hw, hw + 1)
    dc, dr = np.meshgrid(offsets, offsets, indexing="ij")
    centers = matlab_round(p + 1).astype(np.intp) - 1
    rows = centers[:, 0, None] + dr.ravel()
    cols = centers[:, 1, None] + dc.ravel()
    seed, offset = np.nonzero((rows >= 0) & (rows < height) & (cols >= 0) & (cols < width))
    rows, cols = rows[seed, offset], cols[seed, offset]
    measured = valid[rows, cols]
    rows, cols, seed = rows[measured], cols[measured], seed[measured]
    # CubicInterpolant's grid starts at zero. MATLAB's starts at -hw.
    y, x = (rows - p[seed, 0]) + hw, (cols - p[seed, 1]) + hw
    samples = [_nan_to_zero(kg(y, x))]
    if deriv:
        e = 0.25
        ky = (_nan_to_zero(kg(y + e, x)) - _nan_to_zero(kg(y - e, x))) / (2 * e)
        kx = (_nan_to_zero(kg(y, x + e)) - _nan_to_zero(kg(y, x - e))) / (2 * e)
        samples.extend((ky, kx))
    pix, indices = np.unique(rows + height * cols, return_inverse=True)
    nb = len(samples)
    columns = np.concatenate([seed * nb + j for j in range(nb)])
    a = sparse.csc_matrix(
        (np.concatenate(samples), (np.tile(indices, nb), columns)),
        shape=(len(pix), nb * len(p)),
    )
    # MATLAB sparse drops explicit zeros (including samples off support).
    a.eliminate_zeros()
    return a, pix


def _nan_to_zero(x: np.ndarray) -> np.ndarray:
    """Replace NaNs by zero in interpolated source samples.

    Returns
    -------
    np.ndarray
        The samples with NaNs set to zero.
    """
    return np.where(np.isnan(x), 0, x)


def _window3(p: npt.ArrayLike, shape: tuple[int, ...]) -> tuple[slice, slice]:
    """Slices for the image's 3 x 3 neighbourhood around a rounded point.

    Returns
    -------
    tuple[slice, slice]
        Row and column slices clipped to the image.
    """
    r, c = matlab_round(np.asarray(p) + 1).astype(np.intp) - 1
    return (
        slice(max(r - 1, 0), max(0, min(r + 2, shape[0]))),
        slice(max(c - 1, 0), max(0, min(c + 2, shape[1]))),
    )


def _peak_near(f: np.ndarray, p: npt.ArrayLike) -> float:
    """Return the largest measured value in a clipped 3 x 3 neighbourhood.

    Returns
    -------
    float
        The largest non-NaN value, or -inf if there is none.
    """
    return np.fmax.reduce(f[_window3(p, f.shape)].ravel(), initial=-np.inf)
