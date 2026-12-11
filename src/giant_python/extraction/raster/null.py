"""Per-brightness null of SiLo's activity image, from a parametric bootstrap.

SiLo's activity image sums squared spatio-temporal maxima of a Z-scored,
filtered movie. At SLAP2's photon counts (0.03-1 photons per pixel and frame on
most pixels) the filtered statistic is far from Gaussian: its upper tail is
many times heavier, and its lower tail nearly empty, so a sign-flip null misses
the excess, and one threshold means a different false-positive rate on dim and
bright pixels. Here each trial's activity image is calibrated against noise
movies drawn with that trial's baseline, gain, noise correlations and skew, put
through the same filters and score:

* :func:`noise_model` measures the gain, the correlations at 1 and 2 frames and
  1 row and column, and the skew, from the residual (movie - baseline) of the
  dimmer half of the valid pixels;
* :func:`null_movie` draws filtered compound Poisson noise with that model,
  y = b + s (k * (N - lambda)), N ~ Poisson(lambda) per voxel and k
  a separable kernel with the measured correlations; its mean is the baseline,
  its variance gain * b * v (scaled per voxel where the rate varies across
  the kernel, in space or time), and its skew q times that of filtered
  Poisson noise at that gain (larger photon events, as in
  slap2_f0.simulate);
* :func:`null_calibration` scores the null movies like the trial and returns
  (act_im - m0) / s0, with m0 and s0 the null image's centre and
  scale among pixels of similar brightness (12 equal-count bins of log photons
  per frame, fewer if a bin would hold under 500 null values). By default
  (null_scale="tail") they are the median and the distance from it to
  the 99.5th percentile in Gaussian units, so every
  brightness has the same upper tail: at 0.03-0.3 photons the null image is
  so heavy-tailed that a bin's SD hangs on a few pixels. "sd" uses the
  mean and SD.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .localization import RasterLocalizationParams


class NullUnavailable(ValueError):
    """A trial has too few pixels with enough frames for the noise model or the null calibration.

    That is a trial of a few frames, or almost unimaged.
    """


_N_BINS = 12
_MIN_BIN_VALUES = 500  # null values per brightness bin, at least
_TAIL_Q = 0.995
_TAIL_Z = 2.5758293035489004  # standard normal quantile at 0.995


def _pooled_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Return the pooled correlation of centred values (sum of products over norms).

    Returns
    -------
    float
        The correlation; 0 where it is undefined.
    """
    ok = ~np.isnan(a) & ~np.isnan(b)
    a = np.where(ok, a, 0.0)
    b = np.where(ok, b, 0.0)
    den = np.sqrt((a**2).sum() * (b**2).sum())
    r = float((a * b).sum() / den) if den > 0 else 0.0
    return r if np.isfinite(r) else 0.0


def spatial_kernel(rho: float) -> np.ndarray:
    """Return [a, 1, a] / (1 + 2a), whose neighbour correlation is rho.

    Returns
    -------
    np.ndarray
        The three taps of the kernel.
    """
    rho = float(np.clip(rho, 0.0, 0.7))
    a = 0.0 if rho == 0 else (1 - np.sqrt(1 - 2 * rho**2)) / (2 * rho)
    return np.array([a, 1.0, a]) / (1 + 2 * a)


def temporal_kernel(t1: float, t2: float) -> np.ndarray:
    """Return seven symmetric taps fitted to the correlations at 1 and 2 frames.

    As slap2_f0.simulate.noise_kernels without its long-average term; short
    kernels are preferred where the two lags leave taps free. Sums to 1; only
    taps whose raw sum is at least 0.5 are considered, so it stays finite.

    Returns
    -------
    np.ndarray
        The seven taps of the kernel.
    """
    t1 = float(np.clip(t1, 0.0, 0.9))
    t2 = float(np.clip(t2, -0.2, 0.8))
    k1, k2, k3 = np.meshgrid(
        np.linspace(0, 1.5, 61),
        np.linspace(-0.5, 1.5, 81),
        np.linspace(-0.5, 1.5, 81),
        indexing="ij",
        sparse=True,
    )
    r0 = 1 + 2 * (k1**2 + k2**2 + k3**2)
    r1 = 2 * (k1 + k1 * k2 + k2 * k3)
    r2 = 2 * k2 + k1**2 + 2 * k1 * k3
    err = (r1 / r0 - t1) ** 2 + (r2 / r0 - t2) ** 2 + 1e-6 * (k1**2 + k2**2 + k3**2)
    # only kernels that can be normalised: a sum near 0 (negative lag-2
    # correlations) would blow the taps up
    err = np.where(1 + 2 * (k1 + k2 + k3) >= 0.5, err, np.inf)
    i = np.unravel_index(np.argmin(err), err.shape)
    a1, a2, a3 = k1.flat[i[0]], k2.flat[i[1]], k3.flat[i[2]]
    k = np.array([a3, a2, a1, 1.0, a1, a2, a3])
    return k / k.sum()


def noise_model(
    resid: np.ndarray,
    baseline: np.ndarray,
    var_factor: np.ndarray,
    vidx: np.ndarray,
    shape2d: tuple[int, int],
    frames: np.ndarray | None = None,
) -> dict:
    """Measure a trial's photon-noise model.

    Parameters
    ----------
    resid, baseline, var_factor : ndarray of shape (frames, n_valid)
        Movie minus baseline, the baseline (counts) and the variance factor
        at the valid pixels (NaN where not imaged).
    vidx : ndarray of int
        Flat index of each valid pixel in the frame (shape2d).
    shape2d : tuple
        Frame shape (rows, cols).
    frames : ndarray of int, optional
        Frames to measure on (default all).

    Returns
    -------
    dict
        gain (single-frame variance / (baseline x variance factor)),
        rho (correlations at 1, 2 frames, 1 row, 1 column), kernels kt,
        kr, kc, their W2 = sum k^2, q (photon event size
        against Poisson, 1-3) and the medians skew_measured and
        skew_poisson.

    Raises
    ------
    NullUnavailable
        If too few imaged pixels are available to measure the noise model.
    """
    sel = slice(None) if frames is None else frames
    r = resid[sel].astype(np.float64)
    b = baseline[sel].astype(np.float64)
    v = var_factor[sel].astype(np.float64)
    ok = ~np.isnan(r) & ~np.isnan(b) & ~np.isnan(v)
    r[~ok] = np.nan
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b_mean = np.where(ok, b, 0).sum(0) / n
        bv_mean = np.where(ok, b * v, 0).sum(0) / n
        r -= np.where(ok, r, 0).sum(0) / n
        var = np.where(ok, r**2, 0).sum(0) / n
        m3 = np.where(ok, r**3, 0).sum(0) / n
        use = (n > 50) & (bv_mean > 0) & (var > 0)
    if use.sum() >= 10:
        use &= b_mean <= np.median(b_mean[use])
    if use.sum() < 10:
        raise NullUnavailable("too few imaged pixels to measure the noise model")
    gain = float(np.median(var[use] / bv_mean[use]))

    # lags in recorded frames: each measured frame is paired with the one k
    # frames later if that was measured too, also across discarded frames
    t_idx = np.arange(resid.shape[0])[sel]
    row_of = np.full(resid.shape[0] + 3, -1)
    row_of[t_idx] = np.arange(t_idx.size)
    rho = []
    for k in (1, 2):
        j = row_of[t_idx + k]
        i = np.flatnonzero(j >= 0)
        rho.append(_pooled_corr(r[i][:, use], r[j[i]][:, use]))
    col_of = np.full(shape2d[0] * shape2d[1], -1)
    col_of[vidx[use]] = np.flatnonzero(use)
    col_of = col_of.reshape(shape2d)
    for a, c in (
        (col_of[:-1, :], col_of[1:, :]),
        (col_of[:, :-1], col_of[:, 1:]),
    ):
        pair = (a >= 0) & (c >= 0)
        rho.append(_pooled_corr(r[:, a[pair]], r[:, c[pair]]))
    kt = temporal_kernel(rho[0], rho[1])
    kr, kc = spatial_kernel(rho[2]), spatial_kernel(rho[3])
    w2 = float((kt**2).sum() * (kr**2).sum() * (kc**2).sum())
    w3 = float((kt**3).sum() * (kr**3).sum() * (kc**3).sum())

    skew_m = m3[use] / var[use] ** 1.5
    lam = b_mean[use] ** 2 * w2 / (gain * bv_mean[use])  # events per voxel
    skew_p = w3 / w2**1.5 / np.sqrt(lam)
    skew_measured = float(np.median(skew_m))
    skew_poisson = float(np.median(skew_p))
    q = skew_measured / skew_poisson if skew_poisson > 0 else 1.0
    q = float(np.clip(q, 1.0, 3.0)) if np.isfinite(q) else 1.0
    return {
        "gain": gain,
        "rho": np.array(rho),
        "kt": kt,
        "kr": kr,
        "kc": kc,
        "W2": w2,
        "q": q,
        "skew_measured": skew_measured,
        "skew_poisson": skew_poisson,
    }


def _filter_rows_cols(d: np.ndarray, kr: np.ndarray, kc: np.ndarray) -> np.ndarray:
    """Return the zero-padded 'same' convolution of each frame with kr and kc.

    Returns
    -------
    np.ndarray
        The filtered frames, shaped like d.
    """
    from scipy import ndimage

    out = ndimage.correlate1d(d, kr, axis=1, mode="constant", cval=0.0)
    return ndimage.correlate1d(out, kc, axis=2, mode="constant", cval=0.0)


def _fill_unobserved(lam: np.ndarray) -> np.ndarray:
    """Return rates with non-finite voxels filled.

    A voxel takes the rate from the nearest earlier observed frame of the same
    pixel (the next later one before the first); 0 if never.

    Returns
    -------
    np.ndarray
        The rates, without non-finite voxels.
    """
    ok = np.isfinite(lam)
    if ok.all():
        return lam
    n_t = lam.shape[0]
    t = np.arange(n_t, dtype=np.int32)[:, None]
    src = np.maximum.accumulate(np.where(ok, t, -1), axis=0)
    nxt = np.minimum.accumulate(np.where(ok, t, n_t)[::-1], axis=0)[::-1]
    src = np.where(src >= 0, src, nxt)
    never = src >= n_t
    out = np.take_along_axis(lam, np.minimum(src, n_t - 1), axis=0)
    out[never] = 0.0
    return out


def _variance_factor(
    lam: np.ndarray,
    a: int,
    b: int,
    h: int,
    vidx: np.ndarray,
    rows: int,
    cols: int,
    kt: np.ndarray,
    kr: np.ndarray,
    kc: np.ndarray,
) -> np.ndarray:
    """Return the per-voxel factor (frames a..b-1) giving each voxel variance gain * b * v.

    The kernels mix the neighbouring voxels' Poisson fluctuations into a
    voxel, in space and time, so where the rate changes across the kernel
    (next to bright structures, or where the baseline changes within a few
    frames) the variance would follow the neighbours' rates. This scales each
    voxel by sqrt(sum(k^2) lam / (k^2 * lam)) (1 where the rates are
    uniform, 0 at a zero rate), with zero rates outside the trial as in the
    draw.

    Returns
    -------
    np.ndarray
        The factor for frames a to b - 1 at the valid pixels.
    """
    n_t = lam.shape[0]
    lo, hi = max(0, a - h), min(n_t, b + h)
    full = np.zeros((b - a + 2 * h, rows * cols), np.float32)
    full[lo - (a - h) : hi - (a - h), vidx] = lam[lo:hi]
    mixed = _filter_rows_cols(full.reshape(-1, rows, cols), kr**2, kc**2)
    n_out = b - a
    m = np.zeros((n_out, rows, cols), np.float32)
    for j, w in enumerate((kt**2)[::-1]):
        m += np.float32(w) * mixed[j : j + n_out]
    m = m.reshape(n_out, -1)[:, vidx]
    w2 = float((kt**2).sum() * (kr**2).sum() * (kc**2).sum())
    own = np.float32(w2) * lam[a:b].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.sqrt(own / m)
    # a zero rate gets no noise (0), not its neighbours'; 1 where nothing
    # was drawn at all
    f[~(m > 0)] = 1.0
    f[~(own > 0) & (m > 0)] = 0.0
    return f


def _build_shot_arrays(
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    noise_var: np.ndarray,
    noise: dict,
    block: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Build float32 (lam_all, gain_z) in bounded frame blocks.

    Returns
    -------
    lam_all : np.ndarray
        The Poisson rate at each sample.
    gain_z : np.ndarray
        The scale of the shot noise in Z-score units at each sample.
    """
    n_t = baseline.shape[0]
    lam_scale = noise["W2"] / (noise["q"] ** 2 * noise["gain"])
    w2 = noise["W2"]
    gain = noise["gain"]
    lam_all = np.empty(baseline.shape, dtype=np.float32)
    gain_z = np.empty(baseline.shape, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for a in range(0, n_t, block):
            b = min(n_t, a + block)
            b_blk = baseline[a:b].astype(np.float64)
            vf_blk = var_factor[a:b].astype(np.float64)
            nv_blk = noise_var[a:b].astype(np.float64)
            st_blk = std[a:b].astype(np.float64)
            nan_in = ~np.isfinite(nv_blk) | ~np.isfinite(b_blk) | ~np.isfinite(vf_blk)
            nv = np.maximum(0.0, nv_blk)
            b_pos = np.maximum(0.0, b_blk)
            shot = np.minimum(nv, np.maximum(0.0, gain * b_pos * vf_blk))
            lam = np.where(shot > 0, b_pos * lam_scale / vf_blk, 0.0)
            lam[nan_in] = np.nan
            gz = np.where(
                (lam > 0) & (st_blk > 0),
                np.sqrt(shot / (w2 * lam)) / st_blk,
                0.0,
            )
            lam_all[a:b] = lam.astype(np.float32)
            gain_z[a:b] = gz.astype(np.float32)
    lam_all = _fill_unobserved(lam_all)
    lam_all[~(lam_all > 0)] = 0.0
    return lam_all, gain_z


def _build_add_arrays(
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    noise_var: np.ndarray,
    noise: dict,
    block: int = 256,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Build float32 (add_all, inv_std) in blocks when additive variance exists.

    Without additive variance, (None, None) with zero full-trial
    allocation.

    Returns
    -------
    add_all : np.ndarray or None
        The additive noise variance at each sample.
    inv_std : np.ndarray or None
        The inverse of the Z-score's SD at each sample.
    """
    n_t = baseline.shape[0]
    gain = noise["gain"]
    any_add = False
    with np.errstate(invalid="ignore"):
        for a in range(0, n_t, block):
            b = min(n_t, a + block)
            nv = noise_var[a:b]
            p_v = np.float32(gain) * np.fmax(np.float32(0), baseline[a:b]) * var_factor[a:b]
            if np.any(nv > p_v):
                any_add = True
                break
    if not any_add:
        return None, None
    add_all = np.empty(baseline.shape, dtype=np.float32)
    inv_std = np.empty(baseline.shape, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for a in range(0, n_t, block):
            b = min(n_t, a + block)
            b_blk = baseline[a:b].astype(np.float64)
            vf_blk = var_factor[a:b].astype(np.float64)
            nv_blk = noise_var[a:b].astype(np.float64)
            st_blk = std[a:b].astype(np.float64)
            nan_in = ~np.isfinite(nv_blk) | ~np.isfinite(b_blk) | ~np.isfinite(vf_blk)
            nv = np.maximum(0.0, nv_blk)
            b_pos = np.maximum(0.0, b_blk)
            shot = np.minimum(nv, np.maximum(0.0, gain * b_pos * vf_blk))
            adv = np.maximum(0.0, nv - shot)
            adv[nan_in] = np.nan
            add_all[a:b] = adv.astype(np.float32)
            inv_std[a:b] = np.where(st_blk > 0, 1.0 / st_blk, 0.0).astype(np.float32)
    add_all = _fill_unobserved(add_all)
    add_all[~(add_all > 0)] = 0.0
    return add_all, inv_std


def _filter_block(
    drawn: np.ndarray,
    a: int,
    b: int,
    h: int,
    n_t: int,
    rows: int,
    cols: int,
    kr: np.ndarray,
    kc: np.ndarray,
    kt: np.ndarray,
) -> np.ndarray:
    """Apply spatial (kr, kc) and temporal kt kernels to drawn.

    Returns
    -------
    np.ndarray
        The filtered movie of frames a to b - 1, (frames, rows, cols).
    """
    f = _filter_rows_cols(drawn.reshape(-1, rows, cols), kr, kc)
    f = np.concatenate([
        np.zeros((max(0, h - a), rows, cols), np.float32),
        f,
        np.zeros((max(0, b + h - n_t), rows, cols), np.float32),
    ])
    n_out = f.shape[0] - kt.size + 1  # 'valid' in time: frames a .. b-1
    g = np.zeros((n_out, rows, cols), np.float32)
    for j, w in enumerate(kt[::-1]):
        g += np.float32(w) * f[j : j + n_out]
    return g


def _accumulate_component(
    flat_out: np.ndarray,
    rate: np.ndarray,
    scale_z: np.ndarray,
    vidx: np.ndarray,
    n_t: int,
    rows: int,
    cols: int,
    noise: dict,
    block: int,
    draw_fn: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Draw, filter, and variance-correct one latent noise component."""
    kt, kr, kc = noise["kt"], noise["kr"], noise["kc"]
    h = (kt.size - 1) // 2
    drawn = np.zeros((0, rows * cols), dtype=np.float32)
    d0 = 0
    for a in range(0, n_t, block):
        b = min(n_t, a + block)
        hi = min(n_t, b + h)
        start = d0 + drawn.shape[0]
        if hi > start:
            fresh = np.zeros((hi - start, rows * cols), dtype=np.float32)
            fresh[:, vidx] = draw_fn(rate[start:hi])
            drawn = np.concatenate([drawn, fresh])
        drop = max(0, a - h - d0)
        if drop:
            drawn = drawn[drop:]
            d0 += drop
        f = _filter_block(drawn, a, b, h, n_t, rows, cols, kr, kc, kt)
        corr = _variance_factor(rate, a, b, h, vidx, rows, cols, kt, kr, kc)
        flat_out[a:b, vidx] += f.reshape(b - a, -1)[:, vidx] * scale_z[a:b] * corr


def null_movie(
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    nans: np.ndarray,
    vidx: np.ndarray,
    noise: dict,
    seed: int,
    block: int = 256,
    noise_var: np.ndarray | None = None,
) -> np.ndarray:
    """Draw a Z-scored noise movie with the trial's baseline and noise model.

    Parameters
    ----------
    baseline, var_factor, std : ndarray of shape (frames, n_valid)
        Baseline (counts), variance factor and the Z-score's SD at the valid
        pixels.
    nans : ndarray of bool, shape (frames, rows, cols)
        Voxels not imaged; NaN in the output, as in the trial.
    vidx : ndarray of int
        Flat index of each valid pixel in the frame.
    noise : dict
        From :func:`noise_model`.
    seed : int
        Seed of the draw.
    block : int
        Frames drawn and filtered at a time.
    noise_var : ndarray of shape (frames, n_valid), optional
        Target single-frame noise variance at the valid pixels (before any
        variance floor). Splits into compound-Poisson shot noise up to
        gain * max(0, baseline) * var_factor plus zero-mean correlated
        Gaussian additive noise for any remaining variance (including at
        nonpositive baselines).

    Returns
    -------
    ndarray of float32, shape of nans
        (y - baseline) / std: what the localization sees after its
        high-pass if the trial held only noise.
    """
    rng = np.random.default_rng(seed)
    n_t, rows, cols = nans.shape
    out = np.full(nans.shape, np.nan, dtype=np.float32)
    flat_out = out.reshape(n_t, -1)
    flat_out[:, vidx] = 0.0
    if noise_var is None:
        s = noise["q"] * noise["gain"] / noise["W2"]
        lam_scale = noise["W2"] / (noise["q"] ** 2 * noise["gain"])
        with np.errstate(invalid="ignore", divide="ignore"):
            lam_all = (baseline.astype(np.float64) * lam_scale / var_factor).astype(np.float32)
            gain_z = (s * var_factor / std).astype(np.float32)
        lam_all = _fill_unobserved(lam_all)
        lam_all[~(lam_all > 0)] = 0.0
        _accumulate_component(
            flat_out,
            lam_all,
            gain_z,
            vidx,
            n_t,
            rows,
            cols,
            noise,
            block,
            lambda lam: (rng.poisson(lam) - lam).astype(np.float32),
        )
        del lam_all, gain_z
    else:
        lam_all, gain_z = _build_shot_arrays(baseline, var_factor, std, noise_var, noise, block)
        if (lam_all > 0).any():
            _accumulate_component(
                flat_out,
                lam_all,
                gain_z,
                vidx,
                n_t,
                rows,
                cols,
                noise,
                block,
                lambda lam: (rng.poisson(lam) - lam).astype(np.float32),
            )
        del lam_all, gain_z
        add_all, inv_std = _build_add_arrays(baseline, var_factor, std, noise_var, noise, block)
        if add_all is not None:
            inv_w2 = 1.0 / np.sqrt(noise["W2"])
            _accumulate_component(
                flat_out,
                add_all,
                inv_std,
                vidx,
                n_t,
                rows,
                cols,
                noise,
                block,
                lambda av: (rng.standard_normal(av.shape) * np.sqrt(av) * inv_w2).astype(
                    np.float32
                ),
            )
            del add_all, inv_std
    out[nans] = np.nan
    return out


def _pixel_index(valid: np.ndarray) -> np.ndarray:
    """Return each valid pixel's number among the valid ones (row-major).

    Returns
    -------
    np.ndarray
        The numbers, -1 elsewhere.
    """
    index = np.full(valid.shape, -1, np.int64)
    index[valid] = np.arange(int(valid.sum()))
    return index


def _tile_views(valid: np.ndarray, index: np.ndarray, reach: int) -> list:
    """Return the views for rectangles around the valid pixels grown by reach.

    The rectangles are those of
    :func:`~giant_python.extraction.raster.localization.score_tiles`. A view is
    the grown rectangle's shape, where its valid pixels sit in it and their
    numbers, and the same for the pixels of the rectangle itself.

    Returns
    -------
    list
        One view per rectangle.
    """
    from .localization import score_tiles

    rows, cols = valid.shape
    views = []
    for r0, r1, c0, c1 in score_tiles(valid, reach):
        a0, a1 = max(0, r0 - reach), min(rows, r1 + reach)
        b0, b1 = max(0, c0 - reach), min(cols, c1 + reach)
        sub = index[a0:a1, b0:b1]
        pr, pc = np.nonzero(sub >= 0)
        own = index[r0:r1, c0:c1]
        qr, qc = np.nonzero(own >= 0)
        views.append((
            (a1 - a0, b1 - b0),
            (pr, pc, sub[pr, pc]),
            (qr + r0 - a0, qc + c0 - b0, own[qr, qc]),
        ))
    return views


def _filter_valid(x: np.ndarray, views: list, kr: np.ndarray, kc: np.ndarray) -> np.ndarray:
    """Return :func:`_filter_rows_cols` of frames that hold x at the valid pixels.

    x is (frames, valid pixels) with zeros elsewhere in the frames; the
    result is at the valid pixels, filtered on rectangles around them, the
    same sums.

    Returns
    -------
    np.ndarray
        The filtered values, (frames, valid pixels).
    """
    out = np.empty(x.shape, np.float32)
    for shape, (pr, pc, col), (qr, qc, own) in views:
        crop = np.zeros((x.shape[0],) + shape, np.float32)
        crop[:, pr, pc] = x[:, col]
        out[:, own] = _filter_rows_cols(crop, kr, kc)[:, qr, qc]
    return out


def _variance_factor_valid(
    lam: np.ndarray,
    a: int,
    b: int,
    h: int,
    views: list,
    kt: np.ndarray,
    kr: np.ndarray,
    kc: np.ndarray,
) -> np.ndarray:
    """Return :func:`_variance_factor` from rates at the valid pixels.

    The rates are (frames, valid pixels), at the valid pixels: the same values.

    Returns
    -------
    np.ndarray
        The per-voxel factor for frames a to b - 1 at the valid pixels.
    """
    n_t, n_v = lam.shape
    lo, hi = max(0, a - h), min(n_t, b + h)
    full = np.zeros((b - a + 2 * h, n_v), np.float32)
    full[lo - (a - h) : hi - (a - h)] = lam[lo:hi]
    mixed = _filter_valid(full, views, kr**2, kc**2)
    n_out = b - a
    m = np.zeros((n_out, n_v), np.float32)
    for j, w in enumerate((kt**2)[::-1]):
        m += np.float32(w) * mixed[j : j + n_out]
    w2 = float((kt**2).sum() * (kr**2).sum() * (kc**2).sum())
    own = np.float32(w2) * lam[a:b].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.sqrt(own / m)
    f[~(m > 0)] = 1.0
    f[~(own > 0) & (m > 0)] = 0.0
    return f


def _accumulate_component_valid(
    out: np.ndarray,
    rate: np.ndarray,
    scale_z: np.ndarray,
    views: list,
    noise: dict,
    block: int,
    draw_fn: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Run :func:`_accumulate_component` at the valid pixels.

    out, rate and scale_z are (frames, valid pixels); the draws
    are the same, the filters in space run on rectangles around the valid
    pixels and the filter in time per pixel.
    """
    kt, kr, kc = noise["kt"], noise["kr"], noise["kc"]
    h = (kt.size - 1) // 2
    n_t, n_v = out.shape
    drawn = np.zeros((0, n_v), dtype=np.float32)
    d0 = 0
    for a in range(0, n_t, block):
        b = min(n_t, a + block)
        hi = min(n_t, b + h)
        start = d0 + drawn.shape[0]
        if hi > start:
            fresh = np.asarray(draw_fn(rate[start:hi]), dtype=np.float32)
            drawn = np.concatenate([drawn, fresh])
        drop = max(0, a - h - d0)
        if drop:
            drawn = drawn[drop:]
            d0 += drop
        f = _filter_valid(drawn, views, kr, kc)
        f = np.concatenate([
            np.zeros((max(0, h - a), n_v), np.float32),
            f,
            np.zeros((max(0, b + h - n_t), n_v), np.float32),
        ])
        n_out = f.shape[0] - kt.size + 1  # 'valid' in time: frames a .. b-1
        g = np.zeros((n_out, n_v), np.float32)
        for j, w in enumerate(kt[::-1]):
            g += np.float32(w) * f[j : j + n_out]
        corr = _variance_factor_valid(rate, a, b, h, views, kt, kr, kc)
        out[a:b] += g * scale_z[a:b] * corr


def null_movie_valid(
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    nan_v: np.ndarray,
    valid: np.ndarray,
    noise: dict,
    seed: int,
    block: int = 256,
    noise_var: np.ndarray | None = None,
) -> np.ndarray:
    """:func:`null_movie` at the valid pixels, the same values.

    The draws are made for the valid pixels only in :func:`null_movie` too;
    its filters in space reach as far as the noise kernels (a pixel or two)
    and see zeros outside the valid pixels, so they run on rectangles around
    the valid pixels here, and the filter in time per pixel.

    Parameters
    ----------
    baseline, var_factor, std : ndarray of shape (frames, n_valid)
    nan_v : ndarray of bool, shape (frames, n_valid)
        Samples not imaged; NaN in the output.
    valid : ndarray of bool, shape (rows, cols)
        The valid pixels, in whose row-major order the columns are.
    noise, seed, block, noise_var
        As in :func:`null_movie`.

    Returns
    -------
    ndarray of float32, shape (frames, n_valid)
    """
    rng = np.random.default_rng(seed)
    kr, kc = noise["kr"], noise["kc"]
    views = _tile_views(valid, _pixel_index(valid), max(kr.size, kc.size) // 2)
    out = np.zeros(nan_v.shape, dtype=np.float32)

    def shot(lam: np.ndarray) -> np.ndarray:
        """Return compound-Poisson draws around their rate.

        Returns
        -------
        np.ndarray
            The draws (float32), centred on zero.
        """
        return (rng.poisson(lam) - lam).astype(np.float32)

    if noise_var is None:
        s = noise["q"] * noise["gain"] / noise["W2"]
        lam_scale = noise["W2"] / (noise["q"] ** 2 * noise["gain"])
        with np.errstate(invalid="ignore", divide="ignore"):
            lam_all = (baseline.astype(np.float64) * lam_scale / var_factor).astype(np.float32)
            gain_z = (s * var_factor / std).astype(np.float32)
        lam_all = _fill_unobserved(lam_all)
        lam_all[~(lam_all > 0)] = 0.0
        _accumulate_component_valid(out, lam_all, gain_z, views, noise, block, shot)
        del lam_all, gain_z
    else:
        lam_all, gain_z = _build_shot_arrays(baseline, var_factor, std, noise_var, noise, block)
        if (lam_all > 0).any():
            _accumulate_component_valid(out, lam_all, gain_z, views, noise, block, shot)
        del lam_all, gain_z
        add_all, inv_std = _build_add_arrays(baseline, var_factor, std, noise_var, noise, block)
        if add_all is not None:
            inv_w2 = 1.0 / np.sqrt(noise["W2"])
            _accumulate_component_valid(
                out,
                add_all,
                inv_std,
                views,
                noise,
                block,
                lambda av: (rng.standard_normal(av.shape) * np.sqrt(av) * inv_w2).astype(
                    np.float32
                ),
            )
            del add_all, inv_std
    out[nan_v] = np.nan
    return out


def _edge_valid(nan_v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return the pixels whose 3x3 neighbourhood holds a sample not imaged.

    A pixel outside the frame counts too, in more than half the frames, from
    the valid pixels' samples: the whole-frame filter's values at the valid
    pixels (True elsewhere).

    Returns
    -------
    np.ndarray
        Boolean map of the frame, True at such pixels (and at pixels that are
        not valid).
    """
    from scipy import ndimage

    edge = np.ones(valid.shape, bool)
    rows_of, cols_of = np.nonzero(valid)
    for shape, (pr, pc, col), (qr, qc, own) in _tile_views(valid, _pixel_index(valid), 1):
        nans = np.ones((nan_v.shape[0],) + shape, bool)
        nans[:, pr, pc] = nan_v[:, col]
        part = ndimage.maximum_filter(nans, size=(1, 3, 3), mode="constant", cval=1).mean(0) > 0.5
        edge[rows_of[own], cols_of[own]] = part[qr, qc]
    return edge


def _brightness_bins(lp: np.ndarray, draws: int) -> tuple[np.ndarray, np.ndarray]:
    """Return bins of log brightness, each holding at least _MIN_BIN_VALUES null values.

    The null values are pixels x draws, when there are that many in all.

    Up to _N_BINS equal-count bins by value, so tied pixels stay
    together; a bin left under the minimum (ties collapse edges, or a few
    pixels sit below a tied block) is merged with its smaller neighbour until
    none is. With few values, a bin's 99.5th percentile would be its maximum.

    Returns
    -------
    bins : np.ndarray
        Each pixel's bin.
    counts : np.ndarray
        The null values per bin.
    """
    n0 = int(np.clip(lp.size * draws // _MIN_BIN_VALUES, 1, _N_BINS))
    edges = np.unique(np.quantile(lp, np.linspace(0, 1, n0 + 1)))
    if edges.size == 1:  # a single brightness: one bin
        edges = np.repeat(edges, 2)

    def assign(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the bin of each pixel and the values per bin.

        The top value goes last.

        Returns
        -------
        b : np.ndarray
            The bin of each pixel.
        counts : np.ndarray
            The null values per bin.
        """
        b = np.clip(np.searchsorted(edges, lp, side="right") - 1, 0, None)
        b = np.minimum(b, edges.size - 2)
        return b, np.bincount(b, minlength=edges.size - 1) * draws

    bins, counts = assign(edges)
    while counts.size > 1 and counts.min() < _MIN_BIN_VALUES:
        k = int(np.argmin(counts))
        if k == 0 or (k < counts.size - 1 and counts[k + 1] < counts[k - 1]):
            edges = np.delete(edges, k + 1)  # merge with the next bin
        else:
            edges = np.delete(edges, k)  # merge with the previous bin
        bins, counts = assign(edges)
    return bins, counts


def _calibration_maps(
    photons: np.ndarray, centre: np.ndarray, m0: np.ndarray, s0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-pixel null centre and scale.

    They are linear in log photons between the bins' centres, constant beyond
    the outer ones. Zero or negative brightness takes the dimmest bin;
    undefined (NaN) the middle one.

    Returns
    -------
    m_map : np.ndarray
        The null centre at each pixel.
    s_map : np.ndarray
        The null scale at each pixel.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log(photons)
    m_map = np.interp(lp, centre, m0)
    s_map = np.interp(lp, centre, s0)
    mid = (centre.size - 1) // 2
    nan = np.isnan(photons)
    m_map[nan], s_map[nan] = m0[mid], s0[mid]
    dark = ~nan & ~(photons > 0)
    m_map[dark], s_map[dark] = m0[0], s0[0]
    return m_map, s_map


def _fit_bins(
    lp: np.ndarray, vals: np.ndarray, draws: int, null_scale: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the centre, location m0, scale s0, and sample counts per bin.

    Returns
    -------
    centre : np.ndarray
        Each bin's centre, in log photons.
    m0 : np.ndarray
        Each bin's location.
    s0 : np.ndarray
        Each bin's scale.
    used : np.ndarray
        The number of null values in each bin.
    """
    bins, counts = _brightness_bins(lp, draws)
    centre, m0, s0, used = [], [], [], []
    for k in range(counts.size):
        in_bin = bins == k
        x = vals[:, in_bin].ravel()
        if x.size < 2:
            continue
        if null_scale == "tail":
            mid_x = float(np.median(x))
            sd = (float(np.quantile(x, _TAIL_Q)) - mid_x) / _TAIL_Z
        else:
            mid_x, sd = float(np.mean(x)), float(np.std(x, ddof=1))
        if sd > 0:
            centre.append(float(np.median(lp[in_bin])))
            m0.append(mid_x)
            s0.append(sd)
            used.append(int(counts[k]))
    return np.array(centre), np.array(m0), np.array(s0), np.array(used)


def _dark_null_values(
    dark_ok: np.ndarray,
    null_ims: np.ndarray,
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    nans: np.ndarray,
    vidx: np.ndarray,
    noise: dict,
    noise_var: np.ndarray,
    params: RasterLocalizationParams,
    sd_u: float | None,
    nan_v: np.ndarray | None = None,
) -> np.ndarray:
    """Return null scores on nonpositive-baseline pixels.

    Cropped draws are added when needed to reach _MIN_BIN_VALUES samples.
    With nan_v (frames x valid pixels) and the squared-maxima score the
    cropped draws are made and scored at the valid pixels (the same values;
    nans not used).

    Returns
    -------
    np.ndarray
        The null scores at the dark pixels, one row per null draw.
    """
    from .localization import activity_score, activity_score_tiled

    on_valid = nan_v is not None and params.score == "squared_maxima"

    vals = [null_ims[k, dark_ok] for k in range(params.null_draws)]
    n_dark = int(dark_ok.sum())
    need = math.ceil(_MIN_BIN_VALUES / n_dark) - params.null_draws
    if need > 0:
        extra = min(30, need)
        rows, cols = dark_ok.shape
        pad = (
            math.ceil(2 * params.sigma_px)
            + (math.ceil(10 * params.sigma_px) if params.surround else 0)
            + 3
        )
        rr, cc = np.nonzero(dark_ok)
        r0, r1 = max(0, int(rr.min()) - pad), min(rows, int(rr.max()) + pad + 1)
        c0, c1 = max(0, int(cc.min()) - pad), min(cols, int(cc.max()) + pad + 1)
        vr, vc = vidx // cols, vidx % cols
        in_c = (vr >= r0) & (vr < r1) & (vc >= c0) & (vc < c1)
        c_vidx = (vr[in_c] - r0) * (c1 - c0) + (vc[in_c] - c0)
        c_dark = dark_ok[r0:r1, c0:c1]
        if on_valid:
            c_valid = np.zeros((r1 - r0, c1 - c0), bool)
            c_valid.ravel()[c_vidx] = True
            c_nan_v = nan_v[:, in_c]
        else:
            c_nans = nans[:, r0:r1, c0:c1]
        for j in range(extra):
            seed = params.null_seed + params.null_draws + j
            if on_valid:
                z_c = null_movie_valid(
                    baseline[:, in_c],
                    var_factor[:, in_c],
                    std[:, in_c],
                    c_nan_v,
                    c_valid,
                    noise,
                    seed,
                    noise_var=noise_var[:, in_c],
                )
                sk_c = activity_score_tiled(z_c, c_nan_v, c_valid, params)
            else:
                z_c = null_movie(
                    baseline[:, in_c],
                    var_factor[:, in_c],
                    std[:, in_c],
                    c_nans,
                    c_vidx,
                    noise,
                    seed,
                    noise_var=noise_var[:, in_c],
                )
                sk_c, _ = activity_score(z_c, c_nans, params, sd_u)
            vals.append(sk_c[c_dark])
            del z_c
    return np.stack(vals)


def _photons_and_nv(
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    noise_var: np.ndarray | None,
    noise: dict,
    shape: tuple[int, int],
    vidx: np.ndarray,
    block: int = 256,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return effective photons, mean noise_var, and floor-attenuation maps.

    They are accumulated in bounded frame blocks without full-trial float64
    copies.

    Returns
    -------
    photons : np.ndarray
        The effective photons per frame, as a frame-shaped map.
    nv_map : np.ndarray or None
        The mean noise_var map; None without noise_var.
    al_map : np.ndarray or None
        The floor-attenuation map; None without noise_var.
    """
    n_t, n_px = baseline.shape
    gain = noise["gain"]
    if noise_var is None:
        ph_sum = np.zeros(n_px, dtype=np.float64)
        cnt = np.zeros(n_px, dtype=np.int64)
        with np.errstate(invalid="ignore", divide="ignore"):
            for a in range(0, n_t, block):
                b = min(n_t, a + block)
                q = baseline[a:b].astype(np.float64) / (gain * var_factor[a:b].astype(np.float64))
                ok_q = np.isfinite(q)
                ph_sum += np.where(ok_q, q, 0.0).sum(0)
                cnt += ok_q.sum(0)
            ph = np.where(cnt > 0, ph_sum / cnt, np.nan)
        photons = np.full(shape[0] * shape[1], np.nan)
        photons[vidx] = ph
        return photons.reshape(shape), None, None

    ph_sum = np.zeros(n_px, dtype=np.float64)
    sv_sum = np.zeros(n_px, dtype=np.float64)
    nv_sum = np.zeros(n_px, dtype=np.float64)
    al_sum = np.zeros(n_px, dtype=np.float64)
    cnt = np.zeros(n_px, dtype=np.int64)
    cnt_al = np.zeros(n_px, dtype=np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        for a in range(0, n_t, block):
            b = min(n_t, a + block)
            b_blk = baseline[a:b].astype(np.float64)
            vf_blk = var_factor[a:b].astype(np.float64)
            nv_blk = noise_var[a:b].astype(np.float64)
            st_blk = std[a:b].astype(np.float64)
            ok_v = np.isfinite(nv_blk) & np.isfinite(b_blk) & np.isfinite(vf_blk)
            nv = np.maximum(0.0, nv_blk)
            b_pos = np.maximum(0.0, b_blk)
            shot = np.minimum(nv, np.maximum(0.0, gain * b_pos * vf_blk))
            q = b_pos / (gain * vf_blk)
            ok_q = ok_v & np.isfinite(q)
            ph_sum += np.where(ok_q, q, 0.0).sum(0)
            sv_sum += np.where(ok_q, shot, 0.0).sum(0)
            nv_sum += np.where(ok_q, nv, 0.0).sum(0)
            cnt += ok_q.sum(0)
            ok_a = ok_v & np.isfinite(st_blk) & (st_blk > 0)
            al = np.where(ok_a, nv / (st_blk * st_blk), 0.0)
            al_sum += al.sum(0)
            cnt_al += ok_a.sum(0)
        ph_raw = np.where(cnt > 0, ph_sum / cnt, np.nan)
        sv_m = np.where(cnt > 0, sv_sum / cnt, np.nan)
        nv_m = np.where(cnt > 0, nv_sum / cnt, np.nan)
        al_m = np.where(cnt_al > 0, al_sum / cnt_al, np.nan)
        ph = np.where((sv_m > 0) & (ph_raw > 0), ph_raw * (nv_m / sv_m) ** 3, 0.0)
        ph[np.isnan(nv_m)] = np.nan
    n_all = shape[0] * shape[1]
    photons, nv_map, al_map = (np.full(n_all, np.nan) for _ in range(3))
    photons[vidx], nv_map[vidx], al_map[vidx] = ph, nv_m, al_m
    return (
        photons.reshape(shape),
        nv_map.reshape(shape),
        al_map.reshape(shape),
    )


def _alpha_bands(al_ok: np.ndarray, draws: int) -> tuple[np.ndarray, int]:
    """Return the band index per pixel for alpha_map, keeping imbalanced plateaus.

    Returns
    -------
    bins : np.ndarray
        The band of each pixel.
    n_bands : int
        The number of bands.
    """
    n_bands = int(np.clip(al_ok.size * draws // _MIN_BIN_VALUES, 2, 4))
    u_al = np.unique(al_ok)
    if u_al.size <= n_bands:
        mids = 0.5 * (u_al[:-1] + u_al[1:])
        edges = np.concatenate([[u_al[0] - 1.0], mids, [u_al[-1] + 1.0]])
    else:
        edges = np.linspace(float(al_ok.min()), float(al_ok.max()), 8 + 1)

    def assign(ed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the band of each pixel and the null sample count per band.

        Returns
        -------
        b : np.ndarray
            The band of each pixel.
        counts : np.ndarray
            The null sample count per band.
        """
        b = np.clip(np.searchsorted(ed, al_ok, side="right") - 1, 0, None)
        b = np.minimum(b, ed.size - 2)
        return b, np.bincount(b, minlength=ed.size - 1) * draws

    bins, counts = assign(edges)
    while counts.size > 1 and (counts.min() < _MIN_BIN_VALUES or counts.size > n_bands):
        if counts.min() < _MIN_BIN_VALUES:
            k = int(np.argmin(counts))
        else:
            # merge the smallest adjacent pair to cap at n_bands
            k = int(np.argmin(counts[:-1] + counts[1:]))
            edges = np.delete(edges, k + 1)
            bins, counts = assign(edges)
            continue
        if k == 0 or (k < counts.size - 1 and counts[k + 1] < counts[k - 1]):
            edges = np.delete(edges, k + 1)
        else:
            edges = np.delete(edges, k)
        bins, counts = assign(edges)
    return bins, counts.size


def _positive_maps_soft_th(
    photons: np.ndarray,
    alpha_map: np.ndarray,
    ok: np.ndarray,
    null_ims: np.ndarray,
    params: RasterLocalizationParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return 2-D (alpha, log_photons) calibration maps.

    Used when soft_threshold makes floor attenuation nonlinear.

    Returns
    -------
    tuple of np.ndarray or None
        The null centre map and scale map, and the bins' centres, locations
        m0, scales s0 and null value counts; None if no bin was fitted.
    """
    al_ok = alpha_map[ok]
    if not (al_ok.size >= 4 and al_ok.max() > 1.05 * max(al_ok.min(), 1e-12)):
        c, m0, s0, u = _fit_bins(
            np.log(photons[ok]),
            null_ims[:, ok],
            params.null_draws,
            params.null_scale,
        )
        if not c.size:
            return None
        return (*_calibration_maps(photons, c, m0, s0), c, m0, s0, u)
    b_idx, n_groups = _alpha_bands(al_ok, params.null_draws)
    al_centres, m_stack, s_stack = [], [], []
    first_fit = None
    ok_rows, ok_cols = np.nonzero(ok)
    for b in range(max(n_groups, 1)):
        sel = b_idx == b
        if sel.sum() < 2:
            continue
        sub_mask = np.zeros_like(ok)
        sub_mask[ok_rows[sel], ok_cols[sel]] = True
        c, m0, s0, u = _fit_bins(
            np.log(photons[sub_mask]),
            null_ims[:, sub_mask],
            params.null_draws,
            params.null_scale,
        )
        if not c.size:
            continue
        if first_fit is None:
            first_fit = (c, m0, s0, u)
        al_centres.append(float(np.median(al_ok[sel])))
        mb, sb = _calibration_maps(photons, c, m0, s0)
        m_stack.append(mb)
        s_stack.append(sb)
    if not al_centres:
        return None
    if len(al_centres) == 1:
        return m_stack[0], s_stack[0], *first_fit
    ac = np.asarray(al_centres)
    ms, ss = np.stack(m_stack), np.stack(s_stack)
    al_clamped = np.clip(np.where(np.isfinite(alpha_map), alpha_map, ac[0]), ac[0], ac[-1])
    hi = np.clip(np.searchsorted(ac, al_clamped, side="right"), 1, ac.size - 1)
    lo = hi - 1
    den = np.maximum(ac[hi] - ac[lo], 1e-12)
    w = (al_clamped - ac[lo]) / den
    rr, cc = np.indices(photons.shape)
    m_map = (1.0 - w) * ms[lo, rr, cc] + w * ms[hi, rr, cc]
    s_map = (1.0 - w) * ss[lo, rr, cc] + w * ss[hi, rr, cc]
    return m_map, s_map, *first_fit


def _fit_positive_maps(
    photons: np.ndarray,
    alpha_map: np.ndarray | None,
    ok: np.ndarray,
    work_ims: np.ndarray,
    params: RasterLocalizationParams,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit positive-baseline calibration maps and bin summary tuple.

    Returns
    -------
    tuple
        The null centre map and scale map (None if no bin was fitted) and the
        bins' centres, locations m0, scales s0 and null value counts.
    """
    if ok.sum() < 2:
        empty = np.array([])
        return None, None, empty, empty, empty, empty
    if alpha_map is not None and params.score == "soft_threshold":
        got = _positive_maps_soft_th(photons, alpha_map, ok, work_ims, params)
        if got is not None:
            return got
        empty = np.array([])
        return None, None, empty, empty, empty, empty
    centre, m0, s0, used = _fit_bins(
        np.log(photons[ok]),
        work_ims[:, ok],
        params.null_draws,
        params.null_scale,
    )
    if not centre.size:
        return None, None, centre, m0, s0, used
    m_map, s_map = _calibration_maps(photons, centre, m0, s0)
    return m_map, s_map, centre, m0, s0, used


def _apply_dark_calibration(
    m_map: np.ndarray | None,
    s_map: np.ndarray | None,
    dark_pos: np.ndarray,
    dark_ok: np.ndarray,
    nv_map: np.ndarray | None,
    scale_div: np.ndarray | None,
    null_ims: np.ndarray,
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    nans: np.ndarray,
    vidx: np.ndarray,
    noise: dict,
    noise_var: np.ndarray | None,
    params: RasterLocalizationParams,
    sd_u: float | None,
    fallback_ms: tuple[float, float] | None,
    nan_v: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fill (m_map, s_map) at nonpositive-baseline pixels.

    The maps are filled in place, and the dark-region bin tuple is returned
    when fitted.

    Returns
    -------
    tuple of np.ndarray or None
        The dark-region bins' centres, locations m0, scales s0 and null
        value counts; None if no bin was fitted.
    """
    dark_fit = None
    if dark_ok.sum() >= 2:
        d_vals = _dark_null_values(
            dark_ok,
            null_ims,
            baseline,
            var_factor,
            std,
            nans,
            vidx,
            noise,
            noise_var,
            params,
            sd_u,
            nan_v,
        )
        if scale_div is not None:
            d_vals = d_vals / scale_div[dark_ok]
        c_d, m_d, s_d, u_d = _fit_bins(
            np.log(nv_map[dark_ok]),
            d_vals,
            d_vals.shape[0],
            params.null_scale,
        )
        if c_d.size:
            dark_fit = (c_d, m_d, s_d, u_d)
    if m_map is not None:
        if dark_fit is not None:
            md_map, sd_map = _calibration_maps(nv_map, *dark_fit[:3])
            m_map[dark_pos] = md_map[dark_pos]
            s_map[dark_pos] = sd_map[dark_pos]
        elif dark_pos.any() and fallback_ms is not None:
            m_map[dark_pos], s_map[dark_pos] = fallback_ms
    return dark_fit


def null_calibration(
    act_im: np.ndarray,
    baseline: np.ndarray,
    var_factor: np.ndarray,
    std: np.ndarray,
    nans: np.ndarray,
    valid: np.ndarray,
    vidx: np.ndarray,
    noise: dict,
    params: RasterLocalizationParams,
    sd_u: float | None,
    noise_var: np.ndarray | None = None,
    nan_v: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Calibrate a trial's activity image per pixel brightness.

    Runs params.null_draws null movies (:func:`null_movie`) through the
    trial's activity score (with the trial's sd_u) and returns
    (act_im - m0) / s0: m0 and s0 are the null image's centre and
    scale among pixels of similar brightness (12 equal-count bins of the log
    mean photons per frame, fewer if a bin would hold under 500 null values;
    linear in between, constant beyond the outer bins'
    centres): with params.null_scale "tail" the median and
    (q99.5 - median) / 2.576, with "sd" the mean and SD. Also returns
    the noise model, bin brightness (photons per frame), m0, s0,
    the null images calibrated the same way (null_im, (draws, rows,
    cols) float32, NaN outside the valid pixels) and the seconds taken.

    With nan_v (the samples not imaged, frames x valid pixels) and the
    squared-maxima score, the null movies are made and scored at the valid
    pixels (:func:`null_movie_valid`,
    :func:`~giant_python.extraction.raster.localization.activity_score_tiled`):
    the same values without whole frames; nans is then not used.

    Returns
    -------
    out : np.ndarray
        The calibrated activity image (act_im - m0) / s0.
    info : dict
        The noise model (noise), the bin brightness (photons, photons
        per frame), m0, s0, the null values per bin (counts), the
        number of null movies (draws), the calibrated null images
        (null_im) and the seconds taken (seconds).

    Raises
    ------
    NullUnavailable
        If too few imaged pixels remain for the null calibration.
    ValueError
        If the null activity image has no spread.
    """
    from .localization import activity_score, activity_score_tiled

    on_valid = nan_v is not None and params.score == "squared_maxima"

    t0 = time.time()
    photons, nv_map, alpha_map = _photons_and_nv(
        baseline, var_factor, std, noise_var, noise, valid.shape, vidx
    )

    null_ims = []
    for k in range(params.null_draws):
        seed = params.null_seed + k
        if on_valid:
            z0 = null_movie_valid(
                baseline,
                var_factor,
                std,
                nan_v,
                valid,
                noise,
                seed,
                noise_var=noise_var,
            )
            sk0 = activity_score_tiled(z0, nan_v, valid, params)
        else:
            z0 = null_movie(
                baseline,
                var_factor,
                std,
                nans,
                vidx,
                noise,
                seed,
                noise_var=noise_var,
            )
            sk0, _ = activity_score(z0, nans, params, sd_u)
        sk0[~valid] = np.nan
        null_ims.append(sk0)
        del z0
    null_ims = np.stack(null_ims)

    # pixels that rarely have a full 3x3 neighbourhood (the edges of the
    # imaged area) can never be maxima there; they do not set the scale
    if on_valid:
        edge = _edge_valid(nan_v, valid)
    else:
        from scipy import ndimage

        edge = ndimage.maximum_filter(nans, size=(1, 3, 3), mode="constant", cval=1).mean(0) > 0.5
    finite_null = np.isfinite(null_ims).all(0)
    ok = valid & ~edge & (photons > 0) & finite_null
    dark_pos = (
        valid & ~np.isnan(photons) & ~(photons > 0) & (nv_map > 0)
        if nv_map is not None
        else np.zeros_like(valid)
    )
    dark_ok = dark_pos & ~edge & finite_null
    if ok.sum() < 2 and dark_ok.sum() < 2:
        raise NullUnavailable("too few imaged pixels for the null calibration")
    scale_div = None
    if alpha_map is not None and params.score == "squared_maxima":
        scale_div = np.where(alpha_map > 0, alpha_map, 1.0)
    work_ims = null_ims if scale_div is None else null_ims / scale_div
    m_map, s_map, centre, m0, s0, used = _fit_positive_maps(
        photons, alpha_map, ok, work_ims, params
    )
    fb = (m0[-1], s0[-1]) if centre.size else None
    dark_fit = _apply_dark_calibration(
        m_map,
        s_map,
        dark_pos,
        dark_ok,
        nv_map,
        scale_div,
        null_ims,
        baseline,
        var_factor,
        std,
        nans,
        vidx,
        noise,
        noise_var,
        params,
        sd_u,
        fb,
        nan_v if on_valid else None,
    )
    if m_map is None:
        if dark_fit is None:
            raise ValueError("the null activity image has no spread")
        centre, m0, s0, used = dark_fit
        m_map, s_map = _calibration_maps(nv_map, centre, m0, s0)
    if scale_div is not None:
        m_map = m_map * scale_div
        s_map = s_map * scale_div
    out = (act_im - m_map) / s_map
    info = {
        "noise": noise,
        "photons": np.exp(centre),
        "m0": m0,
        "s0": s0,
        "counts": used,
        "draws": params.null_draws,
        # the null movies' activity images, calibrated like the trial's:
        # what the calibrated image would be if the trial held only noise
        "null_im": ((null_ims - m_map) / s_map).astype(np.float32),
        "seconds": time.time() - t0,
    }
    return out, info
