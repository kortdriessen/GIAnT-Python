"""Deterministic parts of SiLo's subproblem solver: baseline and noise.

Ports of the local functions of GIAnT-MATLAB's extractTrial.m that do
not iterate to a tolerance: splitFreq (the baseline's starting value),
computeFloor, getSurround, bsplineBasis, fitB (one bounded
quadratic program per pixel, solved here to machine precision) and the
noise and SNR estimate. Arrays are pixels x frames or sources x frames,
float64.
"""

from __future__ import annotations

import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import linalg, ndimage, optimize, sparse

from .localization import movmean_nan
from .solver_setup import SolverParams, conv_operator, sel_coords


def smooth_lowess(a: np.ndarray, window: int) -> np.ndarray:
    """MATLAB smoothdata(a, 2, 'lowess', window, 'omitmissing').

    Each value is replaced by a local linear fit over its window
    nearest samples (the window is shifted at the ends to keep its
    length), with tricube weights that reach zero at the farthest of
    them. NaN samples are left out of the fit. Where the weights leave
    fewer than two samples, the result is their weighted mean, or the
    mean of the window's samples if all weights are zero.

    Returns
    -------
    np.ndarray
        The smoothed array, same shape as a (pixels x frames).
    """
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[1]
    window = int(min(window, n))
    back = window // 2
    out = np.empty_like(a)
    ok = ~np.isnan(a)
    a0 = np.where(ok, a, 0.0)
    for i in range(n):
        lo = min(max(i - back, 0), n - window)
        x = np.arange(lo, lo + window, dtype=np.float64) - i
        h = np.abs(x).max()
        w = (1 - (np.abs(x) / h) ** 3) ** 3 if h > 0 else np.ones(1)
        wk = w[None, :] * ok[:, lo : lo + window]
        yk = a0[:, lo : lo + window]
        s0 = wk.sum(1)
        s1 = wk @ x
        s2 = wk @ (x * x)
        t0 = (wk * yk).sum(1)
        t1 = (wk * yk) @ x
        den = s0 * s2 - s1 * s1
        with np.errstate(invalid="ignore", divide="ignore"):
            fit = (s2 * t0 - s1 * t1) / den
            mean_w = t0 / s0
            cnt = ok[:, lo : lo + window].sum(1)
            mean_all = yk.sum(1) / cnt
        degenerate = den <= 1e-12 * s0 * s2
        res = np.where(degenerate, mean_w, fit)
        res = np.where(s0 > 0, res, mean_all)
        out[:, i] = res
    return out


def ordfilt_rows(a: np.ndarray, order: int, n: int, pad: str = "zeros") -> np.ndarray:
    """MATLAB ordfilt2(a, order, ones(1, n), pad) along the rows.

    The order-th smallest (1-based) of each window of n samples;
    an even window reaches n/2 - 1 samples back and n/2 ahead.
    pad is 'zeros' or 'symmetric'.

    Returns
    -------
    np.ndarray
        The filtered rows, same shape as a (at least two-dimensional).
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    mode = {"zeros": "constant", "symmetric": "reflect"}[pad]
    origin = -1 if n % 2 == 0 else 0
    out = np.empty_like(a)
    for i, row in enumerate(a):
        out[i] = ndimage.rank_filter(row, order - 1, size=n, mode=mode, cval=0.0, origin=origin)
    return out


def interp1_extrap(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """MATLAB interp1(x, y', xq, 'linear', 'extrap') for rows of y.

    Returns
    -------
    np.ndarray
        The rows of y interpolated (and extrapolated) at xq.
    """
    j = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.size - 2)
    frac = (xq - x[j]) / (x[j + 1] - x[j])
    return y[:, j] + (y[:, j + 1] - y[:, j]) * frac


def split_freq_pages(ma: np.ndarray, lp_factor: int) -> np.ndarray:
    """Low-pass of the page means in splitFreq (pixels x pages).

    A lowess fit marks the pages that lie low (at or below a low order
    statistic of their window's residuals); the others are dropped and the
    rest averaged in a moving window, with up to three more passes to fill
    windows that held no low page.

    Returns
    -------
    np.ndarray
        The low-passed page means (pixels x pages).
    """
    ma = np.array(ma, dtype=np.float64)
    resid = ma - smooth_lowess(ma, lp_factor)
    order = max(2, math.ceil(0.15 * lp_factor))
    low = resid <= ordfilt_rows(resid, order, lp_factor, "zeros")
    ma[~low] = np.nan
    sma = movmean_nan(ma.T, lp_factor).T
    for _ in range(3):
        nans = np.isnan(sma)
        if not nans.any():
            break
        tmp = movmean_nan(sma.T, lp_factor).T
        sma[nans] = tmp[nans]
    return sma


def split_freq(a: np.ndarray, denoise_window: int, lp_factor: int) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB's splitFreq: a slow lower envelope of a and the rest.

    a (pixels x frames) is averaged in pages of denoise_window
    frames, the page means are low-passed over lp_factor pages keeping
    the low ones (:func:`split_freq_pages`), and the result is
    interpolated linearly back to the frames.

    Returns
    -------
    lp, hp : ndarray
        The low-pass component and a - lp.
    """
    a = np.asarray(a, dtype=np.float64)
    n_px, n_t = a.shape
    n_pages = n_t // denoise_window
    if n_pages < 2:
        with np.errstate(invalid="ignore"):
            lp = np.repeat(np.nanmean(a, axis=1)[:, None], n_t, axis=1)
        return lp, a - lp
    pages = a[:, : n_pages * denoise_window].reshape(n_px, n_pages, denoise_window)
    with np.errstate(invalid="ignore"):
        ma = np.nanmean(pages, axis=2)
    sma = split_freq_pages(ma, lp_factor)
    t_ds = (denoise_window + 1) / 2 + denoise_window * np.arange(n_pages)
    lp = interp1_extrap(t_ds, sma, np.arange(1, n_t + 1, dtype=np.float64))
    return lp, a - lp


def initial_baseline(
    y: np.ndarray, params: SolverParams, min_baseline: float | None = None
) -> np.ndarray:
    """Starting baseline of a channel: ``splitFreq``'s low-pass, bounded.

    Where the low-pass is NaN (a pixel with no low page for longer than
    the fill passes of :func:`split_freq_pages` reach), the baseline is
    ``min_baseline`` (default: params.min_baseline), as MATLAB's
    max returns it.

    Returns
    -------
    np.ndarray
        The baseline, same shape as y (pixels x frames).
    """
    lp, _ = split_freq(y, params.denoise_window, params.lp_factor)
    mb = params.min_baseline if min_baseline is None else float(min_baseline)
    return np.fmax(mb, lp)


def compute_floor(x: np.ndarray, denoise_window: float, baseline_window: float) -> np.ndarray:
    """MATLAB's computeFloor of the activity (sources x frames).

    A running median over 2 ceil(denoise_window) + 1 frames, then the
    10th-percentile order statistic over a baseline window, then a moving
    mean over a baseline window (symmetric padding for the first two).

    Returns
    -------
    np.ndarray
        The floor (sources x frames).
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    order = math.ceil(0.1 * baseline_window)
    n_med = 2 * math.ceil(denoise_window) + 1
    n_base = math.ceil(baseline_window)
    med = ordfilt_rows(x, (n_med + 1) // 2, n_med, "symmetric")
    low = ordfilt_rows(med, order, n_base, "symmetric")
    return movmean_nan(low.T, n_base).T


def _shorth_center(vals: np.ndarray) -> float | None:
    """Mode center from shortest half of vals (1-D).

    Returns
    -------
    float or None
        The median of the shortest half, or None if there are fewer than 16
        values.
    """
    n = vals.size
    if n < 16:
        return None
    s = np.sort(vals)
    m = max(n // 2, 1)
    idx = int(np.argmin(s[m - 1 :] - s[: n - m + 1]))
    return float(np.median(s[idx : idx + m]))


def _solve_wls_block(
    nt_blk: np.ndarray, rhs_blk: np.ndarray, obs_blk: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve one (B, K, K) WLS block.

    Fall back per frame if a frame's observed footprints become collinear.

    Returns
    -------
    z_b : np.ndarray
        The solution of each frame, shape (B, K).
    c_b : np.ndarray
        The diagonal of the inverse normal matrix of each frame, shape (B, K).
    obs : np.ndarray
        Boolean mask (B, K) of the observed footprints; frames that could
        not be solved are all False.
    """
    b_len, n_src = rhs_blk.shape
    idx_k = np.arange(n_src)
    unobs = ~obs_blk
    if unobs.any():
        nt_blk[unobs[:, :, None] | unobs[:, None, :]] = 0.0
        nt_blk[:, idx_k, idx_k] = np.where(unobs, 1.0, nt_blk[:, idx_k, idx_k])
        rhs_blk[unobs] = 0.0
    try:
        z_b = np.linalg.solve(nt_blk, rhs_blk[..., None])[..., 0]
        c_b = np.diagonal(np.linalg.inv(nt_blk), axis1=1, axis2=2)
        return z_b, c_b, obs_blk
    except np.linalg.LinAlgError:
        z_b = np.zeros((b_len, n_src), dtype=np.float64)
        c_b = np.ones((b_len, n_src), dtype=np.float64)
        obs_out = obs_blk.copy()
        for t in range(b_len):
            try:
                z_b[t] = np.linalg.solve(nt_blk[t], rhs_blk[t])
                c_b[t] = np.diag(np.linalg.inv(nt_blk[t]))
            except np.linalg.LinAlgError:
                obs_out[t] = False
        return z_b, c_b, obs_out


_BLOCK_POOLS: dict = {}


def _block_pool() -> ThreadPoolExecutor | None:
    """Return threads for independent blocks of numpy work.

    As many as the solver's (torch's) thread count, or None for one. Kept
    per process (a forked child gets its own: the parent's threads do not
    exist there).

    Returns
    -------
    ThreadPoolExecutor or None
        The pool of this process, or None if the solver uses one thread.
    """
    import torch

    n = torch.get_num_threads()
    if n <= 1:
        return None
    key = (os.getpid(), n)
    if key not in _BLOCK_POOLS:
        _BLOCK_POOLS[key] = ThreadPoolExecutor(n, "giant-wls")
    return _BLOCK_POOLS[key]


def _per_frame_wls_traces(
    yb: np.ndarray,
    finv_a: np.ndarray,
    h: np.ndarray,
    resid_var: np.ndarray,
    block_frames: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-frame WLS projection of y - b onto h.

    The projection is done in bounded frame blocks excluding synthetic
    samples.

    Returns
    -------
    tuple or None
        (z_all, cov_t, obs_src), or None if insufficient.
    """
    fin_f = np.isfinite(finv_a) & (finv_a > 0)
    if not fin_f.any():
        return None
    sub_ref = float(np.nanpercentile(finv_a[fin_f], 10))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_ref = np.nanpercentile(
            np.where(fin_f, finv_a, np.nan), 10, axis=1, keepdims=True
        )
    ref_f = np.minimum(row_ref, 5.0 * sub_ref)
    obs_pf = np.isfinite(yb) & fin_f & (finv_a <= 50.0 * ref_f)
    if obs_pf.any(axis=0).sum() < 16:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        obs_ref = np.nanmedian(np.where(obs_pf, finv_a, np.nan), axis=1)
    rv_scale = np.where(
        (resid_var > 0) & np.isfinite(obs_ref) & (obs_ref > 0),
        resid_var / np.maximum(obs_ref, 1e-12),
        0.0,
    )
    inv_rv = np.where(resid_var > 0, 1.0 / resid_var, 0.0)
    info_ref = np.einsum("pk,p,pk->k", h, inv_rv, h)
    n_src, n_f = h.shape[1], yb.shape[1]
    z_all = np.zeros((n_src, n_f), dtype=np.float64)
    cov_t = np.ones((n_src, n_f), dtype=np.float64)
    obs_src = np.zeros((n_src, n_f), dtype=bool)

    def block(t0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve one block of frames: its traces, variances and coverage.

        Returns
        -------
        tuple
            The block's (z, cov, obs) from :func:`_solve_wls_block`.
        """
        t1 = min(t0 + block_frames, n_f)
        obs_b = obs_pf[:, t0:t1]
        den_b = np.where(obs_b, rv_scale[:, None] * finv_a[:, t0:t1], 1.0)
        w_b = np.where(obs_b & (den_b > 0), 1.0 / den_b, 0.0)
        yb_b = np.where(obs_b, yb[:, t0:t1], 0.0)
        nt_b = np.einsum("pk,pt,pl->tkl", h, w_b, h)
        rhs_b = np.einsum("pk,pt,pt->tk", h, w_b, yb_b)
        # Spatial footprint coverage only (never drop high-finv scan phases)
        cov_b = np.einsum("pk,pt,pk->tk", h, obs_b * inv_rv[:, None], h)
        ok_b = cov_b >= 0.5 * info_ref[None, :]
        return _solve_wls_block(nt_b, rhs_b, ok_b)

    # the blocks are independent and einsum releases the GIL: they run in
    # the solver's threads, each computed exactly as one after another
    starts = range(0, n_f, block_frames)
    pool = _block_pool()
    if pool is None:
        parts = map(block, starts)
    else:
        err, err_call = np.geterr(), np.geterrcall()

        def worker(t0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Solve a block with the caller's NumPy error settings.

            Returns
            -------
            tuple
                The block's (z, cov, obs).
            """
            with np.errstate(call=err_call, **err):
                return block(t0)

        parts = pool.map(worker, starts)
    for t0, (z_b, c_b, ok_b) in zip(starts, parts):
        t1 = min(t0 + block_frames, n_f)
        z_all[:, t0:t1] = z_b.T
        cov_t[:, t0:t1] = c_b.T
        obs_src[:, t0:t1] = ok_b.T
    return z_all, cov_t, obs_src


def _source_lag_factor(zc: np.ndarray, quiet: np.ndarray, tau: float, max_lag: int) -> float:
    """Short-lag correlation factor 1 + 2 * sum((1 - l/tau) * rho_l).

    Returns
    -------
    float
        The factor.
    """
    n_f = zc.size
    c_temp = 1.0
    for lag in range(1, max_lag + 1):
        if lag >= n_f:
            break
        pair = quiet[:-lag] & quiet[lag:]
        if pair.sum() < 8:
            continue
        a = zc[:-lag][pair] - zc[:-lag][pair].mean()
        b_l = zc[lag:][pair] - zc[lag:][pair].mean()
        den = math.sqrt(float((a * a).sum() * (b_l * b_l).sum()))
        rho = float((a * b_l).sum() / den) if den > 0 else 0.0
        if rho > 0 and math.isfinite(rho):
            c_temp += 2.0 * (1.0 - lag / float(tau)) * rho
    return c_temp


def _projected_trace_noise(
    y: np.ndarray,
    b: np.ndarray,
    finv: np.ndarray,
    h: np.ndarray,
    resid_var: np.ndarray,
    cov: np.ndarray,
    tau: float,
    wls: tuple | None = None,
) -> np.ndarray:
    """Compute the WLS-projected trace noise SD from y - b.

    This avoids fitted-activity noise absorption, with per-pixel/per-frame
    synthetic-sample exclusion, footprint renormalization, and short-lag
    temporal correlation.

    Returns
    -------
    np.ndarray
        The noise SD of each source (sources,).
    """
    diag_var = np.diag(cov)
    if not np.isfinite(diag_var).all():
        return np.sqrt(diag_var / tau)
    if wls is None:
        yb = np.asarray(y, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        wls = _per_frame_wls_traces(
            yb, np.asarray(finv, np.float64), h, resid_var
        )
    if wls is None:
        return np.sqrt(np.maximum(0.0, diag_var) / tau)
    z_all, cov_t, obs_src = wls
    out = np.empty(h.shape[1], dtype=np.float64)
    for k in range(h.shape[1]):
        ok_k = obs_src[k] & np.isfinite(z_all[k]) & np.isfinite(cov_t[k]) & (cov_t[k] > 0)
        if ok_k.sum() < 16 or not (diag_var[k] > 0):
            out[k] = math.sqrt(max(0.0, float(diag_var[k])) / tau)
            continue
        mu0 = _shorth_center(z_all[k, ok_k])
        if mu0 is None:
            out[k] = math.sqrt(max(0.0, float(diag_var[k])) / tau)
            continue
        var_ref_k = float(np.mean(cov_t[k, ok_k]))
        zc = np.where(
            ok_k,
            (z_all[k] - mu0) * np.sqrt(var_ref_k / np.where(ok_k, cov_t[k], 1.0)),
            0.0,
        )
        neg = ok_k & (zc < 0.0)
        if neg.sum() < 8:
            out[k] = math.sqrt(max(0.0, float(diag_var[k])) / tau)
            continue
        g0 = float((zc[neg] ** 2).mean())
        quiet = ok_k & (np.abs(zc) <= 2.5 * math.sqrt(g0))
        max_lag = min(max(math.floor(tau), 0), 6, int(ok_k.sum()) // 4)
        c_temp = _source_lag_factor(zc, quiet, tau, max_lag)
        out[k] = math.sqrt(g0 * c_temp / float(tau))
    return out


def _stabilize_resid_var(
    resid: np.ndarray,
    finv: np.ndarray,
    resid_var: np.ndarray,
    pixel_var: np.ndarray,
) -> np.ndarray:
    """Fill pixels with ``< 8`` negative residuals or invalid variance."""
    pv = np.asarray(pixel_var, dtype=np.float64)
    obs = _observed_finv_mask(finv)
    obs_neg = np.isfinite(resid) & (resid < 0) & obs
    neg_cnt = obs_neg.sum(1)
    keep = (neg_cnt >= 8) & np.isfinite(resid_var) & (resid_var > 0)
    return np.where(keep, resid_var, pv)


def _filled_wls_traces(
    yb: np.ndarray, h: np.ndarray, wls: tuple | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(z_wls, obs_src)`` with unobserved frames filled via OLS."""
    n_src, n_f = h.shape[1], yb.shape[1]
    if wls is None:
        z_wls = np.zeros((n_src, n_f), dtype=np.float64)
        obs_src = np.zeros((n_src, n_f), dtype=bool)
    else:
        z_all, _, obs_src = wls
        z_wls = z_all.copy()
    need_t = ~obs_src.all(axis=0)
    if need_t.any() and n_src > 0:
        yb_sub = yb[:, need_t]
        if not np.isfinite(yb_sub).all():
            yb_sub = np.where(np.isfinite(yb_sub), yb_sub, 0.0)
        fb = np.linalg.lstsq(
            np.asarray(h, dtype=np.float64), yb_sub, rcond=None
        )[0]
        z_wls[:, need_t] = np.where(
            obs_src[:, need_t], z_wls[:, need_t], fb
        )
    return z_wls, obs_src


def activity_noise(
    y: np.ndarray,
    finv: np.ndarray,
    b: np.ndarray,
    h: np.ndarray,
    x: np.ndarray,
    tau: float,
    snr_mode: str = "diagonal",
    *,
    pixel_var: np.ndarray | None = None,
    return_wls: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noise and SNR of the activity, as extractSources estimates them.

    The variance of each pixel's residual is taken from its negative
    residuals, weighted by the freshness; the activity's noise follows
    from the footprints by weighted least squares, over tau frames
    (snr_mode='diagonal'), or directly from the WLS-projected negative
    and quiet residuals so spatial bilinear covariance and short-lag
    temporal correlation enter (``snr_mode='projected'``).
    When ``pixel_var`` is given, pixels with fewer than 8 negative
    residuals or non-positive/NaN empirical variance use ``pixel_var``.
    When ``return_wls`` is True, also returns ``(z_wls, obs_src)`` as a
    fourth element, with unobserved frames filled from unweighted ``lstsq``.

    Returns
    -------
    resid_var : ndarray of shape (pixels,)
    x_noise, x_snr : ndarray of shape (sources,)
    wls_pair : tuple ``(z_wls, obs_src)``, optional
        Returned when ``return_wls`` is True.
    """
    resid = y - (b + h @ x)
    w = np.where(resid >= 0, 0.0, 1.0 / finv)
    if pixel_var is not None:
        w = np.where(_observed_finv_mask(finv), w, 0.0)
    wls = None
    yb = None
    with np.errstate(invalid="ignore", divide="ignore"):
        resid_var = (resid * resid * w).sum(1) / w.sum(1)
        if pixel_var is not None:
            resid_var = _stabilize_resid_var(resid, finv, resid_var, pixel_var)
        normal = h.T @ (h / resid_var[:, None])
        try:
            cov = np.linalg.inv(normal)
        except np.linalg.LinAlgError:
            warnings.warn(
                "activity noise: the footprints' normal matrix is singular "
                "(a footprint all zero?); noise Inf and SNR 0, as MATLAB",
                RuntimeWarning,
                stacklevel=2,
            )
            cov = np.full(normal.shape, np.inf)
        if return_wls:
            yb = np.asarray(y, dtype=np.float64) - np.asarray(
                b, dtype=np.float64
            )
            wls = _per_frame_wls_traces(
                yb, np.asarray(finv, np.float64), h, resid_var
            )
        if snr_mode == "projected":
            x_noise = _projected_trace_noise(y, b, finv, h, resid_var, cov, tau, wls=wls)
        else:
            x_noise = np.sqrt(np.diag(cov) / tau)
        x_snr = np.std(x, axis=1, ddof=1) / x_noise
    if return_wls:
        return resid_var, x_noise, x_snr, _filled_wls_traces(yb, h, wls)
    return resid_var, x_noise, x_snr


def _bspline_parts(n_t: int, delta: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Values and first column of the four splines at each frame.

    Returns
    -------
    vals : np.ndarray
        The four splines' values at each frame, shape (frames, 4).
    first : np.ndarray
        Index of each frame's first spline coefficient.
    n_coef : int
        Number of coefficients (intervals + 3).
    """
    t = np.arange(n_t, dtype=np.float64)
    n = max(1, math.floor((n_t - 1) / delta + 0.5))
    delta = max(n_t - 1, 1) / n
    u = t / delta
    i = np.minimum(np.floor(u), n - 1)
    f = u - i
    vals = (
        np.stack(
            [
                (1 - f) ** 3,
                3 * f**3 - 6 * f**2 + 4,
                -3 * f**3 + 3 * f**2 + 3 * f + 1,
                f**3,
            ],
            axis=1,
        )
        / 6
    )
    return vals, i.astype(np.int64), n + 3


def bspline_basis(n_t: int, delta: float) -> sparse.csr_matrix:
    """MATLAB's bsplineBasis: uniform cubic B-splines on 0..n_t-1.

    The knot spacing is adjusted from delta so that whole knot
    intervals tile the trial. Sparse, frames x (intervals + 3).

    Returns
    -------
    sparse.csr_matrix
        The basis, frames x (intervals + 3).
    """
    vals, first, n_coef = _bspline_parts(n_t, delta)
    cols = first[:, None] + np.arange(4)[None, :]
    rows = np.broadcast_to(np.arange(n_t)[:, None], cols.shape)
    return sparse.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(n_t, n_coef))


def _bspline_products(n_t: int, delta: float) -> sparse.csr_matrix:
    """Products of the splines at each frame: frames x (coef * coef).

    Returns
    -------
    sparse.csr_matrix
        The products, frames x (coef * coef).
    """
    vals, first, n_coef = _bspline_parts(n_t, delta)
    cols = first[:, None] + np.arange(4)[None, :]
    prod = vals[:, :, None] * vals[:, None, :]
    idx = cols[:, :, None] * n_coef + cols[:, None, :]
    rows = np.broadcast_to(np.arange(n_t)[:, None, None], idx.shape)
    return sparse.csr_matrix(
        (prod.ravel(), (rows.ravel(), idx.ravel())),
        shape=(n_t, n_coef * n_coef),
    )


def curvature_penalty(n_coef: int) -> np.ndarray:
    """Squared second differences of the spline coefficients, per interval.

    Returns
    -------
    np.ndarray
        The penalty matrix, n_coef x n_coef.
    """
    d = np.zeros((n_coef - 2, n_coef))
    i = np.arange(n_coef - 2)
    d[i, i], d[i, i + 1], d[i, i + 2] = 1, -2, 1
    return d.T @ d / (n_coef - 3)


def _bvls_fallback(g: np.ndarray, c: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Solve one bounded QP by scipy, with the objective as given.

    Variables whose bounds coincide are set to them first, and the others
    solved with their contribution moved into the linear term: by
    bounded-variable least squares on the Cholesky factor where G is
    positive definite, and otherwise (G singular, so that the linear term
    may act alone along some direction) by L-BFGS-B on the objective
    itself. No ridge is added.

    Returns
    -------
    np.ndarray
        The solution (n,).
    """
    fixed = lb >= ub
    x = np.where(fixed, lb, 0.0)
    if fixed.all():
        return x
    free = ~fixed
    gf = g[np.ix_(free, free)]
    cf = c[free] - g[np.ix_(free, fixed)] @ x[fixed]
    lo, hi = lb[free], ub[free]
    try:
        r = linalg.cholesky(gf, lower=False)
        rhs = linalg.solve_triangular(r, cf, trans="T")
        x[free] = optimize.lsq_linear(
            r,
            rhs,
            bounds=(lo, hi),
            method="bvls",
            tol=1e-14,
            max_iter=50 * gf.shape[0],
        ).x
    except linalg.LinAlgError:
        # in units of the linear term, so that the tolerance means the same
        # whatever the program's scale
        scale = np.abs(cf).max()
        if scale == 0:
            scale = 1.0  # no linear term: G's unit diagonal sets the scale

        def objective(v: np.ndarray) -> tuple[float, np.ndarray]:
            """Evaluate the objective and its gradient, over the linear term's scale.

            Returns
            -------
            tuple
                The objective value and its gradient.
            """
            gv = gf @ v
            return (0.5 * v @ gv - cf @ v) / scale, (gv - cf) / scale

        x[free] = optimize.minimize(
            objective,
            np.clip(0.0, lo, hi),
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(lo, hi)),
            options={"maxiter": 20000, "ftol": 0.0, "gtol": 1e-12},
        ).x
    return x


def _qp_objective(g: np.ndarray, c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute x'Gx/2 - c'x of each problem of a stack.

    Returns
    -------
    np.ndarray
        The objective of each problem (m,).
    """
    return 0.5 * np.einsum("mi,mij,mj->m", x, g, x) - (c * x).sum(1)


def _qp_backtrack(
    g: np.ndarray,
    c: np.ndarray,
    x: np.ndarray,
    target: np.ndarray,
    grad: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Take projected steps from x towards target that lower the objective.

    The step of each problem is halved until its objective decreases
    enough; a problem that finds no such step stays at x.

    Returns
    -------
    np.ndarray
        The new points, same shape as x.
    """
    f0 = _qp_objective(g, c, x)
    alpha = np.ones(x.shape[0])
    new = x.copy()
    accepted = np.zeros(x.shape[0], dtype=bool)
    for _ in range(40):
        trial = np.clip(x + alpha[:, None] * (target - x), lo, hi)
        ft = _qp_objective(g, c, trial)
        better = ~accepted & (ft <= f0 + 1e-4 * (grad * (trial - x)).sum(1))
        new[better] = trial[better]
        accepted |= better
        if accepted.all():
            break
        alpha = np.where(accepted, alpha, alpha / 2)
    return new


def solve_box_qp(
    g: np.ndarray,
    c: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[np.ndarray, dict]:
    """Minimize x'Gx/2 - c'x within bounds, for a stack of problems.

    A projected Newton method on the free variables (exact for a
    quadratic once the active bounds are identified), run for all problems
    at once; a problem it does not finish goes to scipy's bounded-variable
    least squares. A variable whose row of G is zero enters the objective
    through c alone: it goes to its upper bound where c is
    positive, to its lower bound where c is negative, and to its
    bound nearest zero where c is zero.

    Parameters
    ----------
    g : ndarray of shape (m, n, n)
        Symmetric positive semidefinite matrices.
    c : ndarray of shape (m, n)
    lb, ub : ndarray of shape (m, n)

    Returns
    -------
    x : ndarray of shape (m, n)
    info : dict
        converged (per problem; False where the fallback was used) and
        kkt, the largest gradient component among the variables that
        no bound holds, relative to the largest of c (both with G
        scaled to a unit diagonal). It is computed on the objective as
        given, also for the fallback's solutions; a warning is given if
        one of those is above 1e-6.
    """
    m, n = c.shape
    diag = np.einsum("mii->mi", g)
    dead = diag <= 0
    scale = np.where(dead, 1.0, 1.0 / np.sqrt(np.where(dead, 1.0, diag)))
    # work in x / scale: unit diagonal
    gs = g * scale[:, :, None] * scale[:, None, :]
    cs = c * scale
    lo, hi = lb / scale, ub / scale
    eye = np.eye(n)

    def newton_point(
        gk: np.ndarray, x: np.ndarray, grad: np.ndarray, active: np.ndarray
    ) -> np.ndarray:
        """Compute the minimum over the free variables, the active ones held.

        Returns
        -------
        np.ndarray
            The new points, same shape as x.
        """
        free = ~active
        gm = gk * (free[:, :, None] & free[:, None, :])
        gm = gm + eye[None] * active[:, :, None]
        rhs = np.where(free, -grad, 0.0)[..., None]
        try:
            step = np.linalg.solve(gm, rhs)
        except np.linalg.LinAlgError:
            # collinear predictors: a ridge far below the unit diagonal
            step = np.linalg.solve(gm + 1e-12 * eye[None], rhs)
        return x + step[..., 0]

    def kkt_residual(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the gradient, active bounds and the largest free gradient.

        Returns
        -------
        tuple
            (grad, active, kkt): the gradient, the mask of variables a
            bound holds, and the largest gradient among the others.
        """
        grad = np.einsum("mij,mj->mi", gs, x) - cs
        active = ((x <= lo) & (grad > 0)) | ((x >= hi) & (grad < 0)) | dead
        return grad, active, np.where(active, 0.0, np.abs(grad)).max(1)

    x = np.clip(np.zeros((m, n)), lo, hi)
    done = np.zeros(m, dtype=bool)
    grad_scale = np.maximum(np.abs(cs).max(1), 1e-300)
    for _ in range(max_iter):
        grad, active, kkt = kkt_residual(x)
        done = kkt <= tol * grad_scale
        if done.all():
            break
        todo = ~done
        gk, xt, gt = gs[todo], x[todo], grad[todo]
        target = newton_point(gk, xt, gt, active[todo])
        x[todo] = _qp_backtrack(gk, cs[todo], xt, target, gt, lo[todo], hi[todo])
    for i in np.nonzero(~done)[0]:
        keep = ~dead[i]
        xi = np.zeros(n)
        xi[keep] = _bvls_fallback(gs[i][np.ix_(keep, keep)], cs[i][keep], lo[i][keep], hi[i][keep])
        x[i] = xi
    kkt = kkt_residual(x)[2] / grad_scale
    if np.any(kkt[~done] > 1e-6):
        warnings.warn(
            f"{int(np.sum(kkt[~done] > 1e-6))} bounded quadratic programs "
            "were not solved to tolerance (largest relative gradient "
            f"{kkt[~done].max():.1e})",
            stacklevel=2,
        )
    # back to the given scale; the bounds are met exactly
    x = np.clip(x * scale, lb, ub)
    linear = np.where(c > 0, ub, np.where(c < 0, lb, np.clip(0.0, lb, ub)))
    return np.where(dead, linear, x), {"converged": done, "kkt": kkt}


def surround_operators(sel: np.ndarray, params: SolverParams) -> list:
    """Return the three surround filters as pixels x pixels matrices.

    Dense where the filter reaches a good share of the pixels (a small
    subproblem), sparse otherwise.

    Returns
    -------
    list
        One matrix per filter of params.bfilter, dense or sparse.
    """
    ops = [conv_operator(sel, f) for f in params.bfilter]
    return [op.toarray() if op.nnz > 0.05 * op.shape[0] * op.shape[1] else op for op in ops]


def get_surround(hp: np.ndarray, operators: list) -> np.ndarray:
    """MATLAB's getSurround: (filters, pixels, frames).

    Returns
    -------
    np.ndarray
        The surround predictors, shape (filters, pixels, frames).
    """
    return np.stack([op @ hp for op in operators])


def baseline_programs(
    b0: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    h: np.ndarray,
    finv: np.ndarray,
    sel: np.ndarray,
    params: SolverParams,
    operators: list | None = None,
    offset: np.ndarray | None = None,
) -> dict:
    """Build the per-pixel quadratic programs of fitB.

    Each pixel's coefficients are those of its sources' contributions,
    the three surround predictors and the baseline spline, in that order.
    With offset (pixels x frames), the programs fit y - offset:
    the baseline is then the offset plus the surround and spline parts
    (SolverParams.baseline_mode 'fit_from'). The coefficients' bounds
    still scale with the mean of y.

    Returns
    -------
    dict
        g (pixels x n x n) and c (pixels x n): the normal
        equations, with the curvature penalty on the spline block;
        lb, ub: the bounds; surround (3 x pixels x frames) and
        spline (frames x coefficients, sparse): the baseline's
        predictors; n_sources.
    """
    n_px, n_t = y.shape
    n_src = h.shape[1]
    hx = h @ x
    target = y if offset is None else y - offset
    _, hp = split_freq(target - hx, 2 * params.denoise_window, params.lp_factor)
    hp[np.isnan(hp)] = 0
    if operators is None:
        operators = surround_operators(sel, params)
    sur = get_surround(hp, operators)
    n_sur = sur.shape[0]
    delta = params.baseline_knot_factor * params.baseline_window
    bs = bspline_basis(n_t, delta)
    n_k = bs.shape[1]
    d = n_src + n_sur
    n = d + n_k

    scale = np.fmax(1e-3, y.mean(1))
    w = (1.0 / finv) * (b0 / (b0 + hx)) ** 2
    wy = w * target

    g = np.zeros((n_px, n, n))
    c = np.zeros((n_px, n))
    # sources x sources, for the pairs that share a pixel
    live = (h != 0).astype(np.float64)
    jj, ll = np.nonzero(np.triu(live.T @ live > 0))
    gss = (w @ (x[jj] * x[ll]).T) * h[:, jj] * h[:, ll]
    g[:, jj, ll] = gss
    g[:, ll, jj] = gss
    # sources and spline x surround, surround x surround
    wsur = w[None] * sur
    for f in range(n_sur):
        gsf = (wsur[f] @ x.T) * h
        g[:, :n_src, n_src + f] = gsf
        g[:, n_src + f, :n_src] = gsf
        for f2 in range(f, n_sur):
            v = (wsur[f] * sur[f2]).sum(1)
            g[:, n_src + f, n_src + f2] = v
            g[:, n_src + f2, n_src + f] = v
        c[:, n_src + f] = (wsur[f] * target).sum(1)
        gbf = (bs.T @ wsur[f].T).T
        g[:, d:, n_src + f] = gbf
        g[:, n_src + f, d:] = gbf
    # spline x sources
    for j in range(n_src):
        gbj = (bs.T @ (w * x[j]).T).T * h[:, j : j + 1]
        g[:, d:, j] = gbj
        g[:, j, d:] = gbj
    c[:, :n_src] = (wy @ x.T) * h
    c[:, d:] = (bs.T @ wy.T).T
    # spline x spline, with the curvature penalty
    bb = _bspline_products(n_t, delta)
    penalty = params.baseline_penalty * w.sum(1)
    g[:, d:, d:] = (bb.T @ w.T).T.reshape(n_px, n_k, n_k) + (
        penalty[:, None, None] * curvature_penalty(n_k)[None]
    )
    g = (g + g.transpose(0, 2, 1)) / 2

    wide = 10 * scale[:, None] * np.ones((1, n))
    lb = -wide
    lb[:, :n_src] = 0
    return {"g": g, "c": c, "lb": lb, "ub": wide, "surround": sur, "spline": bs, "n_sources": n_src}


def baseline_from_coef(
    coef: np.ndarray,
    programs: dict,
    min_baseline: float,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the baseline of fitB from its coefficients.

    The baseline is surround + spline (plus the offset the programs were
    formed with, if any).

    Returns
    -------
    np.ndarray
        The baseline (pixels x frames), bounded below by min_baseline.
    """
    n_src = programs["n_sources"]
    sur, bs = programs["surround"], programs["spline"]
    d = n_src + sur.shape[0]
    fast = np.einsum("pf,fpt->pt", coef[:, n_src:d], sur)
    slow = (bs @ coef[:, d:].T).T
    if offset is not None:
        return np.fmax(min_baseline, offset + fast + slow)
    return np.fmax(min_baseline, fast + slow)


def fit_baseline(
    b0: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    h: np.ndarray,
    finv: np.ndarray,
    sel: np.ndarray,
    params: SolverParams,
    operators: list | None = None,
    return_info: bool = False,
    offset: np.ndarray | None = None,
    min_baseline: float | None = None,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """MATLAB's fitB: the baseline given the activity, per pixel.

    For each pixel, a bounded weighted least-squares fit of y to the
    sources' contributions (>= 0), three fast predictors from the
    surrounding pixels and a slow cubic B-spline with a curvature penalty.
    The baseline is the fit without the sources' part, bounded below by
    params.min_baseline.

    Parameters
    ----------
    b0 : ndarray of shape (pixels, frames)
        Current baseline; it sets the weights.
    y, finv : ndarray of shape (pixels, frames)
        Data and variance multiplier.
    x : ndarray of shape (sources, frames)
        Activity (thresholded, as the solver passes it).
    h : ndarray of shape (pixels, sources)
        Footprints.
    sel : ndarray of bool
        The crop of selected pixels.
    operators : list, optional
        :func:`surround_operators` of sel, to reuse them.
    return_info : bool
        Also return the coefficients and the programs' convergence.
    offset : ndarray of shape (pixels, frames), optional
        A baseline to fit the correction to (not a MATLAB option): the
        result is the offset plus the fitted surround and spline parts
        (see :func:`baseline_programs`).

    Returns
    -------
    b : ndarray of shape (pixels, frames)
    info : dict, if return_info
        coef (pixels x (sources + 3 + spline coefficients)), and
        converged and kkt of :func:`solve_box_qp`.
    """
    programs = baseline_programs(b0, y, x, h, finv, sel, params, operators, offset)
    coef, info = solve_box_qp(programs["g"], programs["c"], programs["lb"], programs["ub"])
    mb = params.min_baseline if min_baseline is None else float(min_baseline)
    b = baseline_from_coef(coef, programs, mb, offset)
    if return_info:
        return b, dict(coef=coef, **info)
    return b


# upper bound of a pixel's gain on an external baseline (the 'gain' modes)
GAIN_MAX = 10.0
# fewest pixels outside the footprints that a shared time course is
# estimated from ('gain_shared'); with fewer it is held at 1
MIN_OUTSIDE = 10
# fewest pixels in each half of the outside pixels for the shared
# variance ('gain_shared'); with fewer it is 0
MIN_HALF = 5
# frames whose shared factor's sampling variance exceeds this multiple of
# the median do not enter the estimate of the shared variance
RELIABLE_FACTOR = 4.0
# samples whose variance multiplier exceeds this multiple of the median are
# filled in (the loader gives them 1000 x the mean)
FILLED_FACTOR = 100.0


def _observed_finv_mask(finv: np.ndarray) -> np.ndarray:
    """Samples whose ``finv`` is not a filled-frame placeholder."""
    fin_f = np.isfinite(finv) & (finv > 0)
    if not fin_f.any():
        return np.zeros(finv.shape, dtype=bool)
    sub_ref = float(np.nanpercentile(finv[fin_f], 10))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_ref = np.nanpercentile(
            np.where(fin_f, finv, np.nan), 10, axis=1, keepdims=True
        )
    ref = np.minimum(row_ref, 5.0 * sub_ref)
    return fin_f & (finv <= FILLED_FACTOR * ref)


def _gain_weights(
    b0: np.ndarray,
    hx: np.ndarray,
    finv: np.ndarray,
    s0_var: np.ndarray | None,
) -> np.ndarray:
    """Per-sample weights for gain fitting, masking synthetic samples."""
    if s0_var is None:
        return (1.0 / finv) * (b0 / (b0 + hx)) ** 2
    obs = _observed_finv_mask(finv)
    ratio2 = (b0 / np.maximum(b0 + hx, np.maximum(b0, 1e-30))) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (1.0 / s0_var) * ratio2
    return np.where(obs, w, 0.0)


def gain_programs(
    b0: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    h: np.ndarray,
    finv: np.ndarray,
    predictor: np.ndarray,
    gain_prior_sd: float = 0.0,
    s0_var: np.ndarray | None = None,
) -> dict:
    """Per-pixel programs of the gain fit, fitB's with one predictor.

    Each pixel's data are fitted by its sources' contributions (each with
    a coefficient >= 0, as in :func:`baseline_programs`) and a gain times
    ``predictor`` (pixels x frames; an external baseline), with ``fitB``'s
    weights ``(1 / F) (b0 / (b0 + H x))^2`` (or ``s0_var`` weights) and
    optional Gaussian prior ``N(1, gain_prior_sd^2)`` on the gain. The
    sources' coefficients are bounded as in ``fitB``, the gain to
    ``[0, GAIN_MAX]``.

    Returns
    -------
    dict
        g (pixels x n x n), c (pixels x n), lb, ub with
        n = sources + 1 (the gain last), and n_sources.
    """
    n_px, _ = y.shape
    n_src = h.shape[1]
    hx = h @ x
    w = _gain_weights(b0, hx, finv, s0_var)
    n = n_src + 1
    g = np.zeros((n_px, n, n))
    c = np.zeros((n_px, n))
    live = (h != 0).astype(np.float64)
    jj, ll = np.nonzero(np.triu(live.T @ live > 0))
    gss = (w @ (x[jj] * x[ll]).T) * h[:, jj] * h[:, ll]
    g[:, jj, ll] = gss
    g[:, ll, jj] = gss
    wq = w * predictor
    gq = (wq @ x.T) * h
    g[:, :n_src, n_src] = gq
    g[:, n_src, :n_src] = gq
    g[:, n_src, n_src] = (wq * predictor).sum(1)
    c[:, :n_src] = ((w * y) @ x.T) * h
    c[:, n_src] = (wq * y).sum(1)
    if gain_prior_sd > 0:
        lam_g = 1.0 / (float(gain_prior_sd) ** 2)
        g[:, n_src, n_src] += lam_g
        c[:, n_src] += lam_g
    g = (g + g.transpose(0, 2, 1)) / 2
    lb = np.zeros((n_px, n))
    if s0_var is not None:
        ub = np.full((n_px, n), GAIN_MAX)
    else:
        scale = np.fmax(1e-3, y.mean(1))
        ub = 10 * scale[:, None] * np.ones((1, n))
        ub[:, n_src] = GAIN_MAX
    return {"g": g, "c": c, "lb": lb, "ub": ub, "n_sources": n_src}


def fit_gain(
    b0: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    h: np.ndarray,
    finv: np.ndarray,
    predictor: np.ndarray,
    min_baseline: float,
    gain_prior_sd: float = 0.0,
    gain_fit_mode: str = "qp",
    s0_var: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the baseline max(min_baseline, gain * predictor) per pixel.

    When ``gain_fit_mode == 'qp'``, solves :func:`gain_programs` by
    :func:`solve_box_qp`. When ``gain_fit_mode == 'wls'``, computes the
    closed-form regularized gain holding ``h @ x`` fixed, excluding
    synthetic filled samples.

    Returns
    -------
    b : ndarray of shape (pixels, frames)
    coef : ndarray of shape (pixels, sources + 1)
        The sources' coefficients and the gain (last).
    """
    if gain_fit_mode == "qp":
        programs = gain_programs(
            b0,
            y,
            x,
            h,
            finv,
            predictor,
            gain_prior_sd=gain_prior_sd,
            s0_var=s0_var,
        )
        coef, _ = solve_box_qp(
            programs["g"], programs["c"], programs["lb"], programs["ub"]
        )
        b = np.fmax(min_baseline, coef[:, -1:] * predictor)
        return b, coef
    if gain_fit_mode != "wls":
        raise ValueError(
            f"gain_fit_mode must be 'qp' or 'wls', not {gain_fit_mode!r}"
        )
    n_px = y.shape[0]
    n_src = h.shape[1]
    hx = h @ x
    obs = _observed_finv_mask(finv)
    ratio2 = (b0 / np.maximum(b0 + hx, np.maximum(b0, 1e-30))) ** 2
    denom = finv if s0_var is None else s0_var
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (1.0 / denom) * ratio2
    w_obs = np.where(obs, w, 0.0)
    den = (w_obs * predictor * predictor).sum(1)
    num = (w_obs * (y - hx) * predictor).sum(1)
    if gain_prior_sd > 0:
        lam_g = 1.0 / (float(gain_prior_sd) ** 2)
        num = num + lam_g
        den = den + lam_g
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(
            den > 0, np.clip(num / np.maximum(den, 1e-30), 0.0, GAIN_MAX), 1.0
        )
    b = np.fmax(min_baseline, gain[:, None] * predictor)
    coef = np.column_stack([np.ones((n_px, n_src)), gain])
    return b, coef


def shared_time_course(
    y: np.ndarray,
    q: np.ndarray,
    src: np.ndarray,
    finv: np.ndarray,
    halves: tuple | None = None,
    s0_var: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Estimate a factor per frame shared by pixels, and how it was shrunk.

    From pixels (outside the footprints) with data y, predicted
    baseline q and sources' part src (all pixels x frames): per
    frame, the weighted least-squares factor of q in y - src,

        c_t = sum_p w r q / sum_p w q^2,  r = y - src,
        w = 1 / (F (q + src + 1))  (the solver's loss weights),

    whose sampling variance is alpha / sum_p w q^2, with alpha the
    mean weighted squared residual of the observed samples (not filled in)
    of the reliable frames (1 if the loss's variance model holds).
    Each frame's factor is then shrunk towards their precision-weighted
    mean m by the empirical-Bayes weight s2 / (s2 + var_t), where
    s2 is the variance of the factors about m beyond their
    sampling variance (at least 0), estimated from the reliable frames
    (sampling variance at most RELIABLE_FACTOR times its median, or
    times ten times its 10th percentile if that is lower; this leaves out
    filled-in frames, also where they are most of the trial). Without a
    shared change the factor is m throughout.

    How s2 is estimated:

    - with halves (two boolean masks over the pixels, spatially apart:
      the solver splits the outside pixels at their median column or row
      with a gap): s2 is the covariance over the reliable frames of
      the factors estimated from each half alone. A change shared by the
      pixels appears in both halves; noise shared only by neighbouring
      pixels (the 200 Hz frames are resampled, so neighbours share
      photons) does not. The sampling variance of each frame is then the
      factors' remaining variance, var(c) - s2, apportioned by the
      frame's precision. With fewer than MIN_HALF pixels in a half,
      s2 is 0.
    - without: s2 is the factors' variance beyond the sampling
      variance that independent pixel noise would give. This holds only
      for independent noise (it over-estimates s2 on resampled
      frames).

    Returns
    -------
    c : ndarray of shape (frames,)
    info : dict
        raw (the unshrunk factors), mean (m), alpha, s2.
    """
    y, q, src = (np.asarray(a, np.float64) for a in (y, q, src))
    if s0_var is None:
        w = 1.0 / (np.asarray(finv, np.float64) * (q + src + 1))
    else:
        obs = _observed_finv_mask(np.asarray(finv, np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(obs, 1.0 / np.asarray(s0_var, np.float64), 0.0)
    r = y - src
    den = (w * q * q).sum(0)
    num = (w * r * q).sum(0)
    ok = den > 0
    n_t = y.shape[1]
    raw = np.ones(n_t)
    raw[ok] = num[ok] / den[ok]
    if not ok.any():
        return raw, {"raw": raw, "mean": 1.0, "alpha": float("nan"), "s2": 0.0}
    m = float(num[ok].sum() / den[ok].sum())
    raw[~ok] = m
    # reliable frames: sampling variance (proportional to 1 / den) at most
    # RELIABLE_FACTOR times its median. Filled-in frames (discarded,
    # variance multiplier 1000 x) would otherwise inflate the mean sampling
    # variance without adding spread, and count in alpha's degrees of
    # freedom without adding residual. The median is capped at 10 times
    # the 10th percentile, for trials where most frames are filled in
    inv = np.full(n_t, np.inf)
    inv[ok] = 1.0 / den[ok]
    rel = reliable_frames(den)
    # observed samples: not filled in (variance multiplier far above the
    # typical); filled ones add no residual and would bias alpha down
    finv = np.asarray(finv, np.float64)
    seen = (finv <= FILLED_FACTOR * np.median(finv)) & rel[None, :]
    dof = max(int(seen.sum()) - int(rel.sum()), 1)
    alpha = float((w * (r - raw * q) ** 2)[seen].sum() / dof)
    var_t = alpha * inv
    spread = float(((raw[rel] - m) ** 2).sum() / max(int(rel.sum()) - 1, 1))
    record = {"raw": raw, "mean": m, "alpha": alpha, "var_raw": spread}
    if halves is None:
        s2 = max(0.0, spread - float(var_t[rel].mean()))
    else:
        s2, cov, both = _shared_variance_halves(w, r, q, rel, halves)
        record["cov_halves"] = cov
        # the rest of the factors' variance is their sampling variance,
        # apportioned to the frames by their precision; over the frames of
        # the halves' covariance and centred as it is
        use = both if both.sum() > 1 else rel
        sample_var = float(np.var(raw[use], ddof=1)) if use.sum() > 1 else 0.0
        record["var_used"] = sample_var
        noise = max(sample_var - s2, 0.0)
        var_t = noise * inv / float(inv[use].mean())
    lam = np.zeros(n_t)
    if s2 > 0:
        lam[ok] = s2 / (s2 + var_t[ok])
    c = m + lam * (raw - m)
    record["s2"] = s2
    return c, record


def _shared_variance_halves(
    w: np.ndarray, r: np.ndarray, q: np.ndarray, rel: np.ndarray, halves: tuple
) -> tuple[float, float, np.ndarray]:
    """Compute the covariance of two halves' factors over the reliable frames (>= 0).

    Returns
    -------
    s2 : float
        The covariance, at least 0. It is 0 when a half has fewer than
        MIN_HALF pixels or fewer than two frames are reliable in both.
    cov : float
        The covariance before it is bounded below by 0 (NaN where s2 is
        0 for lack of pixels or frames).
    both : np.ndarray
        The frames reliable for the whole set and for each half, over which
        the covariance is taken.
    """
    a, b = (np.asarray(x, dtype=bool) for x in halves)
    if a.sum() < MIN_HALF or b.sum() < MIN_HALF:
        return 0.0, float("nan"), np.zeros_like(rel)
    fac = []
    both = rel.copy()
    for m in (a, b):
        den = (w[m] * q[m] * q[m]).sum(0)
        num = (w[m] * r[m] * q[m]).sum(0)
        fac.append((num, den))
        # each half's frames must be reliable too (a half can be filled
        # in where the whole is not)
        both &= reliable_frames(den)
    if both.sum() < 2:
        return 0.0, float("nan"), both
    ca = fac[0][0][both] / fac[0][1][both]
    cb = fac[1][0][both] / fac[1][1][both]
    # sample covariance, normalized as the factors' variance
    cov = float(((ca - ca.mean()) * (cb - cb.mean())).sum() / (both.sum() - 1))
    return max(cov, 0.0), cov, both


def reliable_frames(den: np.ndarray) -> np.ndarray:
    """Frames whose factor is reliable, from its precision den.

    A frame is reliable if den is positive and its sampling variance
    (proportional to 1 / den) is at most RELIABLE_FACTOR times its
    median over those frames, or times ten times its 10th percentile if
    that is lower (for trials where most frames are filled in).

    Returns
    -------
    np.ndarray
        Boolean mask of the reliable frames, same shape as den.
    """
    den = np.asarray(den, dtype=np.float64)
    ok = den > 0
    out = np.zeros(den.shape, dtype=bool)
    if not ok.any():
        return out
    inv = 1.0 / den[ok]
    ref = min(np.median(inv), 10 * np.percentile(inv, 10))
    out[ok] = inv <= RELIABLE_FACTOR * ref
    return out


def outside_halves(
    sel: np.ndarray, outside: np.ndarray, gap: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Two spatially separate halves of the outside pixels.

    The outside pixels (a boolean mask over the subproblem's pixels, in
    sel's column-major order) are split at their median column, or
    row if they extend further in rows; pixels within gap of the
    median are left out, so that the halves share no neighbours.

    Returns
    -------
    a, b : ndarray of bool, shape (outside pixels,)
        Masks over the outside pixels.
    """
    rows, cols = sel_coords(sel)
    rows, cols = rows[outside], cols[outside]
    axis = cols if np.ptp(cols) >= np.ptp(rows) else rows
    med = float(np.median(axis))
    return axis < med - gap, axis > med + gap


def fit_network_gain(
    b0: np.ndarray,
    b_ext: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    h: np.ndarray,
    finv: np.ndarray,
    params: SolverParams,
    shared: bool = False,
    sel: np.ndarray | None = None,
    gain_prior_sd: float | None = None,
    gain_fit_mode: str | None = None,
    s0_var: np.ndarray | None = None,
    min_baseline: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Fit the baseline step of the 'gain' and 'gain_shared' modes.

    'gain': B = g_p * b_ext with one gain per pixel
    (:func:`fit_gain`). 'gain_shared' (shared): B = g_p * b_ext *
    c_t. The gains are fitted first with c = 1; c is then
    estimated from the pixels where every footprint is below
    params.outside_footprint of its largest value
    (:func:`shared_time_course`; held at 1 with fewer than
    MIN_OUTSIDE such pixels), and the gains are fitted again with
    b_ext * c as the predictor.

    Parameters
    ----------
    b0 : ndarray of shape (pixels, frames)
        Current baseline (sets fitB's weights).
    b_ext : ndarray of shape (pixels, frames)
        The external baseline.
    y, finv : ndarray of shape (pixels, frames)
    x : ndarray of shape (sources, frames)
        Activity (thresholded, as for fitB).
    h : ndarray of shape (pixels, sources)
    params : SolverParams
    shared : bool
        Also fit the shared time course.
    sel : ndarray of bool, optional
        The subproblem's crop: its outside pixels are split into two
        spatially separate halves (:func:`outside_halves`) for the shared
        variance. Without it the shared variance assumes independent
        pixel noise (see :func:`shared_time_course`).
    gain_prior_sd : float, optional
        Gaussian prior SD around 1.0 on pixel gains; defaults to
        ``params.gain_prior_sd``.
    gain_fit_mode : {'qp', 'wls'}, optional
        Gain solver mode; defaults to ``params.gain_fit_mode``.
    s0_var : ndarray of shape (pixels, frames), optional
        Physical variance denominator ``finv * (a * (b0 + hx) + c)``.

    Returns
    -------
    b : ndarray of shape (pixels, frames)
    info : dict
        gain (pixels); with shared: shared (frames, c),
        n_outside, and the :func:`shared_time_course` record.
    """
    prior_sd = (
        getattr(params, "gain_prior_sd", 0.0)
        if gain_prior_sd is None
        else gain_prior_sd
    )
    fit_mode = (
        getattr(params, "gain_fit_mode", "qp")
        if gain_fit_mode is None
        else gain_fit_mode
    )
    min_b = (
        params.min_baseline if min_baseline is None else float(min_baseline)
    )
    b, coef = fit_gain(
        b0,
        y,
        x,
        h,
        finv,
        b_ext,
        min_b,
        gain_prior_sd=prior_sd,
        gain_fit_mode=fit_mode,
        s0_var=s0_var,
    )
    info = {"gain": coef[:, -1].copy()}
    if not shared:
        return b, info
    n_src = h.shape[1]
    peak = h.max(0)
    live = peak > 0  # a source without a footprint excludes no pixel
    outside = (h[:, live] < params.outside_footprint * peak[None, live]).all(1)
    info["n_outside"] = int(outside.sum())
    if outside.sum() < MIN_OUTSIDE:
        info["shared"] = np.ones(y.shape[1])
        return b, info
    src = (coef[:, :n_src] * h) @ x
    q = coef[:, -1:] * b_ext
    halves = None if sel is None else outside_halves(sel, outside)
    s0_out = None if s0_var is None else s0_var[outside]
    c, record = shared_time_course(
        y[outside], q[outside], src[outside], finv[outside], halves, s0_out
    )
    b, coef = fit_gain(
        b0,
        y,
        x,
        h,
        finv,
        b_ext * c[None, :],
        min_b,
        gain_prior_sd=prior_sd,
        gain_fit_mode=fit_mode,
        s0_var=s0_var,
    )
    info.update(gain=coef[:, -1].copy(), shared=c, **record)
    return b, info


def source_f0(h: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Footprint-weighted baseline of each source (sources x frames).

    Returns
    -------
    np.ndarray
        The baseline of each source, shape (sources, frames): the footprint-weighted
        average of the baseline b over the pixels.
    """
    return (h.T @ b) / (h * h).sum(0)[:, None]


CORE_HALF = 1
"""Half-width of a source's core (:func:`core_mask`): 1, the 3 x 3 pixels
around the footprint's peak pixel."""


def core_mask(
    h: np.ndarray, rows: np.ndarray, cols: np.ndarray, half: int = CORE_HALF
) -> np.ndarray:
    """Return each source's core.

    The core is the pixels within half pixels (in row and in
    column) of its footprint's peak pixel.

    Parameters
    ----------
    h : ndarray of shape (pixels, sources)
        Footprints.
    rows, cols : ndarray of int, shape (pixels,)
        The pixels' positions (any common frame).
    half : int
        Half-width of the core: 0 is the peak pixel alone, 1 the 3 x 3
        around it (pixels that are not among rows, cols are not in
        it).

    Returns
    -------
    ndarray of bool, shape (pixels, sources)
        No pixel for a source whose footprint is 0 everywhere.

    Raises
    ------
    ValueError
        If h, rows and cols disagree in the number of pixels, or half is
        negative.
    """
    h = np.asarray(h, dtype=np.float64)
    rows = np.asarray(rows).ravel()
    cols = np.asarray(cols).ravel()
    if h.shape[0] != rows.size or rows.size != cols.size:
        raise ValueError(f"{h.shape[0]} footprint pixels and {rows.size} rows, {cols.size} columns")
    if half < 0:
        raise ValueError("half must not be negative")
    if h.shape[0] == 0:
        return np.zeros(h.shape, dtype=bool)
    peak = np.argmax(h, axis=0)
    live = h[peak, np.arange(h.shape[1])] > 0
    near = (np.abs(rows[:, None] - rows[peak][None, :]) <= half) & (
        np.abs(cols[:, None] - cols[peak][None, :]) <= half
    )
    return near & live[None, :]


def source_core_f0(
    h: np.ndarray,
    b: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    half: int = CORE_HALF,
) -> np.ndarray:
    """Baseline of each source's core in footprint units (sources x frames).

    The baseline summed over the core (:func:`core_mask`) divided by the
    share of the footprint in it, sum_C b / sum_C h. A source's dF in
    footprint units divided by this is the dF/F of its core, sum_C (h dF)
    / sum_C b: the flux of the source's activity in the core over the
    baseline there. Unlike :func:`source_f0`, whose weights are the
    footprint itself, it does not depend on how far the footprint reaches
    beyond the core. NaN for a source without a footprint.

    Parameters
    ----------
    h : ndarray of shape (pixels, sources)
        Footprints.
    b : ndarray of shape (pixels, frames)
        Baseline.
    rows, cols : ndarray of int, shape (pixels,)
        The pixels' positions.
    half : int
        Half-width of the core (default 1: 3 x 3 pixels).

    Returns
    -------
    ndarray of shape (sources, frames)
    """
    m = core_mask(h, rows, cols, half)
    h = np.asarray(h, dtype=np.float64)
    w = np.where(m, h, 0.0).sum(0)
    num = m.T.astype(np.float64) @ np.asarray(b, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / w[:, None]
    out[~(w > 0)] = np.nan
    return out
