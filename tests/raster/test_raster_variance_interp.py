"""Tests for pooling-conserved kernel variance, projected SNR, clamped bicubic
resampling, pooling-deattenuated solver /sd, the network's noise law, and
discard-masked varFacDS."""

from pathlib import Path
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from giant_python.export.f0_training import read_varfac
from giant_python.extraction.raster.alignment import (
    TrialWarp,
    interp2_cubic,
    interp2_cubic_clamped,
    interp2_linear,
    warp_trial_image,
)
from giant_python.extraction.raster.baseline_map import (
    apply_trial_sd_finv,
    noise_law_slope,
    read_trial_baseline,
    sample_spatial,
    trial_noise_slope,
    trial_sd_scale,
)
from giant_python.extraction.raster.solver import estimate_photon_scale
from giant_python.extraction.raster.solver_baseline import activity_noise
from giant_python.extraction.raster.trial_data import (
    _freshness_scale,
    _kernel_scale,
    frames_at,
)
from tests.registration.synthetic import make_layout, write_recording


def test_kernel_variance_mode_tracks_scan_phase_and_preserves_pooling(
    tmp_path: Path,
) -> None:
    """Check variance_mode='kernel' matches kappa_dt * F2 / F1^2 across scan phases.

    The variance also remains invariant to subpixel shifts (spatial ROI conservation).
    """
    path = tmp_path / "phase_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=80, seed=11)
    write_recording(layout, seed=12, invalid=0.0)
    dt = max(4, layout.lines_per_cycle // 2)
    times = np.arange(
        3 * layout.lines_per_cycle,
        8 * layout.lines_per_cycle,
        max(1, layout.lines_per_cycle // 5),
    )
    trim_r = np.arange(1, layout.n_rows + 1)
    trim_c = np.arange(1, layout.n_cols + 1)
    # Pick interior raster pixels so all 4 bilinear corners are valid
    pix_r = (layout.slot_pixel - 1) // layout.n_cols + 1
    pix_c = (layout.slot_pixel - 1) % layout.n_cols + 1
    grid = np.zeros((layout.n_rows + 2, layout.n_cols + 2), bool)
    grid[pix_r, pix_c] = True
    ok2 = grid[1:-2, 1:-2] & grid[2:-1, 1:-2] & grid[1:-2, 2:-1] & grid[2:-1, 2:-1]
    rr, cc = np.nonzero(ok2)
    r_d = (rr[:4] + 1).astype(np.float64)
    c_d = (cc[:4] + 1).astype(np.float64)
    zeros = np.zeros(times.size)

    ((_, _, fq_fresh),) = frames_at(layout, [0], times, dt, trim_r, trim_c, r_d, c_d, zeros, zeros)
    ((_, _, fq_kern_int),) = frames_at(
        layout,
        [0],
        times,
        dt,
        trim_r,
        trim_c,
        r_d,
        c_d,
        zeros,
        zeros,
        variance_mode="kernel",
    )
    ((_, _, fq_kern_half),) = frames_at(
        layout,
        [0],
        times,
        dt,
        trim_r,
        trim_c,
        r_d,
        c_d,
        np.full(times.size, 0.5),
        np.full(times.size, 0.5),
        variance_mode="kernel",
    )
    f_fresh = fq_fresh.numpy()
    f_int = fq_kern_int.numpy()
    f_half = fq_kern_half.numpy()
    assert np.isfinite(f_int).all() and (f_int > 0).all()
    # Exact analytical F2 / F1^2 * kappa_dt at integer shift for pixel 0
    s_slots = layout.slot_line[layout.slot_pixel == (int(r_d[0]) - 1) * layout.n_cols + int(c_d[0])]
    reach = max(3 * dt, layout.lines_per_cycle) - 1
    k_sc = _kernel_scale(dt, layout.lines_per_cycle, exclusive=True)
    want = []
    for t in times:
        lines = (
            np.arange(layout.num_cycles)[:, None] * layout.lines_per_cycle + s_slots[None, :]
        ).ravel()
        d = np.abs(lines - t)
        w = np.exp(-d[d <= reach] / dt)
        want.append(k_sc * float((w * w).sum()) / float(w.sum() ** 2))
    np.testing.assert_allclose(f_int[0], want, rtol=1e-10)
    assert not np.allclose(f_int[0], f_fresh[0], rtol=1e-3)
    # Exact analytical mixed-corner factor at half-pixel shift (0.5, 0.5):
    # linear (NOT squared!) bilinear weights 0.25 on both F2 and F1 preserve
    # spatial ROI pooling conservation
    r0_i, c0_i = int(r_d[0]), int(c_d[0])
    corner_ids = [
        (r0_i - 1) * layout.n_cols + c0_i,
        r0_i * layout.n_cols + c0_i,
        (r0_i - 1) * layout.n_cols + (c0_i + 1),
        r0_i * layout.n_cols + (c0_i + 1),
    ]
    want_half = []
    for t in times:
        f1_mix = 0.0
        f2_mix = 0.0
        for pid in corner_ids:
            sl = layout.slot_line[layout.slot_pixel == pid]
            lines = (
                np.arange(layout.num_cycles)[:, None] * layout.lines_per_cycle + sl[None, :]
            ).ravel()
            d = np.abs(lines - t)
            w = np.exp(-d[d <= reach] / dt)
            f1_mix += 0.25 * float(w.sum())
            f2_mix += 0.25 * float((w * w).sum())
        want_half.append(k_sc * f2_mix / (f1_mix**2))
    np.testing.assert_allclose(f_half[0], want_half, rtol=1e-10)


def test_projected_snr_is_invariant_to_subpixel_phase_and_temporal_corr() -> None:
    """Check snr_mode='projected' handles spatial and temporal correlation.

    It accounts for bilinear spatial covariance on
    half-pixel patches and short-lag temporal correlation, whereas 'diagonal'
    overestimates SNR on half-pixel patches by ~2x.
    """
    rng = np.random.default_rng(7)
    n_t = 3000
    gh, gw = 7, 7
    raw = rng.standard_normal((gh + 1, gw + 1, n_t + 2))
    # Add 200 Hz-like temporal kernel correlation across adjacent frames
    raw = (0.25 * raw[:, :, :-2] + 1.0 * raw[:, :, 1:-1] + 0.25 * raw[:, :, 2:]) / np.sqrt(1.125)
    # Integer-aligned patch (f=0) vs half-pixel patch (f=0.5) of same raw noise
    noise_int = raw[:gh, :gw].reshape(gh * gw, n_t)
    noise_half = (0.25 * (raw[:-1, :-1] + raw[1:, :-1] + raw[:-1, 1:] + raw[1:, 1:])).reshape(
        gh * gw, n_t
    )

    rr, cc = np.mgrid[0:gh, 0:gw]
    fp = np.exp(-((rr - 3) ** 2 + (cc - 3) ** 2) / (2 * 1.3**2))
    h = (fp.ravel() / fp.sum())[:, None]
    x = np.zeros((1, n_t))
    x[0, 100::120] = 12.0
    b = np.full((gh * gw, n_t), 5.0)
    finv = np.ones((gh * gw, n_t))
    tau = 4.8

    _, xn_d_int, snr_d_int = activity_noise(
        b + h @ x + noise_int, finv, b, h, x, tau, snr_mode="diagonal"
    )
    _, _xn_d_half, snr_d_half = activity_noise(
        b + h @ x + noise_half, finv, b, h, x, tau, snr_mode="diagonal"
    )
    _, xn_p_int, snr_p_int = activity_noise(
        b + h @ x + noise_int, finv, b, h, x, tau, snr_mode="projected"
    )
    _, xn_p_half, snr_p_half = activity_noise(
        b + h @ x + noise_half, finv, b, h, x, tau, snr_mode="projected"
    )
    # Diagonal ignores bilinear correlation -> ~1.8x inflated SNR at f=0.5
    assert snr_d_half[0] > 1.6 * snr_d_int[0]
    # Projected captures spatial + temporal correlation -> patch-invariant SNR
    assert abs(snr_p_half[0] / snr_p_int[0] - 1.0) < 0.15
    assert xn_p_int[0] > 1.15 * xn_d_int[0]  # temporal lag correlation included

    # White noise with negative mean residual (as after nonnegative x >= 0 fit)
    # must NOT be mistaken for positive temporal lag correlation
    white = rng.standard_normal((gh * gw, n_t))
    b_over = np.full((gh * gw, n_t), 5.35)  # positive baseline -> negative resid
    _, xn_w_zero, _ = activity_noise(5.0 + h @ x + white, finv, b, h, x, tau, snr_mode="projected")
    _, xn_w_p, _ = activity_noise(
        5.0 + h @ x + white, finv, b_over, h, x, tau, snr_mode="projected"
    )
    assert abs(xn_w_p[0] / xn_w_zero[0] - 1.0) < 0.08

    # Discarded frames must NOT compress lag spacing across gaps: put positive
    # correlation ONLY at lag 2, and discard every odd frame so obs-compressed
    # indexing would falsely see lag-2 correlation as lag-1!
    e0 = rng.standard_normal((gh * gw, n_t + 2))
    lag2_only = (e0[:, :-2] + 0.8 * e0[:, 2:]) / np.sqrt(1.64)
    finv_gap = np.ones((gh * gw, n_t))
    finv_gap[:, 1::2] = 1000.0  # odd frames discarded -> lag-1 pairs have 0 obs!
    # With tau = 1.9, max_lag = 1: true lag-1 corr is 0, while compressed obs
    # array has lag-1 corr = 0.8 / 1.64 = 0.49!
    _, xn_gap_d, _ = activity_noise(
        b + h @ x + lag2_only,
        finv_gap,
        b,
        h,
        x,
        1.9,
        snr_mode="diagonal",
    )
    _, xn_gap_p, _ = activity_noise(
        b + h @ x + lag2_only,
        finv_gap,
        b,
        h,
        x,
        1.9,
        snr_mode="projected",
    )
    assert abs(xn_gap_p[0] / xn_gap_d[0] - 1.0) < 0.12

    # Fitted activity (both unconstrained LS and nonnegative NNLS) absorbs
    # footprint-aligned noise in y - b - h @ x, yet projected noise on y - b
    # must still recover the true trace noise without inflating SNR!
    y_noisy = b + h @ x + noise_half
    x_ls = np.linalg.lstsq(h, y_noisy - b, rcond=None)[0]
    x_nnls = np.maximum(0.0, x_ls)
    _, xn_fit_ls, _ = activity_noise(y_noisy, finv, b, h, x_ls, tau, snr_mode="projected")
    _, xn_fit_nnls, _ = activity_noise(y_noisy, finv, b, h, x_nnls, tau, snr_mode="projected")
    assert abs(xn_fit_ls[0] / xn_p_half[0] - 1.0) < 0.08
    assert abs(xn_fit_nnls[0] / xn_p_half[0] - 1.0) < 0.08

    # Per-pixel synthetic filled samples (finish_pixels sets finv = 1000x at
    # individual pixels, not whole frames) must be excluded per pixel & frame
    y_syn = y_noisy.copy()
    finv_syn = finv.copy()
    peak_px = int(np.argmax(h[:, 0]))
    y_syn[peak_px, 200:500] = 5000.0  # huge synthetic fill at peak pixel only
    finv_syn[peak_px, 200:500] = 1000.0
    _, xn_syn, _ = activity_noise(y_syn, finv_syn, b, h, x_nnls, tau, snr_mode="projected")
    assert abs(xn_syn[0] / xn_p_half[0] - 1.0) < 0.08

    # Varying finv (3x range so 1/finv drops below 0.5x of 25th-pct ref) +
    # baseline offset must keep high-finv frames without biasing noise low
    finv_var = np.where(np.arange(n_t)[None, :] % 2 == 0, 0.5, 1.5)
    white_var = rng.standard_normal((gh * gw, n_t)) * np.sqrt(finv_var)
    _, _xn_var_d, _ = activity_noise(
        5.0 + h @ x + white_var, finv_var, b, h, x, tau, snr_mode="diagonal"
    )
    _, xn_var_zero, _ = activity_noise(
        5.0 + h @ x + white_var, finv_var, b, h, x, tau, snr_mode="projected"
    )
    _, xn_var_off, _ = activity_noise(
        5.0 + h @ x + white_var,
        finv_var,
        b_over,
        h,
        x,
        tau,
        snr_mode="projected",
    )
    true_sd = float(np.sqrt(finv_var.mean() / ((h[:, 0] ** 2).sum() * float(tau))))
    assert abs(xn_var_zero[0] / true_sd - 1.0) < 0.08
    assert abs(xn_var_off[0] / xn_var_zero[0] - 1.0) < 0.08

    # Single frame with collinear observed footprints must NOT revert trial
    h2 = np.zeros((gh * gw, 2))
    h2[:10, 0] = 0.1
    h2[:10, 1] = 0.1
    h2[10, 0] = 0.2  # pixel 10 distinguishes source 0 from source 1
    h2[11, 1] = 0.2
    x2 = np.zeros((2, n_t))
    finv_col = np.ones((gh * gw, n_t))
    finv_col[10:12, 5] = 1000.0  # frame 5 drops pixels 10..11 -> collinear!
    _, xn_col_clean, _ = activity_noise(b + noise_half, finv, b, h2, x2, tau, snr_mode="projected")
    _, xn_col_p, _ = activity_noise(b + noise_half, finv_col, b, h2, x2, tau, snr_mode="projected")
    _, xn_col_d, _ = activity_noise(b + noise_half, finv_col, b, h2, x2, tau, snr_mode="diagonal")
    assert np.allclose(xn_col_p, xn_col_clean, rtol=0.02)
    assert (xn_col_p > 1.12 * xn_col_d).all()


def test_estimate_photon_scale_deattenuation() -> None:
    """Check estimate_photon_scale recovers the true per-sample gain.

    It recovers the gain from kernel-formed
    noise for both kernel and freshness modes, ignoring filled and NaN frames.
    """
    rng = np.random.default_rng(13)
    n_px, p_cyc, dt = 100, 10, 10
    n_cycles = 900
    n_lines = n_cycles * p_cyc
    true_gain = 4.0
    # Include dim background pixels (for 5th-percentile vb) + bright pixels
    means = np.concatenate([np.full(15, 0.05), np.linspace(5.0, 40.0, n_px - 15)])
    # 4 corner raw pixel streams per pixel at half-pixel shift (0.5, 0.5)
    raw_corners = means[:, None, None] + np.sqrt(
        true_gain * means[:, None, None]
    ) * rng.standard_normal((n_px, 4, n_lines))
    raw_half = raw_corners.mean(axis=1)  # Q_r * Q_c = 0.25 spatial variance

    reach = max(3 * dt, p_cyc) - 1
    times = np.arange(reach + p_cyc, n_lines - reach - p_cyc, 7)
    n_t = times.size
    y = np.empty((n_px, n_t), dtype=np.float64)
    f1 = np.empty(n_t, dtype=np.float64)
    f2 = np.empty(n_t, dtype=np.float64)
    slot_lines = np.arange(0, n_lines, p_cyc)  # 1 visit per cycle at line 0
    for ti, t in enumerate(times):
        d = np.abs(slot_lines - t)
        keep = d <= reach
        w = np.exp(-d[keep] / float(dt))
        f1[ti] = w.sum()
        f2[ti] = (w * w).sum()
        y[:, ti] = (raw_half[:, slot_lines[keep]] @ w) / f1[ti]

    k_kern = _kernel_scale(dt, p_cyc, exclusive=True)
    k_fresh = _freshness_scale(dt, p_cyc, exclusive=True)
    finv_kern = np.broadcast_to(k_kern * (f2 / (f1**2)), (n_px, n_t)).copy()
    finv_fresh = np.broadcast_to(1.0 / f1, (n_px, n_t)).copy()
    q_sp = np.full(n_px, 0.25)

    # Shared NaN frame + filled frames at end
    y[:, 5] = np.nan
    finv_kern[:, 5] = np.nan
    finv_fresh[:, 5] = np.nan
    finv_kern[:, -15:] = 500.0
    finv_fresh[:, -15:] = 500.0
    y[:, -15:] = means[:, None]

    raw_est = estimate_photon_scale(y, finv_fresh)
    est_kern = estimate_photon_scale(y, finv_kern, q_spatial=q_sp, kernel_scale=k_kern)
    est_fresh = estimate_photon_scale(y, finv_fresh, q_spatial=q_sp, kernel_scale=k_fresh)
    assert np.isfinite(est_kern) and np.isfinite(est_fresh)
    assert raw_est < 0.25 * true_gain
    assert 0.78 * true_gain < est_kern < 1.22 * true_gain
    assert 0.78 * true_gain < est_fresh < 1.22 * true_gain


def test_cubic_clamped_preserves_peaks_without_negative_ringing() -> None:
    """Check clamped cubic interpolation preserves peaks.

    interp2_cubic_clamped and sample_spatial('cubic_clamped') preserve
    dendritic Gaussian peaks at half-pixel shifts without negative overshoot.
    """
    rr, cc = np.mgrid[0:15, 0:15].astype(np.float64)
    gauss = 100.0 * np.exp(-((rr - 7.5) ** 2 + (cc - 7.5) ** 2) / (2 * 1.33**2))
    # Evaluate right at the true continuous peak (7.5, 7.5) from integer grid
    v_lin = float(interp2_linear(gauss, 7.5, 7.5))
    v_clamped = float(interp2_cubic_clamped(gauss, 7.5, 7.5))
    assert v_lin < 88.0  # >12% peak droop under bilinear
    assert v_clamped > 96.0  # Keys' bicubic reconstructs >96% of subpixel peak!
    # Off-peak shoulder: cubic_clamped recovers curvature better than linear
    s_true = float(100.0 * np.exp(-(1.0**2) / (2 * 1.33**2)))
    s_lin = float(interp2_linear(gauss, 6.5, 7.5))
    s_clamped = float(interp2_cubic_clamped(gauss, 6.5, 7.5))
    assert abs(s_clamped - s_true) < abs(s_lin - s_true)

    # Single-pixel impulse: unclamped cubic goes negative, clamped stays >= 0
    imp = np.zeros((12, 12))
    imp[6, 6] = 150.0
    q_r, q_c = np.full(1, 4.5), np.full(1, 6.0)
    assert float(interp2_cubic(imp, q_r, q_c)[0]) < -1.0
    assert float(interp2_cubic_clamped(imp, q_r, q_c)[0]) >= 0.0

    # sample_spatial on 3-D stack with NaN border fallback
    stack = np.broadcast_to(imp[None], (4, 12, 12)).copy()
    stack[:, 0, :] = np.nan
    pts = np.array([[4.5, 6.0], [1.5, 6.0]])  # second point's 4x4 touches row 0 NaN
    s_cub, _ = sample_spatial(stack, pts, method="cubic")
    s_cl, _ = sample_spatial(stack, pts, method="cubic_clamped")
    s_ln, _ = sample_spatial(stack, pts, method="linear")
    assert (s_cub[0] < -1.0).all() and (s_cl[0] >= 0.0).all()
    np.testing.assert_allclose(s_cl[1], s_ln[1])
    w = warp_trial_image(imp, TrialWarp.from_shifts([[0.5, 0.5]]), 0, "cubic_clamped")
    assert np.nanmin(w) >= 0.0
    # Unaligned trial with NaN warp coordinates returns NaNs without IndexError
    w_nan = warp_trial_image(imp, TrialWarp.from_shifts([[np.nan, np.nan]]), 0, "cubic_clamped")
    assert np.isnan(w_nan).all()


def test_apply_trial_sd_finv_and_discard_masked_read_varfac(tmp_path: Path) -> None:
    """Check apply_trial_sd_finv scales finv and excludes discarded frames.

    apply_trial_sd_finv scales finv by pooling-deattenuated /sd without
    losing 200 Hz temporal modulation; read_varfac and apply_trial_sd_finv
    both exclude motion-discarded frames.
    """
    rng = np.random.default_rng(21)
    n80, rows, cols = 400, 10, 12
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    vf = np.ones((n80, cols, rows), dtype=np.float32)
    vf[200:202] = 500.0  # huge motion spike on discarded frames 200..201
    rne = -0.5 + 0.001 * rng.standard_normal(n80)
    rne[200:202] += 0.05  # triggers discard_frames
    disc = np.zeros(n80, dtype=bool)
    disc[200:202] = True
    with h5py.File(adata, "w") as f:
        f["alignHz"] = np.array([[80.0]])
        f["recNegErr"] = rne[None]
        f["DSframes"] = np.arange(1, n80 * 10 + 1, 10, dtype=np.float64)
        f["motionDSr"] = np.full(n80, 0.5)  # half-pixel -> q80 = 0.25
        f["motionDSc"] = np.full(n80, 0.5)
        f.create_dataset("slap2/varFacDS", data=vf)
    got_unmasked = read_varfac(adata, (0, rows, 0, cols), "mean")
    got_masked = read_varfac(adata, (0, rows, 0, cols), "mean", disc)
    assert np.allclose(got_masked, 1.0) and (got_unmasked > 3.0).all()

    base_h5 = tmp_path / "E1T1DMD1_BASELINE-80Hz.h5"
    # Row 3 has 2x larger noise SD than row 6 at the same baseline; spike frame
    # 200..201 also has corrupted SD/baseline that must be ignored via keep80!
    b_arr = np.full((n80, cols, rows), 50.0, dtype=np.float16)
    sd_arr = np.full((n80, cols, rows), 10.0, dtype=np.float16)
    sd_arr[:, :, 3] = 20.0
    b_arr[200:202] = 5000.0
    sd_arr[200:202] = 5000.0
    with h5py.File(base_h5, "w") as f:
        f.create_dataset("baseline", data=b_arr)
        f.create_dataset("sd", data=sd_arr)

    rc = np.array([[3.0, 5.0], [6.0, 5.0]])
    tb = read_trial_baseline(
        base_h5,
        rc,
        np.arange(1, n80 * 10 + 1, 10.0),
        25.0,
        spatial_interp="cubic_clamped",
    )
    finv0 = np.array([[1.0, 2.0, 1.5], [1.0, 2.0, 1.5]], dtype=np.float64)
    trial_spike = SimpleNamespace(trial_rc=rc, photon_scale=25.0, finv=finv0.copy())
    assert apply_trial_sd_finv(trial_spike, base_h5, adata, tb, spatial_interp="cubic_clamped")
    assert tb.identity.get("has_sd") is True
    # Compare against identical clean file with no spike on frames 200..201
    with h5py.File(adata, "r+") as f:
        f["slap2/varFacDS"][200:202] = 1.0
    with h5py.File(base_h5, "r+") as f:
        f["baseline"][200:202] = 50.0
        f["sd"][200:202] = 10.0
        f["sd"][200:202, :, 3] = 20.0
    tb_clean = read_trial_baseline(
        base_h5,
        rc,
        np.arange(1, n80 * 10 + 1, 10.0),
        25.0,
        spatial_interp="cubic_clamped",
    )
    trial_clean = SimpleNamespace(trial_rc=rc, photon_scale=25.0, finv=finv0.copy())
    assert apply_trial_sd_finv(
        trial_clean, base_h5, adata, tb_clean, spatial_interp="cubic_clamped"
    )
    # Discarded frames 200..201 must not bias scale relative to clean data!
    np.testing.assert_allclose(trial_spike.finv, trial_clean.finv, rtol=1e-3)
    # Row 3 had 2x SD -> 4x finv relative to row 6, keeping 200 Hz ratios
    np.testing.assert_allclose(trial_spike.finv[0] / trial_spike.finv[1], 4.0, rtol=0.05)
    np.testing.assert_allclose(trial_spike.finv[0] / trial_spike.finv[0, 0], [1.0, 2.0, 1.5])


def test_noise_law_slope_of_a_trial_shares_the_sd_factor(tmp_path):
    """The noise law's slope is fitted to the factor apply_trial_sd_finv
    scales finv by (trial_sd_scale) times b + 1, against the pixels' mean
    baseline: with the network's variance proportional to the baseline
    it is the variance per unit of baseline over the pooling factors.
    It leaves finv alone and records its fit; without /sd (or pixels)
    there is none."""
    rng = np.random.default_rng(5)
    n80, rows, cols = 40, 30, 40

    def alignment(name, varfac):
        """An alignment file, with varFacDS 1.5 or without it."""
        path = tmp_path / name
        with h5py.File(path, "w") as f:
            f["alignHz"] = np.array([[80.0]])
            f["recNegErr"] = np.full((1, n80), -0.5)
            f["DSframes"] = np.arange(1, n80 * 10 + 1, 10, dtype=np.float64)
            f["motionDSr"] = np.full(n80, 0.25)  # q80 = 0.625
            f["motionDSc"] = np.zeros(n80)
            if varfac:
                f["slap2/varFacDS"] = np.full((n80, cols, rows), 1.5, "f4")
        return path

    adata = alignment("E1T1DMD1_ALIGNMENTDATA.h5", True)
    base = 25.0 * np.exp(rng.uniform(0.0, np.log(40.0), (rows, cols)))
    b_arr = np.broadcast_to(base.T[None], (n80, cols, rows))
    base_h5 = tmp_path / "E1T1DMD1_BASELINE-80Hz.h5"
    with h5py.File(base_h5, "w") as f:
        f["baseline"] = b_arr.astype(np.float16)
        # variance 0.9 per unit of baseline, in the data's units
        f["sd"] = np.sqrt(0.9 * 25.0 * b_arr).astype(np.float16)
    r, c = np.mgrid[:rows, :cols]
    rc = np.column_stack([r.ravel(), c.ravel()]).astype(float)
    lines = np.arange(1, n80 * 10 + 1, 10.0)
    tb = read_trial_baseline(base_h5, rc, lines, 25.0)
    # median 2: the factor is made with varFacDS (1.5), not with finv
    finv0 = np.tile([1.0, 2.0, 3.0], (rc.shape[0], 1))
    trial = SimpleNamespace(trial_rc=rc, photon_scale=25.0, finv=finv0.copy())
    out = trial_sd_scale(trial, base_h5, adata, tb)
    scale, b_mean, good, from_file = out
    assert from_file
    slope = trial_noise_slope(trial, base_h5, adata, tb)
    np.testing.assert_array_equal(trial.finv, finv0)
    expect = noise_law_slope(b_mean[good], (scale * (b_mean + 1.0))[good])
    assert expect[1] == "bins"
    assert (slope, tb.identity["noise_law"]["method"]) == expect
    assert tb.noise_slope == slope == tb.identity["noise_law"]["slope"]
    assert tb.identity["noise_law"]["pixels"] == good.sum() == rc.shape[0]
    assert tb.identity["noise_law"]["reason"] is None
    assert "has_sd" not in tb.identity
    json.dumps(tb.identity)
    kappa80 = 1.0 / (2.0 * (1.0 - np.exp(-3.0)))
    assert slope == pytest.approx(0.9 / (0.625 * 1.5 * kappa80), rel=0.01)
    # solver_sd scales finv by the same factor
    assert apply_trial_sd_finv(trial, base_h5, adata, tb)
    np.testing.assert_array_equal(trial.finv, finv0 * scale[:, None])

    # without varFacDS the median of finv stands in for it: solver_sd
    # scales by that factor as before, but there is no slope
    no_vf = alignment("E1T3DMD1_ALIGNMENTDATA.h5", False)
    trial.finv = finv0.copy()
    stand_in = trial_sd_scale(trial, base_h5, no_vf, tb)
    assert not stand_in.varfac_from_file
    np.testing.assert_allclose(stand_in.scale, scale * 1.5 / 2.0, 1e-12)
    no_law = read_trial_baseline(base_h5, rc, lines, 25.0)
    assert trial_noise_slope(trial, base_h5, no_vf, no_law) is None
    assert no_law.noise_slope is None
    assert no_law.identity["noise_law"] == {
        "slope": None,
        "method": None,
        "pixels": 0,
        "reason": "no varFacDS",
    }
    json.dumps(no_law.identity)
    np.testing.assert_array_equal(trial.finv, finv0)
    assert apply_trial_sd_finv(trial, base_h5, no_vf, no_law)
    np.testing.assert_array_equal(trial.finv, finv0 * stand_in.scale[:, None])
    assert no_law.identity["has_sd"] is True

    # no /sd, no pixels: no slope
    bare_h5 = tmp_path / "E1T2DMD1_BASELINE-80Hz.h5"
    with h5py.File(bare_h5, "w") as f:
        f["baseline"] = b_arr.astype(np.float16)
    bare = read_trial_baseline(bare_h5, rc, lines, 25.0)
    trial.finv = finv0.copy()
    assert trial_sd_scale(trial, bare_h5, adata, bare) is None
    assert trial_noise_slope(trial, bare_h5, adata, bare) is None
    assert bare.noise_slope is None
    assert bare.identity["noise_law"] == {
        "slope": None,
        "method": None,
        "pixels": 0,
        "reason": "no /sd",
    }
    assert not apply_trial_sd_finv(trial, bare_h5, adata, bare)
    np.testing.assert_array_equal(trial.finv, finv0)
    empty = SimpleNamespace(
        trial_rc=np.zeros((0, 2)), photon_scale=25.0, finv=np.zeros((0, 3))
    )
    assert trial_sd_scale(empty, base_h5, adata, tb) is None
    assert trial_noise_slope(empty, base_h5, adata, bare) is None
    assert bare.identity["noise_law"]["reason"] == "no pixels"


def test_noise_law_slope_of_a_trial_shares_the_sd_factor(tmp_path):
    """The noise law's slope is fitted to the factor apply_trial_sd_finv
    scales finv by (trial_sd_scale) times b + 1, against the pixels' mean
    baseline: with the network's variance proportional to the baseline
    it is the variance per unit of baseline over the pooling factors.
    It leaves finv alone and records its fit; without /sd (or pixels)
    there is none."""
    rng = np.random.default_rng(5)
    n80, rows, cols = 40, 30, 40

    def alignment(name, varfac):
        """An alignment file, with varFacDS 1.5 or without it."""
        path = tmp_path / name
        with h5py.File(path, "w") as f:
            f["alignHz"] = np.array([[80.0]])
            f["recNegErr"] = np.full((1, n80), -0.5)
            f["DSframes"] = np.arange(1, n80 * 10 + 1, 10, dtype=np.float64)
            f["motionDSr"] = np.full(n80, 0.25)  # q80 = 0.625
            f["motionDSc"] = np.zeros(n80)
            if varfac:
                f["slap2/varFacDS"] = np.full((n80, cols, rows), 1.5, "f4")
        return path

    adata = alignment("E1T1DMD1_ALIGNMENTDATA.h5", True)
    base = 25.0 * np.exp(rng.uniform(0.0, np.log(40.0), (rows, cols)))
    b_arr = np.broadcast_to(base.T[None], (n80, cols, rows))
    base_h5 = tmp_path / "E1T1DMD1_BASELINE-80Hz.h5"
    with h5py.File(base_h5, "w") as f:
        f["baseline"] = b_arr.astype(np.float16)
        # variance 0.9 per unit of baseline, in the data's units
        f["sd"] = np.sqrt(0.9 * 25.0 * b_arr).astype(np.float16)
    r, c = np.mgrid[:rows, :cols]
    rc = np.column_stack([r.ravel(), c.ravel()]).astype(float)
    lines = np.arange(1, n80 * 10 + 1, 10.0)
    tb = read_trial_baseline(base_h5, rc, lines, 25.0)
    # median 2: the factor is made with varFacDS (1.5), not with finv
    finv0 = np.tile([1.0, 2.0, 3.0], (rc.shape[0], 1))
    trial = SimpleNamespace(trial_rc=rc, photon_scale=25.0, finv=finv0.copy())
    out = trial_sd_scale(trial, base_h5, adata, tb)
    scale, b_mean, good, from_file = out
    assert from_file
    slope = trial_noise_slope(trial, base_h5, adata, tb)
    np.testing.assert_array_equal(trial.finv, finv0)
    expect = noise_law_slope(b_mean[good], (scale * (b_mean + 1.0))[good])
    assert expect[1] == "bins"
    assert (slope, tb.identity["noise_law"]["method"]) == expect
    assert tb.noise_slope == slope == tb.identity["noise_law"]["slope"]
    assert tb.identity["noise_law"]["pixels"] == good.sum() == rc.shape[0]
    assert tb.identity["noise_law"]["reason"] is None
    assert "has_sd" not in tb.identity
    json.dumps(tb.identity)
    kappa80 = 1.0 / (2.0 * (1.0 - np.exp(-3.0)))
    assert slope == pytest.approx(0.9 / (0.625 * 1.5 * kappa80), rel=0.01)
    # solver_sd scales finv by the same factor
    assert apply_trial_sd_finv(trial, base_h5, adata, tb)
    np.testing.assert_array_equal(trial.finv, finv0 * scale[:, None])

    # without varFacDS the median of finv stands in for it: solver_sd
    # scales by that factor as before, but there is no slope
    no_vf = alignment("E1T3DMD1_ALIGNMENTDATA.h5", False)
    trial.finv = finv0.copy()
    stand_in = trial_sd_scale(trial, base_h5, no_vf, tb)
    assert not stand_in.varfac_from_file
    np.testing.assert_allclose(stand_in.scale, scale * 1.5 / 2.0, 1e-12)
    no_law = read_trial_baseline(base_h5, rc, lines, 25.0)
    assert trial_noise_slope(trial, base_h5, no_vf, no_law) is None
    assert no_law.noise_slope is None
    assert no_law.identity["noise_law"] == {
        "slope": None,
        "method": None,
        "pixels": 0,
        "reason": "no varFacDS",
    }
    json.dumps(no_law.identity)
    np.testing.assert_array_equal(trial.finv, finv0)
    assert apply_trial_sd_finv(trial, base_h5, no_vf, no_law)
    np.testing.assert_array_equal(trial.finv, finv0 * stand_in.scale[:, None])
    assert no_law.identity["has_sd"] is True

    # no /sd, no pixels: no slope
    bare_h5 = tmp_path / "E1T2DMD1_BASELINE-80Hz.h5"
    with h5py.File(bare_h5, "w") as f:
        f["baseline"] = b_arr.astype(np.float16)
    bare = read_trial_baseline(bare_h5, rc, lines, 25.0)
    trial.finv = finv0.copy()
    assert trial_sd_scale(trial, bare_h5, adata, bare) is None
    assert trial_noise_slope(trial, bare_h5, adata, bare) is None
    assert bare.noise_slope is None
    assert bare.identity["noise_law"] == {
        "slope": None,
        "method": None,
        "pixels": 0,
        "reason": "no /sd",
    }
    assert not apply_trial_sd_finv(trial, bare_h5, adata, bare)
    np.testing.assert_array_equal(trial.finv, finv0)
    empty = SimpleNamespace(
        trial_rc=np.zeros((0, 2)), photon_scale=25.0, finv=np.zeros((0, 3))
    )
    assert trial_sd_scale(empty, base_h5, adata, tb) is None
    assert trial_noise_slope(empty, base_h5, adata, bare) is None
    assert bare.identity["noise_law"]["reason"] == "no pixels"


def test_shorth_center_exact_m_window_and_final_window() -> None:
    """Check _shorth_center scores the final window.

    _shorth_center scores exact m-element windows including the final
    window.
    """
    from giant_python.extraction.raster.solver_baseline import _shorth_center

    low = np.array(
        [0.0 + 0.01 * k for k in range(8)] + [100.0 + 0.001 * k for k in range(7)] + [101.0]
    )
    assert np.isclose(_shorth_center(low), 0.035)
    high = np.array(
        [0.0] + [0.5 + 0.001 * k for k in range(7)] + [200.0 + 0.0001 * k for k in range(8)]
    )
    assert np.isclose(_shorth_center(high), 200.00035)
