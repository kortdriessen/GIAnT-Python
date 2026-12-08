"""Tests of the multi-ROI (raster) SiLo localization port and its options."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
    activity_score,
    gauss_filter,
    localize_sources,
    matlab_prctile,
    movmean_nan,
    movmedian_nan,
)

FIXTURE = Path(__file__).parent / "data" / "matlab_localization.h5"


def _fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return the synthetic trial and GIAnT-MATLAB's results on it.

    HDF5 holds MATLAB's (rows, cols, frames) arrays as (frames, cols, rows).

    Returns
    -------
    movie : np.ndarray
        The synthetic movie, (frames, cols, rows).
    vf : np.ndarray
        Its variance factor, same shape.
    base : np.ndarray
        Its baseline, same shape.
    ref : dict
        MATLAB's results, by kind (movmedian or external): the
        activity image, the summary and the seeds at each threshold.
    """
    with h5py.File(FIXTURE, "r") as f:
        movie = f["movie"][()].transpose(0, 2, 1)
        vf = f["var_factor"][()].transpose(0, 2, 1)
        base = f["baseline"][()].transpose(0, 2, 1)
        ref = {}
        for kind in ("movmedian", "external"):
            g = f["matlab"][kind]
            ref[kind] = {
                "act_im": g["act_im"][()].T,
                "summary": g["summary"][()].T,
                "peaks": {th: np.atleast_2d(g[f"peaks_{th}"][()].T) for th in (3, 5, 8)},
            }
    return movie, vf, base, ref


def _seed_offsets(py: np.ndarray, ml: np.ndarray) -> np.ndarray:
    """Return the distance from each MATLAB seed (1-based) to the nearest Python seed.

    Returns
    -------
    np.ndarray
        The distances, one per MATLAB seed (empty if either set is empty).
    """
    if ml.size == 0 or py.size == 0:
        return np.array([])
    d = np.hypot(ml[:, 1:2] - 1 - py[None, :, 1], ml[:, 2:3] - 1 - py[None, :, 2])
    return d.min(1)


@pytest.mark.parametrize("kind", ["movmedian", "external"])
def test_matches_matlab(kind: str) -> None:
    """Activity image, summary and seeds agree with GIAnT-MATLAB."""
    movie, vf, base, ref = _fixture()
    r = localize_sources(
        movie,
        vf,
        RasterLocalizationParams(),
        base if kind == "external" else None,
    )
    want = ref[kind]
    assert np.array_equal(np.isnan(r.act_im), np.isnan(want["act_im"]))
    ok = np.isfinite(want["act_im"])
    scale = np.max(np.abs(want["act_im"][ok]))
    assert np.max(np.abs(r.act_im[ok] - want["act_im"][ok])) < 1e-3 * scale
    ok = np.isfinite(want["summary"])
    assert np.corrcoef(r.summary[ok], want["summary"][ok])[0, 1] > 0.99999
    from giant_python.extraction.raster.peaks import get_act_im_peaks

    # the optimizers differ (lsqcurvefit vs least_squares), so marginal seeds
    # among many can differ; the strong ones agree
    py = get_act_im_peaks(r.summary, 8)
    ml = want["peaks"][8]
    assert abs(py.shape[0] - ml.shape[0]) <= 1
    assert np.mean(_seed_offsets(py, ml) < 0.1) >= 0.9


def test_peak_port_on_matlab_summary() -> None:
    """Seeds from MATLAB's own summary image agree with MATLAB's seeds."""
    from giant_python.extraction.raster.peaks import get_act_im_peaks

    _, _, _, ref = _fixture()
    for kind in ("movmedian", "external"):
        for th, near in ((5, 0.8), (8, 0.9)):
            ml = ref[kind]["peaks"][th]
            py = get_act_im_peaks(ref[kind]["summary"], th)
            assert abs(py.shape[0] - ml.shape[0]) <= max(1, 0.1 * ml.shape[0])
            assert np.mean(_seed_offsets(py, ml) < 0.25) >= near


def test_moving_windows_match_matlab() -> None:
    """``smoothdata`` movmean/movmedian with 'omitnan' and an even window."""
    x = np.array([1, np.nan, 3, 4, np.nan, 6, 7, 8, 9, 10], np.float32)
    mean = movmean_nan(x[:, None], 4).ravel()
    med = movmedian_nan(x[:, None], 4).ravel()
    np.testing.assert_allclose(mean, [1, 2, 8 / 3, 3.5, 13 / 3, 17 / 3, 7, 7.5, 8.5, 9], rtol=1e-6)
    np.testing.assert_allclose(med, [1, 2, 3, 3.5, 4, 6, 7, 7.5, 8.5, 9])
    assert matlab_prctile(np.array([3, 1, 4, 1, 5, 9, 2, 6.0]), 90) == (pytest.approx(8.1))


def test_no_surround_is_the_gaussian_alone() -> None:
    """surround=False: the spatial filter is the Gaussian, without the DoG."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal((40, 30, 32)).astype(np.float32)
    nans = np.zeros(z.shape, bool)
    p0 = RasterLocalizationParams(surround=False)
    sk, _ = activity_score(z.copy(), nans, p0)
    # the same score by hand: exponential filter, Gaussian, maxima squared
    from giant_python.extraction.raster.localization import temporal_filter

    g = gauss_filter(temporal_filter(z.copy(), p0.tau_frames), p0.sigma_px)
    sk_with, _ = activity_score(z.copy(), nans, RasterLocalizationParams())
    assert not np.allclose(sk, sk_with)
    last = g.shape[0] - int(np.ceil(1.5 * p0.tau_frames))
    from scipy import ndimage

    want = np.zeros(g.shape[1:])
    for fr in range(1, last):
        mx = ndimage.maximum_filter(g[fr], 3, mode="constant", cval=0)
        is_max = (g[fr] == mx) & (g[fr] > g[fr - 1]) & (g[fr] >= g[fr + 1])
        want[is_max] += g[fr][is_max].astype(float) ** 2
    want /= 300 + (last - 1)
    # the 3x3 maximum at the border sees MATLAB's zero padding in both
    np.testing.assert_allclose(sk, want, rtol=1e-5, atol=1e-9)


def test_soft_threshold_ignores_noise_maxima() -> None:
    """Maxima below soft_th add nothing; a strong event still scores."""
    rng = np.random.default_rng(1)
    z = rng.standard_normal((300, 24, 24)).astype(np.float32)
    nans = np.zeros(z.shape, bool)
    p = RasterLocalizationParams(score="soft_threshold", soft_th=2.0)
    sk_noise, sd = activity_score(z.copy(), nans, p)
    sk_sq, _ = activity_score(z.copy(), nans, RasterLocalizationParams())
    assert sd > 0
    assert np.mean(sk_noise == 0) > 0.2 and np.mean(sk_sq == 0) < 0.05
    z[150:153, 12, 12] += 40
    sk_ev, _ = activity_score(z.copy(), nans, p, sd)
    assert np.unravel_index(np.argmax(sk_ev), sk_ev.shape) == (12, 12)


def test_params_validation() -> None:
    """Unknown option values are rejected."""
    with pytest.raises(ValueError):
        RasterLocalizationParams(null="signflip")
    with pytest.raises(ValueError):
        RasterLocalizationParams(score="energy")
    with pytest.raises(ValueError):
        RasterLocalizationParams(null_draws=0)
    for bad in (2.0, True):  # would fail in range() or count as 1
        with pytest.raises(ValueError):
            RasterLocalizationParams(null_draws=bad)
    assert RasterLocalizationParams(null_draws=np.int64(3)).null_draws == 3
    with pytest.raises(ValueError):
        RasterLocalizationParams(soft_th=-1)


def test_external_baseline_shape_checked() -> None:
    """An external baseline must have the movie's shape."""
    movie = np.ones((50, 10, 10), np.float32)
    with pytest.raises(ValueError):
        localize_sources(movie, None, baseline=np.ones((50, 10, 9)))


def test_var_factor_shape_checked() -> None:
    """The variance factor must have the movie's shape.

    A transposed one of the same size, or a single frame, is rejected rather
    than reshaped.
    """
    movie = np.ones((50, 10, 12), np.float32)
    for vf in (np.ones((50, 12, 10)), np.ones((10, 12))):
        with pytest.raises(ValueError, match="var_factor"):
            localize_sources(movie, vf)


def test_no_variance_floor_needs_an_external_baseline() -> None:
    """Without the floor, an external baseline is required.

    The moving median's low bias at low counts would blow up dim pixels'
    Z-scores.
    """
    movie = np.ones((50, 10, 10), np.float32)
    p = RasterLocalizationParams(variance_floor=False)
    with pytest.raises(ValueError, match="external baseline"):
        localize_sources(movie, None, p)


def test_moving_mean_keeps_precision_on_long_recordings() -> None:
    """Prefix sums in float64: no drift over a long float32 recording."""
    x = np.full((24000, 2), 1.1, np.float32)
    out = movmean_nan(x, 8)
    np.testing.assert_allclose(out[-50:], np.float32(1.1), rtol=1e-6)


def test_no_floor_with_a_uniform_external_baseline() -> None:
    """A spatially uniform baseline still gives a finite activity image without the floor.

    That is, no pixel is above the 90th percentile of brightness.
    """
    rng = np.random.default_rng(3)
    base = np.full((600, 20, 20), 9.0, np.float32)
    movie = (base + 3 * rng.standard_normal(base.shape)).astype(np.float32)
    p = RasterLocalizationParams(variance_floor=False)
    loc = localize_sources(movie, None, p, base, find_peaks=False)
    assert np.isfinite(loc.act_im[loc.valid]).all()
    assert loc.info["Vk"] > 0


def test_no_valid_pixels_keeps_find_peaks_false() -> None:
    """The early return for a trial without valid pixels honours find_peaks.

    Peaks are None when seeding was not requested.
    """
    movie = np.full((50, 10, 10), np.nan, np.float32)
    with pytest.warns(UserWarning):
        loc = localize_sources(movie, find_peaks=False)
    assert loc.peaks is None
    with pytest.warns(UserWarning):
        assert localize_sources(movie).peaks.shape == (0, 4)


def test_pixels_mostly_missing_leave_the_variance_model() -> None:
    """As MATLAB (varIM(nanFrac > 0.4) = nan).

    Valid pixels missing more than 40% of frames do not change Vb.
    """
    rng = np.random.default_rng(5)
    t = 600
    movie = (20 + 3 * rng.standard_normal((t, 20, 20))).astype(np.float32)
    gone = rng.random(t) < 0.45
    p = RasterLocalizationParams(nan_thresh=0.5)
    vb = []
    for scale in (0.1, 30.0):  # those pixels' noise: tiny, or huge
        m = movie.copy()
        block = 20 + scale * rng.standard_normal((t, 5, 5))
        m[:, :5, :5] = block.astype(np.float32)
        m[gone, :5, :5] = np.nan
        loc = localize_sources(m, None, p, find_peaks=False)
        assert loc.valid[:5, :5].all()
        vb.append(loc.info["Vb"])
    assert vb[0] == vb[1]


def test_localize_sources_uses_network_sd_and_scales_by_var_factor() -> None:
    """Network baseline_sd whitens heteroscedastic noise.

    It modulates by sqrt(vf_t / mean_t(vf)), with or without the floor and
    bootstrap null.
    """
    rng = np.random.default_rng(11)
    n_t, h, w = 600, 20, 24
    base = np.full((n_t, h, w), 30.0, np.float32)
    sd = np.full((n_t, h, w), 2.0, np.float32)
    sd[:, :, w // 2 :] = 10.0  # right half has 5x higher noise SD
    movie = (base + sd * rng.standard_normal(base.shape)).astype(np.float32)
    # Equal-SNR transient on quiet left vs large raw spike on noisy right
    movie[200:204, 10, 5] += 18.0
    movie[300:304, 10, 18] += 25.0

    p_sd = RasterLocalizationParams(surround=False, variance_floor=False)
    p_mod = RasterLocalizationParams(surround=False, variance_floor=False, use_baseline_sd=False)
    loc_sd = localize_sources(movie, None, p_sd, base, sd, find_peaks=False)
    loc_mod = localize_sources(movie, None, p_mod, base, sd, find_peaks=False)
    assert loc_sd.info["sd_source"] == "network"
    assert loc_sd.info["Vb_sd"] == 0.0
    assert loc_mod.info["sd_source"] == "model"
    # Model uses one global Vk, so the noisy right spike dominates; network SD
    # suppresses the noisy right half so the true left transient wins.
    assert loc_mod.act_im[10, 18] > loc_mod.act_im[10, 5]
    assert loc_sd.act_im[10, 5] > loc_sd.act_im[10, 18]

    # Constant spatial var_factor cancels in vf_t / mean_t(vf), whereas a
    # temporal burst of var_factor downweights noisy frames.
    vf_spatial = np.ones_like(movie)
    vf_spatial[:, :10, :] = 3.0
    loc_sp = localize_sources(movie, vf_spatial, p_sd, base, sd, find_peaks=False)
    np.testing.assert_allclose(loc_sp.act_im, loc_sd.act_im, rtol=1e-5)

    # Single-frame sampling spike on an isolated 1-frame artifact: unsmoothed
    # vf_raw suppresses that frame immediately, unlike smoothed vf.
    one_frame = movie.copy()
    one_frame[100, 4:7, 4:7] += 35.0
    loc_spike_plain = localize_sources(one_frame, None, p_sd, base, sd, find_peaks=False)
    vf_burst = np.ones_like(movie)
    vf_burst[100] = 25.0  # single-frame sampling spike (unsmoothed vf_raw)
    loc_burst = localize_sources(one_frame, vf_burst, p_sd, base, sd, find_peaks=False)
    assert loc_burst.act_im[5, 5] < 0.25 * loc_spike_plain.act_im[5, 5]

    # Bootstrap null uses spatially varying net_var (no 25x null distortion),
    # including zero-baseline regions with positive network uncertainty.
    base_z = base.copy()
    base_z[:, :4, :6] = 0.0
    movie_z = (base_z + sd * rng.standard_normal(base.shape)).astype(np.float32)
    movie_z[200:204, 10, 5] += 18.0
    movie_z[300:304, 10, 18] += 25.0
    p_boot_nf = RasterLocalizationParams(
        surround=False,
        variance_floor=False,
        null="bootstrap",
        null_draws=2,
        null_seed=0,
    )
    loc_boot_nf = localize_sources(movie_z, None, p_boot_nf, base_z, sd, find_peaks=False)
    assert loc_boot_nf.act_im[10, 5] > loc_boot_nf.act_im[10, 18]
    assert np.isfinite(loc_boot_nf.act_im[loc_boot_nf.valid]).all()

    # Floor enabled + bootstrap null compatibility
    p_boot = RasterLocalizationParams(
        surround=False,
        variance_floor=True,
        null="bootstrap",
        null_draws=1,
        null_seed=0,
    )
    loc_boot = localize_sources(movie, None, p_boot, base, sd, find_peaks=False)
    assert loc_boot.info["Vb_sd"] > 0
    assert np.isfinite(loc_boot.act_im[loc_boot.valid]).all()

    with pytest.raises(ValueError, match="external baseline"):
        localize_sources(movie, None, p_sd, None, sd)
    with pytest.raises(ValueError, match="baseline_sd is"):
        localize_sources(movie, None, p_sd, base, sd[:10])


def test_zero_baseline_additive_null_calibration() -> None:
    """Zero-baseline regions with positive network SD draw additive Gaussian noise.

    The noise is drawn in null_movie and calibrates to median ~0, 99.5% tail
    ~2.576.
    """
    from giant_python.extraction.raster.null import (
        null_movie,
        spatial_kernel,
        temporal_kernel,
    )

    # 1. Exact null_movie check on Copilot's scenario: SD=2, gain=4/30, b=0
    n_t, h, w = 600, 6, 8
    n_px = h * w
    noise = {
        "gain": 4.0 / 30.0,
        "kt": temporal_kernel(0.0, 0.0),
        "kr": spatial_kernel(0.0),
        "kc": spatial_kernel(0.0),
        "W2": 1.0,
        "q": 1.0,
    }
    z0 = null_movie(
        np.zeros((n_t, n_px), np.float32),
        np.ones((n_t, n_px), np.float32),
        np.full((n_t, n_px), 2.0, np.float32),
        np.zeros((n_t, h, w), bool),
        np.arange(n_px),
        noise,
        seed=5,
        noise_var=np.full((n_t, n_px), 4.0, np.float32),
    )
    assert np.count_nonzero(z0) > 0.99 * z0.size
    np.testing.assert_allclose(float(z0.mean()), 0.0, atol=0.05)
    np.testing.assert_allclose(float(z0.var()), 1.0, rtol=0.06)

    # 2. Calibration inside a zero-baseline region next to dim shot noise
    n_t2, rows, cols, gain = 1500, 44, 72, 8.0
    corr_noise = {
        "gain": gain,
        "kt": temporal_kernel(0.6, 0.25),
        "kr": spatial_kernel(0.23),
        "kc": spatial_kernel(0.37),
        "q": 1.0,
    }
    corr_noise["W2"] = float(
        (corr_noise["kt"] ** 2).sum()
        * (corr_noise["kr"] ** 2).sum()
        * (corr_noise["kc"] ** 2).sum()
    )
    base = np.full((n_t2, rows, cols), 0.2 * gain, dtype=np.float32)
    base[:, :, :30] = 0.0  # nonpositive-baseline region
    sd = np.where(base > 0, np.sqrt(gain * base), np.float32(2.0)).astype(np.float32)
    flat_b = base.reshape(n_t2, -1)
    ones = np.ones_like(flat_b)
    movie = base + null_movie(
        flat_b,
        ones,
        ones,
        np.zeros((n_t2, rows, cols), bool),
        np.arange(rows * cols),
        corr_noise,
        seed=7,
        noise_var=(sd.reshape(n_t2, -1) ** 2),
    )
    p = RasterLocalizationParams(
        surround=False,
        variance_floor=False,
        null="bootstrap",
        null_draws=2,
        null_seed=19,
    )
    loc = localize_sources(movie, None, p, base, sd, find_peaks=False)
    dark_cal = loc.act_im[3:-3, 3:27].ravel()
    dark_med = float(np.median(dark_cal))
    dark_tail = float(np.quantile(dark_cal, 0.995)) - dark_med
    assert abs(dark_med) < 0.35
    assert 0.7 * 2.576 < dark_tail < 1.3 * 2.576

    # 3. Equal-baseline regions with distinct SDs under variance_floor=True
    base_f = np.full((n_t2, rows, cols), 30.0, dtype=np.float32)
    sd_f = np.full((n_t2, rows, cols), 2.0, dtype=np.float32)  # var = 4
    sd_f[:, :, 36:] = 4.0  # var = 16 at the same baseline = 30
    noise_f = dict(corr_noise, gain=100.0 / 30.0)
    flat_f = base_f.reshape(n_t2, -1)
    movie_f = base_f + null_movie(
        flat_f,
        ones,
        ones,
        np.zeros((n_t2, rows, cols), bool),
        np.arange(rows * cols),
        noise_f,
        seed=13,
        noise_var=(sd_f.reshape(n_t2, -1) ** 2),
    )
    p_floor = RasterLocalizationParams(
        surround=False,
        variance_floor=True,
        null="bootstrap",
        null_draws=2,
        null_seed=23,
    )
    loc_f = localize_sources(movie_f, None, p_floor, base_f, sd_f, find_peaks=False)
    for sl in (slice(3, 33), slice(39, cols - 3)):
        reg = loc_f.act_im[3:-3, sl].ravel()
        med_r = float(np.median(reg))
        tail_r = float(np.quantile(reg, 0.995)) - med_r
        assert abs(med_r) < 0.35
        assert 0.7 * 2.576 < tail_r < 1.3 * 2.576

    # 4. Imbalanced attenuation plateaus (9:1) under score='soft_threshold'
    from giant_python.extraction.raster.null import _alpha_bands

    al_imb = np.concatenate([np.full(9000, 0.4), np.full(1000, 0.7)])
    b_imb, n_imb = _alpha_bands(al_imb, draws=1)
    assert n_imb == 2 and (b_imb[:9000] == 0).all() and (b_imb[9000:] == 1).all()
    p_soft = RasterLocalizationParams(
        surround=False,
        variance_floor=True,
        score="soft_threshold",
        soft_th=1.2,
        null="bootstrap",
        null_draws=2,
        null_seed=29,
    )
    rows_s, cols_s = 104, 108  # ~90% low-SD plateau, ~10% high-SD plateau
    base_s = np.full((600, rows_s, cols_s), 30.0, dtype=np.float32)
    sd_s = np.full((600, rows_s, cols_s), 2.0, dtype=np.float32)
    sd_s[:, :, 92:] = 4.5  # ~15% columns -> ~12% interior pixels (> 500 null vals)
    ones_s = np.ones((600, rows_s * cols_s), dtype=np.float32)
    movie_s = base_s + null_movie(
        base_s.reshape(600, -1),
        ones_s,
        ones_s,
        np.zeros((600, rows_s, cols_s), bool),
        np.arange(rows_s * cols_s),
        noise_f,
        seed=31,
        noise_var=(sd_s.reshape(600, -1) ** 2),
    )
    loc_s = localize_sources(movie_s, None, p_soft, base_s, sd_s, find_peaks=False)
    for sl in (slice(3, 88), slice(95, cols_s - 3)):
        reg = loc_s.act_im[3:-3, sl].ravel()
        med_r = float(np.median(reg))
        tail_r = float(np.quantile(reg, 0.995)) - med_r
        assert abs(med_r) < 0.4
        assert 0.65 * 2.576 < tail_r < 1.35 * 2.576


def _sparse_scene(
    seed: int, rows: int = 150, cols: int = 170, n: int = 120
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a Z-scored movie on a few thin ROIs far apart.

    One of them is at the frame's border, with samples and whole frames
    missing.

    Returns
    -------
    dense : np.ndarray
        The movie, (frames, rows, cols), NaN where missing.
    nans : np.ndarray
        Boolean mask of the missing samples, same shape.
    valid : np.ndarray
        Boolean mask of the ROI pixels, (rows, cols).
    """
    rng = np.random.default_rng(seed)
    valid = np.zeros((rows, cols), bool)
    valid[0:6, 0:40] = True  # at the border
    valid[70:76, 30:60] = True
    valid[72:110, 54:60] = True  # touching the one above
    valid[130:138, 120:170] = True
    valid[20:26, 140:150] = True
    dense = rng.standard_normal((n, rows, cols)).astype(np.float32)
    dense[:, ~valid] = np.nan
    dense[rng.random(dense.shape) < 0.02] = np.nan
    dense[[7, 50]] = np.nan
    return dense, np.isnan(dense), valid


@pytest.mark.parametrize("surround", [True, False])
def test_tiled_score_equals_the_whole_frame_score(surround: bool) -> None:
    """The score on rectangles around the valid pixels is the score on the whole frame.

    It is so bit for bit, whatever the tiling.
    """
    from giant_python.extraction.raster import localization as loc

    p = RasterLocalizationParams(surround=surround)
    dense, nans, valid = _sparse_scene(1)
    ref, _ = activity_score(dense.copy(), nans, p)
    y = dense[:, valid]  # a copy, row-major
    tiles = loc.score_tiles(valid, loc.filter_reach(p))
    assert len(tiles) > 1
    covered = np.zeros(valid.shape, int)
    for r0, r1, c0, c1 in tiles:
        covered[r0:r1, c0:c1] += 1
    assert (covered[valid] == 1).all() and covered.max() == 1
    got = loc.activity_score_tiled(y.copy(), np.isnan(y), valid, p)
    np.testing.assert_array_equal(got, ref)
    # another tiling (every block of 16 px on its own): the same values
    real = loc.score_tiles
    try:
        loc.score_tiles = lambda v, m: [
            (r, min(r + 16, v.shape[0]), c, min(c + 16, v.shape[1]))
            for r in range(0, v.shape[0], 16)
            for c in range(0, v.shape[1], 16)
            if v[r : r + 16, c : c + 16].any()
        ]
        got = loc.activity_score_tiled(y.copy(), np.isnan(y), valid, p)
    finally:
        loc.score_tiles = real
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("size", [3, 5])
def test_nanmedfilt2_is_the_median_of_every_window(size: int) -> None:
    """Sorting only the windows that hold a value gives the NaN-median of every window.

    It does so bit for bit (the form it replaces): on mostly-NaN
    images with imaged islands, values at the border, infinite values
    (also +inf next to -inf, whose median is NaN), NaN of other bit
    patterns, an image without values and one without NaN, and images
    smaller than the window. Neither form warns.
    """
    import struct
    import warnings

    from numpy.lib.stride_tricks import sliding_window_view

    from giant_python.extraction.raster.localization import nanmedfilt2

    def every_window(a: np.ndarray) -> np.ndarray:
        """Return the NaN-median of each pixel's window, all of them.

        Returns
        -------
        np.ndarray
            The medians, the shape of a.
        """
        m = (size - 1) // 2
        padded = np.pad(np.asarray(a, np.float64), m, constant_values=np.nan)
        win = sliding_window_view(padded, (size, size)).reshape(a.shape + (size * size,))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(win, axis=-1)

    rng = np.random.default_rng(7)
    islands = np.full((61, 83), np.nan)
    islands[5:20, 10:40] = rng.normal(size=(15, 30))
    islands[0:3, 70:83] = rng.normal(size=(3, 13))  # at the border
    islands[40, 41] = 2.0  # a lone pixel
    islands[50:58, 3:9] = rng.normal(size=(8, 6))
    islands[52, 5] = np.nan  # a hole
    with_inf = islands.copy()
    with_inf[8, 15], with_inf[53, 4] = np.inf, -np.inf
    other_nan = islands.copy()  # NaN as 0/0 gives it, and one with a payload
    other_nan[30, 60] = struct.unpack("d", struct.pack("Q", 0xFFF8 << 48))[0]
    other_nan[6, 12] = struct.unpack("d", struct.pack("Q", (0x7FF8 << 48) + 1))[0]
    other_nan[45:48, 70:75] = other_nan[30, 60]
    cases = [
        islands,
        with_inf,
        other_nan,
        np.array([[np.inf, -np.inf]]),
        np.array([[np.inf, -np.inf, 1.0], [np.nan, -np.inf, np.inf]]),
        np.full((9, 11), np.nan),
        rng.normal(size=(12, 7)),
        rng.normal(size=(2, 2)),
        np.array([[np.nan, 1.0]]),
        islands.astype(np.float32),
    ]
    for a in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the new form warns of nothing
            got = nanmedfilt2(a, size)
        want = every_window(a)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize(
    "size",
    [0, 2, 4, -3, 5.0, True, np.True_, "5", None, np.timedelta64(5, "D")],
)
def test_nanmedfilt2_wants_an_odd_window(size: object) -> None:
    """A window that has no centre pixel is refused whatever the image holds.

    The form it replaces raised ValueError for even sizes too.
    """
    from giant_python.extraction.raster.localization import nanmedfilt2

    for a in (np.full((3, 3), np.nan), np.eye(3)):
        with pytest.raises(ValueError, match="odd"):
            nanmedfilt2(a, size)


def test_nanmedfilt2_checks_its_arguments_before_the_image() -> None:
    """A window side given as a numpy integer of any width is used as a Python int.

    The same holds for a 0-d integer array (13 * 13 does not fit an int8),
    and an array that is not an image is refused whether or not it holds
    a value.
    """
    from giant_python.extraction.raster.localization import nanmedfilt2

    a = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(nanmedfilt2(a, np.int8(13)), 2.5)
    for size in (np.int8(13), np.uint8(13), np.array(13), np.int64(13)):
        assert nanmedfilt2(a, size).tobytes() == nanmedfilt2(a, 13).tobytes()
    for bad in (np.full((2, 3, 3), np.nan), np.ones((2, 3, 3)), np.ones(5)):
        with pytest.raises(ValueError, match="2-D"):
            nanmedfilt2(bad)
