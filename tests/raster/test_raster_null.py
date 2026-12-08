"""Tests of the bootstrap null of the raster SiLo activity image."""

from collections.abc import Callable

import numpy as np
import pytest

from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
    localize_sources,
)
from giant_python.extraction.raster.null import (
    _brightness_bins,
    _calibration_maps,
    noise_model,
    null_movie,
    spatial_kernel,
    temporal_kernel,
)


def _gradient_movie(
    rng: np.random.Generator,
    t: int = 1500,
    rows: int = 40,
    cols: int = 90,
    gain: float = 8.0,
    margin: int = 0,
    photons: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    """Build pure photon noise with brightness 0.03-30 photons across the columns.

    The brightness is that, or the given photons per column. The noise is
    filtered as image formation does (correlations in time and space); with a
    margin of unimaged (NaN) pixels around it, as SLAP2 frames have.

    Returns
    -------
    movie : np.ndarray
        The movie (float32), (t, rows, cols) plus the margin.
    base : np.ndarray
        The baseline the movie was drawn with, shaped like movie.
    noise : dict
        The noise model it was drawn with.
    photons : np.ndarray
        The photons per column.
    """
    if photons is None:
        photons = np.exp(np.linspace(np.log(0.03), np.log(30), cols))
    b = np.broadcast_to(photons[None, :] * gain, (rows, cols))
    base = np.broadcast_to(b[None], (t, rows, cols)).astype(np.float32)
    noise = {
        "gain": gain,
        "kt": temporal_kernel(0.6, 0.25),
        "kr": spatial_kernel(0.23),
        "kc": spatial_kernel(0.37),
        "q": 1.0,
    }
    noise["W2"] = float(
        (noise["kt"] ** 2).sum() * (noise["kr"] ** 2).sum() * (noise["kc"] ** 2).sum()
    )
    vidx = np.arange(rows * cols)
    nans = np.zeros((t, rows, cols), bool)
    flat = base.reshape(t, -1)
    ones = np.ones_like(flat)
    z = null_movie(flat, ones, ones, nans, vidx, noise, seed=3)
    movie = base + z  # std = 1: z is the noise in counts
    if margin:
        pad = ((0, 0), (margin, margin), (margin, margin))
        movie = np.pad(movie, pad, constant_values=np.nan)
        base = np.pad(base, pad, constant_values=np.nan)
    return movie.astype(np.float32), base, noise, photons


def test_kernels_give_the_correlations() -> None:
    """The fitted kernels' autocorrelations are the requested ones."""
    k = temporal_kernel(0.6, 0.25)
    ac = np.correlate(k, k, "full")[k.size - 1 :] / (k**2).sum()
    assert abs(ac[1] - 0.6) < 0.01 and abs(ac[2] - 0.25) < 0.01
    s = spatial_kernel(0.36)
    assert abs((s[0] * s[1] + s[1] * s[2]) / (s**2).sum() - 0.36) < 1e-9
    assert np.isclose(k.sum(), 1) and np.isclose(s.sum(), 1)


def test_noise_model_recovers_gain_and_correlations() -> None:
    """A null movie's measured model is the model it was drawn with."""
    rng = np.random.default_rng(0)
    movie, base, noise, _ = _gradient_movie(rng)
    t = movie.shape[0]
    resid = (movie - base).reshape(t, -1)
    m = noise_model(
        resid,
        base.reshape(t, -1),
        np.ones_like(resid),
        np.arange(resid.shape[1]),
        movie.shape[1:],
    )
    assert abs(m["gain"] / noise["gain"] - 1) < 0.05
    np.testing.assert_allclose(m["rho"], [0.6, 0.25, 0.23, 0.37], atol=0.03)
    assert 1.0 <= m["q"] < 1.3


def test_null_mean_is_the_baseline_and_skew_is_poisson() -> None:
    """Null noise has the baseline's mean, gain x b variance, Poisson skew."""
    rng = np.random.default_rng(1)
    movie, base, noise, photons = _gradient_movie(rng, t=3000, cols=6)
    r = movie - base
    sd_frame = np.sqrt(noise["gain"] * base[0, 0])
    assert np.all(np.abs(r.mean((0, 1))) < 0.1 * sd_frame)
    var = r.var((0, 1))
    np.testing.assert_allclose(var / (noise["gain"] * base[0, 0]), 1, rtol=0.1)
    skew = (r**3).mean((0, 1)) / var**1.5
    w2 = noise["W2"]
    w3 = (noise["kt"] ** 3).sum() * (noise["kr"] ** 3).sum() * (noise["kc"] ** 3).sum()
    want = w3 / w2**1.5 / np.sqrt(photons * w2)
    np.testing.assert_allclose(skew[:3], want[:3], rtol=0.25)


def _tail(x: np.ndarray) -> tuple[float, float]:
    """Return the median and (99.5th percentile - median) of an image's pixels.

    Returns
    -------
    m : float
        The median.
    tail : float
        The 99.5th percentile minus the median.
    """
    x = x[np.isfinite(x)]
    m = np.median(x)
    return m, np.quantile(x, 0.995) - m


def test_bootstrap_calibrates_dim_and_bright_pixels() -> None:
    """On a trial of pure photon noise, the calibrated image is the same at every brightness.

    It has the same centre and upper tail at every brightness; uncalibrated,
    dim pixels' tail is heavier.
    """
    rng = np.random.default_rng(2)
    movie, base, _, photons = _gradient_movie(rng, rows=80, margin=6)
    p_raw = RasterLocalizationParams(variance_floor=False)
    p_cal = RasterLocalizationParams(
        variance_floor=False, null="bootstrap", null_seed=11, null_draws=2
    )
    raw = localize_sources(movie, None, p_raw, base, find_peaks=False)
    cal = localize_sources(movie, None, p_cal, base, find_peaks=False)
    inner = (slice(6 + 2, -6 - 2), slice(6 + 2, -6 - 2))
    a_raw, a_cal = raw.act_im[inner], cal.act_im[inner]
    cols = photons[2:-2]
    dim, bright = cols < 0.3, cols > 3
    assert _tail(a_raw[:, dim])[1] > 1.3 * _tail(a_raw[:, bright])[1]
    for sel in (dim, bright):
        m, t = _tail(a_cal[:, sel])
        assert abs(m) < 0.3
        assert 0.7 * 2.576 < t < 1.3 * 2.576
    info = cal.info["null"]
    assert info["s0"][0] > 1.3 * info["s0"][-1]


def _ar1(rng: np.random.Generator, t: int, n: int, rho: float = 0.6) -> np.ndarray:
    """Return independent AR(1) series (one per column) with lag-1 correlation.

    Returns
    -------
    np.ndarray
        The series, (t, n).
    """
    e = rng.standard_normal((t, n))
    r = np.empty((t, n))
    r[0] = e[0]
    for k in range(1, t):
        r[k] = rho * r[k - 1] + np.sqrt(1 - rho**2) * e[k]
    return r


@pytest.mark.parametrize(
    "kept",
    [
        lambda t: (t // 3) % 2 == 0,  # blocks of 3 kept, 3 discarded
        lambda t: t % 3 != 2,  # 0, 1, 3, 4, 6, 7...: lag 2 spans a gap
    ],
)
def test_lag_correlations_use_recorded_frame_indices(
    kept: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Lags are counted in recorded frames.

    Pairs are matched by their original indices, also across a discarded
    frame between them, and never across a gap that changes the lag.
    """
    rng = np.random.default_rng(4)
    t, n = 3000, 400
    r = _ar1(rng, t, n)
    base = np.full((t, n), 4.0)
    frames = np.flatnonzero(kept(np.arange(t)))
    m = noise_model(r, base, np.ones_like(r), np.arange(n), (20, 20), frames)
    np.testing.assert_allclose(m["rho"][:2], [0.6, 0.36], atol=0.03)


def test_null_variance_around_discarded_frames() -> None:
    """Discarded frames (NaN baseline, as an external baseline gives) keep their latent noise.

    The frames next to them get the full variance.
    """
    t, rows, cols, gain = 4000, 20, 20, 8.0
    noise = {
        "gain": gain,
        "kt": temporal_kernel(0.6, 0.25),
        "kr": spatial_kernel(0.23),
        "kc": spatial_kernel(0.37),
        "q": 1.0,
    }
    noise["W2"] = float(
        (noise["kt"] ** 2).sum() * (noise["kr"] ** 2).sum() * (noise["kc"] ** 2).sum()
    )
    disc = np.arange(t) % 8 == 0
    base = np.full((t, rows * cols), 2.0 * gain, np.float32)
    base[disc] = np.nan
    ones = np.ones_like(base)
    nans = np.zeros((t, rows, cols), bool)
    nans[disc] = True
    z = null_movie(base, ones, ones, nans, np.arange(rows * cols), noise, seed=7)
    assert np.isnan(z[disc]).all()
    inner = z[:, 2:-2, 2:-2]
    phase = np.arange(t) % 8
    var_next = inner[(phase == 1) | (phase == 7)].var()
    var_far = inner[(phase >= 3) & (phase <= 5)].var()
    assert abs(var_next / var_far - 1) < 0.03
    assert abs(var_far / (gain * 2.0 * gain) - 1) < 0.05  # gain x b


def test_null_variance_next_to_bright_structures() -> None:
    """Where brightness changes across the spatial kernel, every pixel keeps the variance.

    The variance is gain x b, and the measured model is still the drawn one.
    """
    t, rows, cols, gain = 3000, 30, 30, 8.0
    photons = np.where((np.arange(cols) // 3) % 2 == 0, 30.0, 0.3)
    b = np.broadcast_to(photons[None, :] * gain, (rows, cols))
    base = np.broadcast_to(b[None], (t, rows, cols)).astype(np.float32)
    noise = {
        "gain": gain,
        "kt": temporal_kernel(0.6, 0.25),
        "kr": spatial_kernel(0.23),
        "kc": spatial_kernel(0.37),
        "q": 1.0,
    }
    noise["W2"] = float(
        (noise["kt"] ** 2).sum() * (noise["kr"] ** 2).sum() * (noise["kc"] ** 2).sum()
    )
    flat = base.reshape(t, -1)
    ones = np.ones_like(flat)
    vidx = np.arange(rows * cols)
    z = null_movie(flat, ones, ones, np.zeros(base.shape, bool), vidx, noise, seed=5)
    inner = (slice(None), slice(2, -2), slice(2, -2))
    var = z[inner].var(0)
    np.testing.assert_allclose((var / (gain * b[2:-2, 2:-2])).mean(0), 1, rtol=0.1)
    m = noise_model(z.reshape(t, -1), flat, ones, vidx, (rows, cols), np.arange(1000))
    np.testing.assert_allclose(m["rho"][:3], [0.6, 0.25, 0.23], atol=0.03)


def test_bootstrap_on_a_uniform_baseline() -> None:
    """A trial of one brightness is calibrated with a single bin."""
    rng = np.random.default_rng(6)
    t, rows, cols = 1200, 30, 30
    base = np.full((t, rows, cols), 16.0, np.float32)
    movie = (base + 4 * rng.standard_normal(base.shape)).astype(np.float32)
    p = RasterLocalizationParams(variance_floor=False, null="bootstrap")
    loc = localize_sources(movie, None, p, base, find_peaks=False)
    assert np.isfinite(loc.act_im[loc.valid]).all()
    assert loc.info["null"]["m0"].size == 1


def test_temporal_kernel_stays_finite_for_negative_lag2() -> None:
    """A negative lag-2 correlation gives a finite kernel.

    The best unconstrained taps sum to 0 ([-0.4, -0.1, 0, 1, 0, -0.1, -0.4]).
    """
    k = temporal_kernel(0.08 / 1.34, -0.2 / 1.34)
    assert np.isfinite(k).all() and np.isclose(k.sum(), 1)
    assert np.abs(k).max() < 2.0
    ac = np.correlate(k, k, "full")[k.size - 1 :] / (k**2).sum()
    np.testing.assert_allclose(ac[1:3], [0.08 / 1.34, -0.2 / 1.34], atol=0.02)
    for t1, t2 in ((0.7, 0.37), (0.6, 0.25), (0.3, 0.05)):
        k = temporal_kernel(t1, t2)  # measured SLAP2 values: unchanged fits
        ac = np.correlate(k, k, "full")[k.size - 1 :] / (k**2).sum()
        assert abs(ac[1] - t1) < 0.02 and abs(ac[2] - t2) < 0.02


def test_null_variance_follows_a_fast_changing_baseline() -> None:
    """Where the baseline changes within the temporal kernel, each frame keeps the variance.

    The baseline here changes every 2 frames, 30 or 0.3 photons; the variance
    is gain x b.
    """
    t, rows, cols, gain = 4000, 12, 12, 8.0
    noise = {
        "gain": gain,
        "kt": temporal_kernel(0.6, 0.25),
        "kr": spatial_kernel(0.23),
        "kc": spatial_kernel(0.37),
        "q": 1.0,
    }
    noise["W2"] = float(
        (noise["kt"] ** 2).sum() * (noise["kr"] ** 2).sum() * (noise["kc"] ** 2).sum()
    )
    bright = (np.arange(t) // 2) % 2 == 0
    b_t = np.where(bright, 30.0, 0.3) * gain
    base = np.repeat(b_t[:, None], rows * cols, 1).astype(np.float32)
    ones = np.ones_like(base)
    z = null_movie(
        base,
        ones,
        ones,
        np.zeros((t, rows, cols), bool),
        np.arange(rows * cols),
        noise,
        seed=8,
    )
    inner = z[:, 2:-2, 2:-2]
    for sel in (bright, ~bright):
        ratio = inner[sel].var() / (gain * b_t[sel][0])
        assert abs(ratio - 1) < 0.1


def test_calibration_of_zero_brightness_is_the_dimmest_bin() -> None:
    """Pixels with zero or negative baseline take the dimmest bin's centre and scale.

    Not the middle bin's; NaN brightness takes the middle.
    """
    centre = np.log([0.1, 1.0, 10.0])
    m0, s0 = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    photons = np.array([0.0, -1.0, np.nan, 0.01, 1.0, 100.0])
    m, s = _calibration_maps(photons, centre, m0, s0)
    np.testing.assert_array_equal(m, [1, 1, 2, 1, 2, 3])
    np.testing.assert_array_equal(s, [10, 10, 20, 10, 20, 30])


def test_null_has_no_noise_at_zero_baselines() -> None:
    """A zero-baseline pixel next to bright ones gets no null noise.

    Its variance gain x b is 0, not its neighbours' mixed in.
    """
    t, rows, cols, gain = 2000, 16, 16, 8.0
    noise = {
        "gain": gain,
        "kt": temporal_kernel(0.6, 0.25),
        "kr": spatial_kernel(0.23),
        "kc": spatial_kernel(0.37),
        "q": 1.0,
    }
    noise["W2"] = float(
        (noise["kt"] ** 2).sum() * (noise["kr"] ** 2).sum() * (noise["kc"] ** 2).sum()
    )
    photons = np.where((np.arange(cols) // 2) % 2 == 0, 20.0, 0.0)
    b = np.broadcast_to(photons[None, :] * gain, (rows, cols))
    base = np.broadcast_to(b[None], (t, rows, cols)).reshape(t, -1)
    base = base.astype(np.float32)
    ones = np.ones_like(base)
    z = null_movie(
        base,
        ones,
        ones,
        np.zeros((t, rows, cols), bool),
        np.arange(rows * cols),
        noise,
        seed=9,
    )
    var = z.var(0)
    assert np.all(var[:, photons == 0] == 0)
    bright = var[2:-2][:, photons > 0][:, 1:-1] / (gain * 20.0 * gain)
    np.testing.assert_allclose(bright.mean(), 1, rtol=0.1)


def test_bootstrap_uses_the_per_frame_variance_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The data's variance follows the per-frame variance factor.

    So the noise model and the null movies get it unsmoothed (the Z-score
    keeps MATLAB's smoothed one).
    """
    import giant_python.extraction.raster.null as null_mod

    rng = np.random.default_rng(10)
    t, rows, cols = 800, 24, 24
    vf = np.where(np.arange(t) % 2 == 0, 1.0, 3.0)[:, None, None]
    vf = np.broadcast_to(vf, (t, rows, cols)).astype(np.float32)
    base = np.full((t, rows, cols), 40.0, np.float32)
    movie = base + np.sqrt(4 * base * vf) * rng.standard_normal(base.shape)
    seen = {}
    real_model, real_movie = null_mod.noise_model, null_mod.null_movie_valid

    def spy_model(
        resid: np.ndarray,
        baseline: np.ndarray,
        var_factor: np.ndarray,
        *a: object,
        **k: object,
    ) -> dict:
        """Record the variance factor given to the noise model.

        Returns
        -------
        dict
            The real noise model's result.
        """
        seen["model"] = np.array(var_factor)
        return real_model(resid, baseline, var_factor, *a, **k)

    def spy_movie(
        baseline: np.ndarray, var_factor: np.ndarray, *a: object, **k: object
    ) -> np.ndarray:
        """Record the variance factor given to the null movie.

        Returns
        -------
        np.ndarray
            The real null movie.
        """
        seen["movie"] = np.array(var_factor)
        return real_movie(baseline, var_factor, *a, **k)

    monkeypatch.setattr(null_mod, "noise_model", spy_model)
    # the squared-maxima score makes its null movies at the valid pixels
    monkeypatch.setattr(null_mod, "null_movie_valid", spy_movie)
    p = RasterLocalizationParams(null="bootstrap")
    localize_sources(movie.astype(np.float32), vf, p, base, find_peaks=False)
    for key in ("model", "movie"):
        got = seen[key]
        assert set(np.unique(got[np.isfinite(got)])) == {1.0, 3.0}


def test_bins_hold_enough_null_values() -> None:
    """A small field of view gets fewer brightness bins.

    So no bin's 99.5th percentile rests on a few dozen values.
    """
    rng = np.random.default_rng(11)
    movie, base, _, _ = _gradient_movie(rng, t=1200, rows=12, cols=30)
    p = RasterLocalizationParams(variance_floor=False, null="bootstrap", null_draws=1)
    loc = localize_sources(movie, None, p, base, find_peaks=False)
    n_ok = 8 * 26  # pixels away from the edges, at most
    assert loc.info["null"]["m0"].size <= max(1, n_ok // 500)


def test_bins_keep_the_minimum_with_tied_brightness() -> None:
    """Ties collapse equal-count edges.

    A few pixels below a tied block would form a bin of their own. Bins merge
    until each holds 500 null values, and tied pixels are never split.
    """
    rng = np.random.default_rng(12)
    lp = np.concatenate([
        np.full(3, -3.0),  # a few darker pixels
        np.zeros(2000),  # half the pixels at one brightness
        rng.uniform(0.1, 3.0, 2000),
    ])
    bins, counts = _brightness_bins(lp, draws=1)
    assert counts.size > 1 and counts.min() >= 500
    np.testing.assert_array_equal(counts, np.bincount(bins))
    for k in range(counts.size - 1):  # contiguous in brightness, no split
        assert lp[bins == k].max() < lp[bins == k + 1].min()
    assert bins[0] == bins[3]  # the darker pixels joined the tied block
    _bins2, counts2 = _brightness_bins(lp, draws=2)  # counts are values
    assert counts2.min() >= 500 and counts2.size >= counts.size


def test_tied_brightness_end_to_end() -> None:
    """Half the columns at one brightness and two darker ones.

    Every bin of the calibration has at least 500 null values, so the dimmest
    bin's 99.5th percentile is not set by a single maximum.
    """
    rng = np.random.default_rng(13)
    cols = 60
    photons = np.r_[[0.05, 0.05], np.full(30, 0.5), np.linspace(1, 30, cols - 32)]
    movie, base, _, _ = _gradient_movie(rng, t=1200, rows=40, cols=cols, photons=photons)
    p = RasterLocalizationParams(variance_floor=False, null="bootstrap", null_draws=1)
    info = localize_sources(movie, None, p, base, find_peaks=False).info
    counts = info["null"]["counts"]
    assert counts.size >= 2 and counts.min() >= 500
    assert counts[0] * (1 - 0.995) >= 2.5  # several values above the q99.5


@pytest.mark.parametrize("t", [1, 5])
def test_trial_too_short_for_the_null_is_left_out(t: int) -> None:
    """A trial of a few frames is left out of localization with a warning.

    No pixel has enough frames for the noise model, so it is treated as a
    trial without valid pixels, instead of failing SILo.
    """
    rng = np.random.default_rng(9)
    base = np.full((t, 30, 30), 16.0, np.float32)
    movie = (base + 4 * rng.standard_normal(base.shape)).astype(np.float32)
    p = RasterLocalizationParams(null="bootstrap")
    with pytest.warns(UserWarning, match="left out of localization"):
        loc = localize_sources(movie, None, p, base, find_peaks=True)
    assert not loc.valid.any()
    assert np.isnan(loc.act_im).all() and np.isnan(loc.summary).all()
    assert loc.peaks.shape == (0, 4)


def test_noise_model_raises_null_unavailable() -> None:
    """The noise model's refusal is a NullUnavailable (a ValueError)."""
    from giant_python.extraction.raster.null import NullUnavailable

    rng = np.random.default_rng(1)
    r = rng.standard_normal((3, 400)).astype(np.float32)
    b = np.full_like(r, 10.0)
    with pytest.raises(NullUnavailable, match="too few imaged pixels"):
        noise_model(r, b, np.ones_like(r), np.arange(400), (20, 20))
    assert issubclass(NullUnavailable, ValueError)


def test_trial_without_calibration_pixels_is_left_out() -> None:
    """A trial whose noise model can be measured is left out of localization.

    Its null calibration has no eligible pixel (a 2-pixel-wide imaged stripe:
    no pixel has a full 3 x 3 neighbourhood), so it is treated as a trial
    without valid pixels.
    """
    from giant_python.extraction.raster.null import noise_model

    rng = np.random.default_rng(4)
    t, rows, cols = 400, 20, 60
    base = np.full((t, rows, cols), np.nan, np.float32)
    base[:, 9:11, 5:55] = np.linspace(4.0, 40.0, 50)[None, None, :]
    movie = (base + 2 * rng.standard_normal(base.shape)).astype(np.float32)
    vidx = np.flatnonzero(np.isfinite(base[0]).ravel())
    flat_m = movie.reshape(t, -1)[:, vidx]
    flat_b = base.reshape(t, -1)[:, vidx]
    noise_model(flat_m - flat_b, flat_b, np.ones_like(flat_b), vidx, (rows, cols))
    p = RasterLocalizationParams(null="bootstrap")
    with pytest.warns(UserWarning, match="null calibration"):
        loc = localize_sources(movie, None, p, base, find_peaks=True)
    assert not loc.valid.any()
    assert np.isnan(loc.act_im).all() and np.isnan(loc.summary).all()
    assert loc.peaks.shape == (0, 4)


@pytest.mark.parametrize("with_sd", [False, True])
def test_null_at_the_valid_pixels_equals_the_whole_frame_null(with_sd: bool) -> None:
    """The null movie, its score and the calibrated activity image are the same.

    Those made at the valid pixels are those made on whole frames, bit for bit: with the
    model's noise SD and with the network's (shot and additive noise, and
    the extra cropped draws for pixels of nonpositive baseline).
    """
    from giant_python.extraction.raster import localization as loc
    from giant_python.extraction.raster import null as null_mod

    rng = np.random.default_rng(4)
    n, rows, cols = 700, 90, 110
    valid = np.zeros((rows, cols), bool)
    valid[0:7, 0:50] = True  # at the frame's border
    valid[40:47, 20:60] = True
    valid[44:80, 54:61] = True
    valid[70:90, 95:110] = True
    base = rng.uniform(0.2, 5, (rows, cols))
    base[40:47, 40:44] = 30  # rates change across the noise kernels
    movie = rng.poisson(base, (n, rows, cols)).astype(np.float32)
    movie[:, ~valid] = np.nan
    movie[rng.random(movie.shape) < 0.02] = np.nan
    movie[[5, 300, 301]] = np.nan
    vf = rng.uniform(0.6, 2.5, movie.shape).astype(np.float32)
    bl = np.broadcast_to(base.astype(np.float32), movie.shape).copy()
    sd = None
    if with_sd:
        bl[:, 72:80, 100:108] = 0.0  # no baseline there, but noise
        sd = np.sqrt(np.maximum(bl, 0.3) * 1.5).astype(np.float32)
    p = RasterLocalizationParams(null="bootstrap", surround=False, null_draws=2)
    ref_cal = null_mod.null_calibration
    seen = {}

    def whole_frames(*a: object, **k: object) -> tuple[np.ndarray, dict]:
        """Return the calibration as before this path existed: on whole frames.

        Returns
        -------
        tuple
            The calibrated activity image and the info, from the reference
            calibration.
        """
        nan_v = k.pop("nan_v")
        seen["dark"] = k.get("noise_var") is not None
        a = list(a)
        nans = np.ones(movie.shape, bool)
        nans.reshape(n, -1)[:, a[6]] = nan_v
        a[4] = nans
        return ref_cal(*a, **k)

    got = loc.localize_sources(movie, vf, p, bl, sd, find_peaks=False)
    null_mod.null_calibration = whole_frames
    try:
        want = loc.localize_sources(movie, vf, p, bl, sd, find_peaks=False)
    finally:
        null_mod.null_calibration = ref_cal
    assert seen["dark"] == with_sd
    np.testing.assert_array_equal(got.act_im, want.act_im)
    np.testing.assert_array_equal(got.summary, want.summary)
    for k in ("photons", "m0", "s0", "counts", "null_im"):
        np.testing.assert_array_equal(got.info["null"][k], want.info["null"][k])
    assert np.isfinite(got.info["null"]["null_im"]).any()
