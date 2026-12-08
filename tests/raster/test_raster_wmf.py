"""GIAnT-MATLAB's TestFindSourcesWMF properties and numeric reference cases."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from giant_python.extraction.raster.alignment import matlab_round
from giant_python.extraction.raster.wmf import (
    _candidates,
    _combine_trials,
    _keep_candidates,
    _ridge_ls,
    _source_kernel,
    _trial_images,
    find_sources_wmf,
)

from .data.compare_matlab_wmf import compare_case
from .wmf_reference import load_case

_SHAPE = (96, 96)
_N_TRIALS = 10
_AMP = 4
_ROWS, _COLS = np.ogrid[:96, :96]
_ELONGATED = np.array([47.3, 47.6])  # MATLAB [48.3, 48.6]
_FIXTURE = Path(__file__).parent / "data" / "matlab_wmf.h5"


def _grid_at(first: float, stop: float, step: float) -> np.ndarray:
    """Return the off-centre Cartesian grid in MATLAB's source order.

    Returns
    -------
    np.ndarray
        Source positions (sources, 2) as (row, column), in MATLAB's source order.
    """
    axis = np.arange(first, stop, step)
    rows, cols = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack((rows.ravel("F"), cols.ravel("F"))) + [0.3, -0.2]


def _grid() -> np.ndarray:
    """Place 24 sources on a 16 px grid with its central position free.

    Returns
    -------
    np.ndarray
        Source positions (24, 2) as (row, column).
    """
    src = _grid_at(15, 80, 16)
    return src[np.hypot(src[:, 0] - 47, src[:, 1] - 47) >= 1]


def _gaussian(center: np.ndarray, sigma: tuple[float, float]) -> np.ndarray:
    """Sample a unit-height Gaussian with independent row and column widths.

    Returns
    -------
    np.ndarray
        The Gaussian sampled on the (96, 96) image grid.
    """
    return np.exp(
        -(
            (_ROWS - center[0]) ** 2 / (2 * sigma[0] ** 2)
            + (_COLS - center[1]) ** 2 / (2 * sigma[1] ** 2)
        )
    )


def _simulate(
    src: np.ndarray,
    amp: float | np.ndarray = 1,
    n_trials: int = _N_TRIALS,
    sigma: tuple[float, float] = (1.2, 1.2),
    seed: int = 0,
    surround: bool = False,
) -> np.ndarray:
    """Simulate Gaussian sources on unit-SD, row-correlated noise.

    Returns
    -------
    np.ndarray
        Simulated trial images (trials, rows, columns).
    """
    rng = np.random.default_rng(seed)
    patches = np.array([_gaussian(center, sigma) for center in src])
    if surround:
        patches -= np.array([_gaussian(s, (2.2, 2.2)) for s in src]) / 2.2**2
    act = np.empty((n_trials, *_SHAPE))
    for t in range(n_trials):
        noise = rng.standard_normal((_SHAPE[0], _SHAPE[1] + 2))
        # conv2(noise, [1 2 1] / sqrt(6), 'valid').
        image = (noise[:, :-2] + 2 * noise[:, 1:-1] + noise[:, 2:]) / np.sqrt(6)
        heights = _AMP * np.asarray(amp) * (0.5 + rng.random(len(src)))
        for height, patch in zip(heights, patches):
            image += height * patch
        act[t] = image
    return act


def _with_elongated_source(
    n_trials: int = _N_TRIALS, grid_amp: float = 1, blob_amp: float = 2, seed: int = 0
) -> np.ndarray:
    """Add one elongated source of constant brightness to the isolated grid.

    Returns
    -------
    np.ndarray
        Simulated trial images (trials, rows, columns) of the grid plus the elongated source.
    """
    act = _simulate(_grid(), grid_amp, n_trials, seed=seed)
    return act + blob_amp * _AMP * _gaussian(_ELONGATED, (1.1, 3))


def _find(
    act: np.ndarray, deblend_th: float = 8, mask: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """Use the threshold and coverage defaults in TestFindSourcesWMF.

    Returns
    -------
    tuple[np.ndarray, dict]
        The seeds and the diagnostics returned by :func:`find_sources_wmf`.
    """
    return find_sources_wmf(act, 5, 3, deblend_th, 0.33, mask)


def _distance(seeds: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Return the Euclidean distance from each seed to one centre.

    Returns
    -------
    np.ndarray
        The distance from each seed to center.
    """
    return np.hypot(seeds[:, 0] - center[0], seeds[:, 1] - center[1])


def _nearest(sources: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Return the distance from each source to its nearest seed.

    Returns
    -------
    np.ndarray
        The distance of each source to its nearest seed (infinite without seeds).
    """
    return np.array([_distance(seeds, s).min(initial=np.inf) for s in sources])


def test_finds_isolated_sources() -> None:
    """Each isolated source has one seed within 1 px, ordered by strength."""
    src = _grid()
    seeds, info = _find(_simulate(src))
    assert _nearest(src, seeds).max() < 1
    assert len(seeds) == len(src)
    assert info["F"].shape == _SHAPE
    assert (np.diff(info["value"]) <= 0).all()


def test_elongated_source_gives_one_seed() -> None:
    """The dip test leaves one seed within 1 px of an elongated centre."""
    seeds, _ = _find(_with_elongated_source(), deblend_th=np.inf)
    d = _distance(seeds, _ELONGATED)
    assert (d < 6).sum() == 1
    assert d[d < 6].item() < 1


def test_deblending_keeps_seeds_on_elongated_source() -> None:
    """Fitted seeds stay on the elongated source and near its centre."""
    seeds, info = _find(_with_elongated_source())
    d = _distance(seeds, _ELONGATED)
    near = d < 6
    assert near.sum() <= 2
    assert (abs(seeds[near, 0] - _ELONGATED[0]) < 1).all()
    assert (abs(seeds[near, 1] - _ELONGATED[1]) < 3).all()
    assert d[near].min() < 1.5
    assert info["added"].sum() == near.sum() - 1


def test_deblending_resolves_close_pair() -> None:
    """A reproducible residual splits the close pair and preserves its grid."""
    src = _grid()
    pair = np.array([[47.3, 46.2], [47.3, 48.2]])
    act = _simulate(np.vstack((src, pair)), np.r_[np.ones(len(src)), 2, 2])
    center = pair.mean(axis=0)
    initial, _ = _find(act, deblend_th=np.inf)
    assert (_distance(initial, center) < 4).sum() == 1
    seeds, info = _find(act)
    assert (_distance(seeds, center) < 4).sum() == 2
    assert _nearest(pair, seeds).max() < 1
    assert info["added"].sum() == 1
    assert _nearest(src, seeds).max() < 1


@pytest.mark.filterwarnings("error::scipy.sparse.linalg.MatrixRankWarning")
def test_deblending_with_unmeasured_half_keeps_fit_without_additions() -> None:
    """An empty half vetoes residual seeds and has zero fit amplitudes."""
    y, x = np.mgrid[:32, :32]
    signal = 40 * (
        np.exp(-((y - 16) ** 2 + (x - 15) ** 2) / 2) + np.exp(-((y - 16) ** 2 + (x - 17) ** 2) / 2)
    )
    act = signal + np.random.default_rng(0).normal(size=(5, 32, 32))
    for offset in range(3):
        act[2 * offset, :, offset::3] = np.nan
    initial, _ = find_sources_wmf(act, 3, 3, np.inf, 0.33)
    seeds, info = find_sources_wmf(act, 3, 3, 8, 0.33)
    assert np.isfinite(info["Z"]).all()
    assert len(seeds) == len(initial) == 1
    assert not np.allclose(seeds, initial)
    np.testing.assert_array_equal(info["added"], [False])
    np.testing.assert_array_equal(_ridge_ls(csc_matrix((0, 1)), np.empty(0)), [0.0])


def test_fallback_kernel_keeps_row_and_column_widths() -> None:
    """Paired anisotropic sources yield a wider fallback along columns."""
    src = _grid_at(13, 74, 20)
    paired = np.vstack((src, src + [0, 5]))
    _, info = _find(_simulate(paired, 3, sigma=(0.8, 1.4)))
    y, x = np.mgrid[-4:5, -4:5]
    k = np.maximum(info["K"], 0)
    assert (k * x**2).sum() / (k * y**2).sum() > 1.5


def test_unimaged_pixels() -> None:
    """Unimaged columns and the half-imaged band have no seeds."""
    src = _grid()
    act = _simulate(src)
    act[:, :, :8] = np.nan
    act[::2, 69:78, :] = np.nan
    seeds, _ = _find(act)
    assert seeds[:, 1].min() > 7
    assert not ((seeds[:, 0] >= 69) & (seeds[:, 0] <= 77)).any()
    keep = (src[:, 1] > 11) & ((src[:, 0] < 65) | (src[:, 0] > 81))
    assert _nearest(src[keep], seeds).max() < 1


def test_source_active_in_one_trial_is_dropped() -> None:
    """A strong event present in just one trial has no seed."""
    act = _simulate(_grid())
    center = np.array([47, 47])
    act[2] += 30 * _gaussian(center, (1.2, 1.2))
    seeds, _ = _find(act)
    assert _distance(seeds, center).min() > 3


def test_one_trial_peak_does_not_suppress_neighbour() -> None:
    """A one-trial peak cannot suppress a persistent neighbour."""
    src = _grid()
    neighbor = _ELONGATED + [0, 4.5]
    act = _simulate(np.vstack((src, _ELONGATED)))
    act[2] += 45 * _gaussian(neighbor, (1.2, 1.2))
    seeds, _ = _find(act, deblend_th=np.inf)
    assert _distance(seeds, _ELONGATED).min() < 1
    assert _distance(seeds, neighbor).min() > 2


def test_excluded_peak_does_not_suppress_neighbour() -> None:
    """An excluded strong peak leaves its weaker neighbour seeded."""
    src = _grid()
    adjacent = _ELONGATED + [0, 4.5]
    act = _simulate(np.vstack((src, _ELONGATED, adjacent)), np.r_[np.ones(len(src)), 3, 1])
    mask = np.hypot(_ROWS - _ELONGATED[0], _COLS - _ELONGATED[1]) <= 1.5
    for threshold in (np.inf, 8):
        seeds, _ = _find(act, deblend_th=threshold, mask=mask)
        assert _distance(seeds, adjacent).min() < 1
        pixel = matlab_round(seeds + 1).astype(int) - 1
        assert not mask[tuple(pixel.T)].any()
        assert _nearest(src, seeds).max() < 1


def test_flat_and_sparse_trials() -> None:
    """Flat and sparse trials preserve finite scores and the original seeds."""
    src = _grid()
    act = _simulate(src, n_trials=4)
    ref, _ = _find(act)
    assert len(ref)
    sparse = np.zeros(_SHAPE)
    pixels = matlab_round(src[:5] + 1).astype(int) - 1
    sparse[tuple(pixels.T)] = 3
    for extra in (np.zeros((2, *_SHAPE)), sparse[None]):
        seeds, info = _find(np.concatenate((act, extra)))
        assert np.isfinite(info["F"][~np.isnan(info["Z"])]).all()
        assert _nearest(ref, seeds).max() < 1


def test_no_background_to_measure_noise() -> None:
    """Fully active coverage leaves the noise autocorrelation white."""
    act = _simulate(_grid_at(44, 55, 5), 8, sigma=(0.8, 0.8))
    mask = np.zeros(_SHAPE, dtype=bool)
    mask[43:56, 43:56] = True
    act[:, ~mask] = np.nan
    _, info = _find(act)
    assert np.count_nonzero(info["R"]) == 1
    assert np.isfinite(info["F"][mask]).all()


def test_no_seed_on_unimaged_pixel() -> None:
    """A seed over a gap falls back to an imaged neighbour."""
    src = _grid()
    center = np.array([47, 47])
    act = _simulate(np.vstack((src, center)), np.r_[np.ones(len(src)), 2])
    act[:, 47, 47] = np.nan
    seeds, info = _find(act)
    pixel = matlab_round(seeds + 1).astype(int) - 1
    assert not np.isnan(info["Z"][tuple(pixel.T)]).any()
    assert _distance(seeds, center).min() < 1.5


def test_negative_surround_falls_back_to_gaussian() -> None:
    """Zero-integral sources yield a centred kernel and recover the grid."""
    src = _grid()
    seeds, info = _find(_simulate(src, sigma=(1, 1), surround=True))
    assert info["K"].ravel("F").argmax() == 4 + 4 * 9
    assert (_nearest(src, seeds) < 1).sum() >= len(src) - 2


@pytest.mark.parametrize("n_trials", [1, 2, 3])
def test_few_trials(n_trials: int) -> None:
    """Few trials seed each strong source and the elongated source once."""
    src = _grid()
    act = _with_elongated_source(n_trials, grid_amp=4, blob_amp=8)
    seeds, _ = _find(act)
    assert _nearest(src, seeds).max() < 1
    assert (_distance(seeds, _ELONGATED) < 6).sum() == 1
    assert len(seeds) == len(src) + 1


def test_no_imaged_pixels() -> None:
    """All-NaN and zero-trial stacks return empty two-column seed arrays."""
    seeds, info = _find(np.full((4, *_SHAPE), np.nan))
    assert seeds.shape == (0, 2)
    assert not info["value"].size
    seeds, _ = _find(np.empty((0, *_SHAPE)))
    assert seeds.shape == (0, 2)


def test_equal_candidates_follow_matlab_find_order() -> None:
    """Tied maxima retain column-major order after sorting."""
    f = np.zeros((5, 6))
    f[1, 3] = f[3, 1] = 5
    z_a = np.full((2, *f.shape), 10.0)
    got = _candidates(f, z_a, np.zeros_like(f, dtype=bool), 3, 2)
    np.testing.assert_array_equal(got, [[3, 1, 5], [1, 3, 5]])


def test_partial_nan_dip_requires_measured_half_endpoints() -> None:
    """Interior NaNs allow a dip if the half has both measured endpoints."""
    f = np.zeros((7, 9))
    f[2, 2:7] = [10, np.nan, 1, 7, 8]
    cand = np.array([[2, 2, 10], [2, 6, 8]], dtype=float)
    np.testing.assert_array_equal(_keep_candidates(cand, f, (f, f), 3), cand)
    half = f.copy()
    half[2, 6] = np.nan
    np.testing.assert_array_equal(_keep_candidates(cand, f, (f, half), 3), cand[:1])


def test_empty_trial_and_activity_padding() -> None:
    """An empty trial counts toward missing coverage and skips zero padding."""
    act = np.full((4, 11, 13), np.nan)
    act[:3, 5, 6] = 1
    z_t, z_a = _trial_images(act)
    assert np.isneginf(z_a[3]).all()
    assert (z_a[:3, 0, 0] == 0).all()
    assert np.isnan(z_t[:, 4, 5]).all() and (z_a[:3, 4, 5] == 0).all()
    assert _combine_trials(z_t, 0.25)[5, 6] == 0
    assert np.isnan(_combine_trials(z_t, 0.24)[5, 6])


def test_empirical_kernel_uses_matlab_asymmetric_border() -> None:
    """Flipping the fifth isolated source across the frame changes K."""
    z = np.zeros((50, 60))
    for r, c in ((5, 12), (18, 12), (18, 32), (34, 12), (34, 32)):
        z[r, c] = 40
        z[r - 1, c] = z[r + 1, c] = 8
        z[r, c - 1] = z[r, c + 1] = 12
    # Row 5 (zero-based) qualifies for a 9x9 empirical patch. The
    # mirrored row 44 fails MATLAB's strict upper bound, leaving four
    # eligible patches. The Gaussian fallback fills the diagonal.
    assert _source_kernel(z, 4)[3, 3] == 0
    assert _source_kernel(z[::-1], 4)[3, 3] > 0


@pytest.mark.parametrize("case", ["fallback_kernel", "islands_nan", "three_trials", "real_crop"])
def test_matches_matlab_reference(case: str) -> None:
    """Ordered seeds, scores, trial counts, flags and images match MATLAB."""
    with h5py.File(_FIXTURE) as f:
        act, mask, params, out, _ = load_case(f[case])
    seeds, info = find_sources_wmf(act, **params, exclude_mask=mask)
    np.testing.assert_allclose(seeds, out["seeds"], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(info["added"], out["added"])
    np.testing.assert_array_equal(info["n_trials"], out["nTrials"])
    for key in ("K", "R", "value", "F", "Z"):
        if key in out:
            rtol = 1e-12 if key == "Z" else 1e-9
            np.testing.assert_allclose(info[key], out[key], atol=1e-12, rtol=rtol, equal_nan=True)


@pytest.mark.parametrize("name", ["wmf_peak_th", "wmf_dip", "wmf_deblend_th", "nan_thresh"])
def test_nan_thresholds_are_refused(name: str) -> None:
    """A NaN threshold would silently switch its test off (every comparison with it is false).

    It is refused, and an infinite deblending threshold is still taken.
    """
    kw = {"wmf_peak_th": 3.0, "wmf_dip": 3.0, "wmf_deblend_th": np.inf, "nan_thresh": 0.33}
    act = np.random.default_rng(0).normal(size=(4, 16, 16))
    find_sources_wmf(act, **kw)
    with pytest.raises(ValueError, match=name):
        find_sources_wmf(act, **dict(kw, **{name: np.nan}))


def test_checkpoint_comparator_explains_compact_fixture() -> None:
    """The full audit tells callers how to obtain missing checkpoints."""
    with h5py.File(_FIXTURE) as f:
        with pytest.raises(ValueError, match="dbg/added.*make_matlab_wmf.m"):
            compare_case(f["fallback_kernel"])
