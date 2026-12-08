"""Tests of SiLo's path-level plan (alignment, sources, pixels, groups)."""

import itertools
import json
from dataclasses import replace
from pathlib import Path
from weakref import ref

import h5py
import numpy as np
import pytest
from scipy.special import erf

from giant_python.extraction.raster import plan as raster_plan
from giant_python.extraction.raster.plan import (
    ExtractionPlan,
    PlanParams,
    TrialImages,
    combined_activity_image,
    frame_offsets,
    group_sources,
    plan_path,
    read_frame_origins,
    read_plan,
    write_plan,
)
from giant_python.extraction.raster.seeding import disk_strel
from giant_python.extraction.raster.wmf import find_sources_wmf
from giant_python.models.params import SiloParams

FIXTURE = Path(__file__).parent / "data" / "matlab_plan.h5"
NAN = np.nan

# sources of the synthetic path (scene coordinates): four apart, and a pair
# four pixels from each other
SOURCES = np.array([[14, 16], [14, 60], [40, 30], [52, 70], [30, 50], [30, 54]], dtype=float)
SHIFTS = np.array([[0, 0], [1, -1], [-1, 2], [2, 1], [0, -2]], dtype=float)


def _blobs(
    shape: tuple[int, int],
    centres: np.ndarray,
    amps: np.ndarray,
    sigma: float,
    shift: np.ndarray,
) -> np.ndarray:
    """Return Gaussian blobs at centres + shift.

    Parameters
    ----------
    shape : tuple of int
        Image shape.
    centres : np.ndarray
        Blob centres (n, 2).
    amps : np.ndarray
        Blob amplitudes.
    sigma : float
        Blob width.
    shift : np.ndarray
        Shift of the centres (2,).

    Returns
    -------
    np.ndarray
        The image of the blobs.
    """
    rr, cc = np.mgrid[: shape[0], : shape[1]].astype(float)
    im = np.zeros(shape)
    for (r0, c0), a in zip(centres, amps):
        im += a * np.exp(-((rr - r0 - shift[0]) ** 2 + (cc - c0 - shift[1]) ** 2) / (2 * sigma**2))
    return im


def _peaks(
    shape: tuple[int, int],
    centres: np.ndarray,
    amp: float,
    sigma: float,
    shift: np.ndarray,
) -> np.ndarray:
    """Return narrow peaks at centres + shift.

    The peaks are Gaussians integrated over each
    pixel, the model that seeding fits (activity images are sharper than
    the PSF, and a sampled Gaussian would leave residual peaks).

    Parameters
    ----------
    shape : tuple of int
        Image shape.
    centres : np.ndarray
        Peak centres (n, 2).
    amp : float
        Peak amplitude.
    sigma : float
        Peak width.
    shift : np.ndarray
        Shift of the centres (2,).

    Returns
    -------
    np.ndarray
        The image of the peaks.
    """

    def axis(n: int, mu: float) -> np.ndarray:
        """Return the integral of the Gaussian over each of n pixels.

        Parameters
        ----------
        n : int
            Number of pixels.
        mu : float
            Centre of the Gaussian.

        Returns
        -------
        np.ndarray
            The integral over each pixel.
        """
        edges = (np.arange(n + 1) - 0.5 - mu) / (np.sqrt(2) * sigma)
        return np.sqrt(np.pi / 2) * sigma * np.diff(erf(edges))

    im = np.zeros(shape)
    for r0, c0 in centres:
        im += amp * np.outer(axis(shape[0], r0 + shift[0]), axis(shape[1], c0 + shift[1]))
    return im


def _synthetic_trials(shape: tuple[int, int] = (64, 84), seed: int = 0) -> list[TrialImages]:
    """Return five trials of one scene at SHIFTS.

    The trials have an imaged region, two
    channels, and activity images that peak at SOURCES.

    Parameters
    ----------
    shape : tuple of int
        Image shape.
    seed : int
        Seed of the random generator.

    Returns
    -------
    list of TrialImages
        The five trials.
    """
    rng = np.random.default_rng(seed)
    scene_c = rng.uniform([6, 6], [shape[0] - 6, shape[1] - 6], (40, 2))
    scene_a = rng.uniform(50, 150, 40)
    imaged = np.zeros(shape, bool)
    imaged[4:60, 5:80] = True
    trials = []
    for shift in SHIFTS:
        mean = 20 + _blobs(shape, scene_c, scene_a, 2.0, shift)
        act = _peaks(shape, SOURCES, 0.05, 0.6, shift)
        act += 0.0005 * np.abs(rng.normal(size=shape))
        mean[~imaged] = NAN
        act[~imaged] = NAN
        trials.append(
            TrialImages(
                np.stack([mean, 0.5 * mean], axis=2),
                act,
                peaks=np.array([[1.0, 2.0, 3.0, 0.4]]),
                discard=np.array([False, True, False]),
            )
        )
    return trials


@pytest.fixture(scope="module")
def synthetic_plan() -> tuple[ExtractionPlan, dict]:
    """Return the plan of the synthetic path, and its intermediates.

    Returns
    -------
    tuple
        The plan and the details dict filled by :func:`plan_path`.
    """
    details = {}
    plan = plan_path(_synthetic_trials(), params=PlanParams(peak_th=12.0), details=details)
    return plan, details


def test_plan_params() -> None:
    """Radii follow MATLAB and options are validated.

    Radii follow MATLAB (selRadius = ceil(2 dXY); zones of
    ceil(1.5 sigma + (validKernel - 1) / 2): MATLAB's 3 x 3 gives
    ceil(1.5 sigma + 1), the default 5 x 5 one more); options are
    validated.
    """
    p = PlanParams()
    assert p.valid_kernel == 5
    assert p.sel_radius == 6 and p.zone_radius == 4
    assert PlanParams(valid_kernel=3).zone_radius == 3
    assert PlanParams(d_xy=2.2, sigma_px=2.0).sel_radius == 5
    assert PlanParams(sigma_px=2.0, valid_kernel=3).zone_radius == 4
    with pytest.raises(ValueError, match="inter_trial_alignment"):
        PlanParams(inter_trial_alignment="elastic")
    with pytest.raises(ValueError, match="peak_method"):
        PlanParams(peak_method="blobs")
    with pytest.raises(ValueError, match="d_xy"):
        PlanParams(d_xy=0)


def test_group_sources_zones_and_order() -> None:
    """Sources whose zones touch form a group, and groups come in MATLAB's order.

    Sources whose zones (5 x 5 squares for radius 3) touch form a group;
    groups come in MATLAB's order, by the first pixel of their zone column
    by column; pixels are the group's disks within the selected pixels.
    """
    sel = np.ones((40, 60), bool)
    sel[:, 30] = False
    # (row, col): b and c touch through adjacent zones (5 columns apart);
    # a is 6 columns from b: its own group; d lies in an earlier column
    rows = np.array([20, 20, 20, 8])
    cols = np.array([20, 26, 31, 10])
    groups = group_sources(rows, cols, sel, zone_radius=3, sel_radius=6)
    assert [g.sources.tolist() for g in groups] == [[3], [0], [1, 2]]
    disk = disk_strel(6)
    first = groups[0]
    assert (first.row0, first.col0) == (3, 5)
    np.testing.assert_array_equal(first.sel, disk)
    np.testing.assert_array_equal(first.sources_rc, [[5, 5]])
    pair = groups[2]
    assert (pair.row0, pair.col0) == (15, 21)
    assert pair.sel.shape == (11, 16)
    np.testing.assert_array_equal(pair.sources_rc, [[5, 5], [5, 10]])
    assert not pair.sel[:, 30 - 21].any()  # the unselected column
    # the pixel lists address the selected-pixel list (column-major)
    cc, rr = np.nonzero(sel.T)
    for g in groups:
        assert (np.diff(g.pixels) > 0).all()
        crop = np.zeros(g.sel.shape, bool)
        crop[rr[g.pixels] - g.row0, cc[g.pixels] - g.col0] = True
        np.testing.assert_array_equal(crop, g.sel)
    assert group_sources(rows[:0], cols[:0], sel, 3, 6) == []
    with pytest.raises(ValueError, match="no selected pixels"):
        group_sources(rows, cols, np.zeros_like(sel), 3, 6)


def test_combined_activity_image() -> None:
    """Check the trials' mean, scaled and minus its NaN-median.

    The trials' mean (NaN where any trial is NaN), scaled to a maximum
    of 10 to 100, minus its 5 x 5 NaN-median.
    """
    rng = np.random.default_rng(1)
    act = rng.uniform(0.001, 0.002, (3, 12, 14))
    act[:, 6, 7] = 0.04
    act[1, 0, 0] = NAN
    im, med, nan_frac = combined_activity_image(act, 0.33)
    assert np.isnan(im[0, 0]) and nan_frac[0, 0] == pytest.approx(1 / 3)
    scaled = act.mean(axis=0) / 1e-3
    np.testing.assert_allclose(im[6, 7] + med[6, 7], 40.0)
    np.testing.assert_allclose(med[3, 3], np.median(scaled[1:6, 1:6]), rtol=1e-12)
    empty = combined_activity_image(act[:0], 0.33)
    assert all(np.isnan(x).all() for x in empty)


def test_plan_of_a_synthetic_path(synthetic_plan: tuple[ExtractionPlan, dict]) -> None:
    """Check a path with known sources.

    Shifts, valid trials, sources, selected pixels and groups of a path
    with known sources.
    """
    plan, details = synthetic_plan
    assert plan.shape == (64, 84) and plan.n_trials == 5
    np.testing.assert_array_equal(plan.valid_trials, np.arange(5))
    np.testing.assert_array_equal(plan.aligned_trials, np.arange(5))
    assert (plan.corr > 0.99).all() and plan.corr_thresh <= 0.9
    # shifts are relative to the template's reference trial
    np.testing.assert_allclose(plan.shifts - plan.shifts[0], SHIFTS - SHIFTS[0], atol=0.1)
    assert plan.n_sources == 6
    # each source is where it was put, in every trial's own frame
    for t in range(5):
        r_t, c_t = plan.warp.coords(t, plan.source_rows, plan.source_cols)
        found = np.column_stack([r_t, c_t])
        expect = SOURCES + SHIFTS[t]
        apart = np.abs(found[:, None] - expect[None]).max(axis=2)
        # a source is the nearest pixel of its seed (half a pixel off)
        assert (apart.min(axis=0) < 0.7).all()
        assert (apart.min(axis=1) < 0.7).all()
    # selected pixels: valid pixels within the disks; the union is sel
    assert plan.sel.sum() == plan.n_pixels
    assert not (plan.sel & ~plan.px_always_valid).any()
    union = np.zeros(plan.shape, bool)
    for k in range(plan.n_sources):
        mask = plan.source_mask(k)
        assert mask[plan.source_rows[k], plan.source_cols[k]]
        assert mask.sum() == plan.source_pixels[k].size
        union |= mask
    np.testing.assert_array_equal(union, plan.sel)
    rows, cols = plan.selected_pixels()
    assert (np.diff(rows + cols * plan.shape[0]) > 0).all()
    # five groups: the pair shares one; every source is in exactly one
    assert sorted(g.sources.size for g in plan.groups) == [1, 1, 1, 1, 2]
    np.testing.assert_array_equal(
        np.sort(np.concatenate([g.sources for g in plan.groups])),
        np.arange(6),
    )
    for g in plan.groups:
        members = np.zeros(plan.shape, bool)
        for k in g.sources:
            members |= plan.source_mask(k)
        crop = members[g.row0 : g.row0 + g.sel.shape[0], g.col0 : g.col0 + g.sel.shape[1]]
        np.testing.assert_array_equal(crop, g.sel)
        assert members.sum() == g.sel.sum() == g.pixels.size
        np.testing.assert_array_equal(
            g.sources_rc,
            np.column_stack([
                plan.source_rows[g.sources] - g.row0,
                plan.source_cols[g.sources] - g.col0,
            ]),
        )
    # images: the mean of the aligned trials, NaN ignored
    assert plan.mean_im.shape == (64, 84, 2)
    np.testing.assert_allclose(
        plan.mean_im[30, 40], np.nanmean(plan.mean_aligned[:, 30, 40], axis=0)
    )
    assert details["keep_sources"].all() and details["rows"].size == 6
    assert details["med_im"].shape == plan.shape


def test_plan_leaves_out_bad_and_missing_trials() -> None:
    """Trials that are bad or missing are not valid.

    A trial that was not localized, one that is not kept, one without an
    activity image and one that does not match the others are not valid;
    sources are seeded from the rest.
    """
    trials = _synthetic_trials()
    shape = trials[0].act_im.shape
    noise = np.random.default_rng(7).uniform(10, 30, shape)
    noise[np.isnan(trials[0].act_im)] = NAN  # nothing like the scene
    odd = TrialImages(np.stack([noise, noise], axis=2), trials[0].act_im)
    blank = TrialImages(trials[1].mean_im, np.full(shape, NAN))
    everything = trials + [None, odd, blank, trials[2]]
    keep = np.ones(len(everything), bool)
    keep[8] = False
    plan = plan_path(everything, params=PlanParams(peak_th=12.0), keep_trials=keep)
    np.testing.assert_array_equal(plan.keep_trials, keep & (np.arange(9) != 5))
    np.testing.assert_array_equal(plan.valid_trials, np.arange(5))
    np.testing.assert_array_equal(plan.aligned_trials, [0, 1, 2, 3, 4, 6])
    assert plan.corr[6] < plan.corr_thresh < 0.9
    assert np.isnan(plan.shifts[[5, 7, 8]]).all()
    assert np.isnan(plan.act_aligned[[5, 7, 8]]).all()
    assert plan.n_sources == 6
    assert plan.trial_peaks[5] is None and plan.trial_peaks[0] is not None
    with pytest.raises(ValueError, match="no trials"):
        plan_path([None, None])


def test_plan_soma_mask_and_given_seeds() -> None:
    """No source is seeded in the soma mask; given seeds replace the seeding.

    No source is seeded in the soma mask (smaller masks sit top left);
    given seeds replace the seeding.
    """
    trials = _synthetic_trials()
    soma = np.zeros((40, 45), bool)
    soma[:25, :30] = True  # covers the source at (14, 16)
    plan = plan_path(trials, soma, PlanParams(peak_th=12.0))
    assert plan.n_sources == 5
    assert plan.soma_mask.shape == plan.shape and plan.soma_mask.sum() == 750
    assert not plan.soma_mask[plan.source_rows, plan.source_cols].any()
    seeds = np.array([[3.0, 20.2, 30.6, 0.5], [2.0, 20.4, 31.4, 0.5], [1.0, 2.0, 2.0, 0.5]])
    given = plan_path(trials, seeds=seeds)
    # the first two round to one pixel; the last is outside the imaged area
    np.testing.assert_array_equal(given.source_rows, [20])
    np.testing.assert_array_equal(given.source_cols, [31])
    np.testing.assert_array_equal(given.seeds, seeds)
    # the same mask drawn on trial 3, whose image is the scene moved by
    # SHIFTS[3]: it lands on the same sources of the consensus frame
    drawn = np.zeros(plan.shape, bool)
    rr, cc = np.nonzero(plan.soma_mask)
    move = np.round(plan.shifts[3]).astype(int)
    drawn[rr + move[0], cc + move[1]] = True
    moved = plan_path(trials, drawn, PlanParams(peak_th=12.0), soma_mask_trial=3)
    np.testing.assert_array_equal(moved.soma_mask, plan.soma_mask)
    np.testing.assert_array_equal(moved.source_rows, plan.source_rows)
    with pytest.warns(UserWarning, match="not aligned"):
        loose = plan_path(trials + [None], drawn, PlanParams(peak_th=12.0), soma_mask_trial=5)
    np.testing.assert_array_equal(loose.soma_mask, drawn)
    with pytest.raises(ValueError, match="soma_mask"):
        plan_path(trials, np.zeros((100, 100), bool))


def test_wmf_seeds_without_complete_overlap_and_prunes_by_mean() -> None:
    """WMF seeds partially covered pixels; mean-image coverage prunes them."""
    rng = np.random.default_rng(21)
    y, x = np.mgrid[:40, :48]
    signal = 8 * (
        np.exp(-((y - 25) ** 2 + (x - 32) ** 2) / 2) + np.exp(-((y - 10) ** 2 + (x - 12) ** 2) / 2)
    )
    mean = rng.uniform(10, 60, signal.shape)
    mean[8:13, 10:15] = np.nan  # second seed has no measured centre
    trials = []
    for t in range(5):
        act = signal + rng.normal(size=signal.shape)
        act[:, t::5] = np.nan  # every pixel is missing in one valid trial
        trials.append(TrialImages(mean[..., None], act))
    p = PlanParams(
        inter_trial_alignment="rigid",
        max_shift=0,
        peak_method="wmf",
        wmf_peak_th=5.0,
        wmf_deblend_th=np.inf,
    )
    details = {}
    plan = plan_path(trials, params=p, details=details)
    assert plan.valid_trials.size == 5 and np.isnan(plan.act_im).all()
    rc, info = find_sources_wmf(
        plan.act_aligned[plan.valid_trials],
        p.wmf_peak_th,
        p.wmf_dip,
        p.wmf_deblend_th,
        p.nan_thresh,
        plan.soma_mask,
    )
    np.testing.assert_array_equal(plan.seeds[:, 1:3], rc)
    np.testing.assert_array_equal(plan.seeds[:, 0], info["value"])
    assert plan.seeds.shape == (2, 4) and np.isnan(plan.seeds[:, 3]).all()
    diagnostic = details["seed_info"]
    assert not diagnostic["wmf_fallback"]
    for key in info:
        np.testing.assert_array_equal(diagnostic[key], info[key])
    np.testing.assert_array_equal(details["keep_sources"], [True, False])
    np.testing.assert_array_equal(plan.source_rows, [25])
    np.testing.assert_array_equal(plan.source_cols, [32])


@pytest.mark.parametrize("method,n_trials", [("getactimpeaks", 5), ("wmf", 5), ("wmf", 3)])
def test_plan_source_values_follow_seeding_method(method: str, n_trials: int) -> None:
    """Retained sources carry WMF scores or Gaussian amplitudes on fallback."""
    details = {}
    plan = plan_path(
        _synthetic_trials()[:n_trials],
        params=PlanParams(peak_method=method, peak_th=12),
        details=details,
    )
    assert plan.n_sources == len(SOURCES)
    if method == "wmf" and n_trials >= 4:
        np.testing.assert_array_equal(plan.source_values, details["seed_info"]["value"])
        assert np.isnan(plan.seeds[:, 3]).all()
    else:
        assert np.isfinite(plan.seeds[:, 3]).all()
        np.testing.assert_array_equal(plan.source_values, plan.seeds[:, 0])


@pytest.mark.parametrize("with_blank", [False, True])
def test_wmf_falls_back_to_existing_gaussian_seeds(with_blank: bool) -> None:
    """Three imaged trials give the original seeds even with a fourth blank."""
    trials = _synthetic_trials()[:3]
    if with_blank:
        trials.append(TrialImages(trials[0].mean_im, np.full_like(trials[0].act_im, NAN)))
    p = PlanParams(peak_th=12.0, inter_trial_alignment="rigid")
    default = plan_path(trials, params=p)
    details = {}
    plan = plan_path(
        trials,
        params=replace(p, peak_method="wmf", wmf_peak_th=1e5),
        details=details,
    )
    assert plan.valid_trials.size == 3
    assert details["seed_info"]["wmf_fallback"]
    np.testing.assert_array_equal(plan.seeds, default.seeds)
    np.testing.assert_array_equal(plan.sel, default.sel)
    # Ordered source pixels from the default seeding at 98faf75.
    np.testing.assert_array_equal(default.source_rows, [15, 41, 31, 31, 15, 53])
    np.testing.assert_array_equal(default.source_cols, [15, 29, 49, 53, 59, 69])


def test_wmf_plan_rechecks_rounded_fitted_positions_in_soma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan passes the soma mask and rechecks rounded fitted positions."""
    trials = _synthetic_trials()
    soma = np.zeros(trials[0].act_im.shape, bool)
    soma[13, 16] = True

    def fitted(*args: object, exclude_mask: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return a half-pixel boundary point and a second, unmasked seed.

        Parameters
        ----------
        *args : object
            Ignored.
        exclude_mask : np.ndarray
            The soma mask the plan passes.

        Returns
        -------
        tuple
            The seeds' (row, column) positions and the info dict.
        """
        np.testing.assert_array_equal(exclude_mask, soma)
        return np.array([[12.5, 15.5], [20.0, 22.0]]), {
            "value": np.array([9.0, 7.0]),
            "n_trials": np.array([3, 4]),
            "added": np.array([True, False]),
        }

    monkeypatch.setattr("giant_python.extraction.raster.plan.find_sources_wmf", fitted)
    details = {}
    p = PlanParams(peak_method="wmf", inter_trial_alignment="rigid")
    plan = plan_path(trials, soma, p, details=details)
    np.testing.assert_array_equal(plan.seeds, [[7, 20, 22, np.nan]])
    np.testing.assert_array_equal(details["seed_info"]["n_trials"], [4])
    np.testing.assert_array_equal(details["seed_info"]["added"], [False])


def test_plan_of_trials_of_different_sizes(synthetic_plan: tuple[ExtractionPlan, dict]) -> None:
    """Trials of different sizes share one canvas.

    Trials of different sizes share one canvas (top left, NaN beyond),
    as in MATLAB; their mean images must have the same channels.
    """
    plan, _ = synthetic_plan
    trials = _synthetic_trials()
    # nothing is imaged in the rows and columns cut off here
    trials[4] = TrialImages(trials[4].mean_im[:60, :80], trials[4].act_im[:60, :80])
    small = plan_path(trials, params=PlanParams(peak_th=12.0))
    assert small.shape == plan.shape
    np.testing.assert_array_equal(small.shifts, plan.shifts)
    np.testing.assert_array_equal(small.act_im, plan.act_im)
    np.testing.assert_array_equal(small.source_rows, plan.source_rows)
    np.testing.assert_array_equal(small.sel, plan.sel)
    trials[1] = TrialImages(trials[1].mean_im[:, :, :1], trials[1].act_im)
    with pytest.raises(ValueError, match="channels"):
        plan_path(trials)


def test_plan_with_a_trial_without_images(synthetic_plan: tuple[ExtractionPlan, dict]) -> None:
    """A kept trial whose images are all NaN does not enter the template.

    A kept trial whose images are all NaN (nothing was imaged often
    enough) does not enter the template, so the other trials are planned
    as without it; in MATLAB it would leave the path without sources.
    """
    plan, _ = synthetic_plan
    trials = _synthetic_trials()
    shape = trials[0].act_im.shape
    blank = TrialImages(np.full(shape + (2,), NAN), np.full(shape, NAN))
    with_blank = plan_path(trials[:2] + [blank] + trials[2:], params=PlanParams(peak_th=12.0))
    rest = [0, 1, 3, 4, 5]
    assert with_blank.keep_trials.all()
    np.testing.assert_array_equal(with_blank.template_trials, rest)
    np.testing.assert_array_equal(with_blank.valid_trials, rest)
    np.testing.assert_array_equal(with_blank.shifts[rest], plan.shifts)
    assert np.isnan(with_blank.shifts[2]).all()
    np.testing.assert_array_equal(with_blank.act_im, plan.act_im)
    np.testing.assert_array_equal(with_blank.source_rows, plan.source_rows)
    np.testing.assert_array_equal(with_blank.source_cols, plan.source_cols)
    with pytest.raises(ValueError, match="mean image"):
        plan_path([blank, blank])


def test_plan_without_sources() -> None:
    """A path whose activity images hold nothing above threshold has no sources.

    A path whose activity images hold nothing above threshold has no
    sources, pixels or groups, and still writes and reads.
    """
    trials = _synthetic_trials()
    plan = plan_path(trials, params=PlanParams(peak_th=1e6))
    assert plan.n_sources == 0 and plan.n_pixels == 0 and plan.groups == []
    assert plan.seeds.shape == (0, 4)


def test_gaussian_fit_releases_valid_activity_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gaussian fitting begins after the valid-trial copy is released."""
    act_valid = None
    original_seeder = raster_plan.seed_sources

    def capture_stack(
        stack: np.ndarray, nan_thresh: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Observe the combined image's input without retaining it.

        Parameters
        ----------
        stack : np.ndarray
            The aligned activity images.
        nan_thresh : float
            The NaN threshold of :func:`combined_activity_image`.

        Returns
        -------
        tuple of np.ndarray
            What :func:`combined_activity_image` returns.
        """
        nonlocal act_valid
        act_valid = ref(stack)
        return combined_activity_image(stack, nan_thresh)

    def check_stack_released(*args: object, **kwargs: object) -> np.ndarray:
        """Check the copy's lifetime at entry to the real seeder.

        Parameters
        ----------
        *args : object
            Forwarded to the real seeder.
        **kwargs : object
            Forwarded to the real seeder.

        Returns
        -------
        np.ndarray
            What the real seeder returns.
        """
        assert act_valid is not None and act_valid() is None
        return original_seeder(*args, **kwargs)

    monkeypatch.setattr(raster_plan, "combined_activity_image", capture_stack)
    monkeypatch.setattr(raster_plan, "seed_sources", check_stack_released)
    assert plan_path(_synthetic_trials()).n_sources > 0


def _assert_plans_equal(a: ExtractionPlan, b: ExtractionPlan) -> None:
    """Every field of two plans is equal (NaN equal to NaN)."""
    assert a.params == b.params
    assert a.corr_thresh == b.corr_thresh
    for name in (
        "keep_trials",
        "template",
        "template_trials",
        "shifts",
        "corr",
        "act_valid_pix",
        "valid_trials",
        "mean_ims",
        "act_ims",
        "mean_aligned",
        "act_aligned",
        "mean_im",
        "act_im",
        "soma_mask",
        "px_always_valid",
        "seeds",
        "source_rows",
        "source_cols",
        "source_values",
        "sel",
    ):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype.kind == y.dtype.kind, name
        np.testing.assert_array_equal(x, y, err_msg=name)
    np.testing.assert_array_equal(a.warp.affine, b.warp.affine)
    np.testing.assert_array_equal(a.warp.nodes, b.warp.nodes)
    np.testing.assert_array_equal(a.warp.disp, b.warp.disp)
    assert len(a.source_pixels) == len(b.source_pixels)
    for x, y in zip(a.source_pixels, b.source_pixels):
        np.testing.assert_array_equal(x, y)
    assert len(a.groups) == len(b.groups)
    for x, y in zip(a.groups, b.groups):
        assert (x.row0, x.col0) == (y.row0, y.col0)
        for name in ("sources", "pixels", "sel", "sources_rc"):
            np.testing.assert_array_equal(getattr(x, name), getattr(y, name))
    for x, y in zip(a.trial_peaks + a.trial_discard, b.trial_peaks + b.trial_discard):
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_array_equal(x, y)


def test_write_and_read_plan(tmp_path: Path, synthetic_plan: tuple[ExtractionPlan, dict]) -> None:
    """A plan survives the file, and a file that is not a plan is refused.

    A plan survives the file; several paths share a file by group; a
    file that is not a plan, or a newer version, is refused.
    """
    plan, _ = synthetic_plan
    fn = tmp_path / "extraction_plan.h5"
    write_plan(fn, plan)
    back = read_plan(fn)
    _assert_plans_equal(plan, back)
    assert back.trial_discard[0].dtype == bool
    # an empty plan, written next to it as a second imaging path
    empty = plan_path(_synthetic_trials()[:2] + [None], params=PlanParams(peak_th=1e6))
    write_plan(fn, plan, group="DMD1")
    write_plan(fn, empty, group="DMD2")
    write_plan(fn, empty, group="DMD2")  # replaces the group
    _assert_plans_equal(read_plan(fn, "DMD1"), plan)
    _assert_plans_equal(read_plan(fn, "DMD2"), empty)
    with h5py.File(fn, "r+") as f:
        f["DMD2"].attrs["version"] = 99
        f.create_group("other")
    with pytest.raises(ValueError, match="version 99"):
        read_plan(fn, "DMD2")
    with pytest.raises(ValueError, match="does not hold"):
        read_plan(fn, "other")


@pytest.mark.parametrize("method", ["getactimpeaks", "wmf"])
def test_plan_saves_numpy_wmf_thresholds(tmp_path: Path, method: str) -> None:
    """Accepted NumPy thresholds become built-in floats before saving."""
    thresholds = {
        "wmf_peak_th": np.float32(4),
        "wmf_dip": np.float32(2),
        "wmf_deblend_th": np.float32(np.inf),
    }
    p = SiloParams(peak_method=method, **thresholds)
    plan = plan_path(_synthetic_trials(), params=replace(p.plan_params(), **thresholds))
    for name in thresholds:
        assert type(getattr(p, name)) is float
        assert type(getattr(plan.params, name)) is float
    fn = tmp_path / "plan.h5"
    write_plan(fn, plan)
    saved = read_plan(fn)
    assert saved.params.peak_method == method
    if method == "wmf":
        _assert_plans_equal(saved, plan)


def test_gaussian_plan_omits_inactive_wmf_settings(
    tmp_path: Path, synthetic_plan: tuple[ExtractionPlan, dict]
) -> None:
    """Version-1 Gaussian payloads keep the original parameter fields."""
    plan, _ = synthetic_plan
    inactive = replace(plan.params, wmf_peak_th=4, wmf_dip=2, wmf_deblend_th=9)
    fn = tmp_path / "plan.h5"
    write_plan(fn, replace(plan, params=inactive))
    with h5py.File(fn) as f:
        assert f.attrs["version"] == 1
        params = json.loads(f.attrs["params"])
        assert not any(name.startswith("wmf_") for name in params)
    _assert_plans_equal(read_plan(fn), plan)


def _matlab_case(case: str) -> tuple[list[TrialImages | None], PlanParams, dict]:
    """Return the inputs of one fixture case and MATLAB's results on them.

    The fixture holds a 72 x 96 window of five trials of one imaging path
    (780125) and what SILo.m and extractTrial.m (GIAnT-MATLAB main
    5a0673b) compute from it, in Python's orientation and zero-based.

    Parameters
    ----------
    case : str
        The fixture case, e.g. all_trials.

    Returns
    -------
    tuple
        The trials (None for those not kept), the plan parameters of the
        case, and MATLAB's results on them.
    """
    with h5py.File(FIXTURE, "r") as f:
        mean = f["inputs/mean_ims"][()].astype(np.float64)
        act = f["inputs/act_ims"][()]
        g = f["matlab"][case]
        ref = {k: g[k][()] for k in g}
        ref.update({k: g.attrs[k] for k in g.attrs})
        a = f["inputs"].attrs
        params = PlanParams(
            nan_thresh=float(a["nanThresh"]),
            peak_th=float(ref["peakth"]),
            min_peak_distance=int(a["minPeakDistance"]),
            d_xy=float(a["dXY"]),
            sigma_px=float(a["sigma_px"]),
            # MATLAB's algorithm (the defaults are the local fit, merging,
            # the 5 x 5 support and the patchwise alignment)
            seed_fit="matlab",
            seed_merge_px=0.0,
            valid_kernel=3,
            inter_trial_alignment="rigid",
        )
    keep = ref["keep_trials"].astype(bool)
    trials = [TrialImages(mean[t], act[t]) if keep[t] else None for t in range(keep.size)]
    return trials, params, ref


def _lists(ref: dict, name: str) -> list[np.ndarray]:
    """Return the index lists of the fixture (<name>_index and <name>_ptr).

    Parameters
    ----------
    ref : dict
        MATLAB's results, as :func:`_matlab_case` returns them.
    name : str
        The prefix of the index and pointer arrays.

    Returns
    -------
    list of np.ndarray
        The index list between each pair of consecutive pointers.
    """
    index, ptr = ref[f"{name}_index"], ref[f"{name}_ptr"]
    return [index[a:b] for a, b in itertools.pairwise(ptr)]


@pytest.mark.parametrize("case", ["all_trials", "one_trial_out"])
def test_plan_matches_matlab(case: str) -> None:
    """Every step but the Gaussian fit of the seeds reproduces MATLAB.

    Every step but the Gaussian fit of the seeds reproduces MATLAB: the
    template, shifts, valid trials, aligned and combined images to rounding
    error; given MATLAB's seeds, the sources, their pixels and the
    subproblems exactly.
    """
    trials, params, ref = _matlab_case(case)
    details = {}
    plan = plan_path(trials, params=params, seeds=ref["seeds"], details=details)
    close = {"rtol": 0, "atol": 1e-9}
    np.testing.assert_allclose(plan.template, ref["template"], **close)
    np.testing.assert_array_equal(plan.template_trials, ref["template_trials"])
    np.testing.assert_allclose(plan.shifts, ref["shifts"], **close)
    np.testing.assert_allclose(plan.corr, ref["corr"], **close)
    assert plan.corr_thresh == pytest.approx(ref["corr_thresh"], abs=1e-12)
    np.testing.assert_allclose(plan.act_valid_pix, ref["act_valid_pix"], **close)
    np.testing.assert_array_equal(plan.valid_trials, ref["valid_trials"])
    np.testing.assert_allclose(plan.act_aligned, ref["act_aligned"], **close)
    np.testing.assert_allclose(plan.act_im, ref["act_im"], **close)
    if "mean_aligned" in ref:
        np.testing.assert_allclose(plan.mean_aligned, ref["mean_aligned"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(plan.mean_im, ref["mean_im"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(details["med_im"], ref["med_im"], **close)
    # from MATLAB's seeds on: exact
    np.testing.assert_array_equal(details["keep_sources"], ref["keep_sources"].astype(bool))
    np.testing.assert_array_equal(plan.source_rows, ref["source_rows"])
    np.testing.assert_array_equal(plan.source_cols, ref["source_cols"])
    np.testing.assert_array_equal(plan.source_values, ref["source_values"])
    np.testing.assert_array_equal(plan.px_always_valid, ref["px_always_valid"].astype(bool))
    np.testing.assert_array_equal(plan.sel, ref["sel"].astype(bool))
    for mine, matlab in zip(plan.source_pixels, _lists(ref, "source_pixel")):
        np.testing.assert_array_equal(mine, matlab)
    assert len(plan.groups) == ref["group_rows"].shape[0]
    for g, src, pix, rows, cols in zip(
        plan.groups,
        _lists(ref, "group_source"),
        _lists(ref, "group_pixel"),
        ref["group_rows"],
        ref["group_cols"],
    ):
        np.testing.assert_array_equal(g.sources, src)
        np.testing.assert_array_equal(g.pixels, pix)
        assert (g.row0, g.row0 + g.sel.shape[0] - 1) == tuple(rows)
        assert (g.col0, g.col0 + g.sel.shape[1] - 1) == tuple(cols)


@pytest.mark.parametrize("case, same_pixel", [("all_trials", 0.85), ("one_trial_out", 1.0)])
def test_own_seeds_are_close_to_matlabs(case: str, same_pixel: float) -> None:
    """Seeding MATLAB's combined activity image gives nearly MATLAB's sources.

    Seeding MATLAB's combined activity image with this package's fit
    gives nearly MATLAB's sources. They are not identical: the Gaussian fit
    is ill-conditioned for peaks narrower than a pixel and MATLAB's
    lsqcurvefit stops on a tolerance or on its evaluation limit, so where
    it ends depends on the optimizer (at a threshold of 3 SDs MATLAB finds
    21 sources in this window and this package 20).
    """
    trials, params, ref = _matlab_case(case)
    plan = plan_path(trials, params=params)
    matlab = np.column_stack([ref["source_rows"], ref["source_cols"]])
    mine = np.column_stack([plan.source_rows, plan.source_cols])
    apart = np.abs(matlab[:, None] - mine[None]).max(axis=2)
    assert abs(len(mine) - len(matlab)) <= 1
    assert (apart.min(axis=1) == 0).mean() >= same_pixel
    assert (apart.min(axis=1) <= 1).all() and (apart.min(axis=0) <= 1).all()


@pytest.mark.parametrize("case", ["all_trials", "one_trial_out"])
def test_default_seeding_on_matlabs_window(case: str) -> None:
    """The default seeding stays within 1 px of MATLAB's sources.

    The default seeding (local fits, merging residual peaks within
    1.5 px) on MATLAB's combined activity image: every MATLAB source is
    within 1 px of a source here, and every source here within 1 px of a
    MATLAB source; only sources next to another are merged (all trials: 16
    of MATLAB's 21). Without merging the local fit gives MATLAB's count.
    """
    import dataclasses

    trials, params, ref = _matlab_case(case)
    matlab = np.column_stack([ref["source_rows"], ref["source_cols"]])
    plan = plan_path(
        trials,
        params=dataclasses.replace(
            params,
            seed_fit=PlanParams.seed_fit,
            seed_merge_px=PlanParams.seed_merge_px,
        ),
    )
    mine = np.column_stack([plan.source_rows, plan.source_cols])
    apart = np.abs(matlab[:, None] - mine[None]).max(axis=2)
    assert len(mine) <= len(matlab)
    assert (apart.min(axis=1) <= 1).all() and (apart.min(axis=0) <= 1).all()
    unmerged = plan_path(
        trials,
        params=dataclasses.replace(params, seed_fit="local", seed_merge_px=0),
    )
    assert abs(unmerged.n_sources - len(matlab)) <= 1


def test_plans_written_before_the_seed_options_read_as_matlabs(
    tmp_path: Path, synthetic_plan: tuple[ExtractionPlan, dict]
) -> None:
    """A plan file without the seed fields reads back with MATLAB's seed fit.

    A plan file without the seed fields (written before they existed)
    reads back with MATLAB's seed fit and no merging, the settings it was
    made with; a current plan keeps its own.
    """
    import json

    import h5py

    plan, _ = synthetic_plan
    fn = tmp_path / "plan.h5"
    write_plan(fn, plan)
    assert read_plan(fn).params.seed_fit == plan.params.seed_fit
    with h5py.File(fn, "r+") as f:
        saved = json.loads(f.attrs["params"])  # a one-path plan: the root
        del saved["seed_fit"], saved["seed_merge_px"]
        f.attrs["params"] = json.dumps(saved)
    old = read_plan(fn).params
    assert (old.seed_fit, old.seed_merge_px) == ("matlab", 0.0)


def _cropped(trial: TrialImages, c0: int) -> TrialImages:
    """Return a trial whose registered image starts c0 columns later.

    The leftmost ROIs were deleted before it.

    Parameters
    ----------
    trial : TrialImages
        The trial to crop.
    c0 : int
        Number of columns cut off on the left.

    Returns
    -------
    TrialImages
        The cropped trial.
    """
    return TrialImages(trial.mean_im[:, c0:], trial.act_im[:, c0:], trial.peaks, trial.discard)


def test_frame_offsets_and_origins(tmp_path: Path) -> None:
    """Offsets are relative to the earliest start; origins come from the alignment files.

    Offsets are relative to the earliest start; unknown starts and a
    session without any give zero. Origins come from the alignment files'
    slap2/cropRow and cropCol; NaN without the file or the fields.
    """
    o = np.array([[115, 147], [115, 196], [NAN, NAN], [117, 285]])
    np.testing.assert_array_equal(frame_offsets(o, 4), [[0, 0], [0, 49], [0, 0], [2, 138]])
    assert not frame_offsets(None, 3).any()
    assert not frame_offsets(np.full((2, 2), NAN), 2).any()
    files = []
    for k, (row, col) in enumerate([(16.0, 203.0), (16.0, 252.0)]):
        f = tmp_path / f"t{k}.h5"
        with h5py.File(f, "w") as h:
            h["slap2/cropRow"] = np.array([[row]])
            h["slap2/cropCol"] = np.array([[col]])
        files.append(f)
    bare = tmp_path / "bare.h5"
    with h5py.File(bare, "w") as h:
        h["meanIM"] = np.zeros((2, 2))
    got = read_frame_origins(files + [None, bare, tmp_path / "missing.h5"])
    np.testing.assert_array_equal(got[:2], [[16, 203], [16, 252]])
    assert np.isnan(got[2:]).all()


def test_plan_places_trials_by_frame_origin(tmp_path: Path) -> None:
    """Trials whose registered images start elsewhere on the raster are placed by their start.

    Trials whose registered images start elsewhere on the raster (the
    ROIs changed) are placed by their start: their maps include the
    offset, the consensus images agree with those of the uncropped
    session, and the sources are found where every trial imaged them. The
    same origin in every trial changes nothing.
    """
    full = _synthetic_trials()
    p = PlanParams(peak_th=12.0)
    ref = plan_path(full, params=p)
    same = plan_path(full, params=p, frame_origins=np.tile([100.0, 200.0], (5, 1)))
    np.testing.assert_array_equal(same.shifts, ref.shifts)
    np.testing.assert_array_equal(same.act_im, ref.act_im)
    assert not same.frame_offset.any()

    c0 = 30
    trials = full[:3] + [_cropped(t, c0) for t in full[3:]]
    origins = np.array([[100, 200]] * 3 + [[100, 200 + c0]] * 2, float)
    plan = plan_path(trials, params=p, frame_origins=origins)
    np.testing.assert_array_equal(plan.frame_offset[:, 1], [0, 0, 0, c0, c0])
    assert not plan.frame_offset[:, 0].any()
    assert plan.shape == ref.shape
    np.testing.assert_array_equal(plan.valid_trials, np.arange(5))
    # the cropped trials' own images are read c0 columns to the left; the
    # consensus frame itself may sit a whole pixel or two elsewhere (it
    # follows the template), by the same amount for every trial
    d = plan.shifts + plan.frame_offset - ref.shifts
    g = np.round(np.median(d, axis=0)).astype(int)
    np.testing.assert_allclose(d, np.tile(g, (5, 1)), atol=0.15)
    assert np.abs(g).max() <= 2
    # aligned images: the cropped trials match the full ones where imaged
    want = np.roll(ref.mean_aligned[3, :, :, 0], tuple(-g), axis=(0, 1))
    got = plan.mean_aligned[3, :, :, 0]
    both = ~np.isnan(got) & ~np.isnan(want)
    both[:3], both[-3:], both[:, :3], both[:, -3:] = False, False, False, False
    assert both.sum() > 2000 and not both[:, : c0 - 5].any()
    np.testing.assert_allclose(got[both], want[both], rtol=0.02)
    # sources right of the columns that only three of five trials imaged
    right = ref.source_cols > c0 + 8
    assert right.sum() == 4
    found = np.column_stack([plan.source_rows, plan.source_cols])
    for r, c in zip(ref.source_rows[right], ref.source_cols[right]):
        assert np.hypot(found[:, 0] - (r - g[0]), found[:, 1] - (c - g[1])).min() <= 1.0
    assert (plan.source_cols > c0 - 3).all()
    # the plan file keeps the offsets
    f = tmp_path / "plan.h5"
    write_plan(f, plan)
    np.testing.assert_array_equal(read_plan(f).frame_offset, plan.frame_offset)
    assert read_plan(f).frame_offset.dtype == np.int64

    # a soma mask drawn on a cropped trial lands on the same tissue
    soma_full = np.zeros(ref.shape, bool)
    soma_full[36:45, 46:56] = True
    a = plan_path(trials, soma_mask=soma_full, params=p, frame_origins=origins)
    b = plan_path(
        trials,
        soma_mask=soma_full[:, c0:],
        soma_mask_trial=3,
        params=p,
        frame_origins=origins,
    )
    moved = np.round(b.shifts[3] + b.frame_offset[3]).astype(int)
    np.testing.assert_array_equal(b.soma_mask, np.roll(a.soma_mask, tuple(-moved), axis=(0, 1)))
