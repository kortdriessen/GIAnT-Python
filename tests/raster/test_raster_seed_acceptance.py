"""Tests of the seed threshold set from the combined image's null.

That is seed_acceptance='null' (GIAnT-Python#51); also tests of the null
images that carry it from the localize stage to the plan stage.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from giant_python.extraction.raster.peaks import get_act_im_peaks, ordfilt3x3
from giant_python.extraction.raster.plan import (
    PlanParams,
    TrialImages,
    combined_activity_image,
    combined_null_image,
    plan_path,
)
from giant_python.extraction.raster.seeding import (
    candidate_statistic,
    null_background,
    null_threshold,
    seed_sources,
)
from giant_python.extraction.raster.stage_files import (
    read_localization,
    write_localization,
)
from giant_python.models.params import SiloParams


def _noise_field(
    rng: np.random.Generator, shape: tuple[int, int] = (120, 140), sigma: float = 1.3
) -> np.ndarray:
    """Smoothed Gaussian noise: a stand-in for a null activity image.

    Returns
    -------
    np.ndarray
        The noise image of the given shape.
    """
    return ndimage.gaussian_filter(rng.standard_normal(shape), sigma)


def test_candidate_statistic_is_the_seeding_rule() -> None:
    """Maxima whose second-largest neighbour exceeds a threshold are the candidates.

    They are exactly get_act_im_peaks' candidates.
    """
    rng = np.random.default_rng(0)
    im = _noise_field(rng)
    im[:3] = np.nan
    excl = np.zeros(im.shape, bool)
    excl[50:60, 50:60] = True
    rc, value = candidate_statistic(im, excl)
    th = np.quantile(value, 0.9)
    explored = im * ~excl
    with np.errstate(invalid="ignore"):
        cand = (ordfilt3x3(explored, 8) > th) & (explored == ordfilt3x3(explored, 9))
    mine = np.zeros(im.shape, bool)
    mine[tuple(rc[value > th].T)] = True
    np.testing.assert_array_equal(mine, cand)
    assert not excl[tuple(rc.T)].any()


def test_null_threshold_gives_the_expected_false_seeds() -> None:
    """A null threshold gives about the requested false candidates per field.

    A threshold set on one null field for 2 false candidates per field is
    crossed about twice per field on independent fields of the same noise; a
    lax target is read off the null, a strict one extrapolated.
    """
    rng = np.random.default_rng(1)
    fields = [_noise_field(rng) for _ in range(41)]
    (mu, sd), th, info = null_threshold(np.stack(fields[:4]), 2.0)
    assert info["extrapolated"] and info["draws"] == 4
    counts = [np.sum((candidate_statistic(f)[1] - mu) / sd > th) for f in fields[4:]]
    assert 1.0 < np.mean(counts) < 4.0
    _, th_lax, info_lax = null_threshold(fields[0], 200.0)
    assert not info_lax["extrapolated"]
    assert np.sum((candidate_statistic(fields[0])[1] - mu) / sd > th_lax) <= 210
    _, th_strict, _ = null_threshold(fields[0], 0.1)
    assert th_strict > th_lax
    with pytest.raises(ValueError):
        null_threshold(fields[0], 0.0)
    with pytest.raises(ValueError):
        null_threshold(np.zeros((20, 20)), 1.0)


def test_background_override() -> None:
    """The image's own median and robust SD as the background reproduce MATLAB's threshold.

    A doubled scale with half the threshold does too.
    """
    rng = np.random.default_rng(2)
    im = _noise_field(rng, (60, 60)) * 0.2
    for r, c in ((15, 15), (30, 44), (45, 20)):
        im[r - 2 : r + 3, c - 2 : c + 3] += 3 * np.exp(
            -np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2) / 2
        )
    v = im[np.isfinite(im)]
    mu = np.median(v)
    sd = np.median(np.abs(v - mu)) / 0.6741891400433162
    ref = get_act_im_peaks(im, 5.0, fit="local")
    same = get_act_im_peaks(im, 5.0, fit="local", background=(mu, sd))
    half = get_act_im_peaks(im, 2.5, fit="local", background=(mu, 2 * sd))
    np.testing.assert_allclose(same, ref)
    np.testing.assert_allclose(half, ref)
    assert ref.shape[0] == 3
    with pytest.raises(ValueError):
        get_act_im_peaks(im, 5.0, background=(0.0, 0.0))


def test_seed_sources_with_the_null() -> None:
    """acceptance='null' seeds at the null's threshold and reports it.

    It needs the null image.
    """
    rng = np.random.default_rng(3)
    im = _noise_field(rng, (80, 80))
    g = np.exp(-np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 4)
    im[37:44, 37:44] += 3.0 * g  # a source well above the noise (SD ~0.2)
    null = np.stack([_noise_field(rng, (80, 80)) for _ in range(2)])
    info = {}
    seeds = seed_sources(
        im,
        99.0,
        fit="local",
        acceptance="null",
        null_im=null,
        false_per_field=1.0,
        info=info,
    )
    bg, th, _ = null_threshold(null, 1.0)
    np.testing.assert_allclose(seeds, get_act_im_peaks(im, th, fit="local", background=bg))
    assert info["peak_th"] == pytest.approx(th) and info["draws"] == 2
    assert np.hypot(*(seeds[:, 1:3] - 40).T).min() < 1.0
    with pytest.raises(ValueError):
        seed_sources(im, 3.0, acceptance="null")
    with pytest.raises(ValueError):
        seed_sources(im, 3.0, acceptance="robust")
    info = {}
    seed_sources(im, 3.0, fit="local", info=info)
    assert info == {"peak_th": 3.0, "background": None}


def test_combined_null_is_combined_like_the_image() -> None:
    """Null images equal to the activity images combine to the combined activity image.

    Same scale, mask and median subtraction.
    """
    rng = np.random.default_rng(4)
    act = np.stack([np.abs(_noise_field(rng, (30, 40))) * 50 for _ in range(4)])
    act[1, :2] = np.nan
    im, _, _ = combined_activity_image(act, 0.33)
    null = combined_null_image(act[:, None], act, 0.33)
    assert null.shape == (1, 30, 40)
    np.testing.assert_allclose(null[0], im, equal_nan=True)


def _trials(
    rng: np.random.Generator,
    n: int = 3,
    shape: tuple[int, int] = (48, 52),
    null: bool = True,
) -> list[TrialImages]:
    """Trials of one structured mean image with noise activity images.

    Returns
    -------
    list of TrialImages
        n trials sharing a mean image, each with a noise activity image
        and, when null is true, a noise null image.
    """
    base = ndimage.gaussian_filter(rng.random(shape), 2) * 100 + 10
    out = []
    for _ in range(n):
        act = np.abs(_noise_field(rng, shape))
        act[20, 20] += 5
        nul = np.abs(_noise_field(rng, shape))[None] if null else None
        out.append(TrialImages(base[..., None] + rng.random(shape + (1,)), act, null_im=nul))
    return out


def test_plan_with_null_acceptance() -> None:
    """The plan seeds with the trials' null images and reports the threshold.

    Without null images it refuses.
    """
    rng = np.random.default_rng(5)
    trials = _trials(rng)
    det = {}
    p = PlanParams(
        seed_acceptance="null",
        seed_false_per_field=2.0,
        inter_trial_alignment="rigid",
    )
    plan = plan_path(trials, params=p, details=det)
    assert det["null_im"].shape == (1,) + plan.shape
    assert det["seed_info"]["draws"] == 1 and det["seed_info"]["background"]
    det0 = {}
    plan_path(trials, params=PlanParams(inter_trial_alignment="rigid"), details=det0)
    assert det0["seed_info"]["background"] is None and "null_im" not in det0
    with pytest.raises(ValueError, match="null images"):
        plan_path(_trials(rng, null=False), params=p)
    with pytest.raises(ValueError):
        PlanParams(seed_acceptance="robust")
    with pytest.raises(ValueError):
        PlanParams(seed_false_per_field=0)


def test_null_images_round_trip(tmp_path: Path) -> None:
    """Localization files keep the null images when given."""
    rng = np.random.default_rng(6)
    act = rng.random((6, 7))
    null = rng.random((2, 6, 7)).astype(np.float32)
    path = tmp_path / "loc.h5"
    write_localization(
        path,
        rng.random((6, 7, 1)),
        act,
        act,
        np.zeros(5, bool),
        None,
        {},
        None,
        null,
    )
    rec = read_localization(path)
    np.testing.assert_array_equal(rec.null_im, null)
    assert rec.attrs["null_im"] == 1
    np.testing.assert_array_equal(rec.trial_images().null_im, null)
    write_localization(path, rng.random((6, 7, 1)), act, act, np.zeros(5, bool), None, {})
    assert read_localization(path).null_im is None


def test_silo_params_null_acceptance() -> None:
    """The localization keeps null images exactly when the seeding needs them (unless set).

    Both need the bootstrap null; defaults leave the stage hashes and MATLAB's
    fields alone.
    """
    default = SiloParams()
    assert default.seed_acceptance == "image"
    assert default.localization_keep_null is False
    net = SiloParams(baseline_source="network", seed_acceptance="null")
    assert net.localization_keep_null is True
    assert net.plan_params().seed_acceptance == "null"
    assert "localization_keep_null" in net.stage_settings("localize")
    assert "seed_acceptance" in net.stage_settings("plan")
    assert "localization_keep_null" not in SiloParams(baseline_source="network").stage_settings(
        "localize"
    )
    m = net.to_matlab(2, 80.0)
    assert m["seedAcceptance"] == "null" and m["localizationKeepNull"]
    assert "seedAcceptance" not in default.to_matlab(2, 80.0)
    keep = SiloParams(baseline_source="network", localization_keep_null=True)
    assert keep.seed_acceptance == "image" and keep.localization_keep_null
    for bad in (
        {"seed_acceptance": "null"},  # no bootstrap null
        {
            "baseline_source": "network",
            "seed_acceptance": "null",
            "localization_keep_null": False,
        },
        {"baseline_source": "network", "seed_false_per_field": -1.0},
        {"baseline_source": "network", "seed_acceptance": "robust"},
    ):
        with pytest.raises(ValueError):
            SiloParams(**bad)


def test_silo_params_evidence_test() -> None:
    """The evidence test is off by default with MATLAB's baseline.

    It is on with the network's (min_source_event_rate 2 per minute) and
    reaches only the collect stage's settings when on.
    """
    default = SiloParams()
    assert default.min_source_snr == 0 and default.min_source_event_rate == 0
    assert "min_source_snr" not in default.stage_settings("collect")
    assert "min_source_event_rate" not in default.stage_settings("collect")
    net = SiloParams(baseline_source="network")
    assert net.min_source_snr == 0 and net.min_source_event_rate == 2.0
    assert net.stage_settings("collect")["min_source_event_rate"] == 2.0
    assert "min_source_event_rate" not in net.stage_settings("plan")
    on = SiloParams(min_source_snr=2.0, min_source_event_rate=1.5)
    assert on.stage_settings("collect")["min_source_snr"] == 2.0
    assert on.to_matlab(2, 80.0)["minSourceSNR"] == 2.0
    assert on.to_matlab(2, 80.0)["minSourceEventRate"] == 1.5
    for bad in ({"min_source_snr": -1.0}, {"min_source_event_rate": -1}):
        with pytest.raises(ValueError):
            SiloParams(**bad)


def test_seed_heights() -> None:
    """A source's seed height: the second-largest 3 x 3 value around its pixel.

    In robust SDs above the image's median (NaN left out).
    """
    from giant_python.extraction.raster.peaks import _MAD_SCALE
    from giant_python.extraction.raster.seeding import seed_heights

    rng = np.random.default_rng(3)
    im = rng.standard_normal((40, 50))
    mu = np.median(im)
    sigma = np.median(np.abs(im - mu)) / _MAD_SCALE
    im[10, 10], im[10, 11] = 50.0, 9.0 * sigma + mu  # second largest: 9 SDs
    im[0, 0], im[0, 1], im[1, 0], im[1, 1] = 40.0, 30.0, np.nan, np.nan
    h = seed_heights(im, np.array([10, 0, 25]), np.array([10, 0, 30]))
    # the planted values barely move the image's median and MAD
    vals = im[np.isfinite(im)]
    mu = np.median(vals)
    sigma = np.median(np.abs(vals - mu)) / _MAD_SCALE
    win = np.sort(im[24:27, 29:32].ravel())
    np.testing.assert_allclose(
        h, [(im[10, 11] - mu) / sigma, (30.0 - mu) / sigma, (win[-2] - mu) / sigma]
    )
    assert np.isnan(seed_heights(np.full((5, 5), np.nan), [2], [2])).all()
    assert np.isnan(seed_heights(np.ones((5, 5)), [2], [2])).all()


def test_silo_params_evidence_margin() -> None:
    """The evidence test judges sources seeded below peak_th + 2 by default.

    The margin enters the collect hash and the params struct only when the
    test is on, so MATLAB's settings keep both.
    """
    m = SiloParams()
    assert m.evidence_margin == 2.0 and not m.evidence_test
    assert "evidence_margin" not in m.stage_settings("collect")
    assert "evidenceMargin" not in m.to_matlab(2, 80.0)
    net = SiloParams(baseline_source="network")
    assert net.evidence_test and net.evidence_judge_below == 5.0
    assert net.stage_settings("collect")["evidence_margin"] == 2.0
    assert net.to_matlab(2, 80.0)["evidenceMargin"] == 2.0
    every = SiloParams(baseline_source="network", evidence_margin=None)
    assert every.evidence_judge_below is None
    assert every.to_matlab(2, 80.0)["evidenceMargin"] == np.inf
    assert every.stage_settings("collect") != net.stage_settings("collect")
    with pytest.raises(ValueError):
        SiloParams(evidence_margin=-1.0)
    # the null seed thresholds do not count in the image's robust SDs
    # above peak_th: the evidence test then judges every source
    for mode in ("null", "null_sd"):
        p = SiloParams(baseline_source="network", seed_acceptance=mode)
        assert p.evidence_test and p.evidence_judge_below is None


def test_null_sd_acceptance() -> None:
    """acceptance='null_sd' counts peak_th in robust SDs of the null.

    The plan and SiloParams accept it with the null images.
    """
    rng = np.random.default_rng(7)
    im = _noise_field(rng, (80, 80))
    g = np.exp(-np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 4)
    im[37:44, 37:44] += 3.0 * g
    null = 2.0 * _noise_field(rng, (80, 80))[None]
    info = {}
    seeds = seed_sources(im, 4.0, fit="local", acceptance="null_sd", null_im=null, info=info)
    bg = null_background(null)
    np.testing.assert_allclose(seeds, get_act_im_peaks(im, 4.0, fit="local", background=bg))
    assert info["background"] == pytest.approx(bg)
    with pytest.raises(ValueError):
        seed_sources(im, 4.0, acceptance="null_sd")
    det = {}
    plan_path(
        _trials(np.random.default_rng(8)),
        params=PlanParams(seed_acceptance="null_sd", inter_trial_alignment="rigid"),
        details=det,
    )
    assert det["null_im"].shape[0] == 1 and det["seed_info"]["background"]
    p = SiloParams(baseline_source="network", seed_acceptance="null_sd")
    assert p.localization_keep_null and p.plan_params().seed_acceptance == ("null_sd")


def test_amplitude_rule_pixel_keeps_sharp_peaks() -> None:
    """The 'pixel' amplitude rule keeps sharp peaks that MATLAB's test drops.

    MATLAB's final test (a 2 x 2 pixel mean of the Gaussian) drops a sharp
    peak whose own pixel is well above the threshold; 'pixel' keeps it, and
    drops a peak whose own pixel is below.
    """
    from giant_python.extraction.raster.peaks import _finish

    theta = np.array([[0.9, 10.0, 10.0, 0.3], [0.1, 20.0, 20.0, 0.3]])
    excl = np.zeros((30, 30), bool)
    assert _finish(theta, 0.22, excl, False).shape[0] == 0
    kept = _finish(theta, 0.22, excl, False, "pixel")
    np.testing.assert_allclose(kept[:, 1:3], [[9.0, 9.0]])
    with pytest.raises(ValueError):
        get_act_im_peaks(np.zeros((10, 10)), 3.0, amplitude_rule="area")
    with pytest.raises(ValueError):
        PlanParams(seed_amplitude_rule="area")
    p = SiloParams(seed_amplitude_rule="pixel")
    assert p.plan_params().seed_amplitude_rule == "pixel"
    assert "seed_amplitude_rule" in p.stage_settings("plan")
    assert "seed_amplitude_rule" not in SiloParams().stage_settings("plan")


def test_null_images_from_localization_and_empty_plans() -> None:
    """The in-memory adapter carries the localization's null images.

    A plan without valid trials has no seeds in the null modes too.
    """
    from types import SimpleNamespace

    rng = np.random.default_rng(9)
    null = rng.random((1, 6, 7))
    loc = SimpleNamespace(act_im=rng.random((6, 7)), peaks=None, info={"null": {"null_im": null}})
    trial = SimpleNamespace(mean_im=rng.random((6, 7, 1)), discard=np.zeros(4, bool), half_ims=None)
    np.testing.assert_array_equal(TrialImages.from_localization(loc, trial).null_im, null)
    loc.info = {}
    assert TrialImages.from_localization(loc, trial).null_im is None
    blank = [
        TrialImages(t.mean_im, np.full(t.act_im.shape, np.nan), null_im=t.null_im)
        for t in _trials(np.random.default_rng(10))
    ]
    plan = plan_path(
        blank,
        params=PlanParams(seed_acceptance="null", inter_trial_alignment="rigid"),
    )
    assert plan.valid_trials.size == 0 and plan.seeds.shape == (0, 4)


def test_trial_null_seeds_are_independent() -> None:
    """With kept null images every trial-path draws its own null movies.

    Distinct seeds, apart by more than a trial's draws; the default
    calibration's seed is not used for them.
    """
    from giant_python.pipeline.silo import trial_null_seed

    seeds = {trial_null_seed(0, d, t) for d in range(3) for t in range(200)}
    assert len(seeds) == 600
    s = sorted(seeds)
    assert min(np.diff(s)) >= 1000 and min(s) > 0
    assert trial_null_seed(7, 0, 0) == trial_null_seed(0, 0, 0) + 7


def test_pixel_rule_uses_the_fits_pixel_edges() -> None:
    """Beside a gap in the imaged columns the fits' pixel is wider.

    The 'pixel' rule integrates the same wider pixel.
    """
    from giant_python.extraction.raster.peaks import _finish, _pixel_bounds

    finite = np.ones((20, 20), bool)
    finite[:, 11:14] = False  # a gap of 3 columns right of column 10
    (ylo, yhi), (xlo, xhi) = _pixel_bounds(finite)
    np.testing.assert_allclose([ylo[5], yhi[5]], [5.5, 6.5])
    assert xhi[10] - xlo[10] == pytest.approx(2.5)  # midpoint to column 15
    theta = np.array([[0.3, 10.0, 11.4, 0.6]])  # 1-based centre in col 11
    excl = np.zeros((20, 20), bool)
    unit = _finish(theta, 0.22, excl, False, "pixel")
    wide = _finish(theta, 0.22, excl, False, "pixel", 0.0, ((ylo, yhi), (xlo, xhi)))
    assert unit.shape[0] == 0 and wide.shape[0] == 1


def test_trial_null_seeds_leave_room_for_many_draws() -> None:
    """With more draws than the default block, blocks widen.

    So no two trial-paths share a seed.
    """
    from giant_python.pipeline.silo import trial_null_seed

    draws = 2500
    used = set()
    for d in range(2):
        for t in range(4):
            s0 = trial_null_seed(0, d, t, draws)
            block = set(range(s0, s0 + draws))
            assert not block & used
            used |= block
