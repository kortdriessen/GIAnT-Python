"""Tests of SILo's one parameter set and the types shared by its stages."""

from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from giant_python.cli_silo import params_from_args
from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.extraction.raster.container import (
    read_container,
    read_subproblem,
    write_container,
)
from giant_python.extraction.raster.localization import (
    RasterLocalizationParams,
)
from giant_python.extraction.raster.plan import (
    PlanParams,
    group_sources,
    loader_warp,
)
from giant_python.extraction.raster.solver import SolverOptions
from giant_python.extraction.raster.solver_setup import (
    SolverParams,
    Subproblem,
)
from giant_python.extraction.raster.trial_data import (
    RigidShift,
    TrialData,
    TrialLoadParams,
)
from giant_python.io.hdf5 import write_matlab_value
from giant_python.models.params import (
    SiloExecution,
    SiloParams,
    resolve_silo_options,
)
from giant_python.pipeline.silo import _plan_hash, check_plan_seeding

# GIAnT-MATLAB's /params of a SLAP2 SILo run (main 5a0673b): name, MATLAB
# size and class. Values of the scalars are checked below.
# the settings that make SiloParams MATLAB's algorithm (the defaults differ
# from it in the footprint fit and the seed fit)
MATLAB_ALGORITHM = {
    "footprint_variance": "model",
    "seed_fit": "matlab",
    "seed_merge_px": 0.0,
    "valid_kernel": 3,
    "f0_im_trim_s": None,
    "variance_mode": "freshness",
    "snr_mode": "diagonal",
    "warp_interp": "linear",
}

MATLAB_FIELDS = {
    "Bfilter": ((25, 25, 3), np.float64),
    "Hfilter": ((9, 9), np.float64),
    "VIF": ((1, 1), np.float64),
    "activityChannel": ((1, 1), np.float64),
    "alignHz": ((1, 1), np.float64),
    "alignPatchPx": ((1, 1), np.float64),
    "allowAnnotationGUI": ((1, 1), np.int8),
    "analyzeHz": ((1, 1), np.float64),
    "baselineWindow_Ca_s": ((1, 1), np.float64),
    "baselineWindow_Glu_s": ((1, 1), np.float64),
    "baselineWindow_samps": ((1, 1), np.float64),
    "dXY": ((1, 1), np.float64),
    "debiasVariance": ((1, 1), object),
    "denoiseWindow_s": ((1, 1), np.float64),
    "denoiseWindow_samps": ((1, 1), np.float64),
    "discardInitial_s": ((1, 1), np.float64),
    "drawUserRois": ((1, 1), np.int8),
    "endTime": ((1, 1), object),
    "includeIntegrationROIs": ((1, 1), np.int8),
    "interTrialAlignment": ((1, 1), object),
    "isSLAP2": ((1, 1), np.int8),
    "k": ((1, 59), np.float64),
    "k2": ((1, 361), np.float64),
    "lambda": ((1, 1), np.float64),
    "minBaseline": ((1, 1), np.float64),
    "minKineticScore": ((1, 1), np.float64),
    "minPeakDistance": ((1, 1), np.float64),
    "motionThresh": ((1, 1), np.float64),
    "nWorkers": ((1, 1), np.float64),
    "nanThresh": ((1, 1), np.float64),
    "nmfIter": ((1, 1), np.float64),
    "numChannels": ((1, 1), np.float64),
    "peakMethod": ((1, 1), object),
    "peakth": ((1, 1), np.float64),
    "phi": ((1, 1), np.float64),
    "photonScale": ((1, 1), np.float64),
    "saveSubproblemsDir": ((1, 1), object),
    "selRadius": ((1, 1), np.float64),
    "sigma_px": ((1, 1), np.float64),
    "startTime": ((1, 1), object),
    "tau2_s": ((1, 1), np.float64),
    "tau2_samps": ((1, 1), np.float64),
    "tau_full": ((1, 1), np.float64),
    "tau_s": ((1, 1), np.float64),
    "validKernel": ((3, 3), np.int8),
    "wmfDeblendth": ((1, 1), np.float64),
    "wmfDip": ((1, 1), np.float64),
    "wmfPeakth": ((1, 1), np.float64),
}

MATLAB_VALUES = {
    "VIF": 1.67,
    "activityChannel": 1,
    "alignHz": 80,
    "alignPatchPx": 1500,
    "analyzeHz": 200,
    "baselineWindow_Glu_s": 4,
    "baselineWindow_samps": 800,
    "dXY": 3,
    "denoiseWindow_samps": 40,
    "lambda": 0.9,
    "minBaseline": 0.01,
    "minKineticScore": 0.2,
    "nanThresh": 0.33,
    "nmfIter": 2,
    "numChannels": 2,
    "peakth": 3,
    "photonScale": 25,
    "selRadius": 6,
    "tau2_samps": 30,
    "tau_full": 4.8,
    "wmfDeblendth": 8,
}


def test_defaults_are_matlabs_slap2_silo() -> None:
    """Check that derived stage parameters keep each stage's MATLAB defaults.

    The defaults hold aside from SiloParams' explicit SLAP2 Python defaults.
    """
    from dataclasses import replace

    p = SiloParams()
    assert replace(p.plan_params(), warp_interp="linear") == PlanParams()
    assert replace(p.load_params(), variance_mode="freshness") == (TrialLoadParams())
    assert replace(p.solver_params(), snr_mode="diagonal") == SolverParams()
    loc = p.localization_params(80.0)
    # peakth is 3 for SLAP2 in every stage (RasterLocalizationParams' own
    # default, 8, is MATLAB's for other recordings)
    assert loc.peak_th == 3.0
    assert replace(loc, peak_th=8.0) == RasterLocalizationParams()
    assert p.sel_radius == 6


def test_footprint_default_is_the_solvers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The footprint fit's default comes from the solver, not from here."""
    from dataclasses import fields

    from giant_python.extraction.raster import solver_setup

    assert SiloParams().footprint_variance == SolverParams.footprint_variance
    default = next(
        f.default for f in fields(solver_setup.SolverParams) if f.name == "footprint_variance"
    )
    assert SiloParams().solver_params().footprint_variance == default
    monkeypatch.setattr(solver_setup.SolverParams, "footprint_variance", "model")
    assert SiloParams().footprint_variance == "model"
    assert SiloParams(footprint_variance="fixed").footprint_variance == ("fixed")


def test_one_setting_reaches_every_stage() -> None:
    """A shared setting is passed to each stage that uses it."""
    p = SiloParams(sigma_px=1.5, nan_thresh=0.2, peak_th=4.0)
    assert p.plan_params().sigma_px == 1.5
    assert p.solver_params().sigma_px == 1.5
    assert p.localization_params(80).sigma_px == 1.5
    assert p.plan_params().nan_thresh == 0.2
    assert p.load_params().nan_thresh == 0.2
    assert p.localization_params(80).nan_thresh == 0.2
    assert p.localization_params(80).peak_th == 4.0
    assert SiloParams(localization_peak_th=8.0).localization_params(80).peak_th == 8.0
    assert p.localization_params(123.0).align_hz == 123.0
    net = SiloParams(localization_baseline="network", localization_variance_floor=False)
    assert net.localization_params(80).variance_floor is False


def test_to_matlab_has_matlabs_fields_types_and_values(tmp_path: Path) -> None:
    """Check that the struct of MATLAB's algorithm has MATLAB's schema.

    The struct is written as saveStructToH5 would.
    """
    m = SiloParams(**MATLAB_ALGORITHM).to_matlab(2, 80.0, 12, "a", "b")
    assert set(m) == set(MATLAB_FIELDS)
    path = tmp_path / "p.h5"
    with h5py.File(path, "w") as f:
        write_matlab_value(f, "params", m)
    with h5py.File(path) as f:
        g = f["params"]
        for name, (size, cls) in MATLAB_FIELDS.items():
            # h5py shows MATLAB's dimensions reversed
            assert g[name].shape == size[::-1], name
            if cls is object:
                assert g[name].dtype.kind == "O", name
            else:
                assert g[name].dtype == cls, name
        for name, value in MATLAB_VALUES.items():
            assert g[name][()].item() == pytest.approx(value), name
        assert g["debiasVariance"][()].item() == b"fixed"
        assert g["peakMethod"][()].item() == b"getactimpeaks"
        assert g["saveSubproblemsDir"][()].item() == b""
        assert g["isSLAP2"][()].item() == 1
        assert g["allowAnnotationGUI"][()].item() == 0
    sp = SolverParams()
    np.testing.assert_array_equal(m["k"], sp.k)
    np.testing.assert_array_equal(m["Bfilter"][:, :, 2], sp.bfilter[2])


def test_python_only_settings_are_recorded_when_not_matlabs() -> None:
    """MATLAB's algorithm has MATLAB's fields only.

    Other settings add one
    each, the defaults (fixed-variance footprint fit, local seed fit with
    merging, F0 images) too.
    """
    assert set(SiloParams(**MATLAB_ALGORITHM).to_matlab(2, 80.0)) == set(MATLAB_FIELDS)
    assert set(SiloParams().to_matlab(2, 80.0)) - set(MATLAB_FIELDS) == {
        "footprintVariance",
        "seedFit",
        "seedMergePx",
        "F0imTrim_s",
        "varianceMode",
        "snrMode",
        "warpInterp",
    }
    m = SiloParams(
        localization_baseline="network",
        trial_peaks=False,
        localization_peak_th=8.0,
        seed_fit="matlab",
        seed_merge_px=0.0,
        f0_im_trim_s=None,
        variance_mode="freshness",
        snr_mode="diagonal",
        warp_interp="linear",
    ).to_matlab(2, 80.0)
    assert m["footprintVariance"] == "fixed"
    assert m["localizationBaseline"] == "network"
    assert m["trialPeaks"] == np.bool_(False)
    assert m["localizationPeakth"] == 8.0
    assert set(m) - set(MATLAB_FIELDS) == {
        "footprintVariance",
        "localizationBaseline",
        "trialPeaks",
        "localizationPeakth",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma_px": 0},
        {"activity_channel": 0},
        {"activity_channel": 1.5},
        {"lam": -1},
        {"debias_variance": "other"},
        {"footprint_variance": "other"},
        {"localization_baseline": "other"},
        {"localization_null": "other"},
        {"trial_peaks": 1},
        {"min_frames": 0},
        {"nan_thresh": 1.1},
        {"localization_null_seed": -1},
        {"localization_null_seed": 1.5},
        {"localization_null_seed": True},
        # without the variance floor localization needs the network baseline
        {"localization_variance_floor": False},
        {"min_kinetic_score": float("nan")},
        # the solver needs a baseline window longer than the denoise window
        {"baseline_window_s": 0.1},
        {"seed_fit": "other"},
        {"peak_method": "other"},
        {"wmf_dip": -1},
        {"wmf_deblend_th": -np.inf},
        {"wmf_deblend_th": np.nan},
        {"seed_merge_px": -1.0},
        {"valid_kernel": 4},
        {"valid_kernel": 0},
        {"valid_kernel": -3},
        {"valid_kernel": 5.0},
        {"valid_kernel": True},
    ],
)
def test_invalid_values_are_rejected(kwargs: dict) -> None:
    """Values no stage can run with raise ValueError."""
    with pytest.raises(ValueError):
        SiloParams(**kwargs)


def test_wmf_thresholds_and_evidence() -> None:
    """WMF thresholds reach the plan and evidence judges every WMF seed."""
    p = SiloParams(
        peak_method="wmf",
        wmf_peak_th=4.0,
        wmf_dip=2.0,
        wmf_deblend_th=np.inf,
        min_source_event_rate=2.0,
    )
    pp = p.plan_params()
    assert pp.peak_method == "wmf"
    assert (pp.wmf_peak_th, pp.wmf_dip, pp.wmf_deblend_th) == (4, 2, np.inf)
    assert p.evidence_test and p.evidence_judge_below is None
    assert replace(p, peak_method="getactimpeaks").evidence_judge_below == 5


def test_wmf_hash_only_depends_on_active_seed_settings() -> None:
    """The original plan hash survives and every WMF threshold affects WMF."""
    session = SimpleNamespace(n_trials=0)
    default = SiloParams()
    wmf = replace(default, peak_method="wmf")

    def plan_hash(params: SiloParams) -> str:
        """Hash a plan without any input file identities.

        Parameters
        ----------
        params : SiloParams
            The settings to hash.

        Returns
        -------
        str
            The plan's settings hash.
        """
        return _plan_hash(session, params, 0, None, None)

    old = "c8097bb03c1ece9987cd0a5904b474785926cde36403f8b886cb65e862939996"
    assert plan_hash(default) == old  # measured at 98faf75
    assert plan_hash(wmf) != old
    for key in ("wmf_peak_th", "wmf_dip", "wmf_deblend_th"):
        changed = {key: getattr(wmf, key) + 1}
        assert plan_hash(replace(default, **changed)) == old
        assert plan_hash(replace(wmf, **changed)) != plan_hash(wmf)


def test_collect_checks_wmf_settings_against_the_saved_plan() -> None:
    """Collection uses the same method and active thresholds as the plan."""
    p = SiloParams(peak_method="wmf")
    plan = SimpleNamespace(params=p.plan_params())
    check_plan_seeding("plan", plan, p)
    with pytest.raises(ValueError, match="peak_method='wmf'"):
        check_plan_seeding("plan", plan, SiloParams())
    for name in ("wmf_peak_th", "wmf_dip", "wmf_deblend_th"):
        with pytest.raises(ValueError, match=name):
            check_plan_seeding("plan", plan, replace(p, **{name: 10.0}))


def test_collect_suggests_parseable_infinite_wmf_threshold() -> None:
    """The collection recovery setting parses when deblending was off."""
    p = SiloParams(peak_method="wmf", wmf_deblend_th=np.inf)
    plan = SimpleNamespace(params=p.plan_params())
    with pytest.raises(ValueError, match="wmf_deblend_th") as exc:
        check_plan_seeding("plan", plan, replace(p, wmf_deblend_th=8))
    suggested = str(exc.value).rsplit("--set ", 1)[1]
    recovered = params_from_args(Namespace(set=["peak_method=wmf", suggested]))
    check_plan_seeding("plan", plan, recovered)


def test_alignment_modes() -> None:
    """The three across-trial alignments are accepted and reach the plan stage.

    Others are rejected. The patch size counts in the plan's
    settings only when it is not the default (plans made before it was a
    field stay current).
    """
    for mode in ("rigid", "affine", "patchwise"):
        p = SiloParams(inter_trial_alignment=mode, align_patch_px=1200)
        assert p.plan_params().inter_trial_alignment == mode
        assert p.plan_params().align_patch_px == 1200
    with pytest.raises(ValueError, match="inter_trial_alignment"):
        SiloParams(inter_trial_alignment="elastic")
    assert "align_patch_px" not in SiloParams().stage_settings("plan")
    assert SiloParams(align_patch_px=1000).stage_settings("plan")["align_patch_px"] == 1000
    assert SiloParams().stage_settings("localize") == SiloParams(
        inter_trial_alignment="patchwise"
    ).stage_settings("localize")


def test_stage_settings_change_only_with_their_fields() -> None:
    """A solver setting changes the solve stage's settings only."""
    a, b = SiloParams(), SiloParams(lam=0.5)
    for stage in ("localize", "plan", "prepare", "collect"):
        assert a.stage_settings(stage) == b.stage_settings(stage)
    assert a.stage_settings("solve") != b.stage_settings("solve")
    assert a.stage_settings("plan") != SiloParams(peak_th=4.0).stage_settings("plan")
    # the frames a trial keeps reach the prepare stage through solver_sd
    # alone (its average of the network's variance over the kept frames)
    for sd in (False, True):
        p_net = SiloParams(baseline_mode="fit_from", solver_sd=sd)
        for change in ({"motion_thresh": 3.0}, {"discard_initial_s": 0.5}):
            other = replace(p_net, **change)
            same = p_net.stage_settings("prepare") == other.stage_settings("prepare")
            assert same is not sd
    with pytest.raises(ValueError):
        a.stage_settings("other")


def test_seed_fit_settings_reach_the_plan_and_keep_old_hashes() -> None:
    """The seed fit's defaults (local fits, merging within 1.5 px) are the plan stage's.

    They reach the plan and the per-trial peaks' stage and
    are in those stages' settings, so outputs made with MATLAB's fit (the
    behaviour before the options existed) are not current. Asking for
    MATLAB's fit leaves those stages' settings as they were then.
    """
    a = SiloParams()
    assert (
        (a.seed_fit, a.seed_merge_px)
        == (
            PlanParams.seed_fit,
            PlanParams.seed_merge_px,
        )
        == ("local", 1.5)
    )
    assert (a.plan_params().seed_fit, a.plan_params().seed_merge_px) == (
        "local",
        1.5,
    )
    matlab = SiloParams(seed_fit="matlab", seed_merge_px=0.0)
    for stage in ("localize", "plan"):
        assert a.stage_settings(stage)["seed_fit"] == "local"
        assert a.stage_settings(stage)["seed_merge_px"] == 1.5
        assert "seed_fit" not in matlab.stage_settings(stage)
        assert "seed_merge_px" not in matlab.stage_settings(stage)
    for stage in ("prepare", "solve", "collect"):
        assert a.stage_settings(stage) == matlab.stage_settings(stage)
    m = a.to_matlab(2, 80.0)
    assert (m["seedFit"], m["seedMergePx"]) == ("local", 1.5)
    assert "seedFit" not in matlab.to_matlab(2, 80.0)


def test_valid_kernel_is_one_setting_for_plan_and_solver() -> None:
    """The footprint support reaches the plan's zones and the solver together.

    The default is 5 x 5, one default for the three types; 3 (MATLAB's)
    leaves every stage's settings as before the setting existed, so outputs
    made then stay current with it; another value changes the plan's and
    the solve's only; the saved params struct records validKernel at its
    size.
    """
    a, b = SiloParams(valid_kernel=3), SiloParams()
    assert b.valid_kernel == PlanParams.valid_kernel == 5
    assert b.valid_kernel == SolverParams.valid_kernel
    assert a.plan_params().valid_kernel == a.solver_params().valid_kernel == 3
    assert b.plan_params().valid_kernel == b.solver_params().valid_kernel == 5
    assert a.plan_params().zone_radius == 3
    assert b.plan_params().zone_radius == 4
    for stage in ("localize", "plan", "prepare", "solve", "collect"):
        assert "valid_kernel" not in a.stage_settings(stage)
    for stage in ("localize", "prepare", "collect"):
        assert a.stage_settings(stage) == b.stage_settings(stage)
    for stage in ("plan", "solve"):
        assert b.stage_settings(stage) == {
            **a.stage_settings(stage),
            "valid_kernel": 5,
        }
    ma, mb = a.to_matlab(2, 80.0), b.to_matlab(2, 80.0)
    assert set(ma) == set(mb)  # validKernel is MATLAB's own field
    np.testing.assert_array_equal(ma["validKernel"], np.ones((3, 3), bool))
    np.testing.assert_array_equal(mb["validKernel"], np.ones((5, 5), bool))


def test_execution_options() -> None:
    """Execution options validate and give the solver's options."""
    e = SiloExecution(device="cuda", dtype="float32", batch_bytes=1e8)
    assert e.solver_options() == SolverOptions(device="cuda", dtype="float32", batch_bytes=1e8)
    for bad in (
        {"solver_threads": 0},
        {"device": "gpu"},
        {"device": "cudax"},
        {"device": "cuda:"},
        {"device": "cuda:-1"},
        {"loader_device": "cpu:0"},
        {"dtype": "float16"},
        {"batch_bytes": -1.0},
        {"overwrite": 1},
    ):
        with pytest.raises(ValueError):
            SiloExecution(**bad)
    assert SiloExecution(device="cuda:1").device == "cuda:1"
    p, e = resolve_silo_options({"lam": 0.5}, {"workers": 2})
    assert p.lam == 0.5 and e.workers == 2
    with pytest.raises(TypeError):
        resolve_silo_options({"nWorkers": 2})


def _trial(sel: np.ndarray, n_frames: int = 30, seed: int = 0) -> TrialData:
    """Build a trial with random data at the selected pixels of sel.

    Parameters
    ----------
    sel : np.ndarray
        Boolean mask of the selected pixels, (rows, cols).
    n_frames : int
        Number of frames.
    seed : int
        Seed of the random generator.

    Returns
    -------
    TrialData
        The trial, with random data at the selected pixels.
    """
    rng = np.random.default_rng(seed)
    cols, rows = np.nonzero(sel.T)
    rc = np.stack([rows, cols], 1)
    return TrialData(
        y=rng.random((2, rows.size, n_frames)).astype(np.float32),
        finv=(1 + rng.random((rows.size, n_frames))).astype(np.float32),
        frame_lines=np.arange(1, n_frames + 1),
        motion_r=np.zeros(n_frames),
        motion_c=np.zeros(n_frames),
        discard=np.zeros(n_frames, bool),
        global_f=rng.random((2, n_frames)),
        roi_f=np.zeros((0, 2, n_frames)),
        roi_fsvd=np.zeros((0, 2, n_frames)),
        pixel_rc=rc,
        trial_rc=rc.astype(float),
        photon_scale=25.0,
    )


def test_plan_groups_container_and_solver_share_one_type(tmp_path: Path) -> None:
    """A plan group's subproblem equals the container's: the solver's type."""
    shape = (20, 24)
    rows, cols = np.array([5, 6, 14]), np.array([5, 8, 17])
    sel = np.zeros(shape, bool)
    for r, c in zip(rows, cols):
        sel[max(r - 4, 0) : r + 5, max(c - 4, 0) : c + 5] = True
    groups = group_sources(rows, cols, sel, zone_radius=3, sel_radius=6)
    assert len(groups) == 2
    trial = _trial(sel)
    direct = [g.subproblem(trial.y, trial.finv) for g in groups]
    assert all(isinstance(s, Subproblem) for s in direct)
    path = tmp_path / "c.h5"
    write_container(
        path,
        trial,
        np.stack([rows, cols], 1),
        [g.pixels for g in groups],
        [g.sources for g in groups],
        shape,
    )
    container = read_container(path)
    for k, sub in enumerate(direct):
        for got in (container.subproblem(k), read_subproblem(path, k)):
            assert isinstance(got, Subproblem)
            for name in ("y", "finv", "sel", "sources_rc", "pixels"):
                np.testing.assert_array_equal(getattr(got, name), getattr(sub, name))
            np.testing.assert_array_equal(got.sources, sub.sources)
            assert (got.row0, got.col0) == (sub.row0, sub.col0)


def test_loader_warp() -> None:
    """A shift reaches the loader as a RigidShift.

    An affine map reaches it as a
    function of zero-based coordinates; an unaligned trial raises.
    """
    warp = TrialWarp.from_shifts(np.array([[1.5, -2.0], [np.nan, np.nan]]))
    w = loader_warp(warp, 0)
    assert w == RigidShift(1.5, -2.0)
    with pytest.raises(ValueError):
        loader_warp(warp, 1)
    affine = np.array([[[1.0, 0.1, 0.5], [0.0, 1.0, -1.0]]])
    warp = TrialWarp(affine)
    f = loader_warp(warp, 0)
    r, c = f(np.array([2.0]), np.array([3.0]))
    np.testing.assert_allclose(r, [2 + 0.3 + 0.5])
    np.testing.assert_allclose(c, [3 - 1.0])
