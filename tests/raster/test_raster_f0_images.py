"""Tests of SILo's per-trial F0 images (f0_im_trim_s).

Covers the frames they average, the solver's per-subproblem image, results
files, assembly over subproblems and the summaries (GIAnT-MATLAB's spine-size
branch).
"""

import argparse
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from giant_python.cli_silo import params_from_args
from giant_python.extraction.raster.results import (
    TrialOutcome,
    TrialRecord,
    _same,
    read_results,
    write_results,
)
from giant_python.extraction.raster.solver import (
    SolverOptions,
    SubproblemResult,
    assemble_results,
    solve_subproblem,
)
from giant_python.extraction.raster.solver_setup import Subproblem, f0_image_frames
from giant_python.extraction.raster.summary import PathResult, write_summaries
from giant_python.models.params import SiloParams
from giant_python.spine.summary_io import RunSummary

from .test_raster_solver import (
    PARAMS,
    _placed,
    _result,
    fixture,  # noqa: F401 (a pytest fixture)
)
from .test_raster_summary import N_TRIALS, C, H, W, alignment, make_plan
from .test_raster_summary import outcome as summary_outcome


def test_f0_image_frames_trim_the_kept_frames() -> None:
    """Kept frames less the trim at each end.

    All kept frames when the trim leaves none; no trim keeps every kept frame.
    """
    discard = np.zeros(20, bool)
    discard[[5, 6]] = True
    fr = f0_image_frames(discard, 0.02, 200.0)  # 4 frames each end
    want = ~discard
    want[:4] = want[16:] = False
    np.testing.assert_array_equal(fr, want)
    np.testing.assert_array_equal(f0_image_frames(discard, 0.0, 200), ~discard)
    # a trial too short for the trim is averaged whole (its kept frames)
    np.testing.assert_array_equal(f0_image_frames(discard, 1.0, 200), ~discard)
    assert not f0_image_frames(np.ones(5, bool), 0.0, 200).any()
    # half a frame rounds up (MATLAB's round, the spine readout's trim)
    fr = f0_image_frames(np.zeros(20, bool), 0.0125, 200.0)  # 2.5 frames
    assert fr[3:17].all() and not fr[:3].any() and not fr[17:].any()


def test_solver_averages_its_final_baseline(
    fixture: tuple[Subproblem, dict[str, np.ndarray]],  # noqa: F811
) -> None:
    """The F0 image is the final baseline averaged over the given frames.

    The final baseline is as kept with keep_baseline; averaged per channel and
    pixel.
    """
    sub, _ = fixture
    n_t = sub.y.shape[2]
    frames = np.zeros(n_t, bool)
    frames[n_t // 5 : 4 * n_t // 5] = True
    frames[::7] = False
    r = solve_subproblem(
        replace(sub, f0_frames=frames),
        PARAMS,
        SolverOptions(keep_baseline=True),
    )
    assert r.f0_image.shape == (sub.y.shape[0], sub.y.shape[1])
    np.testing.assert_allclose(r.f0_image, r.baseline[:, :, frames].mean(axis=2), rtol=1e-12)
    assert solve_subproblem(sub, PARAMS).f0_image is None
    with pytest.raises(ValueError, match="f0_frames has"):
        solve_subproblem(replace(sub, f0_frames=frames[:-1]), PARAMS)


def _with_image(result: SubproblemResult, image: npt.ArrayLike) -> SubproblemResult:
    """Return result with an F0 image.

    Returns
    -------
    SubproblemResult
        A copy of result whose f0_image is image as a float array.
    """
    return replace(result, f0_image=np.asarray(image, float))


def test_assembly_averages_shared_pixels() -> None:
    """Pixels held by several subproblems get the mean of their images.

    In movie units; pixels held by none are NaN; without an image in every
    subproblem there is none.
    """
    subs = [_placed([0, 1, 4], [2], 6), _placed([2, 4], [0, 3], 6)]
    a = _with_image(_result(3, 1, 6, 1.0), [[1, 2, 3], [4, 5, 6]])
    b = _with_image(_result(2, 2, 6, 2.0), [[10, 20], [30, 40]])
    t = assemble_results(subs, [a, b], 6, 5, photon_scale=25.0)
    want = np.full((2, 6), np.nan)
    want[:, [0, 1]] = [[1, 2], [4, 5]]
    want[:, 2] = [10, 30]
    want[:, 4] = [(3 + 20) / 2, (6 + 40) / 2]
    np.testing.assert_allclose(t.f0_image, 25.0 * want)
    t2 = assemble_results(subs, [a, _result(2, 2, 6, 2.0)], 6, 5, photon_scale=25.0)
    assert t2.f0_image is None
    with pytest.raises(ValueError, match="f0_image is"):
        assemble_results(subs, [a, _with_image(b, [[1, 2, 3]])], 6, 5, photon_scale=25.0)


def _record(n_t: int = 6) -> TrialRecord:
    """Build a trial record of n_t frames.

    Returns
    -------
    TrialRecord
        A record of n_t frames with zero fluorescence, no ROIs and no discarded frames.
    """
    return TrialRecord(
        frame_lines=np.arange(n_t) + 1,
        discard=np.zeros(n_t, bool),
        global_f=np.zeros((2, n_t)),
        roi_f=np.zeros((0, 2, n_t)),
        roi_fsvd=np.zeros((0, 2, n_t)),
    )


def test_results_files_keep_the_image(tmp_path: Path) -> None:
    """The image goes into the results file and back.

    A result without one reads back without one, and the two do not count as
    equal.
    """
    a = _with_image(_result(3, 1, 6, 1.0), [[1, 2, 3], [4, 5, 6]])
    b = _result(3, 1, 6, 1.0)
    attrs = {"n_subproblems": 2, "n_pixels": 6, "n_sources": 5}
    path = write_results(
        tmp_path / "r.h5",
        _record(),
        {0: (np.array([0, 1, 4]), np.array([2]), a), 1: ([2, 3, 5], [0], b)},
        attrs,
    )
    back = read_results(path).results
    np.testing.assert_array_equal(back[0][2].f0_image, a.f0_image)
    assert back[1][2].f0_image is None
    with h5py.File(path) as f:
        assert "f0_image" in f["subproblems/0"]
        assert "f0_image" not in f["subproblems/1"]
    assert _same(back[0], (np.array([0, 1, 4]), np.array([2]), a))
    assert not _same(back[0], (np.array([0, 1, 4]), np.array([2]), b))


def _f0_outcome(t: int, n_px: int, scale: float) -> TrialOutcome:
    """Build the summary tests' trial outcome with an F0 image.

    The analysis channel c of pixel p holds scale * (100 c + p + 1).

    Returns
    -------
    TrialOutcome
        The summary tests' outcome for trial t and n_px pixels, with that F0 image
        set on its activity.
    """
    out = summary_outcome(t, n_px)
    img = scale * (100.0 * np.arange(C)[:, None] + np.arange(n_px)[None, :] + 1)
    out.activity.f0_image = img
    return out


def test_summaries_hold_the_f0_images(tmp_path: Path) -> None:
    """The summaries hold the per-trial F0 images and the user ROIs' F0.

    The per-trial F0 images (file channel order, NaN outside the selected
    pixels and for trials without one), their mean over trials and the user
    ROIs' F0 with coverage, in MATLAB's layout, read back by the spine
    readout's reader.
    """
    plan = make_plan()
    n_px = plan.n_pixels
    result = PathResult(
        plan=plan,
        trials=[None, _f0_outcome(1, n_px, 1.0), _f0_outcome(2, n_px, 2.0)],
        alignment=[None, alignment(1), alignment(2)],
        roi_labels=["spine01", "soma"],
        roi_masks=[np.eye(H, W, dtype=bool), np.ones((H, W), bool)],
    )
    params = SiloParams(activity_channel=2).to_matlab(C, 80.0, 1, "a", "b")
    exp = tmp_path / "experiment_summary.h5"
    per = tmp_path / "per_trial_summary.h5"
    write_summaries(exp, per, [result], params, N_TRIALS, C, 2)
    rows, cols = plan.selected_pixels()
    # activity channel 2 is analysis channel 0
    want = np.full((N_TRIALS, H, W, C), np.nan)
    for t, scale in ((1, 1.0), (2, 2.0)):
        want[t, rows, cols, 1] = scale * (np.arange(n_px) + 1)
        want[t, rows, cols, 0] = scale * (100 + np.arange(n_px) + 1)
    with h5py.File(per) as f:
        g = f["Path1"]
        raw = g["visualizations/per_trial_F0_im"]
        assert raw.dtype == np.float32
        assert raw.shape == g["visualizations/per_trial_mean_im"].shape
        np.testing.assert_allclose(raw[()].T[:, :, 0].transpose(0, 2, 3, 1), want)
        roi = g["user_rois/per_trial_F0"][()].T  # rois, channels, trials
        cov = g["user_rois/per_trial_F0_coverage"][()].T  # rois, trials
    with h5py.File(exp) as f:
        f0_im = f["Path1/visualizations/F0_im"][()].T[:, 0]  # C, H, W
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(want[1:], axis=0).transpose(2, 0, 1)
    np.testing.assert_allclose(f0_im, mean)
    eye = np.eye(H, W, dtype=bool)
    for r, mask in enumerate((eye, np.ones((H, W), bool))):
        for t in range(N_TRIALS):
            vals = want[t][mask]  # pixels, channels
            if t == 0:
                assert np.isnan(roi[r, :, t]).all() and cov[r, t] == 0
                continue
            np.testing.assert_allclose(roi[r, :, t], np.nanmean(vals, 0))
            assert cov[r, t] == pytest.approx(np.isfinite(vals[:, 1]).mean())
    run = RunSummary(tmp_path)
    for c in range(C):
        np.testing.assert_allclose(run.per_trial_images(1, "per_trial_F0_im", c), want[..., c])


def test_no_f0_images_without_them(tmp_path: Path) -> None:
    """Trials without F0 images give no F0 datasets."""
    plan = make_plan()
    n_px = plan.n_pixels
    result = PathResult(
        plan=plan,
        trials=[None, summary_outcome(1, n_px), summary_outcome(2, n_px)],
        alignment=[None, alignment(1), alignment(2)],
        roi_labels=["spine01", "soma"],
        roi_masks=[np.eye(H, W, dtype=bool), np.ones((H, W), bool)],
    )
    params = SiloParams(f0_im_trim_s=None).to_matlab(C, 80.0)
    exp, per = tmp_path / "e.h5", tmp_path / "p.h5"
    write_summaries(exp, per, [result], params, N_TRIALS, C, 1)
    with h5py.File(per) as f, h5py.File(exp) as g:
        assert "per_trial_F0_im" not in f["Path1/visualizations"]
        assert "per_trial_F0" not in f.get("Path1/user_rois", {})
        assert "F0_im" not in g["Path1/visualizations"]
        assert "F0imTrim_s" not in g["params"]


def test_trial_outcome_carries_the_image() -> None:
    """A trial's processed activity keeps the assembled F0 image."""
    from giant_python.extraction.raster.results import trial_outcome

    class File:
        """A results file in memory."""

        def __init__(self, results: dict, attrs: dict) -> None:
            """Hold the parts :func:`trial_outcome` reads."""
            self.record = _record()
            self.results = results
            self.attrs = attrs

    a = _with_image(_result(3, 1, 6, 1.0), [[1, 2, 3], [4, 5, 6]])
    attrs = {
        "n_subproblems": 1,
        "n_pixels": 3,
        "n_sources": 1,
        "photon_scale": 2.0,
        "container": "c",
        "container_hash": "h",
    }
    out = trial_outcome(
        [File({0: (np.arange(3), np.array([0]), a)}, attrs)],
        replace(PARAMS),
    )
    assert isinstance(out, TrialOutcome)
    np.testing.assert_allclose(out.activity.f0_image, 2.0 * a.f0_image)


def test_settings_and_options() -> None:
    """The trim is a solve-stage setting recorded only when F0 images are made.

    Results files made without them stay current then; the command line turns
    them off or sets the trim, not both.
    """
    assert "f0_im_trim_s" not in SiloParams(f0_im_trim_s=None).stage_settings("solve")
    assert SiloParams().stage_settings("solve")["f0_im_trim_s"] == 1.0
    assert SiloParams().to_matlab(2, 80.0)["F0imTrim_s"] == 1.0
    with pytest.raises(ValueError, match="f0_im_trim_s"):
        SiloParams(f0_im_trim_s=-1.0)

    def args(**kw: object) -> argparse.Namespace:
        """Build a namespace with the F0-image options.

        Returns
        -------
        argparse.Namespace
            The options f0_im_trim_s (None) and no_f0_images (False), overridden by
            kw.
        """
        return argparse.Namespace(**{"f0_im_trim_s": None, "no_f0_images": False, **kw})

    assert params_from_args(args()).f0_im_trim_s == 1.0
    assert params_from_args(args(no_f0_images=True)).f0_im_trim_s is None
    assert params_from_args(args(f0_im_trim_s=0.5)).f0_im_trim_s == 0.5
    with pytest.raises(ValueError, match="not both"):
        params_from_args(args(f0_im_trim_s=0.5, no_f0_images=True))


def test_results_without_images_assemble_without(tmp_path: Path) -> None:
    """Results of a run without F0 images give a trial without an image.

    Also for older files.
    """
    r = SubproblemResult(
        footprints=np.ones((2, 1)),
        events=np.zeros((2, 1, 6)),
        ls=np.zeros((2, 1, 6)),
        f0=np.ones((2, 1, 6)),
        snr=np.ones(1),
    )
    t = assemble_results([_placed([0, 1], [0], 6)], [r], 2, 1, 25.0)
    assert t.f0_image is None
