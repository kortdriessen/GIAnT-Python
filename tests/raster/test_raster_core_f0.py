"""Test each source's core baseline (f0_core, GIAnT-Python#50).

The tests cover the core and its baseline, their independence of the footprint's support, the
solver's output, results files, assembly and the summaries.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster.results import (
    TrialOutcome,
    TrialRecord,
    _same,
    read_results,
    trial_outcome,
    trial_shape,
    write_results,
)
from giant_python.extraction.raster.solver import (
    SolverOptions,
    SubproblemResult,
    assemble_results,
    solve_subproblem,
)
from giant_python.extraction.raster.solver_baseline import (
    core_mask,
    source_core_f0,
    source_f0,
)
from giant_python.extraction.raster.solver_setup import sel_coords
from giant_python.extraction.raster.summary import PathResult, write_summaries
from giant_python.io.experiment_summary import read_summary, write_summary
from giant_python.models.params import SiloParams

from .test_raster_solver import (
    PARAMS,
    SubproblemFixture,
    _placed,
    _result,
    fixture,  # noqa: F401 (a pytest fixture)
)
from .test_raster_summary import FRAMES, N_TRIALS, C, alignment, make_plan
from .test_raster_summary import outcome as summary_outcome


def _grid(n: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Return the rows and columns of an n x n crop, in column-major order.

    Returns
    -------
    rows : np.ndarray
        Row index of each pixel.
    cols : np.ndarray
        Column index of each pixel.
    """
    return sel_coords(np.ones((n, n), bool))


def _gaussian(
    rows: np.ndarray, cols: np.ndarray, centre: tuple[float, float], sigma: float
) -> np.ndarray:
    """Return a Gaussian profile (peak 1) at the pixels.

    Returns
    -------
    np.ndarray
        The profile's value at each pixel.
    """
    d2 = (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2
    return np.exp(-d2 / (2 * sigma**2))


def test_core_is_the_3x3_around_the_peak() -> None:
    """The core is the 3 x 3 around each footprint's peak pixel.

    It is cut by the crop's edge; half 0 is the peak alone; a footprint of zeros has none.
    """
    rows, cols = _grid(5)
    h = np.zeros((25, 3))
    h[:, 0] = _gaussian(rows, cols, (2, 2), 1.0)
    h[:, 1] = _gaussian(rows, cols, (0, 4), 1.0)  # a corner of the crop
    m = core_mask(h, rows, cols)
    want0 = (np.abs(rows - 2) <= 1) & (np.abs(cols - 2) <= 1)
    np.testing.assert_array_equal(m[:, 0], want0)
    np.testing.assert_array_equal(m[:, 1], (rows <= 1) & (cols >= 3))
    assert not m[:, 2].any()
    m0 = core_mask(h, rows, cols, half=0)
    assert m0[:, 0].sum() == 1 and m0[(rows == 2) & (cols == 2), 0].all()
    with pytest.raises(ValueError, match="footprint pixels"):
        core_mask(h[:-1], rows, cols)
    with pytest.raises(ValueError, match="half"):
        core_mask(h, rows, cols, half=-1)


def test_core_baseline_values() -> None:
    """The baseline summed over the core over the footprint's share in it.

    It is per frame; at half 0 the peak pixel's baseline over its weight; NaN for
    a source without a footprint.
    """
    rows, cols = _grid(5)
    rng = np.random.default_rng(0)
    h = np.zeros((25, 2))
    h[:, 0] = _gaussian(rows, cols, (2, 1), 1.2)
    h[:, 0] /= h[:, 0].sum()
    b = 10 + rng.random((25, 7))
    got = source_core_f0(h, b, rows, cols)
    m = (np.abs(rows - 2) <= 1) & (np.abs(cols - 1) <= 1)
    np.testing.assert_allclose(got[0], b[m].sum(0) / h[m, 0].sum())
    assert np.isnan(got[1]).all()
    pk = (rows == 2) & (cols == 1)
    np.testing.assert_allclose(source_core_f0(h, b, rows, cols, half=0)[0], b[pk][0] / h[pk, 0])


def test_core_dff_does_not_depend_on_the_support() -> None:
    """A source whose activity has a known profile is fitted with footprints of that profile.

    The footprints are cut to supports of different size: the least-squares dF
    over the core baseline is the same for every support (the core's dF/F),
    while dF over the footprint-weighted F0 falls as the footprint widens.
    """
    n = 15
    rows, cols = _grid(n)
    p = _gaussian(rows, cols, (7, 7), 1.6)  # the activity's profile
    b = np.full((n * n, 4), 50.0)  # baseline per pixel
    x = np.array([0.0, 100.0, 300.0, 50.0])  # activity, flux units of p
    y = b + np.outer(p / p.sum(), x)
    core = []
    weighted = []
    for radius in (1.5, 2.5, 4.0, 99.0):
        h = np.where((rows - 7) ** 2 + (cols - 7) ** 2 <= radius**2, p, 0.0)
        h = (h / h.sum())[:, None]
        ls = np.linalg.lstsq(h, y - b, rcond=None)[0][0]
        core.append(ls / source_core_f0(h, b, rows, cols)[0])
        weighted.append(ls / source_f0(h, b)[0])
    core, weighted = np.array(core), np.array(weighted)
    m = (np.abs(rows - 7) <= 1) & (np.abs(cols - 7) <= 1)
    want = x * (p[m].sum() / p.sum()) / b[m, 0].sum()  # true core dF/F
    np.testing.assert_allclose(core, np.broadcast_to(want, core.shape))
    assert np.all(np.diff(weighted[:, 2]) < 0)  # wider: lower


def test_solver_returns_the_core_baseline(fixture: SubproblemFixture) -> None:  # noqa: F811
    """The solver's core baseline is that of its final footprints and baseline, per channel."""
    sub, _ = fixture
    r = solve_subproblem(sub, PARAMS, SolverOptions(keep_baseline=True))
    n_ch, n_src, n_t = r.f0.shape
    assert r.f0_core.shape == (n_ch, n_src, n_t)
    rows, cols = sub.coords
    for c in range(n_ch):
        np.testing.assert_allclose(
            r.f0_core[c],
            source_core_f0(r.footprints, r.baseline[c], rows, cols),
            rtol=1e-12,
        )
    # on a real subproblem the core's dF/F is above the weighted one
    assert (np.nanmedian(r.f0_core[0], 1) < np.nanmedian(r.f0[0], 1)).all()


def _with_core(result: SubproblemResult, value: float) -> SubproblemResult:
    """Return result with a core baseline filled with value.

    Returns
    -------
    SubproblemResult
        A copy of the result with the core baseline set.
    """
    return replace(result, f0_core=np.full(result.f0.shape, float(value)))


def _record(n_t: int = 6) -> TrialRecord:
    """Return a trial record of n_t frames.

    Returns
    -------
    TrialRecord
        The record.
    """
    return TrialRecord(
        frame_lines=np.arange(n_t) + 1,
        discard=np.zeros(n_t, bool),
        global_f=np.zeros((2, n_t)),
        roi_f=np.zeros((0, 2, n_t)),
        roi_fsvd=np.zeros((0, 2, n_t)),
    )


def test_assembly_places_the_core_baseline() -> None:
    """Core baselines go to their sources in movie units.

    Without one in every subproblem the trial has none; a wrong shape is refused.
    """
    subs = [_placed([0, 1, 4], [2], 6), _placed([2, 3], [0, 3], 6)]
    a = _with_core(_result(3, 1, 6, 1.0), 7.0)
    b = _with_core(_result(2, 2, 6, 2.0), 9.0)
    t = assemble_results(subs, [a, b], 5, 5, photon_scale=25.0)
    assert t.f0_core.shape == t.f0.shape
    np.testing.assert_allclose(t.f0_core[:, 2], 25.0 * 7.0)
    np.testing.assert_allclose(t.f0_core[:, [0, 3]], 25.0 * 9.0)
    assert np.isnan(t.f0_core[:, [1, 4]]).all()
    t2 = assemble_results(subs, [a, _result(2, 2, 6, 2.0)], 5, 5, photon_scale=25.0)
    assert t2.f0_core is None
    bad = replace(b, f0_core=np.ones((2, 2, 5)))
    with pytest.raises(ValueError, match="f0_core"):
        assemble_results(subs, [a, bad], 5, 5, photon_scale=25.0)


def test_results_files_keep_the_core_baseline(tmp_path: Path) -> None:
    """The core baseline goes into the results file and back, reaches the trial's activity.

    The trial's sizes say whether it is there; a
    result without one (older files) reads back without one.
    """
    a = _with_core(_result(3, 1, 6, 1.0), 4.0)
    b = _result(3, 1, 6, 1.0)
    attrs = {
        "n_subproblems": 1,
        "n_pixels": 3,
        "n_sources": 1,
        "photon_scale": 2.0,
        "container": "c",
        "container_hash": "h",
    }
    pa = write_results(
        tmp_path / "a.h5",
        _record(),
        {0: (np.arange(3), np.array([0]), a)},
        attrs,
    )
    pb = write_results(
        tmp_path / "b.h5",
        _record(),
        {0: (np.arange(3), np.array([0]), b)},
        attrs,
    )
    back = read_results(pa).results[0]
    np.testing.assert_array_equal(back[2].f0_core, a.f0_core)
    assert read_results(pb).results[0][2].f0_core is None
    with h5py.File(pa) as f, h5py.File(pb) as g:
        assert "f0_core" in f["subproblems/0"]
        assert "f0_core" not in g["subproblems/0"]
    assert _same(back, (np.arange(3), np.array([0]), a))
    assert not _same(back, (np.arange(3), np.array([0]), b))
    out = trial_outcome([read_results(pa)], PARAMS)
    np.testing.assert_allclose(out.activity.f0_core, 2.0 * a.f0_core)
    assert trial_shape([pa], PARAMS).has_core
    assert not trial_shape([pb], PARAMS).has_core
    assert trial_outcome([read_results(pb)], PARAMS).activity.f0_core is None


def _core_outcome(t: int, n_px: int) -> TrialOutcome:
    """Return the summary tests' trial outcome with a core baseline: F0 + 0.5.

    Returns
    -------
    TrialOutcome
        The trial outcome, with its activity's core baseline set.
    """
    out = summary_outcome(t, n_px)
    out.activity.f0_core = out.activity.f0 + 0.5
    return out


def _path(trials: list[tuple[int, Callable[[int, int], TrialOutcome]]]) -> PathResult:
    """Return a path result of the summary tests' plan with the given trials.

    Returns
    -------
    PathResult
        The path result.
    """
    plan = make_plan()
    return PathResult(
        plan=plan,
        trials=[None] + [f(t, plan.n_pixels) for t, f in trials],
        alignment=[None] + [alignment(t) for t, _ in trials],
    )


def test_summaries_hold_the_core_baseline(tmp_path: Path) -> None:
    """``sources/temporal/F0_core`` is beside F0, in the same layout.

    It is NaN in a trial whose results have none; read and written by the summary
    codec; absent when no trial has one.
    """
    params = SiloParams().to_matlab(C, 80.0)
    exp, per = tmp_path / "e.h5", tmp_path / "p.h5"
    result = _path([(1, _core_outcome), (2, summary_outcome)])
    write_summaries(exp, per, [result], params, N_TRIALS, C, 1)
    with h5py.File(exp) as f:
        g = f["Path1/sources/temporal"]
        assert g["F0_core"].shape == g["F0"].shape
        f0, core = g["F0"][()], g["F0_core"][()]
    n1 = FRAMES[1]
    np.testing.assert_allclose(core[:n1], f0[:n1] + 0.5)
    assert np.isnan(core[n1:]).all()
    summary = read_summary(exp)
    src = summary.paths[0].sources[0]
    np.testing.assert_allclose(src.f0_core, core[:, :, 0].T)
    copy = tmp_path / "copy.h5"
    write_summary(summary, copy)
    again = read_summary(copy).paths[0].sources[0]
    np.testing.assert_array_equal(again.f0_core, src.f0_core)
    exp2, per2 = tmp_path / "e2.h5", tmp_path / "p2.h5"
    plain = _path([(1, summary_outcome), (2, summary_outcome)])
    write_summaries(exp2, per2, [plain], params, N_TRIALS, C, 1)
    with h5py.File(exp2) as f:
        assert "F0_core" not in f["Path1/sources/temporal"]
    assert read_summary(exp2).paths[0].sources[0].f0_core is None
