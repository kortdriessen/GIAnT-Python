"""SILo's stages and driver on a small synthetic session.

The registered movies and the raw data are stood in for: localization and
trial loading are replaced by functions that return synthetic images and
200 Hz data (with known sources), so that the stages' plumbing (files,
settings hashes, skipping, shards, assembly, summaries) is tested with the
real plan stage, solver, kinetics test and writers.
"""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from multiprocessing.synchronize import Lock
from pathlib import Path
from typing import NoReturn

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from giant_python.cli import build_parser, main
from giant_python.cli_silo import params_from_args, parse_numbers
from giant_python.extraction.raster import trial as trial_mod
from giant_python.extraction.raster import trial_data as trial_data_mod
from giant_python.extraction.raster.localization import RasterLocalization
from giant_python.extraction.raster.plan import read_plan
from giant_python.extraction.raster.results import read_results
from giant_python.extraction.raster.trial import RegisteredTrial
from giant_python.extraction.raster.trial_data import TrialAlignment, TrialData
from giant_python.io.hdf5 import load_struct_h5, save_struct_h5
from giant_python.models.params import SiloExecution, SiloParams
from giant_python.pipeline import silo, silo_collect, silo_solve
from giant_python.pipeline.silo_session import SiloSession

H, W = 24, 30
N_PATHS, N_TRIALS = 2, 3
SOURCES = np.array([[6, 7], [8, 9], [15, 20], [18, 8]])
FRAMES = {0: 260, 1: 240, 2: 60}  # trial 3 is too short to extract
SHIFTS = {0: (0, 0), 1: (1, -1), 2: (0, 1)}


def _blobs(
    amplitude: Sequence[float], sigma: float = 1.3, shift: tuple[int, int] = (0, 0)
) -> np.ndarray:
    """Build Gaussian blobs at the sources (moved into a trial's frame).

    Returns
    -------
    np.ndarray
        The image (H, W) with one blob per source, of the given amplitudes.
    """
    r, c = np.mgrid[:H, :W]
    img = np.zeros((H, W))
    for (sr, sc), a in zip(SOURCES, amplitude):
        img += a * np.exp(-((r - sr - shift[0]) ** 2 + (c - sc - shift[1]) ** 2) / (2 * sigma**2))
    return img


def fake_localize(
    moco_dir: str | Path,
    fn: str,
    num_channels: int,
    params: object = None,
    **kw: object,
) -> tuple[RasterLocalization, RegisteredTrial]:
    """Build the images of a localized trial (instead of reading its movie).

    Returns
    -------
    tuple of (RasterLocalization, RegisteredTrial)
        The trial's localization and its registered data, synthetic.
    """
    t = int(fn.split("T")[1][0]) - 1
    rng = np.random.default_rng(t)
    shift = SHIFTS[t]
    act = _blobs([30, 25, 40, 20], shift=shift) + rng.random((H, W))
    mean = np.stack([_blobs([5, 5, 5, 5], 3, shift) + 10, np.full((H, W), 4.0)], 2)
    loc = RasterLocalization(
        act_im=act,
        summary=act,
        peaks=None,
        valid=np.ones((H, W), bool),
    )
    half_ims = None
    if kw.get("half_ims"):  # two noisy halves, as the patchwise plan needs
        noise = 0.05 * rng.standard_normal((2,) + mean.shape)
        half_ims = (mean[None] + noise).astype(np.float32)
    reg = RegisteredTrial(
        movie=np.zeros((1, H, W), np.float32),
        var_factor=None,
        mean_im=mean.astype(np.float32),
        discard=np.zeros(50, bool),
        align_hz=80.0,
        half_ims=half_ims,
    )
    return loc, reg


def fake_load(
    dat_path: str | Path,
    first_line: float,
    last_line: float,
    alignment: TrialAlignment | str | Path,
    sel_pix: np.ndarray,
    warp: Callable,
    discard_frames: np.ndarray,
    mean_image: np.ndarray,
    roi_masks: Sequence[np.ndarray] = (),
    params: object = None,
    device: str = "cpu",
    dtype: npt.DTypeLike = np.float32,
) -> TrialData:
    """Build a trial at the selected pixels: baseline plus sources with events.

    Returns
    -------
    TrialData
        The synthetic trial at the pixels selected by sel_pix.
    """
    name = Path(dat_path).name
    t = int(name.split("TRIAL")[1][:6]) - 1
    d = int(name.split("DMD")[1][0]) - 1
    n = FRAMES[t]
    rng = np.random.default_rng(100 * d + t)
    cols, rows = np.nonzero(np.asarray(sel_pix).T)
    y = np.full((2, rows.size, n), 2.0)
    k = np.exp(-np.arange(30) / 4.8)
    for sr, sc in SOURCES:
        fp = np.exp(-((rows - sr) ** 2 + (cols - sc) ** 2) / (2 * 1.3**2))
        ev = (rng.random(n) < 0.03) * rng.uniform(2, 6, n)
        trace = np.convolve(ev, k)[:n]
        y[0] += fp[:, None] * trace[None]
    y = rng.poisson(y * 25) / 25.0
    return TrialData(
        y=y.astype(dtype),
        finv=np.ones((rows.size, n), dtype),
        frame_lines=np.arange(n) * 8 + 1 + 1000 * t,
        motion_r=np.zeros(n),
        motion_c=np.zeros(n),
        discard=np.arange(n) % 50 == 0,
        global_f=rng.random((2, n)),
        roi_f=rng.random((len(roi_masks), 2, n)),
        roi_fsvd=rng.random((len(roi_masks), 2, n)),
        pixel_rc=np.stack([rows, cols], 1),
        trial_rc=np.stack([rows, cols], 1).astype(float),
        photon_scale=25.0,
    )


def make_session(root: Path) -> Path:
    """Build the trial table, alignment files and empty movies and raw files.

    Returns
    -------
    Path
        The session's trial_table.h5.
    """
    moco, raw = root / "motion_correction", root / "raw"
    moco.mkdir(parents=True)
    raw.mkdir()
    fn = np.empty((N_PATHS, N_TRIALS), object)
    reg = np.empty_like(fn)
    adata = np.empty_like(fn)
    for d in range(N_PATHS):
        for t in range(N_TRIALS):
            fn[d, t] = f"x_DMD{d + 1}-TRIAL{t + 1:06d}.dat"
            stem = f"E1T{t + 1}DMD{d + 1}"
            reg[d, t] = f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.tif"
            adata[d, t] = f"{stem}_ALIGNMENTDATA.h5"
            (raw / fn[d, t]).write_bytes(b"")
            (moco / reg[d, t]).write_bytes(b"")
            n_ds = 6
            save_struct_h5(
                moco / adata[d, t],
                {
                    "numChannels": 2.0,
                    "alignHz": 80.0,
                    "DSframes": np.linspace(1, FRAMES[t] * 8, n_ds) + 1000 * t,
                    "motionDSr": np.linspace(0, 0.5, n_ds),
                    "motionDSc": np.linspace(0.2, 0, n_ds),
                    "slap2": {
                        "Z_depths": np.float32(-20.0),
                        "onlineMotionXshift": np.arange(n_ds, dtype=float),
                        "onlineMotionYshift": np.zeros(n_ds),
                        "onlineMotionZshift": np.zeros(n_ds),
                    },
                },
            )
    save_struct_h5(
        root / "trial_table.h5",
        {
            "datadr": str(raw),
            "savedr": str(root),
            "filename": fn,
            "slap2_info": {
                "first_line": np.ones((N_PATHS, N_TRIALS)),
                "last_line": np.full((N_PATHS, N_TRIALS), 2000.0),
            },
            "motion_correction": {
                "fn_reg_ds": reg,
                "fn_adata": adata,
                "registration_failed": np.zeros((N_PATHS, N_TRIALS), bool),
            },
        },
    )
    return root / "trial_table.h5"


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch in synthetic localization and loading, in this process."""
    monkeypatch.setattr(trial_mod, "localize_trial", fake_localize)
    monkeypatch.setattr(trial_data_mod, "load_trial", fake_load)


EX = SiloExecution(workers=1, solver_workers=1, solver_threads=1)
PARAMS = SiloParams(min_kinetic_score=0.0)


def seeds_file(root: Path) -> Path:
    """Write the sources as seeds of both paths (zero-based).

    The plan's own seeding is tested with the plan stage.

    Returns
    -------
    Path
        The seeds file in root.
    """
    from giant_python.extraction.raster.stage_files import write_seeds

    seeds = np.column_stack([
        np.full(len(SOURCES), 10.0),
        SOURCES,
        np.full(len(SOURCES), 1.3),
    ]).astype(float)
    path = root / "seeds.h5"
    write_seeds(path, {1: seeds, 2: seeds}, index_base=0)
    return path


def _seeds(session: SiloSession, root: Path) -> list:
    """Read the seeds of :func:`seeds_file` per path.

    Returns
    -------
    list
        Each path's seeds, zero-based.
    """
    from giant_python.extraction.raster.stage_files import read_seeds

    return read_seeds(seeds_file(root), session.n_paths)


def _data(path: Path) -> dict:
    """Read the solved arrays of a results file, by subproblem.

    Returns
    -------
    dict
        For each subproblem key, a dict of its footprints, events, ls,
        f0, snr and f0_image arrays.
    """
    r = read_results(path)
    return {
        k: {n: getattr(v[2], n) for n in ("footprints", "events", "ls", "f0", "snr", "f0_image")}
        for k, v in r.results.items()
    }


def _all_results(session: SiloSession) -> dict:
    """Collect every subproblem's arrays, keyed by (path, trial, subproblem).

    Returns
    -------
    dict
        The arrays of each subproblem, as from :func:`_data`.
    """
    out = {}
    for f in sorted(session.results_dir.glob("*.h5")):
        r = read_results(f)
        for k, v in _data(f).items():
            out[(r.attrs["path"], r.attrs["trial"], k)] = v
    return out


def _summary(path: Path) -> dict:
    """Read a summary file's datasets (params' times left out).

    Returns
    -------
    dict
        The file's datasets without params.
    """
    s = load_struct_h5(path)
    s.pop("params", None)
    return s


def _equal(a: dict, b: dict) -> None:
    """Check that nested dicts of arrays are equal (NaN equal)."""
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], dict):
            _equal(a[k], b[k])
        else:
            np.testing.assert_array_equal(a[k], b[k])


def test_streamed_and_staged_runs_agree(tmp_path: Path, fake: None) -> None:
    """The streaming driver, one job and three jobs give the same results.

    They also give the same
    summaries; reruns keep finished units.
    """
    table = make_session(tmp_path / "streamed")
    seeds = seeds_file(tmp_path)
    report = silo.run_silo(table, PARAMS, EX, seeds_file=seeds)
    s1 = SiloSession.open(table)
    assert s1.keep.all() and s1.num_channels == 2 and s1.align_hz == 80.0
    exp = s1.out_dir / "experiment_summary.h5"
    assert exp.exists() and (s1.out_dir / "per_trial_summary.h5").exists()
    assert report["total"] > 0
    # timings per trial-path: localization, and each trial's solve span
    assert len(report["localize_trials"]) == N_PATHS * N_TRIALS
    assert all(r["seconds"] > 0 for r in report["localize_trials"])
    loaded = [r for r in report["trials"] if "load" in r]
    assert loaded and all(0 <= r["submitted"] <= r["solved"] <= report["total"] for r in loaded)
    streamed = _all_results(s1)
    # every subproblem has its F0 image, and the summaries the trials' F0
    # images on the selected pixels of the extracted trials (not trial 3)
    assert all(v["f0_image"] is not None for v in streamed.values())
    per = load_struct_h5(s1.out_dir / "per_trial_summary.h5")
    plan = read_plan(s1.plan_file(0))
    f0 = np.asarray(per["Path1"]["visualizations"]["per_trial_F0_im"])
    assert f0.shape == np.shape(per["Path1"]["visualizations"]["per_trial_mean_im"])
    act = f0[:, 0, 0]  # trials, rows, cols (activity channel 1)
    for t in range(N_TRIALS):
        if t == 2:
            assert np.isnan(act[t]).all()
        else:
            np.testing.assert_array_equal(np.isfinite(act[t]), plan.sel)
            assert (act[t][plan.sel] > 0).all()
    exp_s = load_struct_h5(exp)
    assert "F0_im" in exp_s["Path1"]["visualizations"]
    # trial 3 is short: its results file has its record and no subproblems
    short = read_results(s1.results_file(0, 2))
    assert short.attrs["extracted"] == 0 and not short.results
    table_after = load_struct_h5(table)
    assert table_after["source_extraction"]["fn_raw"][0, 0].endswith(".dat")
    assert table_after["source_extraction"]["analysis_params"]["peakth"] == 3

    # rerun: everything is up to date
    mtime = s1.results_file(0, 0).stat().st_mtime_ns
    again = silo.run_silo(table, PARAMS, EX, seeds_file=seeds)
    assert again["localize_units"] == 0
    assert all("skipped" in t for t in again["trials"])
    assert s1.results_file(0, 0).stat().st_mtime_ns == mtime

    for machines in (1, 3):
        root = tmp_path / f"staged{machines}"
        s2 = SiloSession.open(make_session(root))
        silo.localize(s2, PARAMS, EX)
        silo.plan(s2, PARAMS, EX, seeds=_seeds(s2, tmp_path))
        prepared = silo.prepare(s2, PARAMS, EX)
        assert len(prepared) == N_PATHS * N_TRIALS
        jobs = silo_solve.dispatch(s2, PARAMS, machines, EX)
        assert len(jobs) == machines
        for job in jobs:
            silo_solve.solve_job(job, execution=EX)
        silo_collect.collect(s2, PARAMS, EX)
        staged = _all_results(s2)
        assert staged.keys() == streamed.keys()
        for key in staged:
            for name, value in staged[key].items():
                np.testing.assert_array_equal(value, streamed[key][name])
        _equal(_summary(s2.out_dir / "experiment_summary.h5"), _summary(exp))
        _equal(
            _summary(s2.out_dir / "per_trial_summary.h5"),
            _summary(s1.out_dir / "per_trial_summary.h5"),
        )
    many = list((tmp_path / "staged3" / "source_extraction" / "silo" / "results").glob("*_s*.h5"))
    assert many, "three jobs split a container into ranges"


def test_valid_kernel_through_the_run(tmp_path: Path, fake: None) -> None:
    """One footprint support for the whole run: streamed and staged runs at 5 agree.

    They differ from 3, and record it; a changed support redoes the
    plan; the stages after the plan refuse files made with another one.
    """
    import json
    from dataclasses import replace

    from giant_python.extraction.raster.container import read_container
    from giant_python.extraction.raster.plan import read_plan

    p5 = replace(PARAMS, valid_kernel=5)
    p3 = replace(PARAMS, valid_kernel=3)  # MATLAB's
    seeds = seeds_file(tmp_path)
    table = make_session(tmp_path / "streamed")
    silo.run_silo(table, p5, EX, seeds_file=seeds)
    s1 = SiloSession.open(table)
    streamed = _all_results(s1)
    assert read_plan(s1.plan_file(0)).params.valid_kernel == 5
    s = SiloSession.open(make_session(tmp_path / "staged"))
    silo.localize(s, p5, EX)
    silo.plan(s, p5, EX, seeds=_seeds(s, tmp_path))
    silo.prepare(s, p5, EX)
    c = read_container(s.container_file(0, 0), data=False)
    assert c.params["valid_kernel"] == 5
    # the solve and collect stages refuse another support
    with pytest.raises(ValueError, match="valid_kernel=5"):
        silo_solve.dispatch(s, p3, 1, EX)
    for job in silo_solve.dispatch(s, p5, 1, EX):
        silo_solve.solve_job(job, execution=EX)
    with pytest.raises(ValueError, match="valid_kernel=5"):
        silo_collect.collect(s, p3, EX)
    silo_collect.collect(s, p5, EX)
    staged = _all_results(s)
    assert staged.keys() == streamed.keys()
    for key in staged:
        for name, value in staged[key].items():
            np.testing.assert_array_equal(value, streamed[key][name])
    with h5py.File(s.out_dir / "experiment_summary.h5") as f:
        assert f["params"]["validKernel"].shape == (5, 5)
    record = json.loads((s.work_dir / "collect.json").read_text())
    assert record["valid_kernel"] == 5
    # a solver at 3 on these containers is refused before anything runs
    with pytest.raises(ValueError, match="--valid-kernel 5"):
        silo_solve.solve_containers(s, p3, EX)
    # a plan at 5 is refused by a prepare at 3; planning at 3 redoes it
    with pytest.raises(ValueError, match="valid_kernel=5"):
        silo.prepare(s, p3, EX)
    assert silo.plan(s, p3, EX, seeds=_seeds(s, tmp_path))[0]["file"]
    assert read_plan(s.plan_file(0)).params.valid_kernel == 3
    silo.prepare(s, p3, EX)
    silo_solve.solve_containers(s, p3, EX)
    three = _all_results(s)
    assert three.keys() == staged.keys()
    assert any(not np.array_equal(three[k]["footprints"], staged[k]["footprints"]) for k in staged)


def test_settings_change_redoes_units(tmp_path: Path, fake: None) -> None:
    """A changed solver setting redoes the solve stage only."""
    s = SiloSession.open(make_session(tmp_path))
    silo.localize(s, PARAMS, EX)
    silo.plan(s, PARAMS, EX, seeds=_seeds(s, tmp_path))
    silo.prepare(s, PARAMS, EX)
    silo_solve.solve_containers(s, PARAMS, EX)
    assert silo.localize(s, PARAMS, EX) == []
    assert silo.prepare(s, PARAMS, EX) == []
    done = silo_solve.solve_containers(s, PARAMS, EX)
    assert all(v is None for v in done.values())
    other = SiloParams(min_kinetic_score=0.0, lam=0.5)
    assert silo.prepare(s, other, EX) == []
    done = silo_solve.solve_containers(s, other, EX)
    assert all(v is not None for v in done.values())


def test_inputs_and_stale_results(
    tmp_path: Path, fake: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed raw file redoes prepare.

    Collect uses only results of the
    current plan and solve settings; a trial found without data loses its
    earlier container and results.
    """
    import os

    from giant_python.pipeline.silo_session import NO_DATA

    s = SiloSession.open(make_session(tmp_path))
    silo.localize(s, PARAMS, EX)
    silo.plan(s, PARAMS, EX, seeds=_seeds(s, tmp_path))
    silo.prepare(s, PARAMS, EX)
    assert silo.prepare(s, PARAMS, EX) == []
    raw = s.raw(0, 0)
    os.utime(raw, ns=(raw.stat().st_atime_ns, raw.stat().st_mtime_ns + 10**9))
    assert [u["unit"] for u in silo.prepare(s, PARAMS, EX)] == [(0, 0)]

    # results of three jobs with lam 0.9, then whole files with lam 0.5
    for job in silo_solve.dispatch(s, PARAMS, 3, EX):
        silo_solve.solve_job(job, execution=EX)
    split = list(s.results_dir.glob("*_s*.h5"))
    assert split
    other = SiloParams(min_kinetic_score=0.0, lam=0.5)
    silo_solve.solve_containers(s, other, EX)
    # the three jobs' range files are from other settings: left out
    with pytest.warns(UserWarning, match="left out"):
        silo_collect.collect(s, other, EX)
    third = SiloParams(min_kinetic_score=0.0, lam=0.3)
    with pytest.raises(FileNotFoundError, match="current"):
        with pytest.warns(UserWarning):
            silo_collect.collect(s, third, EX)

    # the trial has no data any more: its container and results go
    def no_data(dat_path: str | Path, *args: object, **kw: object) -> TrialData:
        """Load a trial, except that path 1, trial 1 has no data now.

        Returns
        -------
        TrialData
            The trial, as from :func:`fake_load`.

        Raises
        ------
        ValueError
            For path 1, trial 1.
        """
        if "DMD1-TRIAL000001" in str(dat_path):
            raise ValueError(NO_DATA)
        return fake_load(dat_path, *args, **kw)

    monkeypatch.setattr(trial_data_mod, "load_trial", no_data)
    ex = SiloExecution(workers=1, solver_workers=1, solver_threads=1, overwrite=True)
    silo.prepare(s, other, ex, units=[(0, 0)])
    assert s.skip_file(0, 0).exists()
    assert not s.container_file(0, 0).exists()
    assert not list(s.results_dir.glob("path1_trial0001*.h5"))
    assert all(u != (0, 0) for u, _ in silo_solve._containers(s))
    silo_collect.collect(s, other, EX)
    e = load_struct_h5(s.out_dir / "experiment_summary.h5")
    frames = e["Path1"]["frame_info"]["trial_num_frames"].ravel()
    assert frames.tolist() == [0, FRAMES[1], FRAMES[2]]

    # a raw file changed after solving: its results are stale
    raw = s.raw(1, 1)
    os.utime(raw, ns=(raw.stat().st_atime_ns, raw.stat().st_mtime_ns + 10**9))
    with pytest.raises(FileNotFoundError, match="current"):
        with pytest.warns(UserWarning, match="left out"):
            silo_collect.collect(s, other, EX)


def test_collect_and_dispatch_without_raw_data(tmp_path: Path, fake: None) -> None:
    """Dispatch and collect need neither the raw data nor the movies.

    A
    short trial is one item of no work.
    """
    import json
    import shutil

    table = make_session(tmp_path)
    s = SiloSession.open(table)
    silo.localize(s, PARAMS, EX)
    silo.plan(s, PARAMS, EX, seeds=_seeds(s, tmp_path))
    silo.prepare(s, PARAMS, EX)
    shutil.rmtree(tmp_path / "raw")
    for movie in (tmp_path / "motion_correction").glob("*.tif"):
        movie.unlink()
    with pytest.raises(ValueError):
        SiloSession.open(table)
    c = SiloSession.open(table, inputs="collect")
    jobs = silo_solve.dispatch(c, PARAMS, 3, EX)
    items = [it for j in jobs for it in json.loads(j.read_text(encoding="utf-8"))["items"]]
    short = [it for it in items if it["container"] == "path1_trial0003.h5"]
    assert len(short) == 1 and short[0]["work"] == 0
    for job in jobs:
        silo_solve.solve_job(job, execution=EX)
    silo_collect.collect(c, PARAMS, EX)
    e = load_struct_h5(c.out_dir / "experiment_summary.h5")
    frames = e["Path1"]["frame_info"]["trial_num_frames"].ravel()
    assert frames.tolist() == [FRAMES[0], FRAMES[1], FRAMES[2]]


def test_localize_fits_missing_peaks(tmp_path: Path, fake: None) -> None:
    """Localization files without their peaks get them from silo-localize.

    A streaming run stopped
    before its background fits leaves such files.
    """
    from giant_python.extraction.raster.stage_files import localization_attrs

    s = SiloSession.open(make_session(tmp_path))
    jobs = silo.localize_jobs(s, PARAMS, fit_peaks=False)
    for job in jobs:
        silo._localize_job(job)
    f = s.localize_file(0, 0)
    assert localization_attrs(f)["peaks_fitted"] == 0
    done = silo.localize(s, PARAMS, EX)
    assert len(done) == N_PATHS * N_TRIALS  # peak fits only
    assert localization_attrs(f)["peaks_fitted"] == 1
    assert silo.localize(s, PARAMS, EX) == []


def test_job_needs_its_container(tmp_path: Path, fake: None) -> None:
    """A job refuses a container other than the one it was made for."""
    s = SiloSession.open(make_session(tmp_path))
    silo.localize(s, PARAMS, EX)
    silo.plan(s, PARAMS, EX, seeds=_seeds(s, tmp_path))
    silo.prepare(s, PARAMS, EX)
    job = silo_solve.dispatch(s, PARAMS, 1, EX)[0]
    with h5py.File(s.container_file(0, 0), "a") as f:
        f.attrs["settings_hash"] = "other"
    with pytest.raises(ValueError, match="not the container"):
        silo_solve.solve_job(job, execution=EX)


def test_job_without_valid_kernel_is_matlabs(tmp_path: Path, fake: None) -> None:
    """A job file written before valid_kernel existed solves its containers at 3 x 3.

    Its params lack the
    field; it solves its containers at MATLAB's 3 x 3, which they were
    prepared for, not at today's default.
    """
    import json
    from dataclasses import replace

    p3 = replace(PARAMS, valid_kernel=3)
    s = SiloSession.open(make_session(tmp_path))
    silo.localize(s, p3, EX)
    silo.plan(s, p3, EX, seeds=_seeds(s, tmp_path))
    silo.prepare(s, p3, EX)
    job = silo_solve.dispatch(s, p3, 1, EX)[0]
    record = json.loads(job.read_text(encoding="utf-8"))
    del record["params"]["valid_kernel"]
    job.write_text(json.dumps(record), encoding="utf-8")
    done = silo_solve.solve_job(job, execution=EX)
    assert done["items"]
    results = read_results(s.results_file(0, 0))
    assert results.results


def test_trial_without_data_is_skipped(
    tmp_path: Path, fake: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trial whose selected pixels have no sample is marked.

    It is also left out
    of the summaries, streamed and staged alike.
    """
    from giant_python.pipeline.silo_session import NO_DATA

    def no_data(dat_path: str | Path, *args: object, **kw: object) -> TrialData:
        """Load a trial, except that path 2, trial 2 has no data.

        Returns
        -------
        TrialData
            The trial, as from :func:`fake_load`.

        Raises
        ------
        ValueError
            For path 2, trial 2.
        """
        if "DMD2-TRIAL000002" in str(dat_path):
            raise ValueError(NO_DATA)
        return fake_load(dat_path, *args, **kw)

    monkeypatch.setattr(trial_data_mod, "load_trial", no_data)
    for staged in (False, True):
        root = tmp_path / str(staged)
        table = make_session(root)
        s = SiloSession.open(table)
        if staged:
            silo.localize(s, PARAMS, EX)
            silo.plan(s, PARAMS, EX, seeds=_seeds(s, tmp_path))
            silo.prepare(s, PARAMS, EX)
            assert not s.container_file(1, 1).exists()
            silo_solve.solve_containers(s, PARAMS, EX)
            silo_collect.collect(s, PARAMS, EX)
        else:
            silo.run_silo(table, PARAMS, EX, seeds_file=seeds_file(tmp_path))
        assert s.skip_file(1, 1).exists()
        e = load_struct_h5(s.out_dir / "experiment_summary.h5")
        frames = e["Path2"]["frame_info"]["trial_num_frames"].ravel()
        assert frames.tolist() == [FRAMES[0], 0, FRAMES[2]]
        # a rerun does not try the trial again
        assert silo.prepare(s, PARAMS, EX, units=[(1, 1)]) == []


def test_seeds_file_replaces_seeding(tmp_path: Path, fake: None) -> None:
    """Seeds from a file (one-based, MATLAB's thetaf) give the plan's sources."""
    from giant_python.extraction.raster.plan import read_plan
    from giant_python.extraction.raster.stage_files import (
        read_seeds,
        write_seeds,
    )

    s = SiloSession.open(make_session(tmp_path))
    silo.localize(s, PARAMS, EX)
    seeds = np.array([[5.0, 7.0, 8.0, 1.0], [4.0, 16.0, 21.0, 1.0]])
    write_seeds(tmp_path / "seeds.h5", {1: seeds}, index_base=1)
    got = read_seeds(tmp_path / "seeds.h5", 2)
    assert got[1] is None
    np.testing.assert_array_equal(got[0][:, 1:3], seeds[:, 1:3] - 1)
    silo.plan(s, PARAMS, EX, paths=[0], seeds=got)
    p = read_plan(s.plan_file(0))
    np.testing.assert_array_equal(p.source_rows, [6, 15])
    np.testing.assert_array_equal(p.source_cols, [7, 20])


def test_cli(tmp_path: Path, fake: None, capsys: pytest.CaptureFixture[str]) -> None:
    """The commands parse their options and run the stages."""
    assert parse_numbers("1,3-4") == [1, 3, 4]
    assert parse_numbers(None) is None
    with pytest.raises(ValueError):
        parse_numbers("0")
    (tmp_path / "p.json").write_text('{"lam": 0.5}')
    args = build_parser().parse_args([
        "silo",
        "t.h5",
        "--params",
        str(tmp_path / "p.json"),
        "--set",
        "nmf_iter=3",
        "--set",
        "footprint_variance=fixed",
        "--peak-th",
        "4",
        "--no-trial-peaks",
    ])
    p = params_from_args(args)
    assert p.valid_kernel == 5  # the default
    for cmd in ("silo", "silo-plan", "silo-prepare", "silo-collect"):
        assert (
            params_from_args(
                build_parser().parse_args([cmd, "t.h5", "--valid-kernel", "5"])
            ).valid_kernel
            == 5
        )
    assert (p.lam, p.nmf_iter, p.footprint_variance, p.peak_th) == (
        0.5,
        3,
        "fixed",
        4.0,
    )
    assert p.trial_peaks is False
    with pytest.raises(ValueError):
        params_from_args(build_parser().parse_args(["silo", "t", "--set", "x=1"]))
    table = make_session(tmp_path / "s")
    opts = ["--workers", "1", "--set", "min_kinetic_score=0"]
    assert main(["silo-localize", str(table), "--paths", "1", *opts]) == 0
    assert main(["silo-localize", str(table), *opts]) == 0
    seeds = str(seeds_file(tmp_path))
    assert main(["silo-plan", str(table), "--seeds", seeds, *opts]) == 0
    assert main(["silo-prepare", str(table), "--trials", "1-3", *opts]) == 0
    assert (
        main([
            "silo-dispatch",
            str(table),
            "--machines",
            "2",
            "--solver-workers",
            "1",
            *opts,
        ])
        == 0
    )
    jobs = sorted((tmp_path / "s" / "source_extraction" / "silo" / "jobs").glob("*.json"))
    for job in jobs:
        assert main(["silo-solve", str(job), "--solver-workers", "1"]) == 0
    assert main(["silo-collect", str(table), *opts]) == 0
    assert (tmp_path / "s" / "source_extraction" / "experiment_summary.h5").exists()
    capsys.readouterr()


class _FakePool:
    """A pool whose tasks finish at a set time on a controlled clock."""

    def __init__(self, now: list[float], finish_at: Sequence[float | None]) -> None:
        """Take the clock and each task's finish time."""
        self.now, self.finish_at, self.futures = now, list(finish_at), []

    def submit(self, *args: object, **kwargs: object) -> Future:
        """Return a future; finished at once (before the next submit) when its time is None.

        Returns
        -------
        Future
            The task's future.
        """
        import concurrent.futures as cf

        f = cf.Future()
        self.now[0] += 0.01  # submitting takes time
        if self.finish_at[len(self.futures)] is None:
            f.set_result(None)
        self.futures.append(f)
        return f


def test_solve_span_is_the_last_subproblem_solved(monkeypatch: pytest.MonkeyPatch) -> None:
    """A trial's solve span ends when its last subproblem is done.

    A
    subproblem solved while the rest are still submitted keeps its own
    time, a trial collected later still ends then, and a trial solved here
    ends when that solve returns. Controlled clock, set completion order.
    """
    import types

    from giant_python.extraction.raster import solver as solver_mod

    now = [0.0]
    monkeypatch.setattr(silo, "time", types.SimpleNamespace(perf_counter=lambda: now[0]))
    sub = types.SimpleNamespace(n_pixels=1, n_frames=1, n_sources=1)
    # the first task is done before the second is submitted
    pool = _FakePool(now, [None, 0.2])
    done = silo._Done()
    futures, _ = silo._submit([sub, sub], None, EX.solver_options(), pool, done)
    assert done.times == [0.01]
    now[0] = 0.2
    pool.futures[1].set_result(None)  # the last subproblem
    now[0] = 0.6  # collected later
    p = silo._Pending(0, 0, None, [], futures, [], {}, Path("x"), 0.0, done)
    assert silo._solve_span(p, 0.0) == (0.0, 0.2)
    # solved here: done when the solve returned
    monkeypatch.setattr(
        solver_mod,
        "solve_subproblems",
        lambda subs, sp, options: now.__setitem__(0, 0.9) or [1],
    )
    now[0] = 0.7
    done = silo._Done()
    _, results = silo._submit([sub], None, EX.solver_options(), None, done)
    now[0] = 1.5
    q = silo._Pending(0, 1, None, [], [], results, {}, Path("y"), 0.7, done)
    assert silo._solve_span(q, 0.0) == (0.7, 0.9)


def test_pool_workers_are_spawned_with_their_thread_counts() -> None:
    """Pool workers start a fresh interpreter (not a fork of this one).

    The thread variables are set before numpy loads its BLAS.
    """
    import os

    from giant_python.pipeline.silo_session import make_pool

    with make_pool(1, 2) as pool:
        assert pool._mp_context.get_start_method() == "spawn"
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            assert pool.submit(os.getenv, name).result() == "2"


def test_plan_pool_workers_let_idle_blas_threads_sleep() -> None:
    """A pool made with blas_idle sets OpenBLAS's thread timeout in its workers.

    It is not set in this process, nor in other pools.
    """
    import os

    from giant_python.pipeline.silo_session import BLAS_IDLE, make_pool

    before = os.environ.get(BLAS_IDLE[0])
    with make_pool(1, 2, blas_idle=True) as pool:
        assert pool.submit(os.getenv, BLAS_IDLE[0]).result() == BLAS_IDLE[1]
    assert os.environ.get(BLAS_IDLE[0]) == before
    with make_pool(1, 2) as pool:
        assert pool.submit(os.getenv, BLAS_IDLE[0]).result() == before


def test_pool_workers_report_their_blas_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every worker of a pool from make_pool starts under its thread variables.

    Its BLAS is at that many threads, and with blas_idle
    OpenBLAS's idle timeout; this process's environment is as before,
    whether the timeout was set or not (starts 3 + 3 processes).
    """
    import os

    from giant_python.parallel import THREAD_VARS
    from giant_python.pipeline import silo_session

    reports = []
    real = silo_session.spawn_pool

    def spawn(*args: object, **kw: object) -> tuple:
        """Call spawn_pool, keeping its workers' reports.

        Returns
        -------
        tuple
            The pool and its workers' start reports, as from spawn_pool.
        """
        pool, started = real(*args, **kw)
        reports.append(started)
        return pool, started

    monkeypatch.setattr(silo_session, "spawn_pool", spawn)
    name, value = silo_session.BLAS_IDLE
    for before in ("28", None):
        if before is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, before)
        with silo_session.make_pool(3, 2, blas_idle=True):
            pass
        started = reports[-1]
        assert len({w["pid"] for w in started}) == 3
        for w in started:
            assert w["env"][name] == value
            assert all(w["env"][k] == "2" for k in THREAD_VARS)
            if w["blas"] is not None:
                assert set(w["blas"].values()) == {2}
        assert os.environ.get(name) == before


def _env_report(name: str) -> str | None:
    """Return this worker's value of the variable name.

    Returns
    -------
    str or None
        The variable's value; None if it is not set.
    """
    import os

    return os.environ.get(name)


def _failing_init() -> NoReturn:
    """Fail as a worker initializer.

    Raises
    ------
    RuntimeError
        Always.
    """
    raise RuntimeError("no start")


def test_pools_started_at_once_restore_the_environment() -> None:
    """Two pools started from two threads at once each start with their own value.

    The value is that of a variable; they leave it unset here (starts 2 x 2
    processes).
    """
    import os
    import threading

    from giant_python.parallel import spawn_pool

    name = "GIANT_TEST_POOL_VAR"
    assert name not in os.environ
    out = {}

    def start(value: str) -> None:
        """Start a pool and ask its workers for the variable."""
        pool, started = spawn_pool(2, {name: value})
        with pool:
            out[value] = [w["env"][name] for w in started] + [
                pool.submit(_env_report, name).result() for _ in range(4)
            ]

    threads = [threading.Thread(target=start, args=(v,)) for v in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == {"a": ["a"] * 6, "b": ["b"] * 6}
    assert name not in os.environ


def _all_ended(procs: Sequence, seconds: float = 30.0) -> bool:
    """Return whether the processes end within seconds.

    A stopped pool's
    workers end by themselves.

    Returns
    -------
    bool
        True if no process is alive within seconds.
    """
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not any(p.is_alive() for p in procs):
            return True
        time.sleep(0.1)
    return False


def _slow_init() -> None:
    """Act as a worker initializer that takes far longer than the pool is given.

    This is also longer than the test waits for the workers to end.
    """
    import time

    time.sleep(600.0)


@pytest.mark.parametrize("failure", ["initializer", "interrupt", "late", "manager"])
def test_failed_pool_start_leaves_no_process(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """A pool whose start fails leaves no worker process behind.

    The start fails when a worker's initializer raises, is
    interrupted, takes longer than it is given (its workers still in their
    initializer) or cannot start the thread that manages it; it leaves no
    worker process behind, raises the first error and leaves the
    environment as it was (starts 3 processes; 1 for the thread).
    """
    import concurrent.futures as cf
    import os

    from giant_python import parallel

    name = "GIANT_TEST_POOL_VAR"
    procs = []
    real_wait = cf.wait

    def wait(futures: Sequence[Future], *args: object, **kw: object) -> object:
        """Wait; the pool's workers kept (and the start interrupted).

        Returns
        -------
        object
            The result of concurrent.futures.wait.

        Raises
        ------
        KeyboardInterrupt
            If the test interrupts the start.
        """
        if failure == "interrupt":
            real_wait(futures, timeout=60)
        procs.extend(mp.active_children())
        if failure == "interrupt":
            raise KeyboardInterrupt
        return real_wait(futures, *args, **kw)

    import multiprocessing as mp

    def no_thread(self: object) -> NoReturn:
        """Fail to start the pool's managing thread.

        Its first worker process has been launched by then.

        Raises
        ------
        RuntimeError
            Always.
        """
        procs.extend(mp.active_children())
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(cf, "wait", wait)
    if failure == "manager":
        import concurrent.futures.process as cfp

        monkeypatch.setattr(cfp._ExecutorManagerThread, "start", no_thread)
    init = {"initializer": _failing_init, "late": _slow_init}.get(failure)
    if failure == "late":
        monkeypatch.setattr(parallel, "START_TIMEOUT", 0.2)
    want = {
        "initializer": Exception,
        "interrupt": KeyboardInterrupt,
        "late": RuntimeError,
        "manager": RuntimeError,
    }[failure]
    with pytest.raises(want) as err:
        parallel.spawn_pool(3, {name: "x"}, init)
    if failure == "late":
        assert "had not started" in str(err.value) or "did not all" in str(err.value)
    if failure == "manager":
        assert "can't start new thread" in str(err.value)
    assert procs or failure == "initializer"
    assert _all_ended(procs + mp.active_children())
    assert name not in os.environ


def _first_only_init(lock: Lock, how: str) -> None:
    """Act as a worker initializer that only the first worker passes.

    The first worker passes (wait)
    or stays in, deaf to SIGTERM (deaf); the others fail once the
    first has had time to get there: they raise (wait) or end
    abruptly (deaf).

    Raises
    ------
    RuntimeError
        In every worker but the first, when how is wait.
    """
    import os
    import signal
    import time

    if lock.acquire(block=False):
        if how == "deaf":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(600.0)
        return
    time.sleep(1.5)
    if how == "deaf":
        os._exit(1)
    raise RuntimeError("this worker's initializer fails")


@pytest.mark.parametrize("how", ["wait", "deaf"])
def test_failed_start_with_a_worker_still_there_ends(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """One worker waits at the start barrier while another's initializer fails.

    Or one stays in its initializer, ignoring SIGTERM, while another
    ends abruptly: the start raises within its time (it waits neither for
    the worker at the barrier, which the pool has ended, nor for the pool
    to end the deaf one) and no process is left (starts 3 processes:
    with a third worker the pool notices the one that ended).
    """
    import multiprocessing as mp
    import os
    import time
    from concurrent.futures.process import BrokenProcessPool

    from giant_python import parallel

    name = "GIANT_TEST_POOL_VAR"
    monkeypatch.setattr(parallel, "START_TIMEOUT", 6.0)
    lock = mp.get_context("spawn").Lock()
    t0 = time.monotonic()
    # the pool's own error, well before the start's deadline (12 s)
    with pytest.raises(BrokenProcessPool):
        parallel.spawn_pool(3, {name: "x"}, _first_only_init, (lock, how))
    assert time.monotonic() - t0 < 10
    assert _all_ended(mp.active_children())
    assert name not in os.environ


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_forked_child_gets_a_free_start_lock() -> None:
    """A child forked while a pool is starting has a start lock of its own, not held.

    The start lock is held by
    another thread in the parent.
    """
    from giant_python import parallel

    with parallel._START_LOCK:
        pid = os.fork()
        if pid == 0:  # the child: 0 if its lock is free
            free = parallel._START_LOCK.acquire(timeout=5)
            os._exit(0 if free else 1)
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_pool_size_must_be_a_positive_integer(bad: float) -> None:
    """A pool of no, or not a whole number of, workers is refused.

    This happens before
    anything starts.
    """
    from giant_python import parallel
    from giant_python.pipeline import silo_session

    with pytest.raises(ValueError, match="workers"):
        parallel.spawn_pool(bad, {})
    with pytest.raises(ValueError, match="workers"):
        silo_session.make_pool(bad, 1)


def test_pool_starts_without_a_blas_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker whose BLAS thread counts cannot be read reports None.

    The start goes on; a count threadpoolctl gives as None is "cannot be
    told".
    """
    import sys
    import threading
    import types

    from giant_python import parallel

    def broken() -> NoReturn:
        """Fail as a probe.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("no count")

    monkeypatch.setattr(parallel, "_START_BARRIER", (threading.Barrier(1), 1))
    monkeypatch.setattr(parallel, "blas_threads", broken)
    assert parallel._pool_started(())["blas"] is None
    monkeypatch.undo()
    fake = types.ModuleType("threadpoolctl")
    fake.threadpool_info = lambda: [
        {"user_api": "blas", "filepath": "libx.so", "num_threads": None}
    ]
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake)
    assert parallel.blas_threads() is None


def test_run_jobs_hands_its_pool_the_idle_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_jobs starts its pool with as many workers as there are jobs at most.

    It uses the threads and blas_idle it was given; one job or one
    worker runs here, without a pool.
    """
    import concurrent.futures as cf

    from giant_python.pipeline import silo_session

    calls = []

    def make_pool(workers: int, threads: int, blas_idle: bool = False) -> cf.ThreadPoolExecutor:
        """Make a pool of threads, what it was asked for recorded.

        Returns
        -------
        cf.ThreadPoolExecutor
            A thread pool of workers threads.
        """
        calls.append((workers, threads, blas_idle))
        return cf.ThreadPoolExecutor(workers)

    monkeypatch.setattr(silo_session, "make_pool", make_pool)
    run = silo_session.run_jobs
    assert run(abs, [-1, -2, -3], 8, 5, blas_idle=True) == [1, 2, 3]
    assert run(abs, [-1, -2], 2, 4) == [1, 2]
    assert calls == [(3, 5, True), (2, 4, False)]
    assert run(abs, [-1], 8, 5, blas_idle=True) == [1]
    assert run(abs, [-1, -2], 1, 5, blas_idle=True) == [1, 2]
    assert len(calls) == 2


class _Here:
    """An executor that runs each task here, at once."""

    def submit(self, fn: Callable, *args: object) -> Future:
        """Run fn now.

        Returns
        -------
        Future
            A finished future holding fn's result or its exception.
        """
        import concurrent.futures as cf

        f = cf.Future()
        try:
            f.set_result(fn(*args))
        except Exception as exc:
            f.set_exception(exc)
        return f

    def shutdown(self, *args: object, **kw: object) -> None:
        """Do nothing, as there is nothing to stop."""


def _record_refits(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record the workers each plan's patchwise alignment was given.

    Returns
    -------
    list
        The workers argument of each patchwise alignment, appended as they run.
    """
    from giant_python.extraction.raster import plan as plan_mod

    refits = []
    real = plan_mod.align_trials_patchwise

    def align(*args: object, **kw: object) -> object:
        """Run the alignment, its workers recorded.

        Returns
        -------
        object
            The result of the patchwise alignment.
        """
        refits.append(kw.get("workers", 1))
        return real(*args, **kw)

    monkeypatch.setattr(plan_mod, "align_trials_patchwise", align)
    return refits


@pytest.mark.parametrize("workers", [1, 3])
def test_plan_stage_processes(
    tmp_path: Path, fake: None, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """silo-plan: with one worker every path is planned and refit here.

    With more, the plans' pool lets idle BLAS threads sleep and each
    plan's patchwise alignment refits in up to 8 processes.
    """
    import os

    s = SiloSession.open(make_session(tmp_path))
    silo.localize(s, PARAMS, EX)
    calls = []
    real = silo.run_jobs

    def run_jobs(
        func: Callable, jobs: Sequence, n: int, threads: int, blas_idle: bool = False
    ) -> list:
        """Run run_jobs, recorded and run here.

        Returns
        -------
        list
            The results of the jobs, as from silo.run_jobs.
        """
        calls.append((n, blas_idle))
        return real(func, jobs, 1, threads)

    monkeypatch.setattr(silo, "run_jobs", run_jobs)
    refits = _record_refits(monkeypatch)
    ex = SiloExecution(workers=workers, solver_workers=1, solver_threads=1)
    silo.plan(s, PARAMS, ex, seeds=_seeds(s, tmp_path))
    threads = max(1, (os.cpu_count() or 1) // N_PATHS)
    assert calls == [(min(workers, N_PATHS), True)]
    assert refits == [1 if workers == 1 else min(8, threads)] * N_PATHS
    # a single path is planned here: refit workers only when asked for
    # (as the silo-plan command does)
    del refits[:]
    one = min(8, os.cpu_count() or 1)
    ex.overwrite = True
    silo.plan(s, PARAMS, ex, paths=[0], seeds=_seeds(s, tmp_path))
    silo.plan(s, PARAMS, ex, [0], _seeds(s, tmp_path), workers_from_here=True)
    assert refits == [1, 1 if workers == 1 else one]
    planned = []
    monkeypatch.setattr(silo, "plan", lambda *a, **kw: planned.append(kw))
    assert main(["silo-plan", str(s.table_path)]) == 0
    assert planned == [{"workers_from_here": True}]


@pytest.mark.parametrize("workers", [1, 2])
def test_one_call_run_plan_processes(
    tmp_path: Path, fake: None, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """``giant silo``: with one worker the paths are planned and refit here, without pools.

    With more, the plans' pool lets idle BLAS threads sleep
    (the localization pool does not) and each plan's patchwise alignment
    refits in up to 8 processes.
    """
    import os

    pools = []

    def make_pool(n: int, threads: int, blas_idle: bool = False) -> _Here:
        """Make a pool that runs here, recorded.

        Returns
        -------
        _Here
            An executor that runs each task here.
        """
        pools.append((n, threads, blas_idle))
        return _Here()

    monkeypatch.setattr(silo, "make_pool", make_pool)
    refits = _record_refits(monkeypatch)
    s = SiloSession.open(make_session(tmp_path))
    ex = SiloExecution(workers=workers, solver_workers=1, solver_threads=1)
    timer = {}
    done = silo._ready_paths(s, PARAMS, ex, _seeds(s, tmp_path), None, timer, None, [], [])
    assert sorted(done) == list(range(N_PATHS))
    threads = max(1, (os.cpu_count() or 1) // N_PATHS)
    if workers == 1:
        assert pools == [] and refits == [1] * N_PATHS
    else:
        assert [p[2] for p in pools] == [False, True]
        assert pools[1][:2] == (N_PATHS, threads)
        assert refits == [min(8, threads)] * N_PATHS
