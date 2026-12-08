"""SILo's prepare and solve stages in several processes of one machine.

prepare_workers (trials prepared at once), trial_workers (trials
solved at once, each whole in its own process) and giant silo with
either (:func:`~giant_python.pipeline.silo.stream_local`) must give the
files the one-process stages and the streamed run give. The synthetic
session of test_raster_silo_stages stands in for a recording; its
loader runs in this process only, so the prepare pool is replaced by
threads here, while the solver pools are real spawned processes.
"""

import concurrent.futures as cf
import ctypes
import os
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from typing import NoReturn
from unittest.mock import Mock, mock_open

import h5py
import numpy as np
import pytest

from giant_python import parallel
from giant_python.cli import build_parser
from giant_python.cli_silo import execution_from_args
from giant_python.extraction.raster import trial as trial_mod
from giant_python.extraction.raster import trial_data as trial_data_mod
from giant_python.models.params import SiloExecution
from giant_python.pipeline import silo, silo_collect, silo_session, silo_solve
from giant_python.pipeline.silo_session import SiloSession

from . import test_raster_silo_stages as stages

EX, PARAMS = stages.EX, stages.PARAMS
SHARED_EX = replace(EX, solver_workers=2)
N_UNITS = stages.N_PATHS * stages.N_TRIALS


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic localization and loading, in this process."""
    monkeypatch.setattr(trial_mod, "localize_trial", stages.fake_localize)
    monkeypatch.setattr(trial_data_mod, "load_trial", stages.fake_load)


@pytest.fixture
def prepare_in_threads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Replace the prepare pool by threads of this process.

    The threads run where the synthetic loader is.

    Returns
    -------
    list[tuple[int, int]]
        The (workers, threads) sizes of the pools asked for, filled as the
        stages ask for pools.
    """
    asked = []

    def pool(workers: int, threads: int) -> cf.ThreadPoolExecutor:
        """Return a thread pool in place of :func:`make_pool`.

        Returns
        -------
        cf.ThreadPoolExecutor
            A thread pool of workers threads.
        """
        asked.append((workers, threads))
        return cf.ThreadPoolExecutor(workers)

    monkeypatch.setattr(silo, "make_pool", pool)
    return asked


def _planned(root: Path) -> SiloSession:
    """Return a session localized and planned (the stages' seeds).

    Returns
    -------
    SiloSession
        The localized and planned session.
    """
    session = SiloSession.open(stages.make_session(root))
    silo.localize(session, PARAMS, EX)
    silo.plan(session, PARAMS, EX, seeds=stages._seeds(session, root.parent))
    return session


def _datasets(path: Path) -> dict:
    """Every dataset of an HDF5 file, by name.

    Returns
    -------
    dict
        The value of each dataset, keyed by its name.
    """
    out = {}
    with h5py.File(path, "r") as f:
        f.visititems(
            lambda name, obj: (
                out.__setitem__(name, obj[()]) if isinstance(obj, h5py.Dataset) else None
            )
        )
    return out


def _same_files(a: Path, b: Path) -> None:
    """Two HDF5 files hold the same datasets (NaN equal)."""
    da, db = _datasets(a), _datasets(b)
    assert da.keys() == db.keys() and da
    for name in da:
        np.testing.assert_array_equal(da[name], db[name], err_msg=name)


def _same_results(a: SiloSession, b: SiloSession) -> None:
    """Two sessions' results files hold the same solved arrays."""
    ra, rb = stages._all_results(a), stages._all_results(b)
    assert ra.keys() == rb.keys() and ra
    for key in ra:
        for name, value in ra[key].items():
            np.testing.assert_array_equal(value, rb[key][name])


def test_options() -> None:
    """The two options: validated, off by default.

    Each one stands in for the other in giant silo; the commands that take
    them.
    """
    ex = SiloExecution()
    assert (ex.prepare_workers, ex.trial_workers) == (0, 0)
    assert not ex.local_stages
    assert SiloExecution(prepare_workers=6).local_workers == (6, 6)
    assert SiloExecution(trial_workers=5).local_workers == (5, 5)
    both = SiloExecution(prepare_workers=16, trial_workers=20)
    assert both.local_stages and both.local_workers == (16, 20)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            SiloExecution(prepare_workers=bad)
        with pytest.raises(ValueError):
            SiloExecution(trial_workers=bad)
    parse = build_parser().parse_args
    run = execution_from_args(
        parse(["silo", "t.h5", "--prepare-workers", "3", "--trial-workers", "4"])
    )
    assert (run.prepare_workers, run.trial_workers) == (3, 4)
    assert not execution_from_args(parse(["silo", "t.h5"])).local_stages
    prep = execution_from_args(parse(["silo-prepare", "t.h5", "--prepare-workers", "2"]))
    assert prep.prepare_workers == 2
    solve = execution_from_args(parse(["silo-solve", "job.json", "--trial-workers", "2"]))
    assert solve.trial_workers == 2
    for cmd, opt in (
        ("silo-prepare", "--trial-workers"),
        ("silo-solve", "--prepare-workers"),
        ("silo-plan", "--prepare-workers"),
    ):
        with pytest.raises(SystemExit):
            parse([cmd, "t.h5", opt, "2"])
    assert silo.prepare_threads(1) == max(1, min(4, os.cpu_count() or 1))
    assert silo.prepare_threads(10**6) == 1


def test_prepare_workers_give_the_same_containers(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]]
) -> None:
    """Trials prepared several at once are the containers prepared one after another.

    A rerun starts no pool.
    """
    one = _planned(tmp_path / "one")
    made_one = silo.prepare(one, PARAMS, EX)
    assert prepare_in_threads == []
    many = _planned(tmp_path / "many")
    ex = replace(EX, prepare_workers=3)
    made = silo.prepare(many, PARAMS, ex)
    assert prepare_in_threads == [(3, silo.prepare_threads(3))]
    assert [m["unit"] for m in made] == [m["unit"] for m in made_one]
    assert len(made) == N_UNITS
    for m in made:
        d, t = m["unit"]
        assert m["file"] == many.container_file(d, t) and m["seconds"] > 0
        _same_files(one.container_file(d, t), many.container_file(d, t))
    assert silo.prepare(many, PARAMS, ex) == []
    assert len(prepare_in_threads) == 1
    # a subset: only as many processes as trials; one trial needs none
    many.container_file(0, 0).unlink()
    many.container_file(1, 1).unlink()
    many.container_file(1, 2).unlink()
    again = silo.prepare(many, PARAMS, ex, units=[(0, 0), (1, 1), (0, 1)])
    assert [m["unit"] for m in again] == [(0, 0), (1, 1)]
    assert prepare_in_threads[-1][0] == 2
    assert len(silo.prepare(many, PARAMS, ex, units=[(1, 2)])) == 1
    assert len(prepare_in_threads) == 2


@pytest.mark.parametrize("check", ["localizations", "valid_kernel"])
def test_parallel_prepare_checks_plans_with_current_containers(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]], check: str
) -> None:
    """A selected path still needs a current, compatible plan.

    This holds when all its containers match the plan on disk.
    """
    session = _planned(tmp_path / "s")
    silo.prepare(session, PARAMS, EX, units=[(0, t) for t in range(session.n_trials)])
    params = PARAMS
    if check == "localizations":
        changed = replace(PARAMS, peak_th=PARAMS.peak_th + 1)
        silo.localize(session, changed, EX, units=[(0, 0)])
        message = "localized again"
    else:
        params = replace(PARAMS, valid_kernel=3)
        message = "valid_kernel"
    with pytest.raises(ValueError, match=message):
        silo.prepare(session, params, replace(EX, prepare_workers=2))
    assert not prepare_in_threads
    assert not session.container_file(1, 0).exists()


def test_prepare_accepts_a_single_unit_iterator(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]]
) -> None:
    """A one-shot selection reaches the serial fallback as prepared."""
    session = _planned(tmp_path / "s")
    ex = replace(EX, prepare_workers=2)
    made = silo.prepare(session, PARAMS, ex, units=iter([(0, 0)]))
    assert [m["unit"] for m in made] == [(0, 0)]
    assert session.container_file(0, 0).is_file()
    assert not prepare_in_threads


def test_prepare_worker_marks_a_trial_without_data(
    tmp_path: Path,
    fake: None,
    prepare_in_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trial without data is marked as skipped by its prepare process.

    It is counted as done on the next run.
    """

    def load(dat_path: str | Path, *args: object, **kwargs: object) -> trial_data_mod.TrialData:
        """No data in path 2's second trial.

        Returns
        -------
        trial_data_mod.TrialData
            The synthetic trial of :func:`stages.fake_load`.

        Raises
        ------
        ValueError
            If the data path is the second trial of path 2.
        """
        if "DMD2-TRIAL000002" in str(dat_path):
            raise ValueError(silo.NO_DATA + " in this trial")
        return stages.fake_load(dat_path, *args, **kwargs)

    monkeypatch.setattr(trial_data_mod, "load_trial", load)
    session = _planned(tmp_path / "s")
    ex = replace(EX, prepare_workers=2)
    made = silo.prepare(session, PARAMS, ex)
    assert len(made) == N_UNITS - 1
    assert session.skip_file(1, 1).exists()
    assert not session.container_file(1, 1).exists()
    assert silo.prepare(session, PARAMS, ex) == []


def test_prepare_process_failure_is_raised(tmp_path: Path, fake: None) -> None:
    """A prepare process that fails stops the stage with its error.

    The processes are real: their loader is the real one, and the raw files are
    empty.
    """
    session = _planned(tmp_path / "s")
    with pytest.raises(Exception) as err:
        silo.prepare(session, PARAMS, replace(EX, prepare_workers=2))
    assert not isinstance(err.value, (AssertionError, KeyboardInterrupt))
    assert not list(session.container_file(0, 0).parent.glob("*.h5"))


def _kill_prepare_worker(job: dict) -> NoReturn:
    """Exit a prepare worker before it can return a result."""
    os._exit(1)


def test_a_killed_worker_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker that dies without a result is reported with what it was doing.

    This is the case when it is killed for memory.
    """
    monkeypatch.setattr(silo, "_prepare_job", _kill_prepare_worker)
    with pytest.raises(RuntimeError, match="preparing trial-paths:.*trial 7"):
        silo._prepare_parallel(None, PARAMS, replace(EX, prepare_workers=2), [(0, 6)], None)


@pytest.mark.parametrize("when", ["submit", "result"])
def test_broken_prepare_pool_reports_the_batch(monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """A broken pool reports the affected batch on submit or result failure.

    The dead worker's assignment is unknown.
    """
    failure = BrokenProcessPool("worker exited")
    pool = Mock()
    if when == "submit":
        pool.submit.side_effect = failure
    else:
        future = cf.Future()
        future.set_exception(failure)
        pool.submit.return_value = future
    monkeypatch.setattr(silo, "make_pool", Mock(return_value=pool))
    with pytest.raises(
        RuntimeError, match="preparing trial-paths: path 1, trial 1; path 2"
    ) as error:
        silo._prepare_parallel(
            None,
            PARAMS,
            replace(EX, prepare_workers=2),
            [(0, 0), (1, 0)],
            None,
        )
    assert type(error.value) is RuntimeError
    pool.shutdown.assert_called_once_with(cancel_futures=True)


def test_trial_workers_give_the_same_results(tmp_path: Path, fake: None) -> None:
    """Trials solved several at once, each whole in a process, give the shared pool's results.

    They give the results files of the shared pool: by job (also with a container split
    over jobs) and for a session's containers.
    """
    ref = _planned(tmp_path / "ref")
    silo.prepare(ref, PARAMS, EX)
    assert silo.plan_subproblems(ref.plan_file(0)) > 1
    for job in silo_solve.dispatch(ref, PARAMS, 1, EX):
        silo_solve.solve_job(job, execution=SHARED_EX)
    ex = replace(EX, trial_workers=2)
    for machines in (1, 3):
        s = _planned(tmp_path / f"jobs{machines}")
        silo.prepare(s, PARAMS, EX)
        for job in silo_solve.dispatch(s, PARAMS, machines, EX):
            report = silo_solve.solve_job(job, execution=ex)
            assert all(r["seconds"] > 0 for r in report["items"].values())
            # up to date: nothing is solved again
            again = silo_solve.solve_job(job, execution=ex)
            assert all(r is None for r in again["items"].values())
        _same_results(ref, s)
        assert all(
            s.container_file(d, t).exists()
            for d in range(stages.N_PATHS)
            for t in range(stages.N_TRIALS)
        )
    s = _planned(tmp_path / "containers")
    silo.prepare(s, PARAMS, EX)
    done = silo_solve.solve_containers(s, PARAMS, ex)
    assert len(done) == N_UNITS and all(done.values())
    _same_results(ref, s)
    # a job names its containers by their hashes, with any workers
    job = silo_solve.dispatch(s, PARAMS, 1, EX)[0]
    with h5py.File(s.container_file(0, 0), "a") as f:
        f.attrs["settings_hash"] = "other"
    with pytest.raises(ValueError, match="not the container"):
        silo_solve.solve_job(job, execution=ex)


def test_shared_pool_solves_multiple_subproblems_for_one_trial(tmp_path: Path, fake: None) -> None:
    """The reference solver uses two processes for a trial with several subproblems."""
    session = _planned(tmp_path / "s")
    silo.prepare(session, PARAMS, EX, units=[(0, 0)])
    options = SHARED_EX.solver_options()
    with silo_solve._pool(SHARED_EX, options) as pool:
        assert pool._max_workers == 2
        submit = pool.submit = Mock(wraps=pool.submit)
        report = silo_solve.solve_container(
            session.container_file(0, 0),
            session.results_file(0, 0),
            PARAMS,
            options,
            pool=pool,
        )
    assert report["solved"] == silo.plan_subproblems(session.plan_file(0)) > 1
    assert submit.call_count == report["solved"]


def test_local_stages_agree_with_the_streamed_run(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]]
) -> None:
    """``giant silo`` with prepare and trial workers gives the streamed run's results.

    It gives the streamed run's results and summaries; its containers are removed once solved,
    or kept where save_subproblems says; a rerun keeps what is
    done.
    """
    seeds = stages.seeds_file(tmp_path)
    t1 = stages.make_session(tmp_path / "streamed")
    silo.run_silo(t1, PARAMS, EX, seeds_file=seeds)
    s1 = SiloSession.open(t1)

    ex = replace(EX, prepare_workers=2, trial_workers=2)
    t2 = stages.make_session(tmp_path / "local")
    report = silo.run_silo(t2, PARAMS, ex, seeds_file=seeds)
    s2 = SiloSession.open(t2)
    assert prepare_in_threads == [(2, silo.prepare_threads(2))]
    _same_results(s1, s2)
    for name in ("experiment_summary.h5", "per_trial_summary.h5"):
        stages._equal(
            stages._summary(s1.out_dir / name),
            stages._summary(s2.out_dir / name),
        )
    trials = report["trials"]
    assert sorted(r["unit"] for r in trials) == sorted(
        (d, t) for d in range(stages.N_PATHS) for t in range(stages.N_TRIALS)
    )
    for r in trials:
        assert r["prepare"] > 0 and r["solve"] > 0
        assert 0 <= r["submitted"] <= r["solved"] <= report["total"]
    assert not list(s2.container_file(0, 0).parent.glob("*.h5"))

    again = silo.run_silo(t2, PARAMS, ex, seeds_file=seeds)
    assert all(r.get("skipped") == "up to date" for r in again["trials"])
    assert len(again["trials"]) == N_UNITS
    assert len(prepare_in_threads) == 1  # nothing to do: no pool

    # only one option given; the containers kept
    kept = tmp_path / "kept"
    t3 = stages.make_session(tmp_path / "local3")
    silo.run_silo(
        t3,
        PARAMS,
        replace(EX, trial_workers=3),
        seeds_file=seeds,
        save_subproblems=kept,
    )
    s3 = SiloSession.open(t3)
    assert prepare_in_threads[-1][0] == 3
    _same_results(s1, s3)
    assert len(list(kept.glob("*.h5"))) == N_UNITS
    assert not list(s3.container_file(0, 0).parent.glob("*.h5"))
    # the kept containers are the staged run's
    s4 = _planned(tmp_path / "staged")
    silo.prepare(s4, PARAMS, EX)
    for f in sorted(kept.glob("*.h5")):
        _same_files(f, s4.container_file(0, 0).parent / f.name)


def test_local_stages_finish_an_interrupted_run(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]]
) -> None:
    """Containers left by a run that stopped are solved without being prepared again.

    A trial without data is skipped; an error in a solver
    process stops the run.
    """
    seeds = stages.seeds_file(tmp_path)
    ref = stages.make_session(tmp_path / "ref")
    silo.run_silo(ref, PARAMS, EX, seeds_file=seeds)
    table = stages.make_session(tmp_path / "s")
    session = SiloSession.open(table)
    silo.localize(session, PARAMS, EX)
    silo.plan(session, PARAMS, EX, seeds=stages._seeds(session, tmp_path))
    silo.prepare(session, PARAMS, EX, units=[(0, 0), (1, 0)])
    mtime = session.container_file(0, 0).stat().st_mtime_ns
    seen = {}
    real = silo._prepare_job

    def watch(job: dict) -> dict | None:
        """Record whether the unit's container was there already.

        Returns
        -------
        dict or None
            The result of the real prepare job.
        """
        d, t = job["unit"]
        f = job["session"].container_file(d, t)
        seen[(d, t)] = f.stat().st_mtime_ns if f.exists() else None
        return real(job)

    from unittest import mock

    ex = replace(EX, prepare_workers=2, trial_workers=2)
    with mock.patch.object(silo, "_prepare_job", watch):
        report = silo.run_silo(table, PARAMS, ex, seeds_file=seeds)
    assert seen[(0, 0)] == mtime and seen[(0, 1)] is None
    by_unit = {r["unit"]: r for r in report["trials"]}
    assert by_unit[(0, 0)]["prepare"] is None
    assert by_unit[(0, 1)]["prepare"] > 0
    _same_results(SiloSession.open(ref), session)
    silo_collect.collect(session, PARAMS, EX)

    # a solver process that fails stops the run with its error
    table = stages.make_session(tmp_path / "bad")
    bad = replace(PARAMS, valid_kernel=3)
    session = SiloSession.open(table)
    silo.localize(session, PARAMS, EX)
    silo.plan(session, PARAMS, EX, seeds=stages._seeds(session, tmp_path))
    silo.prepare(session, PARAMS, EX)
    with pytest.raises(ValueError, match="valid_kernel"):
        silo_solve.solve_containers(session, bad, replace(EX, trial_workers=2))


def test_local_stages_reject_the_results_directory_as_an_archive(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]]
) -> None:
    """An archive alias of the results directory is rejected.

    It is rejected before either trial pool can write files.
    """
    session = _planned(tmp_path / "s")
    alias = session.results_dir / ".." / "results"
    ex = replace(EX, trial_workers=2)
    with pytest.raises(ValueError, match="results directory"):
        silo.stream_local(session, PARAMS, ex, save_subproblems=alias)
    with pytest.raises(ValueError, match="results directory"):
        silo_solve.solve_trials(
            [(session.container_file(0, 0), session.results_file(0, 0), None)],
            PARAMS,
            ex.solver_options(),
            ex,
            then=alias,
        )
    assert not prepare_in_threads
    assert not session.results_dir.exists()


def test_local_stages_reject_stage_directories_as_archives(
    tmp_path: Path,
    fake: None,
    prepare_in_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aliases of stage directories are rejected before either pool starts."""
    session = _planned(tmp_path / "s")
    trial_pool = Mock(side_effect=AssertionError("solver pool started"))
    monkeypatch.setattr(silo_solve, "trial_pool", trial_pool)
    ex = replace(EX, trial_workers=2)
    for folder in (
        session.results_dir,
        session.localize_file(0, 0).parent,
        session.plan_file(0).parent,
        session.jobs_dir,
    ):
        alias = folder / ".." / folder.name
        with pytest.raises(ValueError, match=rf"{folder.name} directory"):
            silo.stream_local(session, PARAMS, ex, save_subproblems=alias)
    assert not prepare_in_threads
    trial_pool.assert_not_called()


def test_local_resume_preserves_standalone_containers(
    tmp_path: Path, fake: None, prepare_in_threads: list[tuple[int, int]]
) -> None:
    """A local rerun keeps prepared containers referenced by a solved job."""
    session = _planned(tmp_path / "s")
    prepared = silo.prepare(session, PARAMS, EX)
    (job,) = silo_solve.dispatch(session, PARAMS, 1, EX)
    silo_solve.solve_job(job, execution=EX)
    report = silo.run_silo(
        session.table_path,
        PARAMS,
        replace(EX, trial_workers=2),
        work_dir=session.work_dir,
        seeds_file=tmp_path / "seeds.h5",
    )
    assert len(prepared) == len(report["trials"]) == N_UNITS
    assert all(r["skipped"] == "up to date" for r in report["trials"])
    assert not prepare_in_threads
    assert all(unit["file"].is_file() for unit in prepared)
    again = silo_solve.solve_job(job, execution=EX)
    assert all(item is None for item in again["items"].values())


def test_local_stages_archive_to_a_directory_named_remove(
    tmp_path: Path,
    fake: None,
    prepare_in_threads: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative --save-subproblems directory named remove keeps files."""
    session = _planned(tmp_path / "s")
    monkeypatch.chdir(tmp_path)
    ex = replace(EX, trial_workers=1)
    silo.stream_local(session, PARAMS, ex, paths=[0], save_subproblems="remove")
    for t in range(session.n_trials):
        container = session.container_file(0, t)
        assert (tmp_path / "remove" / container.name).is_file()
        assert not container.exists()


def test_openblas_fallback_accepts_spaces_in_mapped_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without threadpoolctl, both BLAS fallbacks use the whole pathname."""
    path = "/opt/Science Tools/lib/libscipy_openblas.so"
    maps = mock_open(read_data=f"7f000-7ffff r-xp 0 08:01 42 {path}\n")
    lib = Mock(
        spec=[
            "scipy_openblas_set_num_threads",
            "scipy_openblas_get_num_threads",
        ]
    )
    lib.scipy_openblas_get_num_threads.return_value = 2
    load = Mock(return_value=lib)
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    monkeypatch.setattr("builtins.open", maps)
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert silo_session.limit_blas_threads(2) == 1
    assert parallel.blas_threads() == {path: 2}
    assert [call.args for call in load.call_args_list] == [(path,), (path,)]


def test_thread_limit_holds_after_the_libraries_are_loaded() -> None:
    """``thread_env`` limits a process whose numerical libraries are already loaded.

    The libraries are loaded with one thread per core: the solver process that
    solves in itself (--solver-workers 1) keeps to its threads.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("reads the loaded libraries from /proc")
    code = """
import ctypes, json, os
import numpy as np
import scipy.linalg
from giant_python.pipeline import silo_session
from giant_python.pipeline.silo_solve import thread_env

def counts():
    out = []
    for path in silo_session._loaded_openblas():
        lib = ctypes.CDLL(path)
        for name in silo_session._BLAS_SETTERS:
            get = getattr(lib, name.replace("_set_", "_get_"), None)
            if get is not None:
                out.append(int(get()))
                break
    return out

before = counts()
thread_env(2)
a = np.random.default_rng(0).random((300, 300))
np.linalg.solve(a, a @ a)
import torch
print(json.dumps({"before": before, "after": counts(),
                  "torch": torch.get_num_threads(),
                  "env": os.environ["OPENBLAS_NUM_THREADS"]}))
"""
    env = {k: v for k, v in os.environ.items() if k not in silo_session._THREAD_VARS}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["torch"] == 2 and got["env"] == "2"
    if not got["before"]:
        pytest.skip("no OpenBLAS with a thread setter is loaded")
    assert got["after"] == [2] * len(got["before"])


def test_solver_processes_start_with_their_threads() -> None:
    """The processes that solve whole trials start with the thread variables set.

    The variables are in their environment, so their libraries load with the
    solver's threads.
    """
    pool = silo_solve.trial_pool(SiloExecution(trial_workers=2, solver_threads=3), tasks=1)
    try:
        assert pool._max_workers == 1  # no more processes than trials
        for name in silo_session._THREAD_VARS:
            assert pool.submit(os.getenv, name).result() == "3"
    finally:
        pool.shutdown()


def test_plan_without_trial_images(tmp_path: Path, fake: None) -> None:
    """A plan read without its per-trial image stacks gives each trial's mean image.

    That is each trial's aligned mean image from the file, equal to the whole
    stack's, and everything else the prepare stage uses.
    """
    from giant_python.extraction.raster.plan import TrialStack, read_plan

    session = _planned(tmp_path / "s")
    f = session.plan_file(0)
    full = read_plan(f)
    light = read_plan(f, trial_images=False)
    assert isinstance(light.mean_aligned, TrialStack)
    assert light.mean_aligned.shape == full.mean_aligned.shape
    assert len(light.mean_aligned) == stages.N_TRIALS
    for t in range(stages.N_TRIALS):
        got = light.mean_aligned[t]
        assert got.dtype == full.mean_aligned.dtype
        np.testing.assert_array_equal(got, full.mean_aligned[t])
    assert light.mean_ims is None and light.act_ims is None
    assert light.act_aligned is None
    np.testing.assert_array_equal(light.sel, full.sel)
    np.testing.assert_array_equal(light.valid_trials, full.valid_trials)
    np.testing.assert_array_equal(light.mean_im, full.mean_im)
    assert len(light.groups) == len(full.groups) == silo.plan_subproblems(f)
    assert light.params == full.params and light.shape == full.shape
