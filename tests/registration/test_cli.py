"""The giant register command's summary and exit code."""

from pathlib import Path

import numpy as np
import pytest

from giant_python import cli
from giant_python.models.params import ExecutionOptions, MultiRoiRegistrationParams


@pytest.mark.parametrize(
    "failed,names,recorded,code",
    [
        ([[False, False]], [["a.h5", "b.h5"]], [["x", "y"]], 0),
        ([[False, True]], [["a.h5", "b.h5"]], [["x", "y"]], 0),
        ([[True, True]], [["a.h5", ""]], [["x", "y"]], 1),
        ([[False, True]], [["a.h5", ""]], [["x", ""]], 0),
    ],
)
def test_register_reports_failed_trials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failed: list[list[bool]],
    names: list[list[str]],
    recorded: list[list[str]],
    code: int,
) -> None:
    """Flagged trials are listed.

    A trial that raised makes the exit code nonzero; a cell without a
    recording is listed as skipped.
    """
    from types import SimpleNamespace

    from giant_python.io import trial_table
    from giant_python.pipeline import register

    fields = {
        "registration_failed": np.array(failed),
        "fn_reg_ds": np.array(names, dtype=object),
        "fn_adata": np.array(names, dtype=object),
        "align_params": {},
    }
    monkeypatch.setattr(register, "register_multiroi", lambda *a, **k: fields)
    table = SimpleNamespace(filename=np.array(recorded, dtype=object))
    monkeypatch.setattr(trial_table, "read_trial_table", lambda path: table)
    assert cli.main(["register", "trial_table.h5"]) == code
    out, err = capsys.readouterr()
    n_rec = sum(r != "" for r in recorded[0])
    registered = sum(n != "" for n in names[0])
    assert f"{registered} of {n_rec} trials registered" in out
    flagged = any(f and n for f, n in zip(failed[0], names[0]))
    assert ("registrationFailed" in out) == flagged
    assert ("trial 2 (path 1)" in err) == (code == 1)
    assert ("No recording (skipped): trial 2 (path 1)" in out) == (n_rec == 1)


@pytest.mark.parametrize("flags,save_tif", [([], False), (["--h5"], False), (["--tif"], True)])
def test_register_movie_format(
    monkeypatch: pytest.MonkeyPatch, flags: list[str], save_tif: bool
) -> None:
    """Registered movies are HDF5 unless --tif asks for TIFF."""
    from types import SimpleNamespace

    from giant_python.io import trial_table
    from giant_python.pipeline import register

    seen = {}

    def fake(table: str | Path, params: MultiRoiRegistrationParams, **kwargs: object) -> dict:
        """Fake a registration that records its parameters and writes nothing.

        Returns
        -------
        dict
            The result fields of a single registered trial.
        """
        seen["params"] = params
        return {
            "registration_failed": np.array([[False]]),
            "fn_reg_ds": np.array([["a"]], dtype=object),
            "fn_adata": np.array([["a"]], dtype=object),
            "align_params": {},
        }

    monkeypatch.setattr(register, "register_multiroi", fake)
    table = SimpleNamespace(filename=np.array([["x"]], dtype=object))
    monkeypatch.setattr(trial_table, "read_trial_table", lambda path: table)
    assert cli.main(["register", "trial_table.h5", *flags]) == 0
    assert seen["params"].save_tif is save_tif


def test_register_movie_formats_exclusive() -> None:
    """``--tif`` and --h5 cannot be combined."""
    with pytest.raises(SystemExit):
        cli.main(["register", "trial_table.h5", "--tif", "--h5"])


def test_register_gpu_workers_reach_the_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--gpu-workers`` sets the execution option (default 1)."""
    from types import SimpleNamespace

    from giant_python.io import trial_table
    from giant_python.pipeline import register

    seen = []

    def fake(
        table: str | Path,
        params: MultiRoiRegistrationParams,
        execution: ExecutionOptions | None = None,
        **kwargs: object,
    ) -> dict:
        """Fake a registration that records its execution options.

        Returns
        -------
        dict
            The result fields of a single registered trial.
        """
        seen.append(execution.gpu_workers)
        return {
            "registration_failed": np.array([[False]]),
            "fn_reg_ds": np.array([["a"]], dtype=object),
            "fn_adata": np.array([["a"]], dtype=object),
            "align_params": {},
        }

    monkeypatch.setattr(register, "register_multiroi", fake)
    table = SimpleNamespace(filename=np.array([["x"]], dtype=object))
    monkeypatch.setattr(trial_table, "read_trial_table", lambda path: table)
    assert cli.main(["register", "trial_table.h5"]) == 0
    assert cli.main(["register", "trial_table.h5", "--gpu-workers", "8"]) == 0
    assert seen == [1, 8]


def test_job_workers_per_device() -> None:
    """Processes and threads per process.

    max_workers on the CPU, gpu_workers on CUDA, never more
    processes than trials.
    """
    from giant_python.models.params import ExecutionOptions
    from giant_python.pipeline.register import GPU_JOB_THREADS, job_workers

    ex = ExecutionOptions(max_workers=6, gpu_workers=8)
    assert job_workers("cpu", ex, 100, 128) == (6, 21)
    assert job_workers("cpu", ex, 1, 128) == (1, None)
    assert job_workers("cuda", ex, 100, 128) == (8, GPU_JOB_THREADS)
    assert job_workers("cuda", ex, 3, 128) == (3, GPU_JOB_THREADS)
    assert job_workers("cuda", ex, 100, 8) == (8, 1)
    assert job_workers("cuda", ExecutionOptions(), 100, 128) == (1, None)
    with pytest.raises(ValueError):
        ExecutionOptions(gpu_workers=0)


def test_trials_short_of_device_memory_are_registered_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After several trials shared a device, some trials run again.

    A trial that ran out of memory and a registered trial without its
    statistics file run again, alone; other failures and complete trials do
    not.
    """
    from giant_python.pipeline import register
    from giant_python.registration.stats.io import stats_path

    def job(name: str, stats: bool = True) -> dict:
        """Build a job whose movie is name in the test folder.

        Returns
        -------
        dict
            The job: the recording, the movie, whether to compute statistics,
            and its threads and GPU fraction.
        """
        movie = tmp_path / f"{name}_REGISTERED_DOWNSAMPLED-80Hz.h5"
        return {
            "dat": tmp_path / f"{name}.dat",
            "movie": movie,
            "stats": stats,
            "threads": 4,
            "gpu_fraction": 0.2,
        }

    jobs = [job(n) for n in ("ok", "oom", "nostats", "broken")]
    jobs.append(job("unasked", stats=False))
    stats_path(jobs[0]["movie"]).touch()
    results = [
        {"failed": False, "error": None},
        {"failed": True, "error": "OutOfMemoryError('CUDA out of memory.')"},
        {"failed": False, "error": None},
        {"failed": True, "error": "ValueError('unreadable')"},
        {"failed": False, "error": None},
    ]
    again = []

    def fake(j: dict) -> dict:
        """Record the job and report success.

        Returns
        -------
        dict
            A result that is not failed and has no error.
        """
        again.append((Path(j["dat"]).stem, j["threads"], j["gpu_fraction"]))
        return {"failed": False, "error": None}

    monkeypatch.setattr(register, "_register_job", fake)
    out = register._retry_alone(jobs, results)
    assert again == [("oom", None, None), ("nostats", None, None)]
    assert [r["failed"] for r in out] == [False, False, False, True, False]


@pytest.mark.parametrize(
    "flags,compensate",
    [([], True), (["--compensate-online"], True), (["--no-compensate-online"], False)],
)
def test_register_online_compensation(monkeypatch, flags, compensate):
    """Registration undoes the online motion correction unless ``--no-compensate-online``."""
    from types import SimpleNamespace

    from giant_python.io import trial_table
    from giant_python.pipeline import register

    seen = {}

    def fake(table, params, **kwargs):
        """A registration that records its parameters and writes nothing."""
        seen["params"] = params
        return {
            "registration_failed": np.array([[False]]),
            "fn_reg_ds": np.array([["a"]], dtype=object),
            "fn_adata": np.array([["a"]], dtype=object),
            "align_params": {},
        }

    monkeypatch.setattr(register, "register_multiroi", fake)
    table = SimpleNamespace(filename=np.array([["x"]], dtype=object))
    monkeypatch.setattr(trial_table, "read_trial_table", lambda path: table)
    assert cli.main(["register", "trial_table.h5", *flags]) == 0
    assert seen["params"].compensate_online is compensate


def test_register_compensation_flags_exclusive():
    """``--compensate-online`` and ``--no-compensate-online`` cannot be combined."""
    with pytest.raises(SystemExit):
        cli.main(["register", "trial_table.h5", "--compensate-online", "--no-compensate-online"])
