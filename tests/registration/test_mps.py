"""The Multi-Process Service for registration workers that share a GPU."""

import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
import torch

from giant_python import cli
from giant_python.models.params import ExecutionOptions
from giant_python.pipeline import register
from giant_python.registration import mps

FAKE_CONTROL = """#!/bin/sh
# stands in for nvidia-cuda-mps-control: "-f" serves until told to quit
pipe="$CUDA_MPS_PIPE_DIRECTORY"
if [ "$1" = "-f" ]; then
    [ -n "$FAKE_MPS_FAILS" ] && exit 7
    touch "$pipe/control"
    while [ ! -e "$pipe/quit" ]; do sleep 0.05; done
    exit 0
fi
read line
[ "$line" = "quit" ] && touch "$pipe/quit"
[ "$line" = "get_server_list" ] && [ -z "$FAKE_MPS_NO_SERVER" ] && echo 4242
exit 0
"""


@pytest.fixture
def fake_control(tmp_path, monkeypatch):
    """A stand-in control program, and a test process that needs no GPU."""
    program = tmp_path / "nvidia-cuda-mps-control"
    program.write_text(FAKE_CONTROL)
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(mps.shutil, "which", lambda name: str(program))
    monkeypatch.setattr(mps, "_PROBE", "print('giant-mps-probe')")
    monkeypatch.delenv(mps.PIPE_VARIABLE, raising=False)
    monkeypatch.delenv(mps.LOG_VARIABLE, raising=False)
    return program


def test_start_says_why_it_cannot(monkeypatch):
    """Without the control program, or off Linux, the reason is given and
    nothing is started."""
    monkeypatch.setattr(mps.shutil, "which", lambda name: None)
    with pytest.raises(mps.Unavailable, match="not installed") as why:
        mps.start()
    assert why.value.expected
    monkeypatch.setattr(mps.sys, "platform", "win32")
    with pytest.raises(mps.Unavailable, match="Linux") as why:
        mps.start()
    assert why.value.expected


def test_daemon_of_a_run_starts_serves_and_stops(fake_control):
    """The daemon listens in a folder of its own; ``enter`` hands its
    variables to processes started from here; ``stop`` ends it, puts the
    environment back and removes the folder (and may be called twice)."""
    daemon = mps.start("cuda")
    folder = Path(daemon.environment[mps.PIPE_VARIABLE]).parent
    assert (folder / "pipe" / "control").exists()
    assert daemon._process.poll() is None
    assert mps.PIPE_VARIABLE not in os.environ
    daemon.enter()
    assert os.environ[mps.PIPE_VARIABLE] == str(folder / "pipe")
    assert os.environ[mps.LOG_VARIABLE] == str(folder / "log")
    assert mps.external() == str(folder / "pipe")
    daemon.stop()
    assert daemon._process.poll() == 0
    assert mps.PIPE_VARIABLE not in os.environ
    assert mps.LOG_VARIABLE not in os.environ
    assert not folder.exists()
    daemon.stop()


def test_enter_puts_back_what_was_set(fake_control, monkeypatch):
    """A log folder set before the run is there again after it."""
    monkeypatch.setenv(mps.LOG_VARIABLE, "/somewhere/else")
    daemon = mps.start("cuda")
    daemon.enter()
    assert os.environ[mps.LOG_VARIABLE] != "/somewhere/else"
    daemon.stop()
    assert os.environ[mps.LOG_VARIABLE] == "/somewhere/else"
    assert mps.PIPE_VARIABLE not in os.environ


@pytest.mark.parametrize(
    "probe, reason",
    [
        ("raise SystemExit('no device here')", "could not use the device"),
        ("print('something else')", "could not use the device"),
    ],
)
def test_a_daemon_that_does_not_serve_is_stopped(
    fake_control, monkeypatch, probe, reason
):
    """When a test process cannot use the device through the daemon, the
    daemon is ended, its folder removed and the reason given."""
    monkeypatch.setattr(mps, "_PROBE", probe)
    made = []
    mkdtemp = mps.tempfile.mkdtemp
    monkeypatch.setattr(
        mps.tempfile,
        "mkdtemp",
        lambda **kw: made.append(mkdtemp(**kw)) or made[-1],
    )
    with pytest.raises(mps.Unavailable, match=reason):
        mps.start("cuda")
    assert len(made) == 1 and not Path(made[0]).exists()


def test_a_daemon_without_a_server_is_not_trusted(fake_control, monkeypatch):
    """A test process that reached the device while the daemon started no
    server did not go through the daemon."""
    monkeypatch.setenv("FAKE_MPS_NO_SERVER", "1")
    with pytest.raises(mps.Unavailable, match="no server"):
        mps.start("cuda")


def test_a_daemon_that_ends_at_once(fake_control, monkeypatch):
    """A control program that exits instead of serving is reported."""
    monkeypatch.setenv("FAKE_MPS_FAILS", "1")
    with pytest.raises(mps.Unavailable, match="ended at once"):
        mps.start("cuda")


def test_external_daemon(monkeypatch, tmp_path):
    """A daemon named by the environment, or listening in the default
    folder, is the one the processes use."""
    monkeypatch.delenv(mps.PIPE_VARIABLE, raising=False)
    monkeypatch.setattr(mps, "DEFAULT_PIPE", str(tmp_path / "none"))
    assert mps.external() is None
    (tmp_path / "control").write_text("")
    monkeypatch.setattr(mps, "DEFAULT_PIPE", str(tmp_path))
    assert mps.external() == str(tmp_path)
    monkeypatch.setenv(mps.PIPE_VARIABLE, "/given")
    assert mps.external() == "/given"


class _Service:
    """Stands in for a started daemon."""

    def __init__(self, log):
        """Record calls in ``log``."""
        self.log = log

    def enter(self):
        """Recorded."""
        self.log.append("enter")

    def stop(self):
        """Recorded."""
        self.log.append("stop")


def test_service_modes(monkeypatch, caplog):
    """'off' starts nothing; a daemon that is there already is left alone;
    'auto' goes on without the service where it cannot start and 'on'
    refuses; a started daemon is entered after idle workers are ended."""
    calls = []
    monkeypatch.setattr(mps, "external", lambda: None)
    monkeypatch.setattr(
        register, "_end_idle_workers", lambda: calls.append("idle")
    )
    monkeypatch.setattr(
        mps, "start", lambda device: calls.append(device) or _Service(calls)
    )
    dev = torch.device("cuda:0")
    assert register._shared_device_service(dev, "off") is None
    assert calls == []
    service = register._shared_device_service(dev, "auto")
    assert isinstance(service, _Service)
    assert calls == ["cuda:0", "idle", "enter"]

    def cannot(device):
        """No service here."""
        raise mps.Unavailable("not installed")

    monkeypatch.setattr(mps, "start", cannot)
    with caplog.at_level("INFO", logger=register.log.name):
        assert register._shared_device_service(dev, "auto") is None
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "take turns" in caplog.text and "not installed" in caplog.text
    with pytest.raises(RuntimeError, match="not installed"):
        register._shared_device_service(dev, "on")
    monkeypatch.setattr(mps, "external", lambda: "/tmp/nvidia-mps")
    assert register._shared_device_service(dev, "on") is None


@pytest.mark.parametrize("fails", [False, True])
def test_jobs_run_between_start_and_stop(monkeypatch, fails):
    """The service is stopped when the workers are done, also when they
    raise, after the idle workers (which hold it) are ended; trials that
    met a device error while it was shared are registered again alone."""
    calls = []
    monkeypatch.setattr(
        register,
        "_shared_device_service",
        lambda device, mode: calls.append(mode) or _Service(calls),
    )
    monkeypatch.setattr(
        register, "_end_idle_workers", lambda: calls.append("idle")
    )

    def run(func, jobs, n_workers, desc):
        """Two trials: one fine, one that lost the device."""
        calls.append("map")
        if fails:
            raise KeyboardInterrupt
        return [
            {"failed": False, "error": None},
            {"failed": True, "error": "RuntimeError('CUDA error: x')"},
        ]

    monkeypatch.setattr(register, "map_trials", run)
    monkeypatch.setattr(
        register,
        "_register_job",
        lambda job: calls.append(("alone", job["threads"]))
        or {"failed": False, "error": None},
    )
    jobs = [
        {"dat": Path("a.dat"), "movie": Path("a.h5"), "stats": False},
        {"dat": Path("b.dat"), "movie": Path("b.h5"), "stats": False},
    ]
    args = (jobs, 2, torch.device("cuda"), ExecutionOptions(gpu_workers=2))
    if fails:
        with pytest.raises(KeyboardInterrupt):
            register._register_jobs(*args)
        assert calls == ["auto", "map", "idle", "stop"]
        return
    results = register._register_jobs(*args)
    assert calls == ["auto", "map", "idle", "stop", ("alone", None)]
    assert [r["error"] for r in results] == [None, None]


def test_one_worker_and_the_cpu_start_no_service(monkeypatch):
    """Nothing is shared with one process, or on the CPU."""
    monkeypatch.setattr(
        register,
        "_shared_device_service",
        lambda device, mode: pytest.fail("no service is needed"),
    )
    monkeypatch.setattr(
        register, "map_trials", lambda func, jobs, n_workers, desc: []
    )
    ex = ExecutionOptions(gpu_workers=4, max_workers=4)
    assert register._register_jobs([], 1, torch.device("cuda"), ex) == []
    assert register._register_jobs([], 4, torch.device("cpu"), ex) == []


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_other_systems_go_on_without_the_service(
    monkeypatch, caplog, platform
):
    """On Windows or macOS the default (``gpu_mps='auto'``) starts no
    process, looks for no program, leaves the environment alone (also
    with the service's variable set) and does not warn: the workers run
    as they did before the option existed. Only ``'on'`` refuses."""

    def never(*args, **kwargs):
        """Nothing of the service may be touched."""
        raise AssertionError("the service was reached for")

    monkeypatch.setattr(mps.sys, "platform", platform)
    monkeypatch.setattr(mps.subprocess, "Popen", never)
    monkeypatch.setattr(mps.subprocess, "run", never)
    monkeypatch.setattr(mps.shutil, "which", never)
    monkeypatch.setattr(mps.tempfile, "mkdtemp", never)
    monkeypatch.setattr(register, "_end_idle_workers", never)
    monkeypatch.setenv(mps.PIPE_VARIABLE, "C:/somewhere")
    ran = []

    def run(func, jobs, n_workers, desc):
        """The workers: one trial fine, one with an error of the device."""
        ran.append((n_workers, os.environ[mps.PIPE_VARIABLE]))
        return [
            {"failed": False, "error": None},
            {"failed": True, "error": "RuntimeError('CUDA error: x')"},
        ]

    monkeypatch.setattr(register, "map_trials", run)
    monkeypatch.setattr(register, "_register_job", never)
    jobs = [
        {"dat": Path("a.dat"), "movie": Path("a.h5"), "stats": False},
        {"dat": Path("b.dat"), "movie": Path("b.h5"), "stats": False},
    ]
    dev = torch.device("cuda")
    with caplog.at_level("INFO", logger=register.log.name):
        results = register._register_jobs(
            jobs, 2, dev, ExecutionOptions(gpu_workers=2)
        )
    assert ran == [(2, "C:/somewhere")]
    assert [r["failed"] for r in results] == [False, True]  # as before
    assert [r.levelname for r in caplog.records] == ["INFO"]
    assert "Linux" in caplog.text
    assert mps.external() is None
    with pytest.raises(RuntimeError, match="Linux"):
        register._register_jobs(
            jobs, 2, dev, ExecutionOptions(gpu_workers=2, gpu_mps="on")
        )


def test_device_errors_are_retried_only_after_sharing():
    """Without the service only trials short of memory are registered
    again alone, as before."""
    jobs = [{"dat": Path("a.dat"), "movie": Path("a.h5"), "stats": False}]
    results = [{"failed": True, "error": "RuntimeError('CUDA error: x')"}]
    assert register._retry_alone(jobs, results) == results


def test_mps_option_reaches_the_pipeline(monkeypatch):
    """``--mps`` sets the execution option (default 'auto'), and other
    values are refused."""
    from types import SimpleNamespace

    import numpy as np

    from giant_python.io import trial_table

    seen = []

    def fake(table, params, execution=None, **kwargs):
        """A registration that records its execution options."""
        seen.append(execution.gpu_mps)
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
    assert cli.main(["register", "trial_table.h5", "--mps", "off"]) == 0
    assert cli.main(["register", "trial_table.h5", "--mps", "on"]) == 0
    assert seen == ["auto", "off", "on"]
    with pytest.raises(ValueError, match="gpu_mps"):
        ExecutionOptions(gpu_mps="yes")


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and shutil.which(mps.CONTROL)
        and sys.platform.startswith("linux")
    ),
    reason="needs CUDA and nvidia-cuda-mps-control",
)
def test_real_daemon_serves_a_process_and_stops(monkeypatch):
    """On a machine with the service: a daemon of our own starts, a new
    process reaches the device through it, and it is gone after ``stop``
    (also with a process of this test still alive)."""
    import subprocess

    monkeypatch.delenv(mps.PIPE_VARIABLE, raising=False)
    try:
        daemon = mps.start("cuda")
    except mps.Unavailable as exc:  # e.g. a device in exclusive mode
        pytest.skip(f"the service cannot be used here: {exc}")
    folder = Path(daemon.environment[mps.PIPE_VARIABLE]).parent
    try:
        assert len(daemon.servers()) == 1
        assert "disconnected" in daemon.log_tail(50)  # the test process
        again = subprocess.run(
            [sys.executable, "-c", mps._PROBE, "cuda"],
            env={**os.environ, **daemon.environment},
            capture_output=True,
            timeout=180,
        )
        assert b"giant-mps-probe 28" in again.stdout, again.stderr
    finally:
        daemon.stop()
    assert daemon._process.poll() is not None
    assert not folder.exists()
