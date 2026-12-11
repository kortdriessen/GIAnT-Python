"""The Multi-Process Service for registration workers that share a GPU."""

import os
import shutil
import stat
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock, patch

import pytest
import torch

from giant_python import cli
from giant_python.models.params import ExecutionOptions, MultiRoiRegistrationParams
from giant_python.pipeline import register
from giant_python.registration import mps

FAKE_CONTROL = """#!/bin/sh
# stands in for nvidia-cuda-mps-control: "-f" serves until told to quit
pipe="$CUDA_MPS_PIPE_DIRECTORY"
if [ "$1" = "-f" ]; then
    [ -n "$FAKE_MPS_FAILS" ] && exit 7
    "$FAKE_MPS_PYTHON" -c '
import socket, sys
socket.socket(socket.AF_UNIX).bind(sys.argv[1])
' "$pipe/control" || exit 1
    while [ ! -e "$pipe/quit" ]; do sleep 0.05; done
    exit 0
fi
read line
[ "$line" = "quit" ] && touch "$pipe/quit"
[ "$line" = "get_server_list" ] && [ -z "$FAKE_MPS_NO_SERVER" ] && echo 4242
exit 0
"""


@pytest.fixture(autouse=True)
def one_visible_device(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a single visible CUDA device for the stand-in tests.

    The machine checks see one CUDA device, as on a one-GPU machine (the
    real-daemon test sees the machine's own).
    """
    if "real_daemon" not in request.node.name:
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


@pytest.fixture
def fake_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide a stand-in control program and a test process that needs no GPU.

    Returns
    -------
    Path
        The path to the stand-in control program.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("the shell stand-in needs Linux")
    program = tmp_path / "nvidia-cuda-mps-control"
    program.write_text(FAKE_CONTROL)
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(mps.shutil, "which", lambda name: str(program))
    monkeypatch.setattr(mps, "_PROBE", "print('giant-mps-probe')")
    monkeypatch.setenv("FAKE_MPS_PYTHON", sys.executable)
    monkeypatch.delenv(mps.PIPE_VARIABLE, raising=False)
    monkeypatch.delenv(mps.LOG_VARIABLE, raising=False)
    return program


def test_start_says_why_it_cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check both expected reasons for startup refusal.

    Without the control program, or off Linux, the reason is given and
    nothing is started.
    """
    monkeypatch.setattr(mps.sys, "platform", "linux")
    monkeypatch.setattr(mps.shutil, "which", lambda name: None)
    with pytest.raises(mps.Unavailable, match="not installed") as why:
        mps.start()
    assert why.value.expected
    monkeypatch.setattr(mps.sys, "platform", "win32")
    with pytest.raises(mps.Unavailable, match="Linux") as why:
        mps.start()
    assert why.value.expected


def test_daemon_of_a_run_starts_serves_and_stops(fake_control: Path) -> None:
    """Check the daemon's lifecycle and environment.

    The daemon listens in a folder of its own; ``enter`` hands its
    variables to processes started from here; ``stop`` ends it, puts the
    environment back and removes the folder (and may be called twice).
    """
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


def test_enter_puts_back_what_was_set(fake_control: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A log folder set before the run is there again after it."""
    monkeypatch.setenv(mps.LOG_VARIABLE, "/somewhere/else")
    daemon = mps.start("cuda")
    daemon.enter()
    assert os.environ[mps.LOG_VARIABLE] != "/somewhere/else"
    daemon.stop()
    assert os.environ[mps.LOG_VARIABLE] == "/somewhere/else"
    assert mps.PIPE_VARIABLE not in os.environ


def test_gpu_mask_stays_with_daemon_and_is_restored(
    fake_control: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe and workers use the daemon's ordinals without a mask."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2")
    with patch.object(mps.subprocess, "Popen", wraps=mps.subprocess.Popen) as popen:
        daemon = mps.start("cuda:1")
    try:
        launch, probe = popen.call_args_list[:2]
        assert launch.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,2"
        assert probe.args[0][-1] == "cuda:1"
        assert "CUDA_VISIBLE_DEVICES" not in probe.kwargs["env"]
        daemon.enter()
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
    finally:
        daemon.stop()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,2"


@pytest.mark.parametrize(
    "probe, reason",
    [
        ("raise SystemExit('no device here')", "could not use the device"),
        ("print('something else')", "could not use the device"),
    ],
)
def test_a_daemon_that_does_not_serve_is_stopped(
    fake_control: Path, monkeypatch: pytest.MonkeyPatch, probe: str, reason: str
) -> None:
    """Check cleanup after a failed probe.

    When a test process cannot use the device through the daemon, the
    daemon is ended, its folder removed and the reason given.
    """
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


def test_a_daemon_without_a_server_is_not_trusted(
    fake_control: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a successful probe when the daemon has no server.

    A test process that reached the device while the daemon started no
    server did not go through the daemon.
    """
    monkeypatch.setenv("FAKE_MPS_NO_SERVER", "1")
    with pytest.raises(mps.Unavailable, match="no server"):
        mps.start("cuda")


def test_a_daemon_that_ends_at_once(fake_control: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A control program that exits instead of serving is reported."""
    monkeypatch.setenv("FAKE_MPS_FAILS", "1")
    with pytest.raises(mps.Unavailable, match="ended at once"):
        mps.start("cuda")


@pytest.mark.parametrize("prctl_status,moved", [(0, False), (0, True), (-1, False)])
def test_parent_death_callback_uses_prctl_resolved_before_fork(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prctl_status: int, moved: bool
) -> None:
    """The callback exits if prctl fails or the daemon was reparented."""
    monkeypatch.setattr(mps.sys, "platform", "linux")
    monkeypatch.setattr(mps.shutil, "which", lambda name: "fake")
    folder = tmp_path / "mps"
    folder.mkdir()
    monkeypatch.setattr(mps.tempfile, "mkdtemp", lambda **kw: str(folder))
    prctl = Mock(return_value=prctl_status)
    load = Mock(return_value=SimpleNamespace(prctl=prctl))
    monkeypatch.setattr(mps.ctypes, "CDLL", load)
    monkeypatch.setattr(os, "getppid", lambda: os.getpid() + int(moved))
    exit_child = Mock()
    monkeypatch.setattr(os, "_exit", exit_child)

    def fake_popen(*args: object, preexec_fn: Callable[[], None], **kwargs: object) -> NoReturn:
        """Run the callback after checking that libc was already loaded.

        Raises
        ------
        OSError
            Always after the callback, to block the launch.
        """
        load.assert_called_once()
        preexec_fn()
        raise OSError("launch blocked")

    monkeypatch.setattr(mps.subprocess, "Popen", fake_popen)
    with pytest.raises(mps.Unavailable, match="launch blocked"):
        mps.start()
    prctl.assert_called_once()
    if moved or prctl_status:
        exit_child.assert_called_once_with(1)
    else:
        exit_child.assert_not_called()


@pytest.mark.parametrize("part", ["root", "pipe", "log"])
def test_directory_creation_failures_fall_back_and_clean_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, part: str
) -> None:
    """Auto falls back on any mkdir failure and removes partial trees."""
    monkeypatch.setattr(mps.sys, "platform", "linux")
    monkeypatch.setattr(mps.shutil, "which", lambda name: "fake")
    monkeypatch.setattr(mps, "external", lambda: None)
    folder = tmp_path / "mps"
    mkdir = Path.mkdir

    def fail_mkdir(path: Path, *args: object, **kwargs: object) -> None:
        """Permit all directories except the selected startup step.

        Returns
        -------
        None
            The result of the original ``mkdir`` call.

        Raises
        ------
        PermissionError
            If creating the directory for the selected startup step.
        """
        if path == folder / part:
            raise PermissionError(part)
        return mkdir(path, *args, **kwargs)

    def make_root(**kwargs: object) -> str:
        """Stand in for mkdtemp and fail when testing the root step.

        Returns
        -------
        str
            The daemon's root directory path.

        Raises
        ------
        PermissionError
            If testing failure to create the root directory.
        """
        if part == "root":
            raise PermissionError(part)
        folder.mkdir()
        return str(folder)

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    monkeypatch.setattr(mps.tempfile, "mkdtemp", make_root)
    dispatch = Mock(return_value=[])
    monkeypatch.setattr(register, "map_trials", dispatch)
    register._register_jobs([], 2, torch.device("cuda"), ExecutionOptions())
    dispatch.assert_called_once()
    assert not folder.exists()


def test_external_daemon(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check both locations for an external control socket.

    A daemon named by the environment, or listening in the default
    folder, is the one the processes use.
    """
    monkeypatch.setattr(mps.sys, "platform", "linux")
    monkeypatch.delenv(mps.PIPE_VARIABLE, raising=False)
    monkeypatch.setattr(mps, "DEFAULT_PIPE", str(tmp_path / "none"))
    assert mps.external() is None
    default, given = tmp_path / "default", tmp_path / "given"
    path_stat = Path.stat

    def socket_stat(
        path: Path, *args: object, **kwargs: object
    ) -> os.stat_result | SimpleNamespace:
        """Simulate Unix socket metadata on any host.

        Returns
        -------
        os.stat_result or SimpleNamespace
            Synthetic mode metadata for a control socket, or the actual file metadata.
        """
        if path.name == "control" and path.parent in (default, given):
            return SimpleNamespace(st_mode=stat.S_IFSOCK)
        return path_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", socket_stat)
    monkeypatch.setattr(mps, "DEFAULT_PIPE", str(default))
    assert mps.external() == str(default)
    monkeypatch.setenv(mps.PIPE_VARIABLE, str(given))
    assert mps.external() == str(given)


def test_invalid_control_paths_do_not_prevent_starting_a_daemon(
    fake_control: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only sockets count as external, so a stale override gets replaced."""
    (tmp_path / "control").touch()
    monkeypatch.setattr(mps, "DEFAULT_PIPE", str(tmp_path))
    assert mps.external() is None
    monkeypatch.setenv(mps.PIPE_VARIABLE, str(tmp_path))
    assert mps.external() is None
    missing = str(tmp_path / "removed")
    monkeypatch.setenv(mps.PIPE_VARIABLE, missing)
    assert mps.external() is None
    monkeypatch.setattr(register, "_end_idle_workers", lambda: None)

    def run(*args: object, **kwargs: object) -> list[dict]:
        """Check the environment at worker dispatch.

        The workers inherit the new pipe path.

        Returns
        -------
        list[dict]
            An empty list of trial results.
        """
        assert os.environ[mps.PIPE_VARIABLE] != missing
        assert mps.external() == os.environ[mps.PIPE_VARIABLE]
        return []

    monkeypatch.setattr(register, "map_trials", run)
    ex = ExecutionOptions(gpu_workers=2, gpu_mps="on")
    register._register_jobs([], 2, torch.device("cuda"), ex)
    assert os.environ[mps.PIPE_VARIABLE] == missing


class _Service:
    """Stands in for a started daemon."""

    def __init__(self, log: list) -> None:
        """Record calls in ``log``."""
        self.log = log

    def enter(self) -> None:
        """Record the call to ``enter``."""
        self.log.append("enter")

    def stop(self) -> None:
        """Record the call to ``stop``."""
        self.log.append("stop")


def test_service_modes(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Check service selection by mode.

    'off' starts nothing; a daemon that is there already is left alone;
    'auto' goes on without the service where it cannot start and 'on'
    refuses.
    """
    calls = []
    monkeypatch.setattr(mps, "external", lambda: None)
    monkeypatch.setattr(mps, "start", lambda device: calls.append(device) or _Service(calls))
    dev = torch.device("cuda:0")
    assert register._shared_device_service(dev, "off") == (None, False)
    assert calls == []
    service, using_mps = register._shared_device_service(dev, "auto")
    assert isinstance(service, _Service)
    assert using_mps and calls == ["cuda:0"]

    def cannot(device: str) -> NoReturn:
        """Simulate an unavailable control program.

        Raises
        ------
        Unavailable
            No service here.
        """
        raise mps.Unavailable("not installed")

    monkeypatch.setattr(mps, "start", cannot)
    with caplog.at_level("INFO", logger=register.log.name):
        assert register._shared_device_service(dev, "auto") == (None, False)
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "take turns" in caplog.text and "not installed" in caplog.text
    with pytest.raises(RuntimeError, match="not installed"):
        register._shared_device_service(dev, "on")
    monkeypatch.setattr(mps, "external", lambda: "/tmp/nvidia-mps")
    assert register._shared_device_service(dev, "on") == (None, True)


@pytest.mark.parametrize("fails", [False, True])
def test_jobs_run_between_start_and_stop(monkeypatch: pytest.MonkeyPatch, fails: bool) -> None:
    """Check dispatch, daemon cleanup, and retries in order.

    The service is stopped when the workers are done, also when they
    raise, after the idle workers (which hold it) are ended; trials that
    met a device error while it was shared are registered again alone.
    """
    calls = []
    monkeypatch.setattr(
        register,
        "_shared_device_service",
        lambda device, mode: (calls.append(mode) or _Service(calls), True),
    )
    monkeypatch.setattr(register, "_end_idle_workers", lambda: calls.append("idle"))

    def run(
        func: Callable[[dict], dict], jobs: Iterable[dict], n_workers: int, desc: str | None
    ) -> list[dict]:
        """Simulate worker dispatch.

        Returns
        -------
        list[dict]
            Two trials: one fine, one that lost the device.

        Raises
        ------
        KeyboardInterrupt
            If simulating an interrupted dispatch.
        """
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
        lambda job: calls.append(("alone", job["threads"])) or {"failed": False, "error": None},
    )
    jobs = [
        {"dat": Path("a.dat"), "movie": Path("a.h5"), "stats": False},
        {"dat": Path("b.dat"), "movie": Path("b.h5"), "stats": False},
    ]
    args = (jobs, 2, torch.device("cuda"), ExecutionOptions(gpu_workers=2))
    if fails:
        with pytest.raises(KeyboardInterrupt):
            register._register_jobs(*args)
        assert calls == ["auto", "idle", "enter", "map", "idle", "stop"]
        return
    results = register._register_jobs(*args)
    assert calls == [
        "auto",
        "idle",
        "enter",
        "map",
        "idle",
        "stop",
        ("alone", None),
    ]
    assert [r["error"] for r in results] == [None, None]


@pytest.mark.parametrize("interrupt_at", [1, 2])
def test_interrupt_ending_workers_still_stops_service(
    fake_control: Path, monkeypatch: pytest.MonkeyPatch, interrupt_at: int
) -> None:
    """Both worker shutdowns preserve daemon cleanup on KeyboardInterrupt."""
    monkeypatch.setattr(mps, "DEFAULT_PIPE", "/no-daemon")
    monkeypatch.setenv(mps.LOG_VARIABLE, "previous")
    daemon = mps.start()
    folder = Path(daemon.environment[mps.PIPE_VARIABLE]).parent
    monkeypatch.setattr(mps, "start", lambda device: daemon)
    shutdowns = [None, None]
    shutdowns[interrupt_at - 1] = KeyboardInterrupt()
    monkeypatch.setattr(register, "_end_idle_workers", Mock(side_effect=shutdowns))
    monkeypatch.setattr(register, "map_trials", Mock(return_value=[]))
    try:
        with pytest.raises(KeyboardInterrupt):
            register._register_jobs([], 2, torch.device("cuda"), ExecutionOptions())
        assert daemon._process.poll() is not None
        assert not folder.exists()
        assert os.environ[mps.LOG_VARIABLE] == "previous"
        assert mps.PIPE_VARIABLE not in os.environ
    finally:
        daemon.stop()


def test_one_worker_and_the_cpu_start_no_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is shared with one process, or on the CPU."""
    monkeypatch.setattr(
        register,
        "_shared_device_service",
        lambda device, mode: pytest.fail("no service is needed"),
    )
    monkeypatch.setattr(register, "map_trials", lambda func, jobs, n_workers, desc: [])
    ex = ExecutionOptions(gpu_workers=4, max_workers=4)
    assert register._register_jobs([], 1, torch.device("cuda"), ex) == []
    assert register._register_jobs([], 4, torch.device("cpu"), ex) == []


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_other_systems_go_on_without_the_service(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, platform: str
) -> None:
    """Check MPS mode handling off Linux.

    On Windows or macOS the default (``gpu_mps='auto'``) starts no
    process, looks for no program, leaves the environment alone (also
    with the service's variable set) and does not warn: the workers run
    as they did before the option existed. Only ``'on'`` refuses.
    """

    def never(*args: object, **kwargs: object) -> NoReturn:
        """Fail on any call to the service.

        Raises
        ------
        AssertionError
            Nothing of the service may be touched.
        """
        raise AssertionError("the service was reached for")

    monkeypatch.setattr(mps.sys, "platform", platform)
    monkeypatch.setattr(mps.subprocess, "Popen", never)
    monkeypatch.setattr(mps.subprocess, "run", never)
    monkeypatch.setattr(mps.shutil, "which", never)
    monkeypatch.setattr(mps.tempfile, "mkdtemp", never)
    monkeypatch.setattr(register, "_end_idle_workers", never)
    monkeypatch.setenv(mps.PIPE_VARIABLE, "C:/somewhere")
    ran = []

    def run(
        func: Callable[[dict], dict], jobs: Iterable[dict], n_workers: int, desc: str | None
    ) -> list[dict]:
        """Record the environment at worker dispatch.

        Returns
        -------
        list[dict]
            The workers: one trial fine, one with an error of the device.
        """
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
        results = register._register_jobs(jobs, 2, dev, ExecutionOptions(gpu_workers=2))
    assert ran == [(2, "C:/somewhere")]
    assert [r["failed"] for r in results] == [False, True]  # as before
    assert [r.levelname for r in caplog.records] == ["INFO"]
    assert "Linux" in caplog.text
    assert mps.external() is None
    with pytest.raises(RuntimeError, match="Linux"):
        register._register_jobs(jobs, 2, dev, ExecutionOptions(gpu_workers=2, gpu_mps="on"))


def test_device_errors_are_retried_only_after_sharing() -> None:
    """Check the retry policy without MPS.

    Without the service only trials short of memory are registered
    again alone, as before.
    """
    jobs = [{"dat": Path("a.dat"), "movie": Path("a.h5"), "stats": False}]
    results = [{"failed": True, "error": "RuntimeError('CUDA error: x')"}]
    assert register._retry_alone(jobs, results) == results


@pytest.mark.parametrize("init_error", [None, RuntimeError("CUDA init failed")])
def test_worker_reports_cuda_setup_errors_despite_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch, init_error: RuntimeError | None
) -> None:
    """CUDA setup is a trial failure and cache cleanup preserves its result."""
    from giant_python.registration import multiroi

    setup = Mock(side_effect=init_error)
    cleanup = Mock(side_effect=RuntimeError("CUDA cleanup failed"))
    trial = Mock(return_value=SimpleNamespace(registration_failed=False))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", setup)
    monkeypatch.setattr(torch.cuda, "empty_cache", cleanup)
    monkeypatch.setattr(multiroi, "register_trial", trial)
    job = dict(
        dat="a.dat",
        first=1,
        last=2,
        movie="a.h5",
        adata="b.h5",
        params=None,
        device="cuda:1",
        threads=None,
        gpu_fraction=0.4,
    )
    assert register._register_job(job) == {
        "failed": init_error is not None,
        "error": repr(init_error) if init_error is not None else None,
    }
    setup.assert_called_once_with(0.4, 1)
    cleanup.assert_called_once()
    assert trial.called == (init_error is None)


def test_device_error_with_external_daemon_is_retried_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check isolated retries after sharing through an external daemon.

    Through a daemon that was there already, a trial with a device error
    is registered again alone (that daemon is neither started nor
    stopped).
    """
    monkeypatch.setattr(mps, "external", lambda: "/existing-mps")
    start = Mock()
    monkeypatch.setattr(mps, "start", start)
    success = {"failed": False, "error": None}
    failure = {"failed": True, "error": "RuntimeError('CUDA error: x')"}
    monkeypatch.setattr(register, "map_trials", Mock(return_value=[success, failure]))
    again = []

    def retry(job: dict) -> dict:
        """Stand in for the trial registered again.

        Returns
        -------
        dict
            The successful result of the retried trial.
        """
        again.append(job)
        return success

    monkeypatch.setattr(register, "_register_job", retry)
    monkeypatch.setattr(register, "_end_idle_workers", lambda: again.append("idle"))
    jobs = [dict(dat="a.dat"), dict(dat="b.dat", threads=4, gpu_fraction=0.4)]
    ex = ExecutionOptions(gpu_workers=2)
    assert register._register_jobs(jobs, 2, torch.device("cuda"), ex) == [
        success,
        success,
    ]
    # the workers that used the daemon end first: after a fault its server
    # takes new processes only once those it served have ended
    assert again == [
        "idle",
        dict(dat="b.dat", threads=None, gpu_fraction=None),
    ]
    start.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        "RuntimeError('CUDA error: an illegal memory access')",
        "RuntimeError('cuFFT error: CUFFT_INTERNAL_ERROR')",
        "RuntimeError('CUBLAS_STATUS_EXECUTION_FAILED')",
    ],
)
def test_device_errors_after_sharing_are_retried(
    monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    """Check which device errors qualify for a retry after sharing.

    Through the service, errors of CUDA and of its libraries (the grow
    schedule's FFTs, the products) are registered again alone.
    """
    done = {"failed": False, "error": None}
    again = []
    monkeypatch.setattr(register, "_register_job", lambda job: again.append(job) or done)
    jobs = [{"dat": Path("a.dat"), "movie": Path("a.h5"), "stats": False}]
    results = [{"failed": True, "error": error}]
    assert register._retry_alone(jobs, results, device_errors=True) == [done]
    assert len(again) == 1


def test_several_visible_devices_start_no_daemon(
    fake_control: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the single-device requirement for starting a daemon.

    With several CUDA devices visible no daemon is started (its device
    numbering there was not tried); that is the machine's normal state.
    """
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(mps.Unavailable, match="several CUDA devices") as why:
        mps.start("cuda:1")
    assert why.value.expected


def test_mps_option_reaches_the_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the MPS option from the CLI through to registration.

    ``--mps`` sets the execution option (default 'auto'), and other
    values are refused.
    """
    import numpy as np

    from giant_python.io import trial_table

    seen = []

    def fake(
        table: str | Path,
        params: MultiRoiRegistrationParams,
        execution: ExecutionOptions | None = None,
        **kwargs: object,
    ) -> dict:
        """Simulate a registration that records its execution options.

        Returns
        -------
        dict
            The motion correction fields for a single registered trial.
        """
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
        torch.cuda.is_available() and shutil.which(mps.CONTROL) and sys.platform.startswith("linux")
    ),
    reason="needs CUDA and nvidia-cuda-mps-control",
)
def test_real_daemon_serves_a_process_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise startup, CUDA access, and shutdown with a real daemon.

    On a machine with the service: a daemon of our own starts, a new
    process reaches the device through it, and it is gone after ``stop``
    (also with a process of this test still alive).

    Raises
    ------
    Unavailable
        If the daemon unexpectedly fails to start or serve.
    """
    import subprocess

    monkeypatch.delenv(mps.PIPE_VARIABLE, raising=False)
    try:
        daemon = mps.start("cuda")
    except mps.Unavailable as exc:
        if not exc.expected:
            raise
        pytest.skip(f"the service cannot be used here: {exc}")
    folder = Path(daemon.environment[mps.PIPE_VARIABLE]).parent
    try:
        assert len(daemon.servers()) == 1
        assert "disconnected" in daemon.log_tail(50)  # the test process
        daemon.enter()
        again = subprocess.run(
            [sys.executable, "-c", mps._PROBE, "cuda"],
            capture_output=True,
            timeout=180,
        )
        assert b"giant-mps-probe 28" in again.stdout, again.stderr
    finally:
        daemon.stop()
    assert daemon._process.poll() is not None
    assert not folder.exists()


def test_real_daemon_startup_failure_is_a_test_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected startup error fails the real test after prerequisites."""
    monkeypatch.setattr(mps, "start", Mock(side_effect=mps.Unavailable("early exit")))
    with pytest.raises(mps.Unavailable, match="early exit"):
        test_real_daemon_serves_a_process_and_stops(monkeypatch)
