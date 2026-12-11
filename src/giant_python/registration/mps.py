"""NVIDIA's Multi-Process Service for trials registered at once on one GPU.

Processes that share a CUDA device take turns on it: the device is handed
from one to the next, and each process's calls wait for its turn. The
frame loop of registration makes many small calls, so several processes
gain little that way (four were 1.7 times one on a 48 GB card). Through the
Multi-Process Service (MPS) the processes' calls run side by side: eight
processes were then 5 times one, with the same files.

:func:`start` starts a control daemon that belongs to one run: it listens in
a temporary folder of its own (``CUDA_MPS_PIPE_DIRECTORY``), so only the
processes started with :attr:`Daemon.environment` use it, and every other
program on the device goes on as before. It runs as a child of this process
and ends with it. Where the service cannot be used (no ``nvidia-cuda-mps-
control`` program, not Linux, the daemon does not start, or a process
cannot reach the device through it), :func:`start` says why and the caller
goes on without it.

:func:`start` starts a daemon only where one CUDA device is visible
(``CUDA_VISIBLE_DEVICES`` chooses one on a machine with several): which
devices the processes of a daemon that sees several get, and in what order,
was not tried (NVIDIA's MPS renumbers them, and leaves out older devices
next to newer ones). The run's daemon keeps ``CUDA_VISIBLE_DEVICES`` and its
clients drop it, so that they see the daemon's one device as device 0, as
the run does.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

CONTROL = "nvidia-cuda-mps-control"
"""The control program of the service (part of the NVIDIA driver)."""

PIPE_VARIABLE = "CUDA_MPS_PIPE_DIRECTORY"
LOG_VARIABLE = "CUDA_MPS_LOG_DIRECTORY"
VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"

DEFAULT_PIPE = "/tmp/nvidia-mps"
"""Where a daemon started without a folder of its own listens."""

START_TIMEOUT = 15.0
"""Seconds to wait for the daemon's control socket."""

PROBE_TIMEOUT = 180.0
"""Seconds a test process may take to reach the device through the daemon
(it imports torch and makes one tensor)."""

STOP_TIMEOUT = 10.0
"""Seconds to wait for the daemon to take the request to quit, and then to
end, before it is ended by a signal (it waits for processes that still use
it; the run's workers have ended by then)."""

_PROBE = (
    "import sys, torch\n"
    "x = torch.arange(8, device=sys.argv[1]).sum().item()\n"
    "print('giant-mps-probe', x)\n"
)


class Unavailable(RuntimeError):
    """The service cannot be used here; the message says why.

    ``expected`` is True where the machine simply does not have it (not
    Linux, no control program) and False where it should have worked.
    """

    def __init__(self, message: str, expected: bool = False) -> None:
        """Keep the reason and whether it is the machine's normal state."""
        super().__init__(message)
        self.expected = expected


def external() -> str | None:
    """Find a daemon that the processes of this run would use anyway.

    Returns
    -------
    str or None
        The folder with a control socket, using ``CUDA_MPS_PIPE_DIRECTORY``
        if set and the default folder otherwise. None off Linux.
    """
    if not sys.platform.startswith("linux"):
        return None  # the service exists on Linux only
    folder = os.environ.get(PIPE_VARIABLE, DEFAULT_PIPE)
    if folder:
        try:
            if stat.S_ISSOCK((Path(folder) / "control").stat().st_mode):
                return folder
        except OSError:
            pass
    return None


class Daemon:
    """A control daemon of the Multi-Process Service that belongs to one run.

    Use :func:`start`.

    Attributes
    ----------
    environment : dict
        The pipe and log variables with which a process uses this daemon.
    """

    def __init__(self, process: subprocess.Popen, folder: Path, program: str) -> None:
        """Keep the started daemon."""
        self._process = process
        self._folder = folder
        self._program = program
        self._saved: dict[str, str | None] | None = None
        self.environment = {
            PIPE_VARIABLE: str(folder / "pipe"),
            LOG_VARIABLE: str(folder / "log"),
        }

    def enter(self) -> None:
        """Prepare the environment for the daemon's clients.

        Set the daemon's variables and unset the client GPU mask until
        :meth:`stop`, so that processes started here use its devices.
        """
        if self._saved is None:
            self._saved = {k: os.environ.get(k) for k in (*self.environment, VISIBLE_DEVICES)}
            os.environ.update(self.environment)
            os.environ.pop(VISIBLE_DEVICES, None)

    def _leave(self) -> None:
        """Put this process's environment back."""
        if self._saved is not None:
            for key, value in self._saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            self._saved = None

    def servers(self) -> list[int]:
        """List the daemon's server process IDs.

        Returns
        -------
        list[int]
            Process numbers of the servers the daemon has started (one per
            user whose processes use it); empty if it cannot be asked.
        """
        try:
            done = subprocess.run(
                [self._program],
                input=b"get_server_list\n",
                env={**os.environ, **self.environment},
                capture_output=True,
                timeout=STOP_TIMEOUT,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        return [int(x) for x in done.stdout.split() if x.isdigit()]

    def log_tail(self, lines: int = 5) -> str:
        """Collect the end of each daemon log.

        Returns
        -------
        str
            The last lines of the daemon's logs (for messages).
        """
        out = []
        # in the foreground the daemon and its server write to the output
        for name in ("daemon.out", "control.log", "server.log"):
            path = self._folder / "log" / name
            try:
                text = path.read_text(errors="replace").splitlines()
            except OSError:
                continue
            out += [f"{name}: {line}" for line in text[-lines:]]
        return "\n".join(out)

    def stop(self) -> None:
        """End the daemon and remove its folder.

        The processes that used it must have ended. Never raises.
        """
        self._leave()
        try:
            if self._process.poll() is None:
                try:
                    subprocess.run(
                        [self._program],
                        input=b"quit\n",
                        env={**os.environ, **self.environment},
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=STOP_TIMEOUT,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
                try:
                    self._process.wait(timeout=STOP_TIMEOUT)
                except subprocess.TimeoutExpired:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait()
        except Exception:  # stopping is clean-up: the run's result stands
            log.exception("the MPS daemon did not stop cleanly")
        finally:
            shutil.rmtree(self._folder, ignore_errors=True)


def _probe(daemon: Daemon, device: str) -> None:
    """Reach ``device`` through the daemon from a new process.

    Raises
    ------
    Unavailable
        If the process fails or takes too long.
    """
    env = {**os.environ, **daemon.environment}
    env.pop(VISIBLE_DEVICES, None)
    try:
        done = subprocess.run(
            [sys.executable, "-c", _PROBE, device],
            env=env,
            capture_output=True,
            timeout=PROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise Unavailable("a process did not reach the device through it")
    except OSError as exc:
        raise Unavailable(f"a test process could not start ({exc})")
    if done.returncode != 0 or b"giant-mps-probe" not in done.stdout:
        last = done.stderr.decode(errors="replace").strip().splitlines()
        raise Unavailable(
            "a process could not use the device through it" + (f" ({last[-1]})" if last else "")
        )
    if not daemon.servers():
        # the process reached the device, but not through this daemon
        raise Unavailable("the daemon started no server for the device")


def _wait_for_socket(process: subprocess.Popen, path: Path) -> None:
    """Wait for the control socket while the daemon is still running.

    Raises
    ------
    Unavailable
        If the daemon exits or does not open its socket before the deadline.
    """
    deadline = time.monotonic() + START_TIMEOUT
    while not path.exists():
        if process.poll() is not None:
            raise Unavailable(f"{CONTROL} ended at once (exit {process.returncode})")
        if time.monotonic() > deadline:
            raise Unavailable(f"{CONTROL} did not open its socket")
        time.sleep(0.05)


def _control_program() -> str:
    """Find the control program for this run.

    Returns
    -------
    str
        The control program, where this machine can run the service for the
        run.

    Raises
    ------
    Unavailable
        Not Linux, the control program is not installed, or several CUDA
        devices are visible (all reasons that are the machine's normal
        state).
    """
    if not sys.platform.startswith("linux"):
        raise Unavailable("the Multi-Process Service needs Linux", expected=True)
    program = shutil.which(CONTROL)
    if program is None:
        raise Unavailable(f"{CONTROL} is not installed", expected=True)
    import torch

    if torch.cuda.device_count() > 1:
        raise Unavailable(
            "several CUDA devices are visible (the service is started where "
            "one is: CUDA_VISIBLE_DEVICES chooses it)",
            expected=True,
        )
    return program


def start(device: str = "cuda") -> Daemon:
    """Start a control daemon for this run and check that it serves.

    Parameters
    ----------
    device : str
        The CUDA device the run uses (``'cuda'`` or ``'cuda:N'``); a test
        process makes one tensor on it through the daemon.

    Returns
    -------
    Daemon
        Call :meth:`Daemon.enter` before starting the processes that are to
        use it and :meth:`Daemon.stop` when they have ended.

    Raises
    ------
    Unavailable
        With the reason: not Linux, the control program is not installed,
        several CUDA devices are visible, the daemon did not start, or the
        test process could not use the device through it. Nothing is left
        running.
    """
    program = _control_program()
    folder = None
    try:
        folder = Path(tempfile.mkdtemp(prefix="giant-mps-"))
        (folder / "pipe").mkdir()
        (folder / "log").mkdir()
        env = {
            **os.environ,
            PIPE_VARIABLE: str(folder / "pipe"),
            LOG_VARIABLE: str(folder / "log"),
        }
        prctl = ctypes.CDLL("libc.so.6").prctl
        parent_pid = os.getpid()

        def end_with_parent() -> None:
            """Set PR_SET_PDEATHSIG and check the parent survived the fork."""
            if prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent_pid:
                os._exit(1)

        with open(folder / "log" / "daemon.out", "wb") as out:
            process = subprocess.Popen(
                [program, "-f"],  # in the foreground: a child of this run
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                preexec_fn=end_with_parent,
            )
    except OSError as exc:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        raise Unavailable(f"{CONTROL} could not be started ({exc})")
    daemon = Daemon(process, folder, program)
    try:
        _wait_for_socket(process, folder / "pipe" / "control")
        _probe(daemon, device)
    except BaseException:
        daemon.stop()
        raise
    return daemon
