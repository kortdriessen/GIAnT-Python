"""Tests of the spine readout's workers (:mod:`giant_python.spine.parallel`).

The tests marked processes start a few worker processes.
"""

import multiprocessing
import os
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from typing import NoReturn

import pytest

from giant_python import parallel as shared
from giant_python.parallel import THREAD_VARS
from giant_python.spine import parallel
from giant_python.spine.parallel import (
    LazyPool,
    make_pool,
    n_workers,
    ordered_map,
)


def _square(x: int) -> int:
    """Run a task.

    Returns
    -------
    int
        The square of x.

    Raises
    ------
    ValueError
        If x is negative.
    """
    if x < 0:
        raise ValueError("negative")
    return x * x


def _made(n: int, record: list[int]) -> Iterator[int]:
    """``range(n)`` as tasks, recording each task as it is made.

    Yields
    ------
    int
        Each task, after it has been appended to record.
    """
    for i in range(n):
        record.append(i)
        yield i


@pytest.mark.default_workers
def test_n_workers_defaults_to_up_to_eight_one_per_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """None gives up to 8 workers, one per CPU.

    This is the real default (not the one the other spine tests use).
    """
    assert parallel.DEFAULT_WORKERS == 8
    real = max(1, min(8, os.cpu_count() or 1))
    assert n_workers(None) == real and LazyPool().max_workers == real
    for cpus, want in ((64, 8), (3, 3), (1, 1), (None, 1)):
        monkeypatch.setattr(parallel.os, "cpu_count", lambda c=cpus: c)
        assert n_workers(None) == want


def test_n_workers_takes_numbers_and_checks_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """A number is taken as by int (at least 1, as the readout's threads did).

    Anything else is refused with a clear error; Windows takes at most 61.
    """
    monkeypatch.setattr(sys, "platform", "linux")
    assert n_workers(3) == 3 and n_workers(0) == 1 and n_workers(-2) == 1
    assert n_workers(2.7) == 2 and n_workers(64) == 64
    for bad in (float("nan"), float("inf"), "x", [2]):
        with pytest.raises(ValueError, match="workers must be"):
            n_workers(bad)
    monkeypatch.setattr(sys, "platform", "win32")
    assert n_workers(64) == 61 and n_workers(8) == 8
    monkeypatch.setattr(parallel, "DEFAULT_WORKERS", 100)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 128)
    assert n_workers(None) == 61


def test_lazy_pool_checks_workers_only_when_used() -> None:
    """A readout that has no work for its workers accepts any value (as when they were threads).

    The value is checked when work comes.
    """
    pool = LazyPool(float("nan"))
    assert list(ordered_map(pool, _square, [])) == []
    with pytest.raises(ValueError, match="workers must be"):
        list(ordered_map(pool, _square, [1]))
    pool.shutdown()


@pytest.mark.parametrize("ahead", [1, 3, None])
def test_ordered_map_keeps_the_order_and_bounds_the_tasks(ahead: int | None) -> None:
    """Results come in the tasks' order.

    Also, when the i-th result is taken exactly min(n, i + ahead) tasks have been made (default
    ahead: twice the workers).
    """
    made: list = []
    with ThreadPoolExecutor(3) as pool:
        out = []
        for i, r in enumerate(ordered_map(pool, _square, _made(20, made), ahead=ahead)):
            assert len(made) == min(20, i + (ahead or 6))
            out.append(r)
    assert out == [i * i for i in range(20)]


def test_ordered_map_default_bound_is_twice_the_workers() -> None:
    """The default bound follows the pool's workers (here 4: 8 ahead)."""
    made: list = []
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(ordered_map(pool, _square, _made(30, made))):
            assert len(made) == min(30, i + 8)


def test_ordered_map_checks_ahead() -> None:
    """``ahead`` must be a positive integer, checked at the call."""
    with ThreadPoolExecutor(2) as pool:
        for bad in (0, -1, 1.5, True, "2"):
            with pytest.raises(ValueError, match="ahead"):
                ordered_map(pool, _square, range(3), ahead=bad)


@pytest.mark.parametrize("kind", ["none", "lazy", "threads"])
def test_ordered_map_with_one_worker_makes_nothing_ahead(kind: str) -> None:
    """Without a pool or with one worker each task is made and run here.

    This happens when its result is asked for, so a failing task stops before the next is made.
    """
    pool = {
        "none": None,
        "lazy": LazyPool(1),
        "threads": ThreadPoolExecutor(1),
    }[kind]
    made: list = []
    here = threading.get_ident()
    seen = []

    def task(x: int) -> int:
        """Record where the task runs.

        Returns
        -------
        int
            The square of x.
        """
        seen.append(threading.get_ident())
        return _square(x)

    for i, _ in enumerate(ordered_map(pool, task, _made(5, made))):
        assert len(made) == i + 1
    assert seen == [here] * 5
    made.clear()
    with pytest.raises(ValueError, match="negative"):
        list(ordered_map(pool, _square, (made.append(x) or x for x in [-1, 2])))
    assert made == [-1]
    if kind == "threads":
        pool.shutdown()


class _Recorder(ThreadPoolExecutor):
    """A thread pool that keeps the futures it returns."""

    def __init__(self, workers: int) -> None:
        """Create a pool of workers threads."""
        super().__init__(workers)
        self.futures = []

    def submit(self, *args: object, **kwargs: object) -> Future:
        """Submit and keep the future.

        Returns
        -------
        Future
            The future of the submitted task.
        """
        fut = super().submit(*args, **kwargs)
        self.futures.append(fut)
        return fut


def test_ordered_map_cancels_waiting_tasks_when_a_task_fails() -> None:
    """A task's error surfaces at once.

    The tasks not yet started are cancelled and no more tasks are made.
    """
    gate = threading.Event()

    def task(x: int) -> int:
        """Fail for -1; otherwise wait for the gate.

        Returns
        -------
        int
            The argument x, once the gate is set.

        Raises
        ------
        ValueError
            If x is negative.
        """
        if x < 0:
            raise ValueError("negative")
        gate.wait(10)
        return x

    pool = _Recorder(2)
    made: list = []

    def tasks() -> Iterator[int]:
        """-1, then 0, 1, ..., recording each.

        Yields
        ------
        int
            Each task, after it has been recorded in made.
        """
        for x in [-1] + list(range(10)):
            made.append(x)
            yield x

    t0 = time.monotonic()
    with pytest.raises(ValueError, match="negative"):
        list(ordered_map(pool, task, tasks(), ahead=4))
    assert time.monotonic() - t0 < 5
    assert made == [-1, 0, 1, 2]
    # 0 runs in one thread, 1 in the other or waits; 2 waits
    assert pool.futures[3].cancelled()
    assert pool.futures[2].cancelled() or pool.futures[2].running()
    gate.set()
    pool.shutdown()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_ordered_map_cancels_waiting_tasks_when_the_caller_stops(
    error: type[BaseException],
) -> None:
    """The tasks not yet started are cancelled and no more are made.

    This is so when the caller raises (an interrupt too) and closes the iterator.
    """
    gate = threading.Event()

    def task(x: int) -> int:
        """Return 0 at once; wait for the gate otherwise.

        Returns
        -------
        int
            The argument x, after the wait for the gate unless x is 0.
        """
        if x:
            gate.wait(10)
        return x

    pool = _Recorder(2)
    made: list = []
    with (
        pytest.raises(error),
        closing(ordered_map(pool, task, _made(10, made), ahead=4)) as results,
    ):
        for r in results:
            assert r == 0
            raise error("stop")
    # 1 and 2 run in the two threads; 3 waits
    assert made == [0, 1, 2, 3]
    assert pool.futures[3].cancelled()
    gate.set()
    pool.shutdown()


def test_lazy_pool_with_one_worker_runs_here() -> None:
    """With one worker nothing is started.

    Tasks run at submission and their errors reach the caller.
    """
    pool = LazyPool(1)
    assert pool.submit(_square, 4).result() == 16
    with pytest.raises(ValueError, match="negative"):
        pool.submit(_square, -1).result()
    assert pool._pool is None
    pool.shutdown()


@pytest.mark.parametrize("why", ["daemon", "start", "check"])
def test_lazy_pool_runs_here_when_workers_cannot_start(
    monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """In a daemonic process no start is tried.

    When the start fails (a broken pool, as from a script read from standard input, or workers
    refused by the start-up check) a warning is given once; in both cases the tasks run here,
    in order.
    """
    from concurrent.futures.process import BrokenProcessPool

    starts = []

    def failing(workers: int) -> NoReturn:
        """Fail a start.

        Raises
        ------
        BrokenProcessPool
            If why is "start".
        RuntimeError
            Otherwise.
        """  # noqa: DOC502
        starts.append(workers)
        raise (BrokenProcessPool if why == "start" else RuntimeError)("no")

    monkeypatch.setattr(parallel, "make_pool", failing)
    if why == "daemon":
        monkeypatch.setattr(multiprocessing.current_process(), "daemon", True)
    pool = LazyPool(3)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        assert list(ordered_map(pool, _square, range(6))) == [
            0,
            1,
            4,
            9,
            16,
            25,
        ]
        assert pool.submit(_square, 3).result() == 9
    told = [w for w in got if "could not be started" in str(w.message)]
    assert len(starts) == len(told) == (why != "daemon")
    assert pool._pool is None and pool.max_workers == 1
    pool.shutdown()


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_fallback_stops_at_the_first_failing_task(
    monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    """When the workers cannot be started (here: a daemonic process), the tasks run here.

    They run one after the other with nothing ahead, so the task after one that fails or is
    interrupted is not run.
    """
    monkeypatch.setattr(multiprocessing.current_process(), "daemon", True)
    ran = []

    def task(x: int) -> int:
        """Record the task; the first one fails.

        Returns
        -------
        int
            The argument x.

        Raises
        ------
        BaseException
            The error of the test (as given), for the first task.
        """  # noqa: DOC502
        ran.append(x)
        if x == 0:
            raise error("stop")
        return x

    made: list = []
    with pytest.raises(error):
        list(ordered_map(LazyPool(3), task, _made(6, made)))
    assert ran == [0] and made == [0]


def test_ordered_map_raises_a_task_makers_error_in_its_turn() -> None:
    """An error of the iterable while it makes a later task does not come early.

    It does not come before the error of an earlier task, nor before earlier results.
    """

    def tasks(n_good: int) -> Iterator[int]:
        """``n_good`` tasks, then the maker fails.

        Yields
        ------
        int
            Each of the n_good tasks, 0 to n_good - 1.

        Raises
        ------
        RuntimeError
            After the n_good tasks (the maker fails).
        """
        yield from range(n_good)
        raise RuntimeError("maker")

    def task(x: int) -> int:
        """Fail for task 1.

        Returns
        -------
        int
            The argument x.

        Raises
        ------
        ValueError
            If x is 1.
        """
        if x == 1:
            raise ValueError("task 1")
        return x

    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(ValueError, match="task 1"):
            list(ordered_map(pool, task, tasks(2), ahead=4))
        got = []
        with pytest.raises(RuntimeError, match="maker"):
            for r in ordered_map(pool, task, tasks(1), ahead=4):
                got.append(r)
        assert got == [0]


def test_lazy_pool_start_error_is_raised_while_importing_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a spawned process that is still importing its main module, the start's error is raised.

    The process is the worker of an unguarded script; the error is raised as it is: the worker
    ends instead of doing the script's work again.
    """

    def failing(workers: int) -> NoReturn:
        """Refuse as the standard library does.

        Raises
        ------
        RuntimeError
            Always (bootstrapping phase).
        """
        raise RuntimeError("bootstrapping phase")

    monkeypatch.setattr(parallel, "make_pool", failing)
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    with pytest.raises(RuntimeError, match="bootstrapping"):
        LazyPool(2).submit(_square, 2)


def test_check_started_refuses_missing_or_threaded_workers() -> None:
    """The start-up check wants every worker, each with one thread.

    A worker whose BLAS counts could not be read is judged by its variables.
    """
    one = {k: "1" for k in THREAD_VARS}
    ok = [{"pid": p, "env": one, "blas": {"lib": 1}} for p in (1, 2)]
    parallel._check_started(ok, 2)
    parallel._check_started([ok[0], dict(ok[1], blas=None)], 2)
    with pytest.raises(RuntimeError, match="1 of the 2"):
        parallel._check_started([ok[0], ok[0]], 2)
    env = dict(one, OPENBLAS_NUM_THREADS="3")
    with pytest.raises(RuntimeError, match="one BLAS"):
        parallel._check_started([ok[0], dict(ok[1], env=env)], 2)
    with pytest.raises(RuntimeError, match="one BLAS"):
        parallel._check_started([ok[0], dict(ok[1], blas={"lib": 64})], 2)


def test_ordered_map_keeps_the_awaited_task_cancellable() -> None:
    """A wait that is interrupted cancels the task waited for too, if it has not started.

    It is still among the pending ones.
    """
    from concurrent.futures import Future

    class Pool:
        """An executor of two workers whose first future's wait is interrupted."""

        _max_workers = 2

        def __init__(self) -> None:
            """No futures yet."""
            self.futures = []

        def submit(self, func: Callable[..., object], task: object) -> Future:
            """Return a future that never runs.

            Returns
            -------
            Future
                A future that never runs (the first one's wait is interrupted).
            """
            fut = Future()
            if not self.futures:

                def interrupted(timeout: float | None = None) -> NoReturn:
                    """Interrupt the wait.

                    Raises
                    ------
                    KeyboardInterrupt
                        Always.
                    """
                    raise KeyboardInterrupt

                fut.result = interrupted
            self.futures.append(fut)
            return fut

    pool = Pool()
    with pytest.raises(KeyboardInterrupt):
        list(ordered_map(pool, _square, range(5), ahead=2))
    assert len(pool.futures) == 2
    assert all(f.cancelled() for f in pool.futures)


# ------------------------------------------------ with worker processes


@pytest.fixture
def reports(monkeypatch: pytest.MonkeyPatch) -> list[list[dict]]:
    """Return the start reports of the pools that are started, one list per pool.

    Returns
    -------
    list[list[dict]]
        The start reports, one list per pool that is started (filled as the pools start).
    """
    kept = []
    real = parallel.spawn_pool

    def spawn(*args: object, **kwargs: object) -> tuple[ProcessPoolExecutor, list[dict]]:
        """Call spawn_pool and keep its workers' reports.

        Returns
        -------
        tuple[ProcessPoolExecutor, list[dict]]
            The pool and the reports of its workers, as spawn_pool gives them.
        """
        pool, started = real(*args, **kwargs)
        kept.append(started)
        return pool, started

    monkeypatch.setattr(parallel, "spawn_pool", spawn)
    return kept


def _assert_one_thread(started: list[dict], n: int) -> None:
    """``n`` distinct workers, each with the thread variables at 1.

    And where they can be read, each has one BLAS thread.
    """
    assert len({r["pid"] for r in started}) == n
    readable = shared.blas_threads() is not None  # numpy is loaded here
    for r in started:
        assert set(r["env"].values()) == {"1"}, r
        assert all(c == 1 for c in (r["blas"] or {}).values()), r
        assert bool(r["blas"]) == readable, r


def _thread_env() -> dict[str, str | None]:
    """Return the parent's thread variables.

    Returns
    -------
    dict[str, str | None]
        The value of each thread variable in the parent's environment (None when unset).
    """
    return {k: os.environ.get(k) for k in THREAD_VARS}


def _none_left(before: set[multiprocessing.process.BaseProcess], seconds: float = 30.0) -> bool:
    """Return whether the child processes started since before end within seconds.

    Returns
    -------
    bool
        True if no child process started since before is still running after seconds.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not set(multiprocessing.active_children()) - before:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.processes
def test_every_worker_starts_with_one_thread(
    monkeypatch: pytest.MonkeyPatch, reports: list[list[dict]]
) -> None:
    """Every worker of a pool has one thread per numerical library.

    This holds whatever the parent's variables say; the parent's variables are as before, an
    unset one unset.
    """
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    before = _thread_env()
    pool = make_pool(3)
    try:
        assert _thread_env() == before
        assert "OMP_NUM_THREADS" not in os.environ
        _assert_one_thread(reports[-1], 3)
        # the workers leave a keyboard interrupt to the calling process
        handler = pool.submit(signal.getsignal, signal.SIGINT).result(60)
        assert handler == signal.SIG_IGN
        assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN
    finally:
        pool.shutdown()


@pytest.mark.processes
def test_pools_started_from_two_threads_restore_the_environment(
    monkeypatch: pytest.MonkeyPatch, reports: list[list[dict]]
) -> None:
    """Two pools started at once from two threads leave the parent's variables as they were.

    Both have one thread per worker.
    """
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "12")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    before = _thread_env()
    go = threading.Barrier(2)
    pools = [None, None]

    def start(i: int) -> None:
        """Start pool i when the other thread does."""
        go.wait()
        pools[i] = make_pool(2)

    threads = [threading.Thread(target=start, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    try:
        assert _thread_env() == before
        assert len(reports) == 2
        for started in reports:
            _assert_one_thread(started, 2)
    finally:
        for pool in pools:
            if pool is not None:
                pool.shutdown()


@pytest.mark.processes
@pytest.mark.parametrize("how", ["timeout", "check", "interrupt"])
def test_a_failed_start_leaves_no_worker(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """A failed or interrupted start ends the started workers and restores the parent's variables.

    A start fails when workers do not all start in time or the check fails.
    """
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "5")
    before = _thread_env()
    children = set(multiprocessing.active_children())
    if how == "timeout":
        monkeypatch.setattr(shared, "START_TIMEOUT", 0.001)
        error = RuntimeError
    else:
        error = RuntimeError if how == "check" else KeyboardInterrupt

        def fail(reports: list, n: int) -> NoReturn:
            """Fail after the workers started."""
            assert len(reports) == n
            raise error("stop")

        monkeypatch.setattr(parallel, "_check_started", fail)
    with pytest.raises(error):
        make_pool(3)
    assert _none_left(children)
    assert _thread_env() == before


@pytest.mark.processes
def test_lazy_pool_does_not_wait_for_its_workers_when_cancelled() -> None:
    """``shutdown(cancel=True)`` does not wait for running tasks.

    The workers end by themselves once the tasks they hold have ended.
    """
    pool = LazyPool(2)
    children = set(multiprocessing.active_children())
    held = [pool.submit(time.sleep, 2) for _ in range(3)]
    t0 = time.monotonic()
    pool.shutdown(cancel=True)
    assert time.monotonic() - t0 < 1.5
    assert not all(f.done() for f in held)
    assert _none_left(children)
