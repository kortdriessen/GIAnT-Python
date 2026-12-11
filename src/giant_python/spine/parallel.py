"""Worker processes of the spine readout.

Two parts of a readout take most of its time on a long session: averaging
every trial's network baseline file (reading and decompressing it; h5py
serializes its calls, so threads cannot share that work) and the trend
tests' random trial orders (many small numpy operations, which hold the
interpreter lock between them). Both are done per trial or per source with
nothing shared, so they are given to worker processes; every result is
computed by the same code on the same inputs as in one process, and so does
not depend on the number of workers.

The workers are spawned, so a script that starts a readout with more than
one worker must do so under if __name__ == "__main__": (each worker
imports the script's module). With one worker everything runs in the
calling process and nothing is started. That is also what happens, whatever
the number of workers, in a daemonic process (such as a
multiprocessing.Pool worker), which cannot start processes of its own,
and, with a warning, when the workers cannot be started (for example from
a script read from standard input, which they cannot import).
"""

from __future__ import annotations

import itertools
import multiprocessing
import numbers
import os
import sys
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from typing import Any

from ..parallel import THREAD_VARS, spawn_pool, stop_pool

DEFAULT_WORKERS = 8
"""Workers when none are asked for (fewer on a machine with fewer CPUs)."""

WINDOWS_MAX_WORKERS = 61
"""The most workers a process pool takes on Windows."""


def n_workers(workers: int | None) -> int:
    """Return the number of workers to use.

    Parameters
    ----------
    workers : int or None
        None: up to :data:`DEFAULT_WORKERS`, one per CPU. A number is
        taken as by int (at least 1); on Windows at most
        :data:`WINDOWS_MAX_WORKERS`.

    Returns
    -------
    int
        The number of workers to use.

    Raises
    ------
    ValueError
        If workers is not None and not a number int takes.
    """
    if workers is None:
        n = min(DEFAULT_WORKERS, os.cpu_count() or 1)
    else:
        try:
            n = int(workers)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"workers must be a whole number or None, not {workers!r}") from e
    n = max(1, n)
    if sys.platform == "win32":
        n = min(n, WINDOWS_MAX_WORKERS)
    return n


def _check_started(reports: list, n: int) -> None:
    """Raise unless the workers started as asked.

    reports (the workers' start reports of
    :func:`~giant_python.parallel.spawn_pool`) must come from n distinct
    workers, each with the thread variables at 1 and, where its BLAS
    thread counts could be read, one BLAS thread.

    Raises
    ------
    RuntimeError
        If the reports do not come from n distinct workers, or a worker
        started without one BLAS/OpenMP thread.
    """
    pids = {r["pid"] for r in reports}
    if len(pids) != n:
        raise RuntimeError(f"{len(pids)} of the {n} worker processes started together")
    bad = [
        r
        for r in reports
        if any(v != "1" for v in r["env"].values())
        or any(c != 1 for c in (r["blas"] or {}).values())
    ]
    if bad:
        raise RuntimeError(f"worker processes started without one BLAS/OpenMP thread each: {bad}")


def _worker_init() -> None:
    """Initialize a worker.

    It ignores the keyboard interrupt, which a
    terminal sends to the workers as well: the calling process handles it
    and stops them, and a worker interrupted while it hands over a result
    could leave the pool, and with it the command, waiting for the rest.
    And it loads numpy, and with it its BLAS, so that the worker's start
    report can read the BLAS thread count.
    """
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import numpy  # noqa: F401


def make_pool(workers: int | None) -> ProcessPoolExecutor | None:
    """Return worker processes for the readout, or None for one worker.

    The workers are spawned (not forked: a forked worker would inherit the
    numerical libraries' thread pools) with the thread variables of those
    libraries at 1: each worker does one trial or one source at a time, and
    the workers together use the cores. They are started by the package's
    one pool start (:func:`~giant_python.parallel.spawn_pool`: the
    variables are set in this process while every worker starts, under the
    lock every pool of the package starts under, and then restored; a
    start that fails, is interrupted or is late leaves no worker). Each
    worker's variables are then checked, and its OpenBLAS thread count
    where that can be read (Linux; other libraries' counts are not read).

    Parameters
    ----------
    workers : int or None
        See :func:`n_workers`.

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor or None
        The started worker pool, or None when there is one worker.

    Raises
    ------
    RuntimeError
        If the workers do not all start in time, or one did not start
        with the thread variables at 1 and one OpenBLAS thread.
    """  # noqa: DOC502
    n = n_workers(workers)
    if n <= 1:
        return None
    env = dict.fromkeys(THREAD_VARS, "1")
    pool, started = spawn_pool(n, env, _worker_init)
    try:
        _check_started(started, n)
    except BaseException:
        stop_pool(pool, end_workers=True)  # idle: nothing is handed over
        raise
    return pool


def _pool_workers(pool: Executor | LazyPool) -> int:
    """Return the number of workers of an executor (or of a :class:`LazyPool`).

    This is its _max_workers, as the standard library's executors have it; an
    executor without one counts as one worker.

    Returns
    -------
    int
        The number of workers (at least 1).
    """
    if isinstance(pool, LazyPool):
        return pool.max_workers
    return max(1, int(getattr(pool, "_max_workers", 1)))


_NO_TASK = object()


def ordered_map(
    pool: Executor | LazyPool | None,
    func: Callable[[Any], Any],
    tasks: Iterable,
    ahead: int | None = None,
) -> Iterator[Any]:
    """Return func of each task, in the order of the tasks.

    Without a pool, or with a pool of one worker, each task is made and run
    here, one after the other, and nothing is made ahead. With a pool of
    more workers, at most ahead tasks are submitted and not yet taken
    (default: twice the pool's workers), so that the tasks' inputs are made
    only shortly before they run. When the iteration stops early (a task
    or the caller raises, the caller closes the iterator, or an interrupt)
    the tasks not yet started are cancelled and no more are made; close the
    iterator (contextlib.closing) to stop at once when the caller
    raises. Results are taken in the order of the tasks, so a task's error
    is raised when its turn comes, after the results before it (as when
    the tasks run one after the other); so is an error of the iterable
    while it makes a task (an interrupt there is raised at once).
    Cancelling reaches the tasks the executor has not handed on yet: the
    ones the workers are at, and up to one more than there are workers
    that the executor has already queued for them, still run.

    Parameters
    ----------
    pool : concurrent.futures.Executor or LazyPool or None
        A standard-library executor (its number of workers is read from
        its _max_workers; an executor without that attribute is taken
        to have one worker, and the tasks then run here), a
        :class:`LazyPool`, or None.
    func : callable
        Called with one task (picklable, for worker processes).
    tasks : iterable
    ahead : int, optional
        A positive integer.

    Returns
    -------
    Iterator
        func of each task, in the order of the tasks.

    Raises
    ------
    ValueError
        If ahead is not a positive integer.
    """
    if ahead is not None and (
        isinstance(ahead, bool) or not isinstance(ahead, numbers.Integral) or ahead < 1
    ):
        raise ValueError(f"ahead must be a positive integer, not {ahead!r}")
    return _ordered(pool, func, tasks, ahead)


def _ordered(
    pool: Executor | LazyPool | None,
    func: Callable[[Any], Any],
    tasks: Iterable,
    ahead: int | None,
) -> Iterator[Any]:
    """Generate the results of :func:`ordered_map`.

    Yields
    ------
    object
        func of each task, in the order of the tasks.
    """
    tasks = iter(tasks)
    first = next(tasks, _NO_TASK)
    if first is _NO_TASK:
        return
    tasks = itertools.chain((first,), tasks)
    if isinstance(pool, LazyPool):
        pool.start()  # there is work: now it is known where it runs
    if pool is None or _pool_workers(pool) <= 1:
        for task in tasks:
            yield func(task)
        return
    if ahead is None:
        ahead = 2 * _pool_workers(pool)
    yield from _ordered_ahead(pool, func, tasks, ahead)


def _ordered_ahead(
    pool: Executor | LazyPool,
    func: Callable[[Any], Any],
    tasks: Iterator,
    ahead: int,
) -> Iterator[Any]:
    """Run :func:`ordered_map` with worker processes.

    The results are in order, with
    at most ahead tasks submitted and not yet taken.

    Yields
    ------
    object
        func of each task, in the order of the tasks.
    """
    pending: deque = deque()
    failed = None
    try:
        while True:
            try:
                task = next(tasks)
            except StopIteration:
                break
            except Exception as exc:  # noqa: BLE001
                # making a task failed: raised when its turn comes, after
                # the results (or the error) of the tasks before it
                failed = exc
                break
            pending.append(pool.submit(func, task))
            if len(pending) >= ahead:
                # still in pending while it is waited for, so that an
                # interrupt of the wait cancels it too
                result = pending[0].result()
                pending.popleft()
                yield result
        while pending:
            result = pending[0].result()
            pending.popleft()
            yield result
        if failed is not None:
            raise failed
    finally:
        for fut in pending:
            fut.cancel()


class LazyPool:
    """Worker processes started when the first task is submitted.

    A readout that reuses its cached images and runs no permutations starts
    none; with one worker, tasks run here. They also run here when this process
    is daemonic (it may not have children) and, after a warning, when the
    workers cannot be started (:func:`make_pool` fails with an OSError or
    a RuntimeError); in a spawned process that is still importing its main
    module (the worker of a script that starts a readout outside if
    __name__ == "__main__":) that error is raised as it is, so that such
    a worker ends instead of running the caller's script again.

    Parameters
    ----------
    workers : int, optional
        See :func:`n_workers`; checked when the number is first needed, so
        a readout that has no work for the workers accepts any value, as
        before the workers were processes.
    """

    def __init__(self, workers: int | None = None) -> None:
        """Remember the number of workers; nothing is started yet."""
        self._workers = workers
        self._pool = None
        self._here = False  # the workers could not be started

    @property
    def max_workers(self) -> int:
        """The number of workers (:func:`n_workers`).

        It is 1 once the workers
        could not be started.

        Returns
        -------
        int
            The number of workers.
        """
        return 1 if self._here else n_workers(self._workers)

    def _start(self) -> ProcessPoolExecutor | None:
        """Return the workers' pool, or None when the tasks are to run here.

        Returns
        -------
        concurrent.futures.ProcessPoolExecutor or None
            The started pool, or None when the tasks are to run here.

        Raises
        ------
        OSError
            If the workers cannot be started, in a spawned process that is
            still importing its main module.
        RuntimeError
            If the workers cannot be started, in a spawned process that is
            still importing its main module.
        """
        proc = multiprocessing.current_process()
        if proc.daemon:
            return None
        try:
            return make_pool(self._workers)
        except (OSError, RuntimeError) as exc:
            if getattr(proc, "_inheriting", False):
                raise
            warnings.warn(
                "the spine readout's worker processes could not be started "
                f"({type(exc).__name__}: {exc}); their work is done in "
                "this process",
                RuntimeWarning,
                stacklevel=3,
            )
            return None

    def start(self) -> bool:
        """Start the workers now, if there are to be any and they are not started yet.

        This is what the first :meth:`submit` does.

        Returns
        -------
        bool
            Whether tasks go to workers.
        """
        if self.max_workers > 1 and self._pool is None:
            self._pool = self._start()
            self._here = self._pool is None
        return self._pool is not None

    def submit(self, func: Callable[..., Any], *args: object) -> Future:
        """Submit ``func(*args)``.

        Returns
        -------
        concurrent.futures.Future
            A future (already done when the task ran here).
        """
        if not self.start():
            fut: Future = Future()
            try:
                fut.set_result(func(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)
            return fut
        return self._pool.submit(func, *args)

    def shutdown(self, cancel: bool = False) -> None:
        """Stop the workers (if any were started).

        They stop after their tasks, or
        with cancel without waiting for them
        (:func:`~giant_python.parallel.stop_pool`: the workers end once
        the tasks they hold have, those they are at and the few the
        executor has already queued for them; they are not killed, since
        a worker killed while it hands over an image can leave the pool
        waiting for the rest of it; the Python process itself ends only
        once they have). Tasks still waiting are cancelled by whoever
        submitted them, as :func:`ordered_map` does when it is closed.
        """
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if cancel:
            stop_pool(pool)
        else:
            pool.shutdown()
