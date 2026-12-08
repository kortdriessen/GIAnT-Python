"""Shared settings of the spine tests."""

from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from giant_python.spine.parallel import LazyPool


@pytest.fixture(autouse=True)
def _one_worker_by_default(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Make the readout run its work here unless a test asks for workers.

    The tests start no processes, except those marked processes (which
    compare worker processes with one process, and are run where the
    machine may take them). Tests marked default_workers see the real
    default number of workers.
    """
    if request.node.get_closest_marker("processes") is not None:
        # these tests are about worker processes: doing the work here
        # because the workers could not be started fails them
        from giant_python.spine.parallel import LazyPool

        real = LazyPool._start

        def start(self: "LazyPool") -> ProcessPoolExecutor:
            """Return the workers' pool, which must have started.

            Returns
            -------
            ProcessPoolExecutor
                The workers' pool.
            """
            pool = real(self)
            assert pool is not None, "the workers could not be started"
            return pool

        monkeypatch.setattr(LazyPool, "_start", start)
        return
    if request.node.get_closest_marker("default_workers") is not None:
        return
    monkeypatch.setattr("giant_python.spine.parallel.DEFAULT_WORKERS", 1)


def pytest_configure(config: pytest.Config) -> None:
    """Register the processes and default_workers markers."""
    config.addinivalue_line("markers", "processes: the test starts worker processes")
    config.addinivalue_line(
        "markers",
        "default_workers: the test sees the real default number of workers "
        "(and starts no processes)",
    )
