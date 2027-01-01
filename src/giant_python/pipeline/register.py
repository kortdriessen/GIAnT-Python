"""Register every trial of a SLAP2 raster trial table (MultiRoiRegistration).

Outputs go to <savedr>/motion_correction with GIAnT-MATLAB's names, and
the registration fields of the trial table's motion_correction group are
replaced in place (other groups and other motion_correction entries are
kept), as MultiRoiRegistration.m does. The table must be MATLAB-written
(column-major).

A request is validated before anything is written: the table's layout, the
device, and every recording that will be registered. A rejected request
leaves the outputs and the table as they were.

Cells of a ragged table without a recording (empty filename) are skipped:
their output names stay empty and they are marked registration_failed,
as SILo's verifyFiles treats missing trials. (MATLAB's
MultiRoiRegistration does not skip them; their missing data file aborts the
whole run.)
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import numpy.typing as npt

from ..io.hdf5 import write_matlab_value
from ..io.slap2_raster import raster_exclusion
from ..io.trial_table import read_trial_table
from ..models.params import (
    ExecutionInput,
    ExecutionOptions,
    MultiRoiRegistrationParams,
    RegistrationParamsInput,
    resolve_registration_options,
)
from ..parallel import map_trials

if TYPE_CHECKING:
    import torch

    from ..registration.depth import ReferenceStack
    from ..registration.mps import Daemon

log = logging.getLogger(__name__)


def _now() -> str:
    """Local time as MATLAB's yyyy-MM-dd'T'HH:mm:ss.SSSZZZZZ.

    Returns
    -------
    str
        The current local time, ISO 8601 with millisecond precision.
    """
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def recorded_cells(filenames: npt.ArrayLike) -> np.ndarray:
    """Which cells of a trial table's filename grid name a recording.

    Parameters
    ----------
    filenames : array_like
        The grid (paths x trials); ragged tables leave cells empty.

    Returns
    -------
    ndarray of bool
        Same shape (rank two).
    """

    def named(x: object) -> bool:
        """Whether a cell holds a filename.

        Returns
        -------
        bool
            True if the cell is neither None nor NaN nor blank.
        """
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return False
        return bool(str(x).strip())

    grid = np.atleast_2d(np.asarray(filenames, dtype=object))
    return np.vectorize(named, otypes=[bool])(grid).reshape(grid.shape)


def output_names(
    epoch: int, trial: int, dmd: int, params: MultiRoiRegistrationParams
) -> tuple[str, str]:
    """Registered-movie and alignment-data filenames of one trial.

    Parameters
    ----------
    epoch : int
        The trial's epoch.
    trial, dmd : int
        One-based trial and DMD indices.
    params : MultiRoiRegistrationParams
        Selects .tif or .h5 and the rate in the name.

    Returns
    -------
    tuple of str
        E<epoch>T<trial>DMD<dmd>_REGISTERED_DOWNSAMPLED-<hz>Hz.tif (or
        .h5) and E<epoch>T<trial>DMD<dmd>_ALIGNMENTDATA.h5.
    """
    stem = f"E{int(round(epoch))}T{trial}DMD{dmd}"
    ext = ".tif" if params.save_tif else ".h5"
    hz = int(round(params.align_hz))
    return (
        f"{stem}_REGISTERED_DOWNSAMPLED-{hz}Hz{ext}",
        f"{stem}_ALIGNMENTDATA.h5",
    )


#: CPU threads of each process when several share a CUDA device (reading
#: and forming the frames; the matching runs on the device)
GPU_JOB_THREADS = 4

#: Share of a CUDA device's memory that the processes registering at once
#: take together (the rest is left to the display and other programs)
GPU_MEMORY_SHARE = 0.85


def job_workers(device_type: str, execution: ExecutionOptions, n_jobs: int, n_cpu: int) -> tuple:
    """Return the processes to register trials in, and the CPU threads of each.

    Parameters
    ----------
    device_type : str
        'cpu' or 'cuda'.
    execution : ExecutionOptions
        max_workers (CPU) and gpu_workers (CUDA).
    n_jobs : int
        Trials to register.
    n_cpu : int
        Processors of this machine.

    Returns
    -------
    workers : int
        At least 1, at most n_jobs.
    threads : int or None
        None for one process (torch's default).
    """
    if device_type == "cpu":
        workers = max(1, min(execution.max_workers, n_jobs, n_cpu))
        return workers, (max(1, n_cpu // workers) if workers > 1 else None)
    workers = max(1, min(execution.gpu_workers, n_jobs))
    if workers == 1:
        return 1, None
    return workers, max(1, min(GPU_JOB_THREADS, n_cpu // workers))


def _job_reference(job: dict) -> ReferenceStack | None:
    """Read the reference stack that a job's depth estimate needs from its trial table.

    Returns
    -------
    ReferenceStack or None
        The path's stack; None if the job names none, the table has none, or
        it cannot be used (logged: the trial is registered without depths).
    """
    from ..registration.depth import load_table_stack

    if job.get("reference") is None:
        return None
    try:
        return load_table_stack(*job["reference"])
    except (OSError, ValueError, KeyError) as exc:
        log.warning("no depths for %s: %s", Path(job["movie"]).name, exc)
        return None


def _write_depth_sidecars(table: Path, moco: Path, stems: list[str], workers: int) -> None:
    """Estimate the depths of trials that were registered without them (failures are logged)."""
    from ..registration.depth import (
        is_complete,
        load_table_stack,
        path_number,
        read_depth,
        write_sidecars,
    )

    missing = []
    for stem in sorted(stems, key=path_number):
        try:
            stack = load_table_stack(table, path_number(stem))
            if stack is not None and not is_complete(read_depth(moco, stem, stack.digest), stack):
                missing.append(stem)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("no depths for %s: %s", stem, exc)
    if missing:
        log.info("estimating the depths of %d trial-paths registered before", len(missing))
        for stem, _, error in write_sidecars(table, moco, False, workers, missing):
            if error is not None:
                log.warning("no depths for %s: %s", stem, error)


def _register_job(job: dict) -> dict:
    """Register one trial; failures are logged and reported, not raised.

    With gpu_fraction (several processes on one CUDA device) the
    process keeps to that share of the device's memory, so that the memory
    torch holds back for reuse in one process is not missing in another,
    and gives back what it holds when the trial is done.

    Returns
    -------
    dict
        failed: the trial's registration_failed; error: the
        repr of the exception that was raised, or None.
    """
    fraction = job.get("gpu_fraction")
    if not fraction and "CUDA_MPS_PIPE_DIRECTORY" not in os.environ:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    from ..registration.multiroi import register_trial

    if job["threads"]:
        torch.set_num_threads(job["threads"])
    elif torch.device(job["device"]).type == "cuda":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        if fraction:
            torch.cuda.set_per_process_memory_fraction(
                float(fraction), torch.device(job["device"]).index or 0
            )
        res = register_trial(
            job["dat"],
            job["first"],
            job["last"],
            job["movie"],
            job["adata"],
            job["params"],
            device=job["device"],
            stats=job.get("stats", True),
            layout=job.get("layout"),
            reference=_job_reference(job),
        )
        return {"failed": res.registration_failed, "error": None}
    except Exception as exc:  # reported per trial, as MATLAB continues
        log.exception("registration failed for %s", job["dat"])
        return {"failed": True, "error": repr(exc)}
    finally:
        if fraction or (torch.device(job["device"]).type == "cuda" and torch.cuda.is_available()):
            with suppress(Exception):
                torch.cuda.empty_cache()


def _retry_alone(jobs: list, results: list, device_errors: bool = False) -> list:
    """Register again, one at a time, the trials that lacked device memory.

    These lacked memory while several trials shared the device. Those are
    the trials whose registration raised an out-of-memory error and the
    registered trials without the statistics file they were to get
    (registration skips the statistics when computing them fails). With
    ``device_errors`` (the processes shared the device through the
    Multi-Process Service, where a fault of one process can end the
    others' work on the device), also the trials whose registration raised
    any error of the device. Alone, no other process's fault can end the
    trial's work, also where a daemon that was there before still serves.

    Returns
    -------
    list
        The outcome of each job: the earlier outcome, or that of the
        registration done again.
    """
    from ..registration.stats.io import stats_path

    out = list(results)
    for i, (job, res) in enumerate(zip(jobs, results)):
        if res["error"] is not None:
            error = res["error"].lower()
            again = "out of memory" in error or (
                device_errors and any(k in error for k in ("cuda", "cudnn", "cufft", "cublas"))
            )
        else:
            again = bool(job.get("stats")) and not stats_path(job["movie"]).is_file()
        if again:
            log.info("registering %s again, alone", Path(job["dat"]).name)
            out[i] = _register_job({**job, "threads": None, "gpu_fraction": None})
    return out


def _retry_without_stats(jobs: list, results: list) -> list:
    """Register again, without statistics, the trials that ran out of device memory.

    Registration itself needs far less device memory than its statistics
    (about 0.4 GB against up to 15 GB on a 2,243-frame trial before
    :data:`~giant_python.registration.stats.geometry.CACHE_BYTES`), so a
    trial whose registration raised an out-of-memory error with statistics
    is registered again without them; :func:`_backfill_missing_stats`
    then computes them from the movie, on the CPU if the device is still
    short. Without this, such a trial was left unregistered, also where
    no other process shared the device.

    Returns
    -------
    list
        The outcome of each job: the earlier outcome, or that of the
        registration done again.
    """
    out = list(results)
    for i, (job, res) in enumerate(zip(jobs, results)):
        if (
            job.get("stats")
            and res["error"] is not None
            and "out of memory" in res["error"].lower()
        ):
            log.info("registering %s again, without statistics", Path(job["dat"]).name)
            out[i] = _register_job({**job, "stats": False, "threads": None, "gpu_fraction": None})
    return out


def _is_oom(exc: BaseException) -> bool:
    """Return whether ``exc`` is an out-of-memory error.

    Parameters
    ----------
    exc : BaseException
        Exception raised while computing trial statistics.

    Returns
    -------
    bool
        True if ``exc`` indicates device or host memory exhaustion.
    """
    import torch

    oom_types: tuple[type[BaseException], ...] = (MemoryError,)
    cuda_oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(cuda_oom, type) and issubclass(cuda_oom, BaseException):
        oom_types = (*oom_types, cuda_oom)
    return isinstance(exc, oom_types) or "out of memory" in repr(exc).lower()


def _cleanup_partial_stats(out: Path) -> None:
    """Best-effort removal of a temporary ``.partial`` statistics file.

    Parameters
    ----------
    out : Path
        Target statistics file whose ``.partial`` sibling may exist.
    """
    try:
        out.with_name(out.name + ".partial").unlink(missing_ok=True)
    except OSError:
        log.debug("could not remove temporary statistics file for %s", out.name)


def _backfill_one_stats(job: dict) -> None:
    """Compute a registered trial's missing or stale ``REGSTATS`` sidecar.

    Clears the CUDA allocator cache first when available, and retries once on
    the CPU if CUDA runs out of memory. Logs a warning if computing the
    sidecar still fails, leaving the registered outputs intact.

    Parameters
    ----------
    job : dict
        Trial job dictionary naming ``dat``, ``first``, ``last``, ``movie``,
        ``adata``, and ``device``.
    """
    import torch

    from ..registration.stats.io import stats_path
    from . import reg_stats

    out = stats_path(job["movie"])
    dev = str(job["device"])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        reg_stats.trial_stats(
            job["dat"],
            job["first"],
            job["last"],
            job["movie"],
            job["adata"],
            out,
            device=dev,
        )
        return
    except Exception as exc:
        _cleanup_partial_stats(out)
        if torch.device(dev).type != "cuda" or not _is_oom(exc):
            log.warning(
                "failed to backfill summary statistics for %s: %r",
                Path(job["movie"]).name,
                exc,
            )
            return
        log.info("CUDA out of memory backfilling %s; retrying on CPU", out.name)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        reg_stats.trial_stats(
            job["dat"],
            job["first"],
            job["last"],
            job["movie"],
            job["adata"],
            out,
            device="cpu",
        )
    except Exception as exc:
        _cleanup_partial_stats(out)
        log.warning(
            "CPU fallback failed to backfill summary statistics for %s: %r",
            Path(job["movie"]).name,
            exc,
        )


def _backfill_missing_stats(jobs: list[dict], results: list[dict]) -> None:
    """Backfill missing or stale ``REGSTATS`` sidecars for succeeded trials.

    Parameters
    ----------
    jobs : list of dict
        Trial registration jobs.
    results : list of dict
        Per-job outcomes from :func:`_register_job`.
    """
    from ..registration.stats.io import stats_path
    from .reg_stats import _up_to_date as _stats_up_to_date

    ended_workers = False
    for job, res in zip(jobs, results):
        movie = Path(job["movie"])
        adata = Path(job["adata"])
        if (
            bool(job.get("stats"))
            and not res["failed"]
            and res["error"] is None
            and not _stats_up_to_date(stats_path(movie), adata, movie)
        ):
            if not ended_workers:
                _end_idle_workers()
                ended_workers = True
            log.info("backfilling summary statistics for %s", movie.name)
            _backfill_one_stats(job)


def _shared_device_service(device: torch.device, mode: str) -> tuple[Daemon | None, bool]:
    """Start the Multi-Process Service for the processes that will share a CUDA device.

    As ``ExecutionOptions.gpu_mps`` asks.

    Returns
    -------
    daemon : giant_python.registration.mps.Daemon or None
        The run's daemon, to be entered before the worker processes start
        (:meth:`~giant_python.registration.mps.Daemon.enter`). None with
        ``'off'``, when a daemon is there already (the processes use that
        one: it is left alone), and with ``'auto'`` where none can be
        started (the reason is logged; the processes then take turns on
        the device).
    shared : bool
        Whether the processes will share the device through the service
        (the run's daemon or one that was there).

    Raises
    ------
    RuntimeError
        With ``'on'`` where the service cannot be started.
    """
    from ..registration import mps

    if mode == "off":
        return None, False
    there = mps.external()
    if there is not None:
        log.info("sharing the device through the MPS daemon at %s", there)
        return None, True
    try:
        daemon = mps.start(str(device))
    except mps.Unavailable as exc:
        if mode == "on":
            raise RuntimeError(
                f"the Multi-Process Service was asked for (gpu_mps='on') but cannot be used: {exc}"
            ) from exc
        # a machine without the service is nothing to warn about; a
        # service that is there and does not work is
        log.log(
            logging.INFO if exc.expected else logging.WARNING,
            "the workers take turns on the device (no Multi-Process Service: %s)",
            exc,
        )
        return None, False
    return daemon, True


def _register_jobs(
    jobs: list, workers: int, device: torch.device, execution: ExecutionOptions
) -> list:
    """Register the jobs in ``workers`` processes; results in job order.

    Several processes on one CUDA device share it through the
    Multi-Process Service where ``execution.gpu_mps`` allows and it can be
    started (:func:`_shared_device_service`); the service is stopped when
    they are done, also when they fail. Trials that lacked the device
    while it was shared are then registered again alone
    (:func:`_retry_alone`), and on CUDA trials still short of device
    memory again without statistics (:func:`_retry_without_stats`).

    Returns
    -------
    list
        The outcome of each job, in job order.
    """
    shared = device.type == "cuda" and workers > 1
    service, using_mps = None, False
    try:
        if shared:
            service, using_mps = _shared_device_service(device, execution.gpu_mps)
        if service is not None:
            _end_idle_workers()  # kept workers have the old environment
            service.enter()
            log.info("the workers share the device through a Multi-Process Service")
        results = map_trials(
            _register_job,
            jobs,
            n_workers=workers,
            desc="Registering" if execution.verbose else None,
        )
    finally:
        if service is not None:
            try:
                _end_idle_workers()  # they hold the service until they end
            finally:
                service.stop()
    if shared:
        if using_mps and service is None:
            # a daemon that was there: its server takes new processes after
            # a fault only once all the processes it served have ended
            _end_idle_workers()
        results = _retry_alone(jobs, results, device_errors=using_mps)
    if device.type == "cuda":
        results = _retry_without_stats(jobs, results)
    return results


def _end_idle_workers() -> None:
    """End the worker processes that joblib keeps for reuse.

    Before the processes that share a device are started: kept ones have
    the environment they were started with. After: they hold the device
    (and its Multi-Process Service) until they end.
    """
    try:
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor().shutdown(wait=True)
    except Exception:  # the pool is joblib's: without it, go on
        log.debug("joblib's workers could not be ended", exc_info=True)


def _reusable(movie: Path, adata: Path, settings: dict) -> bool | None:
    """Whether a trial's existing outputs can be kept, and their status.

    Outputs are kept only if their alignment file records the requested
    settings, so that align_params describes every output in the
    table. Outputs made with other settings, or that do not record theirs
    (e.g. MATLAB's), are registered again.

    Parameters
    ----------
    movie, adata : Path
        The trial's registered movie and alignment file.
    settings : dict
        :func:`~giant_python.registration.outputs.settings_record` of the
        requested registration.

    Returns
    -------
    bool or None
        The alignment file's registrationFailed if the outputs can be
        kept; otherwise None (register the trial again).
    """
    from ..registration.outputs import SETTINGS_ATTR

    if not (movie.exists() and adata.exists()):
        return None
    try:
        with h5py.File(adata, "r") as f:
            saved = f.attrs.get(SETTINGS_ATTR)
            failed = bool(np.asarray(f["registrationFailed"][()]).ravel()[0])
        saved = None if saved is None else json.loads(saved)
    except (OSError, KeyError, IndexError, ValueError):
        log.info("%s cannot be read; registering again", adata.name)
        return None
    if saved != settings:
        log.info(
            "%s does not record the requested settings; registering again",
            adata.name,
        )
        return None
    return failed


def _record(
    results: list,
    where: list,
    failed: np.ndarray,
    fn_reg: np.ndarray,
    fn_adata: np.ndarray,
) -> None:
    """Enter each job's outcome in the trial table's grids.

    A trial whose registration raised published nothing; files left from
    an earlier run were made with other settings, so its filenames are
    cleared (the files stay on disk).
    """
    for (d, t), res in zip(where, results):
        failed[d, t] = res["failed"]
        if res["error"] is not None:
            fn_reg[d, t] = fn_adata[d, t] = ""


def _check_column_major(f: h5py.File) -> None:
    """Reject trial tables that are not MATLAB-written (column-major).

    Raises
    ------
    ValueError
        If the table is row-major.
    """
    flag = f.get("row_major")
    if flag is not None and int(np.asarray(flag[()]).ravel()[0]) != 0:
        raise ValueError("only MATLAB-written (column-major) trial tables can be updated")


def _check_recordings(jobs: list) -> dict:
    """Reject the request if a recording to register is not supported.

    Each data file is checked once, before anything is written.

    Returns
    -------
    dict
        The layout of each data file that two or more pending jobs name,
        as read for the check. Those jobs take it with them
        (``job["layout"]``), so that a recording's layout is read once for
        all its trials: reading it opens every file of a CYCLE-split
        recording and parses the metadata for each, which took 7 and 27
        seconds for the two paths of a 48-minute recording of 145 files per
        path, for every trial. The job of a file that only it names reads
        the layout itself, as before, so that no layout is held for the
        whole run to be used once.

    Raises
    ------
    ValueError
        If a recording is not supported or cannot be read.
    """
    from ..registration.multiroi import check_recording

    problems = {}
    layouts = {}
    for dat, count in Counter(job["dat"] for job in jobs).items():
        try:
            if count > 1:
                layouts[dat] = check_recording(dat)
            else:
                check_recording(dat)
        except (OSError, ValueError) as exc:
            problems[dat] = exc
    if problems:
        listed = "; ".join(f"{p.name}: {e}" for p, e in problems.items())
        raise ValueError(
            f"{len(problems)} recording(s) cannot be registered, so nothing was written: {listed}"
        )
    return layouts


def _stage(grp: h5py.Group, fields: dict) -> dict:
    """Write each field under a staged name; remove them all on failure.

    Returns
    -------
    dict
        The staged name of each field.
    """
    # '.' cannot occur in MATLAB field names
    staged = {key: f"{key}.staged" for key in fields}
    try:
        for key, value in fields.items():
            if staged[key] in grp:
                del grp[staged[key]]
            write_matlab_value(grp, staged[key], value)
    except BaseException:
        for name in staged.values():
            if name in grp:
                del grp[name]
        raise
    return staged


def _update_trial_table(path: Path, fields: dict, group: str = "motion_correction") -> None:
    """Replace fields in one of the table's groups.

    Other entries of the group (and their attributes) are left as they
    are. Every new value is first written under a staged name; old values
    are deleted only once all are written, so a failure while writing
    leaves the table unchanged.
    """
    with h5py.File(path, "r+") as f:
        _check_column_major(f)
        grp = f.require_group(group)
        staged = _stage(grp, fields)
        for key, name in staged.items():
            if key in grp:
                del grp[key]
            if name in grp:  # empty values are not written, as in MATLAB
                grp.move(name, key)


def register_multiroi(
    trial_table: str | Path,
    params: RegistrationParamsInput = None,
    *,
    execution: ExecutionInput = None,
    stats: bool = True,
    stack_depth: bool = True,
) -> dict:
    """Register all trials of a trial table (MultiRoiRegistration).

    Pending trials naming the same data file share its preflight layout.

    When the run starts an MPS daemon, its variables are in the process
    environment while the workers run, and joblib's idle workers are ended
    before and after. Avoid using other joblib pools in threads of the
    same process during registration.

    Parameters
    ----------
    trial_table : str or Path
        A MATLAB-written trial_table.h5; it is updated in place.
    params : MultiRoiRegistrationParams, dict or None
        Scientific settings.
    execution : ExecutionOptions, dict or None
        device selects CPU or CUDA. On the CPU, up to max_workers
        trials run in parallel processes; on CUDA, gpu_workers (one at
        a time by default). max_trials is ignored.
    stats : bool
        Also write each registered trial's summary statistics
        (<stem>_REGSTATS-<hz>Hz.h5 next to its movie, see
        :mod:`giant_python.registration.stats`). Trials whose outputs are
        kept are not re-registered; any missing statistics file of a
        succeeded trial is backfilled.
    stack_depth : bool
        Also estimate each registered frame's depth in the trial table's
        reference stack, if it has one (:mod:`giant_python.registration.depth`),
        into the alignment files; trials whose outputs are kept get
        <stem>_STACKDEPTH-<hz>Hz.h5 sidecars. It does not change the
        registration, and is not one of the settings that decide whether
        outputs are kept.

    Returns
    -------
    dict
        The motion_correction fields written: fn_reg_ds,
        fn_adata, registration_failed and align_params. Trials
        whose registration raised, and cells without a recording, are
        failed and have empty filenames.

    Raises
    ------
    ValueError
        Before anything is written, for a row-major trial table, one
        without slap2_info, an unavailable device, or a recording to
        register that is not supported (or cannot be read).
    """
    from ..registration.multiroi import resolve_device
    from ..registration.outputs import settings_record
    from ..registration.stats.io import stats_path
    from .reg_stats import _up_to_date as _stats_up_to_date

    params, execution = resolve_registration_options(params, execution)
    path = Path(trial_table)
    start = _now()
    with h5py.File(path, "r") as f:
        _check_column_major(f)
    tt = read_trial_table(path)
    if tt.slap2_info is None:
        raise ValueError("the trial table has no slap2_info")
    files = np.atleast_2d(np.asarray(tt.filename, dtype=object))
    n_dmd, n_trials = files.shape
    epoch = np.asarray(tt.epoch, dtype=float).reshape(n_dmd, n_trials)
    first = np.asarray(tt.slap2_info.first_line, dtype=float).reshape(n_dmd, n_trials)
    last = np.asarray(tt.slap2_info.last_line, dtype=float).reshape(n_dmd, n_trials)
    moco = Path(tt.savedr) / "motion_correction"
    device = resolve_device(execution.device)
    fn_reg = np.full((n_dmd, n_trials), "", dtype=object)
    fn_adata = np.full((n_dmd, n_trials), "", dtype=object)
    present = recorded_cells(files)
    failed = ~present  # cells without a recording, as verifyFiles does
    jobs, where = [], []
    reused_jobs: list[dict] = []
    reused_stems: list[str] = []
    for d in range(n_dmd):
        for t in range(n_trials):
            if not present[d, t]:
                continue
            movie, adata = output_names(epoch[d, t], t + 1, d + 1, params)
            fn_reg[d, t], fn_adata[d, t] = movie, adata
            dat = Path(tt.datadr) / str(files[d, t])
            if not params.overwrite_existing:
                # outputs made with other DMD pixels left out are not kept
                settings = settings_record(params, raster_exclusion(dat)[1])
                saved = _reusable(moco / movie, moco / adata, settings)
                if saved is not None:
                    log.info("%s is already registered; skipping", adata)
                    failed[d, t] = saved  # as recorded when registered
                    if not saved:
                        reused_stems.append(adata.removesuffix("_ALIGNMENTDATA.h5"))
                    if (
                        bool(stats)
                        and not saved
                        and not _stats_up_to_date(
                            stats_path(moco / movie), moco / adata, moco / movie
                        )
                    ):
                        reused_jobs.append({
                            "dat": Path(tt.datadr) / str(files[d, t]),
                            "first": float(first[d, t]),
                            "last": float(last[d, t]),
                            "movie": moco / movie,
                            "adata": moco / adata,
                            "device": str(device),
                            "stats": True,
                        })
                    continue
            jobs.append({
                "dat": dat,
                # fractional for continuous recordings; MATLAB keeps
                # them unrounded (ceil(first:dt:last))
                "first": float(first[d, t]),
                "last": float(last[d, t]),
                "movie": moco / movie,
                "adata": moco / adata,
                "params": params,
                "device": str(device),
                "threads": None,
                "stats": bool(stats),
                "reference": (path, d + 1) if stack_depth else None,
            })
            where.append((d, t))
    layouts = _check_recordings(jobs)
    moco.mkdir(parents=True, exist_ok=True)
    workers, threads = job_workers(device.type, execution, len(jobs), os.cpu_count() or 1)
    shared = device.type == "cuda" and workers > 1
    for job in jobs:
        job["threads"] = threads
        job["gpu_fraction"] = GPU_MEMORY_SHARE / workers if shared else None
        job["layout"] = layouts.get(job["dat"])
    results = _register_jobs(jobs, workers, device, execution)
    _backfill_missing_stats(jobs, results)
    if reused_jobs:
        _backfill_missing_stats(reused_jobs, [{"failed": False, "error": None}] * len(reused_jobs))
    if stack_depth and reused_stems:
        _write_depth_sidecars(path, moco, reused_stems, execution.max_workers)
    _record(results, where, failed, fn_reg, fn_adata)
    align = params.to_matlab()
    align["nWorkers"] = float(workers)
    align["device"] = str(device)
    align["startTime"] = start
    align["endTime"] = _now()
    from .. import __version__

    align["implementation"] = f"giant_python {__version__}"
    fields = {
        "registration_failed": failed,
        "fn_reg_ds": fn_reg,
        "fn_adata": fn_adata,
        "align_params": align,
    }
    _update_trial_table(path, fields)
    return fields
