"""SILo's solve stage: containers' subproblems solved into results files.

A solver instance needs a job file and the containers it names, nothing
else (no raw data, no SLAP2 reader, no trial table). :func:`dispatch`
writes the job files: shards of about equal estimated work, as contiguous
ranges of each container's subproblems. :func:`solve_job` runs one;
:func:`solve_containers` runs whole containers on this machine.

Each subproblem is solved on its own (MATLAB's algorithm, converged fits),
so the results do not depend on how the subproblems were split into jobs
or ranges, or on how many processes solved them (given the same threads
per process, precision and device).

Two ways to use a machine's cores, with the same results:

* solver_workers processes share one trial's subproblems (the
  default): the calling process reads each container, hands its
  subproblems to the pool and writes the results, one trial after another;
* trial_workers processes each solve a whole trial
  (:func:`solve_trials`): reading, solving and writing all run in
  parallel, which is several times faster on a workstation once the
  containers exist. Each process holds one trial's container.

Job file (JSON)::

    {"format": "giant-silo-job", "format_version": 1,
     "job": 0, "n_jobs": 4,
     "params": {... SiloParams ...},
     "solver": {"device": "cpu", "dtype": "float64", "batch_bytes": null},
     "items": [{"container": "path1_trial0001.h5",
                "container_hash": "...", "span": [0, 46],
                "results": "path1_trial0001_s0000-0045.h5",
                "work": 1.2e9}, ...],
     "work": 5.0e9, "estimated_seconds": 4000.0}

span is [first, stop) in the container's subproblem order; names
are relative to the containers' and results' folders given at run time.
"""

from __future__ import annotations

import itertools
import json
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
import warnings
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..models.params import SiloExecution, SiloParams
from .silo_session import (
    SiloSession,
    attr,
    make_pool,
    pool_failure,
    set_threads,
    skip_hash,
    stage_hash,
)

if TYPE_CHECKING:
    from ..extraction.raster.container import Container
    from ..extraction.raster.solver import SolverOptions, SubproblemResult
    from ..extraction.raster.solver_setup import SolverParams, Subproblem

JOB_FORMAT = "giant-silo-job"
JOB_VERSION = 1

SECONDS_PER_WORK = 8e-7
"""Estimated solve time per unit of :func:`subproblem_work` for one solver
process of 4 threads on the CPU (780125 on a 16-core Threadripper: about
120 s per trial-path of 5.9e8 work with 4 such processes, the trial loader
running beside them). A job's estimated_seconds is for one such
process; P processes take about 1/P of it. A guide for shard sizes only."""


def subproblem_work(n_pixels: npt.ArrayLike, n_sources: npt.ArrayLike, n_frames: int) -> np.ndarray:
    """Return the estimated cost of subproblems: pixels x frames x (sources + 1).

    The fits' arrays are pixels x frames, and the footprint and activity
    fits grow with the sources.

    Parameters
    ----------
    n_pixels : array-like
        Pixels of each subproblem.
    n_sources : array-like
        Sources of each subproblem.
    n_frames : int
        Frames of the trial.

    Returns
    -------
    np.ndarray
        The estimated cost of each subproblem.
    """
    return (
        np.asarray(n_pixels, np.float64)
        * float(n_frames)
        * (np.asarray(n_sources, np.float64) + 1.0)
    )


def effective_batch(options: SolverOptions) -> float | None:
    """Return the batch size the solver uses.

    This is batch_bytes, or on a GPU its
    default of 2e8 (solve_subproblems); None (one subproblem at a time)
    on the CPU. Subproblems are batched exactly when this is not None,
    whatever the number of processes.

    Parameters
    ----------
    options : SolverOptions
        How the fits run.

    Returns
    -------
    float or None
        The batch size in bytes; None on the CPU without batch_bytes.
    """
    if options.batch_bytes is not None:
        return float(options.batch_bytes)
    return None if str(options.device).split(":")[0] == "cpu" else 2e8


def _solve_record(params: SiloParams, options: SolverOptions) -> dict:
    """Return what a results file depends on besides its container and range.

    Parameters
    ----------
    params : SiloParams
        Scientific settings.
    options : SolverOptions
        How the fits run.

    Returns
    -------
    dict
        The solve stage's settings and the solver's options.
    """
    return {
        "stage": "solve",
        "settings": params.stage_settings("solve"),
        "solver": {
            "device": str(options.device).split(":")[0],
            "dtype": options.dtype,
            "batch_bytes": effective_batch(options),
            "max_iter": options.max_iter,
            "fit_max_iter": options.fit_max_iter,
            "ftol": options.ftol,
            "cg_iter": options.cg_iter,
        },
    }


def solve_settings(params: SiloParams, options: SolverOptions) -> str:
    """Return the hash of how subproblems are solved.

    It is the same for every results file
    of one run; recorded as solve_settings.

    Parameters
    ----------
    params : SiloParams
        Scientific settings.
    options : SolverOptions
        How the fits run.

    Returns
    -------
    str
        The settings hash.
    """
    return stage_hash(_solve_record(params, options))


def solve_hash(
    params: SiloParams, options: SolverOptions, container_hash: str, span: tuple[int, int]
) -> str:
    """Return the settings hash of a results file.

    It covers how, which container, which
    subproblems.

    Parameters
    ----------
    params : SiloParams
        Scientific settings.
    options : SolverOptions
        How the fits run.
    container_hash : str
        The container's settings hash.
    span : tuple of int
        The subproblems (first, stop).

    Returns
    -------
    str
        The settings hash.
    """
    return stage_hash({
        **_solve_record(params, options),
        "container": container_hash,
        "span": [int(span[0]), int(span[1])],
    })


def with_f0_frames(
    subs: list[Subproblem], discard: npt.ArrayLike, params: SiloParams
) -> list[Subproblem]:
    """Give a trial's subproblems the frames their F0 images average.

    The frames come from
    :func:`~giant_python.extraction.raster.solver_setup.f0_image_frames`,
    when the run makes F0 images (params.f0_im_trim_s).

    Parameters
    ----------
    subs : list of Subproblem
        The trial's subproblems; modified in place.
    discard : array-like
        The trial's discarded frames.
    params : SiloParams
        Scientific settings.

    Returns
    -------
    list of Subproblem
        subs.
    """
    from ..extraction.raster.solver_setup import f0_image_frames

    if params.f0_im_trim_s is None or not subs:
        return subs
    frames = f0_image_frames(discard, params.f0_im_trim_s, params.analyze_hz)
    for sub in subs:
        sub.f0_frames = frames
    return subs


def _solve_one(sub: Subproblem, params: SolverParams, options: SolverOptions) -> SubproblemResult:
    """Solve one subproblem (a pool task).

    Parameters
    ----------
    sub : Subproblem
        The subproblem.
    params : SolverParams
        The solver's parameters.
    options : SolverOptions
        How the fits run.

    Returns
    -------
    SubproblemResult
        The subproblem's solution.
    """
    from ..extraction.raster.solver import solve_subproblem

    return solve_subproblem(sub, params, options)


def solve_subproblem_list(
    subs: Sequence[Subproblem],
    params: SolverParams,
    options: SolverOptions,
    pool: Executor | None = None,
) -> list[SubproblemResult]:
    """Solve subproblems, in a pool if given; results in input order.

    When the solver batches (:func:`effective_batch`: always on a GPU)
    they are solved together here, with or without a pool, so the results
    do not depend on the number of processes. Larger subproblems are
    submitted first.

    Parameters
    ----------
    subs : sequence of Subproblem
        The subproblems.
    params : SolverParams
        The solver's parameters.
    options : SolverOptions
        How the fits run.
    pool : Executor, optional
        Workers to solve the subproblems in.

    Returns
    -------
    list of SubproblemResult
        The solutions, in the order of subs.
    """
    from ..extraction.raster.solver import solve_subproblems

    if not subs:
        return []
    if effective_batch(options) is not None or pool is None:
        return solve_subproblems(list(subs), params, options)
    order = np.argsort(
        [-s.n_pixels * s.n_frames * (s.n_sources + 1) for s in subs],
        kind="stable",
    )
    futures = {int(i): pool.submit(_solve_one, subs[i], params, options) for i in order}
    return [futures[i].result() for i in range(len(subs))]


def solve_science(params: SiloParams) -> str:
    """Return the hash of the scientific solve settings alone.

    It is recorded as
    solve_science; the collect stage checks it against its own.

    Parameters
    ----------
    params : SiloParams
        Scientific settings.

    Returns
    -------
    str
        The settings hash.
    """
    return stage_hash({"solve": params.stage_settings("solve")})


def penalty_level(params: SiloParams, slope, extracted=True) -> str:
    """Which SD the trial's sources' event penalty used.

    Parameters
    ----------
    params : SiloParams
    slope : float or None
        The trial's slope of the network's noise law
        (``Container.noise_slope``).
    extracted : bool
        Whether the trial's subproblems were solved.

    Returns
    -------
    str
        'none' (no calibrated penalty: ``lam_z`` 0, or the trial was not
        extracted), 'law' (the SD predicted from the noise law) or
        'measured' (the SD measured below the median: asked for, or 'law'
        asked for and the trial has no usable slope).
    """
    from ..extraction.raster.solver_setup import usable_noise_slope

    if not params.lam_z > 0 or not extracted:
        return "none"
    if params.uses_noise_law and usable_noise_slope(slope) is not None:
        return "law"
    return "measured"


def _warn_no_slope(src: dict, cparams: dict) -> None:
    """Warn that a trial asked for the noise law has no slope of it, with
    the reason prepare recorded (``noise_law`` of the baseline's
    identity) when there is one."""
    law = (cparams.get("baseline") or {}).get("noise_law") or {}
    reason = f": {law['reason']}" if law.get("reason") else ""
    warnings.warn(
        f"path {src.get('path', '?')}, trial {src.get('trial', '?')}: "
        "lam_level='law', but the trial has no slope of the network's "
        f"noise law{reason} (its baseline file has no /sd, its alignment "
        "file has no varFacDS, no pixel gave one, or the solver does not "
        "use the network's baseline); its sources' penalty uses the "
        "measured SD",
        stacklevel=3,
    )


def results_attrs(
    container: object,
    name: str,
    container_hash: str,
    span: tuple[int, int],
    n_sub: int,
    extracted: bool,
    h: str,
    params: SiloParams,
    options: SolverOptions,
) -> dict:
    """Return the attributes of a results file.

    Besides the settings hash and the container's identity it records
    solve_settings (:func:`solve_settings`), solve_science
    (:func:`solve_science`) and plan_hash (the plan the container was
    made from), which the collect stage checks, and, when the solver used
    the container's network baseline (a ``baseline_mode`` other than
    'fit'), ``network_baseline`` (JSON: its identity). ``lam_level``
    names the SD the sources' event penalty used (:func:`penalty_level`)
    and ``noise_slope`` is the trial's slope of the network's noise law
    (NaN without one). When the noise law was asked for and the trial has
    no slope, a warning says so (its sources use the measured SD).

    Parameters
    ----------
    container : object
        The container, or a view of it, with source, params,
        pixel_rc, sources_rc and photon_scale.
    name : str
        The container's file name.
    container_hash : str
        The container's settings hash.
    span : tuple of int
        The subproblems solved, (first, stop).
    n_sub : int
        Subproblems of the container.
    extracted : bool
        Whether the trial is extracted (long enough).
    h : str
        The results file's settings hash.
    params : SiloParams
        Scientific settings.
    options : SolverOptions
        How the fits run.

    Returns
    -------
    dict
        The attributes to write.
    """
    from ..extraction.raster.solver_setup import usable_noise_slope

    src = getattr(container, "source", {}) or {}
    cparams = getattr(container, "params", {}) or {}
    plan_hash = cparams.get("plan", "")
    extra = {}
    if cparams.get("baseline") and params.baseline_mode != "fit":
        # only a baseline the solver used ('fit' ignores the container's)
        extra["network_baseline"] = json.dumps(cparams["baseline"], sort_keys=True)
    slope = None
    if params.baseline_mode != "fit":
        # the subproblems get the container's slope with its baseline
        slope = usable_noise_slope(getattr(container, "noise_slope", None))
    level = penalty_level(params, slope, extracted)
    if params.uses_noise_law and extracted and slope is None:
        _warn_no_slope(src, cparams)
    return {
        "settings_hash": h,
        "solve_settings": solve_settings(params, options),
        "solve_science": solve_science(params),
        "plan_hash": str(plan_hash or ""),
        "container": name,
        "container_hash": container_hash,
        "path": int(src.get("path", 0)),
        "trial": int(src.get("trial", 0)),
        "n_subproblems": int(n_sub),
        "n_pixels": int(container.pixel_rc.shape[0]),
        "n_sources": int(container.sources_rc.shape[0]),
        "photon_scale": float(container.photon_scale),
        "extracted": int(extracted),
        "span": np.asarray(span, np.int64),
        "lam_level": level,
        "noise_slope": float("nan") if slope is None else slope,
        **extra,
    }


def check_container(container: Container, params: SiloParams, name: str) -> None:
    """Refuse a container prepared for other settings.

    A container with other baseline settings or another
    footprint support than it was prepared for, or without the baseline
    the solver's mode needs, is refused.

    Parameters
    ----------
    container : Container
        The container.
    params : SiloParams
        Scientific settings.
    name : str
        The container's name, for the error message.

    Raises
    ------
    ValueError
        If the container does not fit params.
    """
    used = (container.params or {}).get("baseline_source", "median")
    if used != params.baseline_source:
        raise ValueError(
            f"{name} was prepared with baseline_source={used!r}, these "
            f"settings have {params.baseline_source!r}: give every stage "
            f"the same settings (e.g. --baseline {used})"
        )
    support = int((container.params or {}).get("valid_kernel", 3))
    if support != params.valid_kernel:
        # its subproblems are the plan's groups, made for that support
        raise ValueError(
            f"{name} was prepared with valid_kernel={support}, these "
            f"settings have {params.valid_kernel}: give every stage the "
            f"same settings (e.g. --valid-kernel {support})"
        )
    if params.baseline_mode != "fit" and not container.baseline_filled:
        raise ValueError(
            f"{name} has no network baseline; baseline_mode "
            f"{params.baseline_mode!r} needs one (prepare it with the "
            "network's baselines)"
        )
    if params.baseline_mode == "fit" and container.baseline_filled:
        # its settings hash covers the baseline, which 'fit' does not use:
        # collect would take the results for stale
        raise ValueError(
            f"{name} was prepared with the network's baseline for a mode "
            "that uses it; these settings have baseline_mode 'fit': give "
            "every stage the same settings (or prepare it again)"
        )


def solve_container(
    container_path: str | Path,
    out_path: str | Path,
    params: SiloParams,
    options: SolverOptions,
    span: tuple[int, int] | None = None,
    pool: Executor | None = None,
    overwrite: bool = False,
) -> dict | None:
    """Solve subproblems of one container into a results file.

    Parameters
    ----------
    container_path : str or Path
        The container (read once, whole).
    out_path : str or Path
        The results file.
    params : SiloParams
        Scientific settings (the solver's are derived from them).
    options : SolverOptions
        How the fits run.
    span : (int, int), optional
        Subproblems first to stop - 1 (default: all).
    pool : Executor, optional
        Workers to solve subproblems in.
    overwrite : bool
        Redo a results file made with the same settings.

    Returns
    -------
    dict or None
        seconds and the number solved; None if skipped (up to date).

    Raises
    ------
    ValueError
        If span is outside the container's subproblems.
    """
    from ..extraction.raster.container import read_container
    from ..extraction.raster.results import (
        TrialRecord,
        subproblem_results,
        write_results,
    )

    container_path, out_path = Path(container_path), Path(out_path)
    chash = attr(container_path, "settings_hash")
    t0 = time.perf_counter()
    c = read_container(container_path, data=False)
    check_container(c, params, container_path.name)
    n_sub = c.n_subproblems
    span = (0, n_sub) if span is None else (int(span[0]), int(span[1]))
    if not 0 <= span[0] <= span[1] <= n_sub:
        raise ValueError(f"span {span} is outside 0..{n_sub}")
    h = solve_hash(params, options, chash, span)
    if not overwrite and attr(out_path, "settings_hash") == h:
        return None
    extracted = c.frame_lines.size >= params.min_frames
    sp = params.solver_params()
    subs, idx = [], []
    if extracted and span[1] > span[0]:
        c = read_container(container_path, data=True)
        idx = list(range(*span))
        subs = with_f0_frames([c.subproblem(k, sp) for k in idx], c.discard, params)
    results = solve_subproblem_list(subs, sp, options, pool)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_results(
        out_path,
        TrialRecord.from_trial(c),
        subproblem_results(subs, results, idx),
        results_attrs(
            c,
            container_path.name,
            chash,
            span,
            n_sub,
            extracted,
            h,
            params,
            options,
        ),
    )
    return {"seconds": time.perf_counter() - t0, "solved": len(subs)}


def _dispose(container: Path, archive: str | Path | None, *, remove: bool = False) -> None:
    """Remove or archive a solved container if requested.

    Parameters
    ----------
    container : Path
        The solved container.
    archive : str or Path, optional
        The folder to move the container to; None to leave it.
    remove : bool
        Delete the container (instead of archiving it).
    """
    if remove:
        container.unlink(missing_ok=True)
    elif archive is not None:
        folder = Path(archive)
        folder.mkdir(parents=True, exist_ok=True)
        if folder.resolve() != container.parent.resolve():
            shutil.move(str(container), str(folder / container.name))


def _solve_container_job(job: dict) -> dict | None:
    """Solve one container's subproblems in this process.

    This is a task of :func:`solve_trials`' pool, whose workers have the
    solver's threads.

    Parameters
    ----------
    job : dict
        container, results, params (SiloParams),
        options (SolverOptions), span, overwrite, then
        (archive folder), and remove
        (:func:`_dispose`, applied once the results file is written or found
        up to date).

    Returns
    -------
    dict or None
        :func:`solve_container`'s return value.
    """
    container = Path(job["container"])
    done = solve_container(
        container,
        job["results"],
        job["params"],
        job["options"],
        job["span"],
        None,
        job["overwrite"],
    )
    _dispose(container, job.get("then"), remove=job.get("remove", False))
    return done


def trial_pool(execution: SiloExecution, tasks: int) -> ProcessPoolExecutor:
    """Return a pool of execution.trial_workers processes.

    There are at most tasks of them, of solver_threads threads each,
    for :func:`_solve_container_job`.

    Parameters
    ----------
    execution : SiloExecution
        trial_workers and solver_threads.
    tasks : int
        The number of tasks to run.

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor
        The started pool.
    """
    return make_pool(max(1, min(execution.trial_workers, tasks)), execution.solver_threads)


def solve_trials(
    tasks: list,
    params: SiloParams,
    options: SolverOptions,
    execution: SiloExecution,
    then: str | Path | None = None,
) -> list:
    """Solve containers execution.trial_workers at a time, each whole in its own process.

    Every process reads its container, solves its subproblems one after
    another with execution.solver_threads threads and writes the
    results file: the same solves as a pool of solver_workers
    processes sharing one trial's subproblems, without the calling process
    reading and writing every trial in turn.

    Parameters
    ----------
    tasks : list of (Path, Path, span)
        Per task: the container, the results file, and the subproblem
        range (first, stop) or None for all.
    params : SiloParams
    options : SolverOptions
    execution : SiloExecution
        trial_workers processes of solver_threads threads;
        overwrite.
    then : str or Path, optional
        Where to archive each container once solved (:func:`_dispose`).

    Returns
    -------
    list
        Per task, in order: :func:`solve_container`'s return value.

    Raises
    ------
    ValueError
        If then is the results directory of a task.
    RuntimeError
        If a worker process ended without a result (:func:`pool_failure`).
    pool_failure
        The error :func:`pool_failure` builds, which is the RuntimeError above.
    """  # noqa: DOC502
    if not tasks:
        return []
    if then is not None:
        then = Path(then).resolve()
        if any(then == Path(results).parent.resolve() for _, results, _ in tasks):
            raise ValueError("cannot archive containers in the results directory")
    pool = None
    try:
        pool = trial_pool(execution, len(tasks))
        futures = [
            pool.submit(
                _solve_container_job,
                {
                    "container": container,
                    "results": results,
                    "params": params,
                    "options": options,
                    "span": span,
                    "overwrite": execution.overwrite,
                    "then": then,
                },
            )
            for container, results, span in tasks
        ]
        return [f.result() for f in futures]
    except BrokenProcessPool as exc:
        names = "; ".join(Path(container).name for container, _, _ in tasks)
        raise pool_failure(f"solving trial-paths: {names}") from exc
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


def _containers(session: SiloSession) -> list:
    """Return the containers of the session's planned, valid trial-paths.

    Parameters
    ----------
    session : SiloSession
        The session.

    Returns
    -------
    list
        ((d, t), container file) per trial-path, in path and trial
        order.

    Raises
    ------
    FileNotFoundError
        If a planned trial-path has no container.
    """
    from .silo import _valid_units

    out = []
    for d, t in _valid_units(session):
        f = session.container_file(d, t)
        plan_hash = attr(session.plan_file(d), "settings_hash")
        if skip_hash(session.skip_file(d, t), "plan_hash") == plan_hash:
            continue  # marked as without data for this plan
        if f.exists():
            out.append(((d, t), f))
        else:
            raise FileNotFoundError(f"not prepared: {f}")
    return out


def _partition(costs: np.ndarray, n: int) -> list:
    """Cut a sequence into at most n contiguous parts of about equal total cost.

    Parameters
    ----------
    costs : np.ndarray
        The cost of each element.
    n : int
        The most parts.

    Returns
    -------
    list
        The parts' (start, stop) ranges ([start, stop)).
    """
    total = float(costs.sum())
    if costs.size == 0:
        return []
    n = max(1, min(n, costs.size))
    edges = [0]
    csum = np.cumsum(costs)
    for j in range(1, n):
        target = total * j / n
        cut = int(np.searchsorted(csum, target))
        # the nearer of the two cuts around the target
        if cut < costs.size and cut > edges[-1]:
            below = csum[cut - 1] if cut > 0 else 0.0
            if target - below > csum[cut] - target:
                cut += 1
        cut = max(cut, edges[-1] + 1)
        if cut >= costs.size:
            break
        edges.append(cut)
    edges.append(costs.size)
    return list(itertools.pairwise(edges))


def dispatch(
    session: SiloSession,
    params: SiloParams,
    machines: int,
    execution: SiloExecution | None = None,
) -> list:
    """Write job files: shards of about equal estimated work.

    The session's subproblems (containers in path and trial order, each
    container's in its order) are cut into machines contiguous parts
    of about equal :func:`subproblem_work`; each part is a job, holding a
    range of subproblems of each container it touches. Earlier job files
    in the folder are removed.

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    machines : int
        Number of jobs (solver instances).
    execution : SiloExecution, optional
        Device, precision and batch size recorded for the solvers.

    Returns
    -------
    list of Path
        The job files.

    Raises
    ------
    ValueError
        If machines is below 1.
    """
    from ..extraction.raster.container import read_container

    if machines < 1:
        raise ValueError("machines must be at least 1")
    ex = execution or SiloExecution()
    options = ex.solver_options()
    entries = []  # (container file, container hash, k, work)
    for _, f in _containers(session):
        c = read_container(f, data=False)
        check_container(c, params, f.name)
        h = attr(f, "settings_hash")
        n_px = [p.size for p in c.subproblem_pixels]
        n_src = [s.size for s in c.subproblem_sources]
        work = subproblem_work(n_px, n_src, c.frame_lines.size)
        if c.frame_lines.size < params.min_frames or not len(work):
            # nothing to solve: one empty item writes the trial's record
            entries.append((f, h, c.n_subproblems, None, 0.0))
            continue
        for k, w in enumerate(work):
            entries.append((f, h, c.n_subproblems, k, float(w)))
    costs = np.array([e[4] for e in entries]) + 1.0
    parts = _partition(costs, machines)
    jobs_dir = session.jobs_dir
    jobs_dir.mkdir(parents=True, exist_ok=True)
    for old in jobs_dir.glob("job_*.json"):
        old.unlink()
    files = []
    for j, (a, b) in enumerate(parts):
        items: list = []
        for f, h, n_sub, k, w in entries[a:b]:
            if items and items[-1]["container"] == f.name and k is not None:
                items[-1]["span"][1] = k + 1
                items[-1]["work"] += w
                continue
            span = [0, n_sub] if k is None else [k, k + 1]
            items.append({
                "container": f.name,
                "container_hash": h,
                "span": span,
                "work": w,
            })
        for it in items:
            whole = it["span"] == [0, _n_sub(entries, it["container"])]
            it["results"] = (
                Path(it["container"]).stem
                + ("" if whole else "_s%04d-%04d" % (it["span"][0], it["span"][1] - 1))
                + ".h5"
            )
        work = sum(it["work"] for it in items)
        job = {
            "format": JOB_FORMAT,
            "format_version": JOB_VERSION,
            "job": j,
            "n_jobs": len(parts),
            "params": asdict(params),
            "solver": {
                "device": options.device,
                "dtype": options.dtype,
                "batch_bytes": options.batch_bytes,
            },
            "items": items,
            "work": work,
            "estimated_seconds": work * SECONDS_PER_WORK,
        }
        path = jobs_dir / f"job_{j:04d}.json"
        path.write_text(json.dumps(job, indent=1), encoding="utf-8")
        files.append(path)
    return files


def _n_sub(entries: list, name: str) -> int:
    """Return the subproblems of a container in the dispatch list.

    Parameters
    ----------
    entries : list
        The dispatch list's (file, hash, n_sub, k, work) entries.
    name : str
        The container's file name.

    Returns
    -------
    int
        The container's number of subproblems; 0 if it is not listed.
    """
    for f, _, n_sub, _, _ in entries:
        if f.name == name:
            return n_sub
    return 0


_JOB_LEGACY = {
    # job files written before valid_kernel existed were made for MATLAB's
    # 3 x 3 support (their containers record none, which means 3), not for
    # today's default
    "valid_kernel": 3,
    # and before the calibrated penalty's settings existed for the fixed
    # penalty lam (before GIAnT-Python#112 none of the three; from #112
    # until the noise law, lam_z and activity_variance without lam_level,
    # which then was the measured SD), not for today's network defaults
    "lam_z": 0.0,
    "lam_level": "measured",
    "activity_variance": "model",
    # and before GIAnT-Python#89 (2026-12-01) for the SNR of the diagonal
    # noise model, which the solver's footprint step thresholds with, on
    # containers prepared with the freshness variance and the linear warp
    "snr_mode": "diagonal",
    "variance_mode": "freshness",
    "warp_interp": "linear",
    # and before the principled solver overhaul: fixed photon_scale 25 and
    # legacy solver defaults
    "photon_scale": 25.0,
    "variance_model": "legacy",
    "lam_per_frame": False,
    "lam_center": "median",
    "lam_skew": "empirical",
    "lam_corr_mode": "constant",
    "gain_prior_sd": 0.0,
    "gain_fit_mode": "qp",
    "skip_activity_floor": False,
    "consistent_init": False,
    "ls_mode": "ols",
    "debias_support": "floor",
}
"""The settings a job file written before they existed was made with
(:func:`job_params`); a job written since stores every field."""


def job_params(job: dict) -> SiloParams:
    """The scientific settings of a job (its ``params``).

    ``dispatch`` stores every field of the run's ``SiloParams`` with its
    resolved value. A field missing from a job file that an earlier
    version wrote takes the value that reproduces what the job was made
    for (``_JOB_LEGACY``: MATLAB's 3 x 3 footprint support, the fixed
    event penalty ``lam``, and the diagonal SNR, freshness variance and
    linear warp from before GIAnT-Python#89), not today's default; the
    values the job holds always win.

    Parameters
    ----------
    job : dict
        A job (:func:`read_job`).

    Returns
    -------
    SiloParams
    """
    return SiloParams(**{**_JOB_LEGACY, **job["params"]})


_JOB_LEGACY = {
    # job files written before valid_kernel existed were made for MATLAB's
    # 3 x 3 support (their containers record none, which means 3), not for
    # today's default
    "valid_kernel": 3,
    # and before the calibrated penalty's settings existed for the fixed
    # penalty lam (before GIAnT-Python#112 none of the three; from #112
    # until the noise law, lam_z and activity_variance without lam_level,
    # which then was the measured SD), not for today's network defaults
    "lam_z": 0.0,
    "lam_level": "measured",
    "activity_variance": "model",
    # and before GIAnT-Python#89 (2026-12-01) for the SNR of the diagonal
    # noise model, which the solver's footprint step thresholds with, on
    # containers prepared with the freshness variance and the linear warp
    "snr_mode": "diagonal",
    "variance_mode": "freshness",
    "warp_interp": "linear",
    # and before the principled solver overhaul: fixed photon_scale 25 and
    # legacy solver defaults
    "photon_scale": 25.0,
    "variance_model": "legacy",
    "lam_per_frame": False,
    "lam_center": "median",
    "lam_skew": "empirical",
    "lam_corr_mode": "constant",
    "gain_prior_sd": 0.0,
    "gain_fit_mode": "qp",
    "skip_activity_floor": False,
    "consistent_init": False,
    "ls_mode": "ols",
    "debias_support": "floor",
}
"""The settings a job file written before they existed was made with
(:func:`job_params`); a job written since stores every field."""


def job_params(job: dict) -> SiloParams:
    """The scientific settings of a job (its ``params``).

    ``dispatch`` stores every field of the run's ``SiloParams`` with its
    resolved value. A field missing from a job file that an earlier
    version wrote takes the value that reproduces what the job was made
    for (``_JOB_LEGACY``: MATLAB's 3 x 3 footprint support, the fixed
    event penalty ``lam``, and the diagonal SNR, freshness variance and
    linear warp from before GIAnT-Python#89), not today's default; the
    values the job holds always win.

    Parameters
    ----------
    job : dict
        A job (:func:`read_job`).

    Returns
    -------
    SiloParams
    """
    return SiloParams(**{**_JOB_LEGACY, **job["params"]})


def read_job(path: str | Path) -> dict:
    """Read and check a job file.

    Parameters
    ----------
    path : str or Path
        The job file.

    Returns
    -------
    dict
        The job (see the module docstring).

    Raises
    ------
    ValueError
        If the file is not a SILo job file or its format is newer.
    """
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    if job.get("format") != JOB_FORMAT:
        raise ValueError(f"{path} is not a SILo job file")
    if int(job.get("format_version", 0)) > JOB_VERSION:
        raise ValueError(f"{path}: job format {job['format_version']} is newer")
    return job


def solve_job(
    job_file: str | Path,
    containers_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    execution: SiloExecution | None = None,
) -> dict:
    """Run one job file (stage solve on one machine).

    Parameters
    ----------
    job_file : str or Path
        The job.
    containers_dir, results_dir : str or Path, optional
        Where the containers are and the results go (default: the job
        folder's siblings containers and results).
    execution : SiloExecution, optional
        Processes and threads to solve with (the job's device, precision
        and batch size are used): solver_workers processes sharing
        each item's subproblems, or, with trial_workers above 0, that
        many processes solving one item each (:func:`solve_trials`).

    Returns
    -------
    dict
        Per item: seconds (None if up to date); total seconds.
    """
    from ..extraction.raster.solver import SolverOptions

    job_file = Path(job_file)
    job = read_job(job_file)
    root = job_file.parent.parent
    containers_dir = Path(containers_dir or root / "containers")
    results_dir = Path(results_dir or root / "results")
    ex = execution or SiloExecution()
    params = job_params(job)
    options = SolverOptions(**job["solver"])
    t0 = time.perf_counter()
    done = {}
    if ex.trial_workers > 0:
        tasks = []
        for it in job["items"]:
            f = containers_dir / it["container"]
            _check_job_container(f, it)
            tasks.append((f, results_dir / it["results"], it["span"]))
        solved = solve_trials(tasks, params, options, ex)
        done = {it["results"]: r for it, r in zip(job["items"], solved)}
        return {"items": done, "seconds": time.perf_counter() - t0}
    pool = _pool(ex, options)
    try:
        for it in job["items"]:
            f = containers_dir / it["container"]
            _check_job_container(f, it)
            done[it["results"]] = solve_container(
                f,
                results_dir / it["results"],
                params,
                options,
                it["span"],
                pool,
                ex.overwrite,
            )
    finally:
        if pool is not None:
            pool.shutdown()
    return {"items": done, "seconds": time.perf_counter() - t0}


def _check_job_container(f: Path, item: dict) -> None:
    """Refuse a container that is not the one the job's item names.

    Parameters
    ----------
    f : Path
        The container file.
    item : dict
        The job's item.

    Raises
    ------
    ValueError
        If the container's settings hash is not the item's.
    """
    if attr(f, "settings_hash") != item["container_hash"]:
        raise ValueError(f"{f} is not the container the job was made for (settings hash differs)")


def solve_containers(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution | None = None,
) -> dict:
    """Solve every container of a session here, one results file each.

    This runs execution.trial_workers trials at a time when that is
    above 0.

    Parameters
    ----------
    session : SiloSession
        The session.
    params : SiloParams
        Scientific settings.
    execution : SiloExecution, optional
        Processes and threads to solve with.

    Returns
    -------
    dict
        Per container file name: :func:`solve_container`'s return value.
    """
    ex = execution or SiloExecution()
    options = ex.solver_options()
    done = {}
    if ex.trial_workers > 0:
        found = _containers(session)
        solved = solve_trials(
            [(f, session.results_file(d, t), None) for (d, t), f in found],
            params,
            options,
            ex,
        )
        return {f.name: r for (_, f), r in zip(found, solved)}
    pool = _pool(ex, options)
    try:
        for (d, t), f in _containers(session):
            done[f.name] = solve_container(
                f,
                session.results_file(d, t),
                params,
                options,
                None,
                pool,
                ex.overwrite,
            )
    finally:
        if pool is not None:
            pool.shutdown()
    return done


def _pool(ex: SiloExecution, options: SolverOptions) -> ProcessPoolExecutor | None:
    """Return a pool of solver processes, or None to solve here.

    None is returned when one process is asked for, or batches; this
    process's threads are then set to solver_threads.

    Parameters
    ----------
    ex : SiloExecution
        Processes and threads to solve with.
    options : SolverOptions
        How the fits run.

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor or None
        The pool; None to solve in this process.
    """
    if ex.solver_workers > 1 and effective_batch(options) is None:
        return make_pool(ex.solver_workers, ex.solver_threads)
    thread_env(ex.solver_threads)
    return None


def thread_env(threads: int) -> None:
    """Set this process's thread counts (before the solver runs).

    The thread variables alone would come too late: numpy and scipy are
    loaded by now, with one BLAS thread per core, and a solver process
    asked for 4 threads would run about 130 (twenty such processes
    oversubscribe a 64-core machine several times over).
    :func:`~giant_python.pipeline.silo_session.set_threads` also limits
    the libraries already loaded.

    Parameters
    ----------
    threads : int
        The thread count.
    """
    set_threads(threads)
