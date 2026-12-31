"""SILo for SLAP2 multi-ROI raster recordings: stages and the streaming driver.

GIAnT-MATLAB's SILo.m (main 5a0673b) as stages, each a function from
files to files that runs for any subset of its units and skips units whose
outputs exist and were made with the same settings:

=========  ==========  ===========================  ========================
stage      unit        reads                        writes
=========  ==========  ===========================  ========================
baseline   trial-path  registered movie             ``*_BASELINE-80Hz.h5``
                                                    (slap2-f0, optional)
localize   trial-path  registered movie, alignment  ``localize/*.h5``
plan       path        localization files,          plan/path<d>.h5
                       annotations, seeds
prepare    trial-path  raw .dat, plan,          ``containers/*.h5``
                       network baseline
dispatch   session     containers                   jobs/job_*.json
solve      job         container(s), job file       ``results/*.h5``
collect    session     plans, results, localization experiment_summary.h5,
                       and alignment files          per_trial_summary.h5,
                                                    trial table fields
=========  ==========  ===========================  ========================

:func:`run_silo` runs them on one machine the way MATLAB does: per path,
trials are loaded one ahead of the solver and their subproblems solved in a
local process pool; no containers are written unless asked for. With
SiloExecution.prepare_workers or trial_workers it instead prepares
the trials in several processes and solves each whole in one of several
solver processes (:func:`stream_local`), which uses a many-core workstation
far better. Every way of running gives the same results files, and
:func:`collect` makes the summaries from them.

With SiloParams.baseline_source='network' the F0 network's baselines
(--baseline-dir, or predicted with --f0-ckpt) are used to localize
and, mapped onto each trial's selected pixels
(:mod:`~giant_python.extraction.raster.baseline_map`), to extract. Each
stage checks that the stage before it used the same baseline.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import json
import logging
import math
import os
import threading
import time
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Optional

import h5py
import numpy as np
import numpy.typing as npt

from ..models.params import (
    SiloExecution,
    SiloParams,
    resolve_silo_options,
)
from .silo_session import (
    NO_DATA,
    SiloSession,
    make_pool,
    pool_failure,
    recording_ids,
    run_jobs,
    skip_hash,
    write_skip,
)
from .silo_session import attr as _attr
from .silo_session import file_id as _file_id
from .silo_session import stage_hash as _hash

if TYPE_CHECKING:
    from ..extraction.raster.annotations import PathAnnotations
    from ..extraction.raster.baseline_map import TrialBaseline
    from ..extraction.raster.plan import ExtractionPlan
    from ..extraction.raster.results import TrialRecord
    from ..extraction.raster.solver import SolverOptions
    from ..extraction.raster.solver_setup import SolverParams, Subproblem
    from ..extraction.raster.trial_data import TrialData

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- localize


def _localize_hash(
    session: SiloSession, params: SiloParams, d: int, t: int, baseline: dict | None
) -> str:
    """Return the settings hash of one localization.

    Returns
    -------
    str
        The hash of the stage, its settings, the movie, the alignment and the baseline.
    """
    record = {
        "stage": "localize",
        "settings": params.stage_settings("localize"),
        "movie": _file_id(session.movie(d, t)),
        "alignment": _file_id(session.alignment(d, t)),
        "baseline": baseline,
    }
    if params.localization_censor != "none":
        from ..extraction.raster.censor import event_windows

        tau = params.tau_s * session.align_hz
        frames = event_windows(tau, params.localization_censor_strength)[0]
        if frames != 2:  # what every sensor's events had before 2026-12-30
            record["event_image_frames"] = frames
    if params.focus_rule() is not None:
        # the focal-shift discards pool the trial's other paths
        record["focus_paths"] = _focus_paths(session, d, t)
    return _hash(record)


def _focus_paths(session: SiloSession, d: int, t: int) -> list:
    """Return the identities of the other paths' files that a trial-path's discards pool.

    Returns
    -------
    list of dict
        Per other path of the trial (:func:`~giant_python.extraction.raster.
        discards.trial_paths`): its stem and its alignment file's and
        movie's identities.
    """
    from ..extraction.raster.discards import trial_paths
    from ..registration.focus import registered_movie

    stem = session.movie(d, t).name.split("_REGISTERED")[0]
    stems, me = trial_paths(session.moco_dir, stem)
    out = []
    for i, other in enumerate(stems):
        if i == me:
            continue
        adata = session.moco_dir / f"{other}_ALIGNMENTDATA.h5"
        movie = registered_movie(session.moco_dir, other, session.align_hz)
        out.append({
            "stem": other,
            "alignment": _file_id(adata),
            "movie": None if movie is None else _file_id(movie),
        })
    return out


def _discard_record(params: SiloParams) -> dict:
    """Return the motion discards' rule as localization files record it.

    Returns
    -------
    dict
        motion_discards, and with the focal-shift rule its thresholds.
    """
    return params._discard_settings() or {"motion_discards": "recnegerr"}


def _recorded_discards(path: Path) -> dict:
    """Return the motion discards' rule a localization file was made with.

    Files made before it was recorded used recNegErr's rule.

    Returns
    -------
    dict
        As :func:`_discard_record`.
    """
    rule = _recorded(path, "motion_discards", "recnegerr")
    if rule != "focus":
        return {"motion_discards": rule}
    return {
        "motion_discards": rule,
        "focus_loss_thresh": float(_attr(path, "focus_loss_thresh")),
        "focus_z_thresh": float(_attr(path, "focus_z_thresh")),
    }


def _baseline_file(baseline_dir: str | Path | None, movie: Path) -> Path | None:
    """Return the network baseline of a registered movie.

    Returns
    -------
    Path or None
        The baseline file's path; None without baseline_dir.
    """
    if baseline_dir is None:
        return None
    stem = movie.name[: movie.name.index("_REGISTERED")]
    return Path(baseline_dir) / f"{stem}_BASELINE-80Hz.h5"


def baseline_folder(session: SiloSession, baseline_dir: str | Path | None = None) -> Path:
    """Return the folder of the network's baselines.

    It is baseline_dir, or the session's default (<work-dir>/baselines, where
    --f0-ckpt puts them).

    Returns
    -------
    Path
        The folder.
    """
    return Path(baseline_dir) if baseline_dir else session.baselines_dir


def registered_name(session: SiloSession, d: int, t: int) -> Path:
    """Return the registered movie's file name that the trial table records.

    The name is that of fn_reg_ds, whether or not the movie is here.

    Returns
    -------
    Path
        The movie's file name, without its folder.
    """
    return Path(PurePath(str(session.fn_reg_ds[d, t]).replace("\\", "/")).name)


def _network_baseline(
    session: SiloSession,
    params: SiloParams,
    d: int,
    t: int,
    baseline_dir: str | Path | None,
) -> Path:
    """Return the baseline file of trial-path (d, t).

    It must exist and have been predicted from the movie that SILo reads (and, if it has a
    record, with this run's settings: check_baseline_record).

    Returns
    -------
    Path
        The baseline file.

    Raises
    ------
    FileNotFoundError
        If the baseline file does not exist.
    ValueError
        If the baseline was predicted from another movie than the one SILo reads.
    """
    from .silo_baseline import check_baseline_record

    base = _baseline_file(baseline_folder(session, baseline_dir), registered_name(session, d, t))
    if not base.exists():
        raise FileNotFoundError(
            f"no network baseline: {base} (predict it with --f0-ckpt, or "
            "give the baselines' folder with --baseline-dir)"
        )
    source = _attr(base, "source")
    if isinstance(source, bytes):
        source = source.decode()
    movie = session.movie(d, t)
    if source and movie is not None and str(source) != movie.name:
        raise ValueError(
            f"{base.name} was predicted from {source}, SILo reads "
            f"{movie.name}: predict it again from that movie (or remove "
            "the other one)"
        )
    check_baseline_record(base, movie, session.alignment(d, t), params)
    return base


def _recorded(path: Path, name: str, default: str = "median") -> str:
    """Return a stage file's record of the baseline it used.

    Files made before the network baseline was wired in used the moving median.

    Returns
    -------
    str
        The recorded value, or default when the file has none.
    """
    value = _attr(path, name)
    if isinstance(value, bytes):
        value = value.decode()
    return default if value is None else str(value)


def _check_same(
    what: str, used: object, given: object, option: str, flag: str = "--baseline"
) -> None:
    """Refuse a stage whose settings differ from the stage before it.

    Raises
    ------
    ValueError
        If used and given differ.
    """
    if used != given:
        raise ValueError(
            f"{what} was made with {option}={used!r}, these settings have "
            f"{given!r}: give every stage the same settings (e.g. "
            f"{flag} {used})"
        )


def _needs_halves(params: SiloParams) -> bool:
    """Return whether the plan needs each trial's half images.

    The patchwise alignment weights its patches with them.

    Returns
    -------
    bool
        True when the inter-trial alignment is patchwise.
    """
    return params.inter_trial_alignment == "patchwise"


def _has_halves(path: Path) -> bool:
    """Return whether a localization file holds the trial's half images.

    Returns
    -------
    bool
        True when the file holds them.
    """
    return bool(_attr(path, "half_ims"))


def check_plan_alignment(what: str, plan: ExtractionPlan, params: SiloParams) -> None:
    """Refuse to extract or collect with another across-trial alignment than the plan's.

    The trials are read through the plan's maps, and the
    summaries record these settings.
    """
    _check_same(
        what,
        plan.params.inter_trial_alignment,
        params.inter_trial_alignment,
        "inter_trial_alignment",
        "--alignment",
    )
    if params.inter_trial_alignment == "patchwise":
        _check_same(
            what,
            float(plan.params.align_patch_px),
            float(params.align_patch_px),
            "align_patch_px",
            "--align-patch-px",
        )


def check_plan_seeding(what: str, plan: ExtractionPlan, params: SiloParams) -> None:
    """Check the seeding settings used by the summary and evidence test.

    Raises
    ------
    ValueError
        If the plan was seeded with other settings than params.
    """
    used, given = float(plan.params.peak_th), float(params.peak_th)
    if used != given:
        raise ValueError(
            f"{what} was seeded with peak_th={used:g}, these settings have "
            f"{given:g}: run the stages again from localization with these "
            f"settings (giant silo redoes them), or collect with "
            f"--peak-th {used:g}"
        )
    fields = ("peak_method",)
    from ..extraction.raster.plan import _EVENT_FIELDS

    fields += _EVENT_FIELDS.get(plan.params.peak_method, ())
    if plan.params.peak_method == "wmf":
        fields += ("wmf_peak_th", "wmf_dip", "wmf_deblend_th")
    for name in fields:
        used, given = getattr(plan.params, name), getattr(params, name)
        if name == "seed_weak_rate" and min(used, given) >= plan.params.seed_min_rate:
            continue  # neither adds weak sources
        if used != given:
            setting = "Infinity" if used == math.inf else used
            raise ValueError(
                f"{what} was seeded with {name}={used!r}, these settings "
                f"have {given!r}: run the stages again from the plan with "
                f"these settings, or collect with --set {name}={setting}"
            )


def check_plan_support(what: str, plan: ExtractionPlan, params: SiloParams) -> None:
    """Refuse to extract with a footprint support other than the plan's.

    The support is the one the plan's zones were made for (valid_kernel: one per run).
    """
    _check_same(
        what,
        int(plan.params.valid_kernel),
        params.valid_kernel,
        "valid_kernel",
        "--valid-kernel",
    )


def maxima_record_path(localize_file: str | Path) -> Path:
    """Return where the censor records a localization file's strong maxima.

    Parameters
    ----------
    localize_file : str or Path
        The localization file.

    Returns
    -------
    Path
        ``<file stem>_maxima.npz`` beside it.
    """
    out = Path(localize_file)
    return out.with_name(out.stem + "_maxima.npz")


def record_hash(path: str | Path) -> Optional[str]:
    """Return the localization settings hash a censor record was made with.

    Parameters
    ----------
    path : str or Path
        The record.

    Returns
    -------
    str or None
        The hash; None for a missing record or one made before records carried it.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            return str(z["settings_hash"]) if "settings_hash" in z else None
    except (OSError, ValueError):
        return None


def write_maxima_record(localize_file: str | Path, censor_state: dict | None) -> None:
    """Write the censor's record beside a localization file.

    It is written to a temporary file, then renamed, so a reader never sees a part of it. With
    ``censor_state`` None, a record an earlier run left there is removed.
    """
    path = maxima_record_path(localize_file)
    if censor_state is None:
        path.unlink(missing_ok=True)
        return
    from ..extraction.raster.censor import record_arrays

    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **record_arrays(censor_state))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _localize_job(job: dict) -> dict:
    """Localize one trial-path and write its file (a pool task).

    Returns
    -------
    dict
        unit, seconds and peak_seconds of the task.
    """
    from ..extraction.raster.peaks import get_act_im_peaks
    from ..extraction.raster.stage_files import write_localization
    from ..extraction.raster.trial import localize_trial

    t0 = time.perf_counter()
    p = SiloParams(**job["params"])
    lp = p.localization_params(job["align_hz"])
    loc, trial = localize_trial(
        job["moco_dir"],
        job["movie"],
        job["num_channels"],
        lp,
        baseline_dir=job["baseline_dir"],
        activity_channel=p.activity_channel,
        motion_thresh=p.motion_thresh,
        discard_initial_s=p.discard_initial_s,
        half_ims=_needs_halves(p),
        find_peaks=False,
        focus=p.focus_rule(),
    )
    t1 = time.perf_counter()
    peaks = None
    if p.trial_peaks and job["fit_peaks"]:
        loc_p = p.localization_params(job["align_hz"])
        peaks = get_act_im_peaks(
            loc.summary,
            loc_p.peak_th,
            None,
            loc_p.min_peak_distance,
            p.seed_fit,
            p.seed_merge_px,
        )
    # the censor's record first, so that a published localization file
    # (whose settings hash marks it current) always has its record
    record = loc.info.get("censor")
    if record is None and p.localization_censor != "none":
        # a trial left out of localization (no valid pixels, no null): an
        # empty record, so that a rerun keeps it as done
        record = {"left_out": True, "counts": {}}
    if record is not None:
        # binds the record to this localization: if writing the file below
        # fails, an older file beside it does not pass as its pair
        record["settings_hash"] = job["attrs"]["settings_hash"]
    write_maxima_record(job["out"], record)
    write_localization(
        job["out"],
        trial.mean_im,
        loc.act_im,
        loc.summary,
        trial.discard,
        peaks,
        job["attrs"],
        trial.half_ims,
    )
    return {
        "unit": job["unit"],
        "seconds": time.perf_counter() - t0,
        "peak_seconds": time.perf_counter() - t1 if peaks is not None else 0,
    }


def _peaks_job(job: dict) -> dict:
    """Fit one localized trial's peaks and add them to its file.

    Returns
    -------
    dict
        unit and seconds of the task.
    """
    from ..extraction.raster.peaks import get_act_im_peaks
    from ..extraction.raster.stage_files import add_peaks, read_localization

    t0 = time.perf_counter()
    rec = read_localization(job["file"], half_ims=False)
    peaks = get_act_im_peaks(
        rec.summary,
        job["peak_th"],
        None,
        job["min_peak_distance"],
        job["seed_fit"],
        job["seed_merge_px"],
    )
    add_peaks(job["file"], peaks)
    return {"unit": job["unit"], "seconds": time.perf_counter() - t0}


def _units(
    session: SiloSession,
    units: Iterable[tuple[int, int]] | None,
    paths: Collection[int] | None = None,
) -> list:
    """Return the kept trial-paths (d, t), zero-based, of units or all.

    Returns
    -------
    list of tuple of int
        The kept (path, trial) pairs.
    """
    if units is None:
        units = [(d, t) for d in range(session.n_paths) for t in range(session.n_trials)]
    out = []
    for d, t in units:
        if paths is not None and d not in paths:
            continue
        if session.keep[d, t]:
            out.append((int(d), int(t)))
    return out


def localize_jobs(
    session: SiloSession,
    params: SiloParams,
    units: Iterable[tuple[int, int]] | None = None,
    baseline_dir: str | Path | None = None,
    fit_peaks: bool = True,
    overwrite: bool = False,
) -> list:
    """Return the localization tasks still to do (stage localize).

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    units : iterable of (int, int), optional
        Zero-based (path, trial) pairs (default: every kept one).
    baseline_dir : str or Path, optional
        Folder of the network baseline files (localization_baseline =
        'network'; default: the session's baselines folder).
    fit_peaks : bool
        Fit the per-trial peaks in the same task (otherwise
        :func:`peaks_jobs` does it later).
    overwrite : bool
        Redo units whose files were made with the same settings.

    Returns
    -------
    list of dict
        Tasks for :func:`_localize_job`.
    """
    network = params.localization_baseline == "network"
    jobs = []
    for d, t in _units(session, units):
        movie = session.movie(d, t)
        base = _network_baseline(session, params, d, t, baseline_dir) if network else None
        h = _localize_hash(session, params, d, t, None if base is None else _file_id(base))
        out = session.localize_file(d, t)
        if (
            not overwrite
            and _attr(out, "settings_hash") == h
            # files made before the baseline was recorded: those made with
            # the network are redone (the plan stage would refuse them)
            and _recorded(out, "localization_baseline") == params.localization_baseline
            # the patchwise alignment needs the half images, which files
            # localized for another alignment lack
            and (not _needs_halves(params) or _has_halves(out))
            # a censored localization needs its record of maxima, made with
            # it (the same settings hash)
            and (params.localization_censor == "none" or record_hash(maxima_record_path(out)) == h)
        ):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        jobs.append({
            "unit": (d, t),
            "params": asdict(params),
            "moco_dir": str(session.moco_dir),
            "movie": movie.name,
            "num_channels": session.num_channels,
            "align_hz": session.align_hz,
            "baseline_dir": (str(base.parent) if base is not None else None),
            "fit_peaks": fit_peaks,
            "out": str(out),
            "attrs": {
                "settings_hash": h,
                "movie": movie.name,
                "path": d + 1,
                "trial": t + 1,
                "align_hz": session.align_hz,
                "num_channels": session.num_channels,
                "localization_baseline": params.localization_baseline,
                # the frames it discarded, which the summary records
                **_discard_record(params),
                # the file localized with (extraction must use it too)
                # and its network, for the summary
                "network_baseline": (
                    json.dumps(baseline_provenance(base), sort_keys=True)
                    if base is not None
                    else ""
                ),
            },
        })
    return jobs


def peaks_jobs(
    session: SiloSession, params: SiloParams, units: Iterable[tuple[int, int]] | None = None
) -> list:
    """Return the peak fits still to do: localization files without peaks.

    The peaks are in the file or its .peaks.h5 sidecar, where :func:`_peaks_job` writes
    them so that the localization file is not written while the plan stage
    reads it.

    Returns
    -------
    list of dict
        Tasks for :func:`_peaks_job`.
    """
    from ..extraction.raster.stage_files import localization_attrs

    if not params.trial_peaks:
        return []
    loc = params.localization_params(session.align_hz)
    jobs = []
    for d, t in _units(session, units):
        f = session.localize_file(d, t)
        attrs = localization_attrs(f)
        if attrs is not None and not int(attrs.get("peaks_fitted", 0)):
            jobs.append({
                "unit": (d, t),
                "file": str(f),
                "peak_th": loc.peak_th,
                "min_peak_distance": loc.min_peak_distance,
                "seed_fit": params.seed_fit,
                "seed_merge_px": params.seed_merge_px,
            })
    return jobs


def ensure_focus_statistics(
    session: SiloSession,
    params: SiloParams,
    workers: int = 1,
    units: Iterable[tuple[int, int]] | None = None,
) -> dict:
    """Save the loss of in-focus structure beside trial-paths registered without it.

    With the focal-shift discards (motion_discards 'focus'), once per run:
    the units' trial-paths and their trials' other paths whose alignment
    files lack the statistics (registered before December 2026, or by
    GIAnT-MATLAB) get a sidecar (:func:`~giant_python.
    registration.focus.write_sidecar`), which every later load reads instead
    of computing them from the movie again. Where the folder cannot be
    written, the loads compute them (with a warning).

    Returns
    -------
    dict
        seconds, written (sidecars made or up to date) and failed (stem:
        error); empty for recNegErr's rule.
    """
    if params.focus_rule() is None:
        return {}
    from ..extraction.raster.discards import trial_paths
    from ..registration.focus import write_sidecars

    t0 = time.perf_counter()
    stems = set()
    for d, t in _units(session, units):
        # with the trial's other paths, whose statistics its discards pool
        stems.update(
            trial_paths(session.moco_dir, session.movie(d, t).name.split("_REGISTERED")[0])[0]
        )
    done = write_sidecars(session.moco_dir, False, workers, sorted(stems))
    failed = {stem: err for stem, _, err in done if err is not None}
    if failed:
        warnings.warn(
            f"the loss of in-focus structure of {len(failed)} trial-paths could not be "
            f"saved beside their movies (first: {next(iter(failed.items()))}); each load "
            "computes it from the movie"
        )
    return {
        "seconds": time.perf_counter() - t0,
        "written": sum(out is not None for _, out, _ in done),
        "failed": failed,
    }


def localize(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution | None = None,
    units: Iterable[tuple[int, int]] | None = None,
    baseline_dir: str | Path | None = None,
) -> list:
    """Stage localize: one localization file per trial-path.

    Units whose files exist with the same settings are kept, but their
    per-trial peaks are fitted if they are missing.

    Returns
    -------
    list of dict
        Per localized unit (and per peak fit): unit and seconds.
    """
    ex = execution or SiloExecution()
    units = None if units is None else list(units)  # read by each pass below
    ensure_focus_statistics(session, params, ex.workers, units)
    jobs = localize_jobs(session, params, units, baseline_dir, True, ex.overwrite)
    threads = max(1, (os.cpu_count() or 1) // max(1, ex.workers))
    done = run_jobs(_localize_job, jobs, ex.workers, threads)
    # peaks still missing (e.g. a streaming run stopped before its
    # background fits ended): fit them now
    done += run_jobs(_peaks_job, peaks_jobs(session, params, units), ex.workers, threads)
    return done


# ---------------------------------------------------------------- plan


def _plan_inputs(session: SiloSession, d: int, half_ims: bool = False) -> list:
    """Return the localization records of path d (None for trials without).

    The half images only with half_ims.

    Returns
    -------
    list
        One localization record per trial, None for trials not kept.
    """
    from ..extraction.raster.stage_files import read_localization

    recs = []
    for t in range(session.n_trials):
        f = session.localize_file(d, t)
        recs.append(
            read_localization(f, peaks=False, half_ims=half_ims) if session.keep[d, t] else None
        )
    return recs


def _localization_hashes(session: SiloSession, d: int) -> dict:
    """Return the settings hashes of path d's localization files, by trial.

    Returns
    -------
    dict
        The settings hash of each kept trial's localization file, by trial index.

    Raises
    ------
    FileNotFoundError
        If a kept trial is not localized.
    """
    locs = {}
    for t in range(session.n_trials):
        if session.keep[d, t]:
            f = session.localize_file(d, t)
            locs[t] = _attr(f, "settings_hash")
            if locs[t] is None:
                raise FileNotFoundError(f"not localized: {f}")
    return locs


def _censor_localizations(session: SiloSession) -> dict:
    """Return every path's localization hashes (by path, then trial).

    These are what a recording-scope censor's plan pooled.

    Returns
    -------
    dict
        The localization settings hashes by path (as text), then by trial.
    """
    return {
        str(d2): _localization_hashes(session, d2)
        for d2 in range(session.n_paths)
        if session.keep[d2].any()
    }


def _json_attr(path: str | Path, name: str) -> dict:
    """Return a JSON attribute of an HDF5 file as a dict.

    Returns
    -------
    dict
        The attribute's contents ({} when absent).
    """
    raw = _attr(path, name)
    if not raw:
        return {}
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)


def check_plan_localizations(session: SiloSession, d: int) -> None:
    """Refuse a plan whose trials were localized again since it was made.

    Their peaks and baselines would not be the plan's: the plan records
    its localizations' settings hashes (plans made before that are not
    checked), and with the recording-scope censor every path's, whose
    records its thresholds pooled.

    Raises
    ------
    ValueError
        If a trial was localized again since the plan was made.
    """
    pf = session.plan_file(d)
    made = _json_attr(pf, "localization_hashes")
    if not made:
        return
    by_path = {int(k): v for k, v in _json_attr(pf, "censor_localizations").items()}
    by_path[d] = made
    for d2, hashes in sorted(by_path.items()):
        for t, h in hashes.items():
            now = _attr(session.localize_file(d2, int(t)), "settings_hash")
            if now != h:
                whose = "its plan" if d2 == d else f"the plan of path {d + 1}"
                raise ValueError(
                    f"path {d2 + 1}, trial {int(t) + 1} was localized again "
                    f"since {whose} was made: plan again and redo the "
                    "stages after it"
                )


def _plan_hash(
    session: SiloSession,
    params: SiloParams,
    d: int,
    seeds: npt.ArrayLike | None,
    annotations: dict | None,
    frame_origins: npt.ArrayLike | None = None,
) -> str:
    """Return the settings hash of a path's plan.

    The trials' frame origins enter it
    only when they differ among the kept trials (so that plans of sessions
    whose ROIs never changed keep their hash).

    Returns
    -------
    str
        The hash of the stage, its settings, the localizations, the seeds and the annotations.
    """
    locs = _localization_hashes(session, d)
    record = {
        "stage": "plan",
        "settings": params.stage_settings("plan"),
        "localization": locs,
        "seeds": None if seeds is None else np.asarray(seeds).tolist(),
        "annotations": annotations,
    }
    if params.censor_in_plan:
        # the recording's thresholds pool every path's localizations
        record["censor_localizations"] = _censor_localizations(session)
    if frame_origins is not None:
        o = np.asarray(frame_origins, dtype=np.float64)[session.keep[d]]
        o = o[np.isfinite(o).all(axis=1)]
        if o.size and np.ptp(o, axis=0).any():
            record["frame_origins"] = np.asarray(frame_origins).tolist()
    return _hash(record)


def trial_frame_origins(session: SiloSession, d: int) -> np.ndarray:
    """Return the raster start [row, col] of the registered image of every trial of path d.

    NaN for trials without an alignment file or without
    the fields, see
    :func:`~giant_python.extraction.raster.plan.read_frame_origins`.

    Returns
    -------
    np.ndarray
        The raster start [row, col] of each trial's registered image.
    """
    from ..extraction.raster.plan import read_frame_origins

    files = []
    for t in range(session.n_trials):
        f = session.alignment(d, t) if session.keep[d, t] else None
        files.append(f if f is not None and Path(f).is_file() else None)
    return read_frame_origins(files)


def write_user_rois(path: Path, labels: Sequence[str], masks: npt.ArrayLike) -> None:
    """Add the user ROIs in the consensus frame to a plan file.

    They are stored as /user_rois: labels JSON attribute, masks (rois, rows,
    cols) uint8.
    """
    with h5py.File(path, "a") as f:
        if "user_rois" in f:
            del f["user_rois"]
        g = f.create_group("user_rois")
        g.attrs["labels"] = json.dumps(list(labels))
        m = np.asarray(masks, dtype=np.uint8)
        g.create_dataset(
            "masks",
            data=m,
            **({"compression": "gzip", "compression_opts": 4} if m.size else {}),
        )


def read_user_rois(path: Path) -> tuple[list, list]:
    """Return the user ROIs of a plan file: labels and masks.

    Returns
    -------
    labels : list
        The ROIs' labels.
    masks : list of np.ndarray
        The ROIs' boolean masks.
    """
    with h5py.File(path, "r") as f:
        if "user_rois" not in f:
            return [], []
        g = f["user_rois"]
        labels = json.loads(g.attrs["labels"])
        masks = [m.astype(bool) for m in g["masks"][()]]
    return labels, masks


def _warn_frame_offsets(plan: ExtractionPlan, d: int) -> None:
    """Say so when a path's trials start at different raster positions."""
    if plan.frame_offset is None or not plan.frame_offset.any():
        return
    off = plan.frame_offset[plan.keep_trials]
    warnings.warn(
        f"path {d + 1}: the trials' registered images start at "
        "different raster positions (the ROIs changed between "
        "acquisitions); trials are placed by their start, row offsets "
        f"{np.unique(off[:, 0]).tolist()}, column offsets "
        f"{np.unique(off[:, 1]).tolist()} px"
    )


def plan_one(
    session: SiloSession,
    params: SiloParams,
    d: int,
    seeds: np.ndarray | None = None,
    overwrite: bool = False,
    refine_workers: int = 1,
) -> Path | None:
    """Stage plan for path d: plan/path<d>.h5.

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    d : int
        Zero-based path.
    seeds : ndarray of shape (n, 4), optional
        Zero-based [amplitude, row, col, sigma] used instead of the
        plan's own seeding (MATLAB's thetaf, for parity runs).
    overwrite : bool
        Redo a plan made with the same settings.
    refine_workers : int
        Worker processes for the patchwise alignment's per-trial refits (1:
        none; the plan does not depend on it).

    Returns
    -------
    Path or None
        The plan file; None for a path without kept trials.
    """
    from ..extraction.raster.annotations import (
        rois_to_consensus,
        session_annotations,
    )
    from ..extraction.raster.plan import plan_path, write_plan
    from ..parallel import check_workers

    check_workers(refine_workers)
    if not session.keep[d].any():
        warnings.warn(f"path {d + 1}: no trial passed file verification")
        return None
    ann = None
    ann_id = None
    if params.user_rois and session.annotations is not None:
        ann = session_annotations(session.annotations, session.n_paths)[d]
        ann_id = _file_id(session.annotations)
    _check_localizations(session, params, d)
    origins = trial_frame_origins(session, d)
    h = _plan_hash(session, params, d, seeds, ann_id, origins)
    out = session.plan_file(d)
    if not overwrite and _attr(out, "settings_hash") == h:
        return out
    recs = _plan_inputs(session, d, _needs_halves(params))
    trials = [None if r is None else r.trial_images() for r in recs]
    soma, soma_trial = _soma_input(session, ann, d)
    censor, details = None, None
    if params.censor_in_plan:
        censor, details = _recording_censor(session, params, d), {}
    plan = plan_path(
        trials,
        soma_mask=soma,
        params=params.plan_params(),
        seeds=seeds,
        soma_mask_trial=soma_trial,
        frame_origins=origins,
        workers=refine_workers,
        censor=censor,
        details=details,
    )
    _warn_frame_offsets(plan, d)
    rois = (
        rois_to_consensus(ann, session.fn_reg_ds[d], plan.warp, plan.shape)
        if ann is not None
        else []
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.partial")
    try:
        write_plan(tmp, plan)
        write_user_rois(
            tmp,
            [r.label for r in rois],
            np.array([r.mask for r in rois]).reshape((len(rois),) + plan.shape),
        )
        if censor is not None:
            write_censor_table(
                tmp,
                details.get("censor", {}),
                censor["pooled"],
                censor["params"].censor_strength,
            )
        with h5py.File(tmp, "a") as f:
            f.attrs["settings_hash"] = h
            f.attrs["path"] = d + 1
            f.attrs["z_depth"] = _z_depth(session, d)
            f.attrs["baseline_source"] = params.baseline_source
            f.attrs["localization_hashes"] = json.dumps(
                _localization_hashes(session, d), sort_keys=True
            )
            if censor is not None:
                # the thresholds pooled every path's localizations
                f.attrs["censor_localizations"] = json.dumps(
                    _censor_localizations(session), sort_keys=True
                )
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return out


def _soma_input(
    session: SiloSession, ann: PathAnnotations | None, d: int
) -> tuple[np.ndarray | None, int | None]:
    """Return the user's soma ROIs of path ``d`` as one mask, and the trial they were drawn on.

    Returns
    -------
    soma : ndarray of bool or None
        The soma ROIs' union; None without any.
    soma_trial : int or None
        The trial the annotations were drawn on; None without annotations.
    """
    from ..extraction.raster.annotations import annotation_trial

    if ann is None or not ann.rois:
        return None, None
    soma_trial = annotation_trial(ann.fn, session.fn_reg_ds[d])
    somas = [r.mask for r in ann.rois if r.is_soma and r.mask.size]
    if not somas:
        return None, soma_trial
    shape = np.max([m.shape for m in somas], axis=0)
    soma = np.zeros(tuple(shape), bool)
    for m in somas:
        soma[: m.shape[0], : m.shape[1]] |= m
    return soma, soma_trial


def _recording_censor(session: SiloSession, params: SiloParams, d: int) -> dict:
    """Return the recording-scope censor's input for path ``d``'s plan.

    Returns
    -------
    dict
        ``records``: the path's records by trial; ``pooled``: the thresholds pooled over every
        path's records (all trial-paths of the recording); ``params``: the localization
        parameters.
    """
    from ..extraction.raster.censor import censor_cut
    from ..extraction.raster.censor_recording import (
        pooled_thresholds,
        read_records,
    )

    lp = params.localization_params(session.align_hz)

    def path_records(d2: int) -> list:
        """Read the records of path ``d2``'s trials.

        Every kept trial's must exist, be of the recording scope, belong to its localization
        file and hold every maximum from the censor's cut.

        Returns
        -------
        list
            One record per trial (None where not kept).
        """
        files = [
            session.localize_file(d2, t) if session.keep[d2, t] else None
            for t in range(session.n_trials)
        ]
        return read_records(
            [None if f is None else maxima_record_path(f) for f in files],
            scope="recording",
            hashes=[None if f is None else _attr(f, "settings_hash") for f in files],
            cut=censor_cut(lp),
            strength=lp.censor_strength,
        )

    by_path = [path_records(d2) for d2 in range(session.n_paths)]
    every = [r for recs in by_path for r in recs]
    return {
        "records": by_path[d],
        "pooled": pooled_thresholds(every, lp),
        "params": lp,
    }


def write_censor_table(
    path: str | Path, table: dict, pooled: dict, strength: str = "sd"
) -> None:
    """Add the recording-scope censor's decisions to a plan file.

    ``/censor`` holds one row per recorded maximum of the path, and the pooled thresholds; its
    attribute ``strength`` is the unit of ``u``.
    """
    with h5py.File(path, "a") as f:
        if "censor" in f:
            del f["censor"]
        g = f.create_group("censor")
        g.attrs["strength"] = strength
        for k, v in table.items():
            g.create_dataset(k, data=np.asarray(v))
        t = g.create_group("thresholds")
        for k in ("edges", "thr", "thr_e", "m_point", "counts"):
            if pooled.get(k) is not None:
                t.create_dataset(k, data=np.asarray(pooled[k]))
        t.attrs["n_pooled"] = int(pooled.get("n", 0))


def _check_localizations(session: SiloSession, params: SiloParams, d: int) -> None:
    """Refuse to plan path d from localizations that do not fit these settings.

    These are localizations made with another
    baseline or motion-discard rule than these settings', or without the
    half images that a patchwise alignment needs.

    Raises
    ------
    ValueError
        If a localization lacks the half images that the patchwise alignment needs.
    """
    for t in np.flatnonzero(session.keep[d]):
        f = session.localize_file(d, int(t))
        if f.exists():
            _check_same(
                f"the localization {f.name}",
                _recorded(f, "localization_baseline"),
                params.localization_baseline,
                "localization_baseline",
            )
            used, given = _recorded_discards(f), _discard_record(params)
            if used != given:
                raise ValueError(
                    f"the localization {f.name} discarded frames by {used}, these "
                    f"settings by {given}: give every stage the same settings (e.g. "
                    f"--set motion_discards={used['motion_discards']}), or run the "
                    "localize stage again (giant silo redoes it)"
                )
            if _needs_halves(params) and not _has_halves(f):
                raise ValueError(
                    f"the localization {f.name} has no half images, which "
                    "the patchwise alignment needs: run the localize stage "
                    "with these settings (it redoes such files)"
                )


def _z_depth(session: SiloSession, d: int) -> float:
    """Return Z_depths of path d (first kept trial's alignment file).

    Returns
    -------
    float
        The depth; NaN when no trial is kept.
    """
    from ..extraction.raster.summary import read_alignment_record

    kept = np.flatnonzero(session.keep[d])
    if not kept.size:
        return math.nan
    return read_alignment_record(session.alignment(d, int(kept[0]))).z_depth


REFINE_WORKERS = 8
"""Most worker processes that refine a path's trials in the patchwise
alignment (the plan's longest step on a long session)."""


def refine_workers(threads: int, workers: int) -> int:
    """Return the worker processes for a path's per-trial refits.

    These are given the threads
    its plan has and the run's workers (SiloExecution.workers):
    up to :data:`REFINE_WORKERS`; none (1) when the run has one worker,
    which keeps the whole plan in one process.

    Returns
    -------
    int
        The number of worker processes.
    """
    if workers <= 1:
        return 1
    return max(1, min(REFINE_WORKERS, int(threads)))


def _plan_job(job: dict) -> dict:
    """Run :func:`plan_one` as a pool task.

    Returns
    -------
    dict
        path, file and seconds of the task.
    """
    session = job["session"]
    t0 = time.perf_counter()
    out = plan_one(
        session,
        SiloParams(**job["params"]),
        job["d"],
        job["seeds"],
        job["overwrite"],
        job.get("refine_workers", 1),
    )
    return {"path": job["d"], "file": out, "seconds": time.perf_counter() - t0}


def plan(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution | None = None,
    paths: Iterable[int] | None = None,
    seeds: list | None = None,
    workers_from_here: bool = False,
) -> list:
    """Stage plan for several paths (in parallel processes).

    With execution.workers 1 the paths are planned here, one after
    another, without child processes. With more, the paths are planned in
    a pool of up to execution.workers processes (a process plans more
    than one path when there are fewer), and each path's patchwise
    alignment refits its trials in up to :data:`REFINE_WORKERS` more
    (:func:`refine_workers`). A single path is planned here, and then
    starts no process either unless workers_from_here is set.

    Parameters
    ----------
    paths : iterable of int, optional
        Zero-based paths (default: all).
    seeds : list of (ndarray or None), optional
        Per path, seeds to use instead of seeding (read_seeds).
    workers_from_here : bool
        Whether a single path, which is planned in this process, may
        start the refit workers from it. False by default, so that a call
        that plans one path starts no process, as before there were refit
        workers; giant silo-plan sets it. A script that sets it must
        call this under if __name__ == "__main__": (the workers are
        spawned and import the script), as one that plans several paths
        with several workers must.

    Returns
    -------
    list of dict
        path, file and seconds of each path.
    """
    ex = execution or SiloExecution()
    paths = list(range(session.n_paths)) if paths is None else list(paths)
    jobs = [
        {
            "session": session,
            "params": asdict(params),
            "d": d,
            "seeds": None if seeds is None else seeds[d],
            "overwrite": ex.overwrite,
        }
        for d in paths
    ]
    threads = max(1, (os.cpu_count() or 1) // max(1, len(jobs)))
    refits = refine_workers(threads, ex.workers)
    if len(jobs) == 1 and not workers_from_here:
        refits = 1  # planned here: no process unless asked for
    for job in jobs:
        job["refine_workers"] = refits
    # idle BLAS threads sleep: the plan's many small calls left 64 threads
    # per path spinning (the thread count is kept: it can change the seeds'
    # last bits)
    return run_jobs(_plan_job, jobs, min(ex.workers, len(jobs)), threads, blas_idle=True)


# ---------------------------------------------------------------- prepare


def load_trial_for(
    session: SiloSession,
    params: SiloParams,
    plan: ExtractionPlan,
    d: int,
    t: int,
    rois: Sequence[np.ndarray],
    device: str = "cpu",
) -> TrialData:
    """Load trial t of path d at the plan's selected pixels.

    Returns
    -------
    TrialData
    """
    from ..extraction.raster.plan import loader_warp
    from ..extraction.raster.trial_data import load_trial

    return load_trial(
        session.raw(d, t),
        session.first_line[d, t],
        session.last_line[d, t],
        session.alignment(d, t),
        plan.sel,
        loader_warp(plan.warp, t),
        plan.trial_discard[t],
        plan.mean_aligned[t],
        roi_masks=rois,
        params=params.load_params(),
        device=device,
    )


def _plan_has_user_rois(path: Path) -> bool:
    """Return whether a plan file stores at least one user-ROI mask without loading masks.

    Parameters
    ----------
    path : Path
        Plan HDF5 file.

    Returns
    -------
    bool
        True if ``/user_rois/masks`` exists with a non-zero leading dimension.
    """
    if not path.exists():
        return False
    with h5py.File(path, "r") as f:
        if "user_rois" not in f or "masks" not in f["user_rois"]:
            return False
        shape = f["user_rois/masks"].shape
        return len(shape) > 0 and int(shape[0]) > 0


def _prepare_hash(
    session: SiloSession,
    params: SiloParams,
    plan_hash: str,
    d: int,
    t: int,
    baseline: Path | None = None,
) -> str:
    """Return the settings hash of a container.

    It covers the prepare settings, the plan, the
    raw recording's files, the trial's lines and its alignment file, and
    the network baseline file mapped into it (when the solver uses one).

    Returns
    -------
    str
        The hash.
    """
    from ..extraction.raster.baseline_map import MIN_WEIGHT
    from ..extraction.raster.trial_data import regstats_sidecar

    adata = session.alignment(d, t)
    prep_settings = dict(params.stage_settings("prepare"))
    if "unmixing_matrix" in prep_settings and not _plan_has_user_rois(session.plan_file(d)):
        prep_settings.pop("unmixing_matrix", None)
    record = {
        "stage": "prepare",
        "settings": prep_settings,
        "plan": plan_hash,
        "unit": [d, t],
        "raw": recording_ids(session.raw(d, t)),
        "lines": [
            float(session.first_line[d, t]),
            float(session.last_line[d, t]),
        ],
        "alignment": _file_id(adata),
    }
    if params.photon_scale == "auto":
        rs = regstats_sidecar(adata, channel=params.activity_channel - 1)
        record["regstats"] = None if rs is None else _file_id(rs)
    if baseline is not None:
        record["baseline"] = {
            "file": _file_id(baseline),
            "min_weight": MIN_WEIGHT,
        }
    return _hash(record)


def _extraction_baseline(
    session: SiloSession,
    params: SiloParams,
    d: int,
    t: int,
    baseline_dir: str | Path | None,
) -> Path | None:
    """Return the baseline file the solver's mode needs for (d, t), or None.

    It must be the file the trial was localized with, when it was localized
    with the network's baseline (one baseline per run, whichever folders
    the stages were given).

    Returns
    -------
    Path or None
        The baseline file; None when the solver fits the baseline.

    Raises
    ------
    ValueError
        If the trial was localized with another baseline file.
    """
    if params.baseline_mode == "fit":
        return None
    base = _network_baseline(session, params, d, t, baseline_dir)
    loc = localization_baseline(session, d, t)
    if loc is not None and loc["file"] != _file_id(base):
        raise ValueError(
            f"path {d + 1}, trial {t + 1} was localized with another "
            f"baseline file than {base} ({loc['file']}): give the stages "
            "the same baselines (--baseline-dir)"
        )
    return base


def baseline_provenance(base: Path) -> dict:
    """Return a baseline file's identity and its network.

    The network is the checkpoint's path
    and step that slap2-f0 records (with the bleed-through slope it took out
    of the activity channel, unmix_alpha), and its identity at prediction time
    from the file's record (when it was predicted here).

    Returns
    -------
    dict
        file, network and, when the file has a record, checkpoint.
    """
    from .silo_baseline import record_path

    network = {}
    for name in ("checkpoint", "step", "unmix_alpha"):
        v = _attr(base, name)
        if isinstance(v, bytes):
            v = v.decode()
        if v is not None:
            network[name] = v.item() if hasattr(v, "item") else v
    out = {"file": _file_id(base), "network": network}
    rec = record_path(base)
    if rec.exists():
        out["checkpoint"] = json.loads(rec.read_text()).get("checkpoint")
    return out


def localization_baseline(session: SiloSession, d: int, t: int) -> dict | None:
    """Return the network baseline trial-path (d, t) was localized with, or None.

    See :func:`baseline_provenance`.

    Returns
    -------
    dict or None
        The baseline's provenance; None when the localization recorded none.
    """
    v = _attr(session.localize_file(d, t), "network_baseline")
    if isinstance(v, bytes):
        v = v.decode()
    return json.loads(v) if v else None


def load_trial_baseline(
    session: SiloSession, params: SiloParams, trial: TrialData, base: Path, d: int, t: int
) -> TrialBaseline:
    """Load the network's baseline at a loaded trial's selected pixels.

    :func:`~giant_python.extraction.raster.baseline_map.read_trial_baseline`,
    with the checkpoint's identity and the prediction's settings added from
    the file's record (when it was predicted here). When the solver's
    penalty uses the network's noise law (``params.uses_noise_law``), the
    trial's slope of the law
    (:func:`~giant_python.extraction.raster.baseline_map.trial_noise_slope`,
    ``TrialBaseline.noise_slope``) is computed too.

    Returns
    -------
    TrialBaseline
        The trial's baseline.
    """
    from ..extraction.raster.baseline_map import (
        apply_trial_sd_finv,
        read_trial_baseline,
        trial_noise_slope,
    )
    from .silo_baseline import check_baseline_record

    adata = session.alignment(d, t)
    with h5py.File(adata, "r") as f:
        # the registered frames' lines (DSframes, as read_alignment)
        ds_lines = np.asarray(f["DSframes"], np.float64).ravel()
    tb = read_trial_baseline(
        base,
        trial.trial_rc,
        ds_lines,
        trial.photon_scale,
        spatial_interp=params.warp_interp,
    )
    if params.needs_noise_law and params.baseline_mode != "fit":
        # from the unscaled finv (solver_sd is not allowed with it)
        trial_noise_slope(
            trial,
            base,
            adata,
            tb,
            spatial_interp=params.warp_interp,
            motion_thresh=params.motion_thresh,
            discard_initial_s=params.discard_initial_s,
            focus=params.focus_rule(),
        )
    if params.solver_sd and params.baseline_mode != "fit":
        apply_trial_sd_finv(
            trial,
            base,
            adata,
            tb,
            spatial_interp=params.warp_interp,
            motion_thresh=params.motion_thresh,
            discard_initial_s=params.discard_initial_s,
            focus=params.focus_rule(),
        )
    rec = check_baseline_record(base, None, adata, params)
    if rec is not None:
        # identified when it was predicted; a file without a record names
        # its checkpoint only by path and step (tb.identity["network"])
        tb.identity["checkpoint"] = rec["checkpoint"]
        tb.identity["prediction"] = rec["settings"]
    return tb


def _attach_trial_extras(subs: list, groups: list, trial: TrialData) -> list:
    """Attach physical trial metadata and ``finv_ch2`` to subproblems.

    Returns
    -------
    list
        The same ``subs``, with the metadata attached.
    """
    from ..extraction.raster.container import _build_finv_ch2, _infer_fill_finv

    ch2 = getattr(trial, "ch2_filled", None)
    fv = getattr(trial, "_fill_finv", None)
    if fv is None and ch2 is not None:
        fv = _infer_fill_finv(trial.finv)
    psk = getattr(trial, "pulse_skew", None)
    dt_l = getattr(trial, "dt_lines", None)
    lpc = getattr(trial, "lines_per_cycle", None)
    for sub, g in zip(subs, groups):
        if psk is not None:
            sub.pulse_skew = float(psk)
        if dt_l is not None:
            sub.dt_lines = float(dt_l)
        if lpc is not None:
            sub.lines_per_cycle = int(lpc)
        if ch2 is not None:
            sub.finv_ch2 = _build_finv_ch2(trial.finv[g.pixels], ch2[g.pixels], fv)
    return subs


def trial_subproblems(
    plan: ExtractionPlan,
    trial: TrialData,
    solver_params: SolverParams,
    baseline: TrialBaseline | None = None,
) -> list:
    """Return the plan's subproblems on a loaded trial.

    With a solver mode that uses an external baseline, each gets the
    network's (``baseline``, a
    :class:`~giant_python.extraction.raster.baseline_map.TrialBaseline`)
    and the slope and intercept of its noise law
    (``TrialBaseline.noise_slope``, ``TrialBaseline.noise_intercept``): the
    same as a container of the trial gives
    (:meth:`~giant_python.extraction.raster.container.Container.subproblem`).

    Returns
    -------
    list of Subproblem
        One subproblem per source group of the plan.

    Raises
    ------
    ValueError
        If the solver's baseline mode needs the network's baseline and baseline is None.
    """
    from ..extraction.raster.baseline_map import subproblem_baseline

    if solver_params.baseline_mode == "fit":
        subs = [g.subproblem(trial.y, trial.finv) for g in plan.groups]
        return _attach_trial_extras(subs, plan.groups, trial)
    if baseline is None:
        raise ValueError(
            f"the solver's baseline mode {solver_params.baseline_mode!r} "
            "needs the network's baseline"
        )
    values = np.asarray(baseline.values, dtype=np.float32)
    subs = [
        g.subproblem(
            trial.y,
            trial.finv,
            subproblem_baseline(
                values[g.pixels],
                baseline.lines,
                trial.frame_lines,
                trial.y[0, g.pixels],
                solver_params,
            ),
        )
        for g in plan.groups
    ]
    slope = getattr(baseline, "noise_slope", None)
    intercept = getattr(baseline, "noise_intercept", None)
    for sub in subs:
        sub.noise_slope = slope
        sub.noise_intercept = intercept
    return _attach_trial_extras(subs, plan.groups, trial)


def _path_plan(session: SiloSession, params: SiloParams, plans: dict, d: int) -> tuple:
    """Return path d's plan, user-ROI masks and settings hash.

    They are read and
    checked against the settings once (kept in plans). The plan's
    per-trial image stacks stay in the file (read_plan(...,
    trial_images=False)): a trial's aligned mean image is read when the
    trial is loaded.

    Returns
    -------
    tuple
        The plan, the user-ROI masks and the plan file's settings hash.
    """
    from ..extraction.raster.plan import read_plan

    if d not in plans:
        f = session.plan_file(d)
        check_plan_localizations(session, d)
        _check_same(
            f"the plan {f.name}",
            _recorded(f, "baseline_source"),
            params.baseline_source,
            "baseline_source",
        )
        plans[d] = (
            read_plan(f, trial_images=False),
            read_user_rois(f)[1],
            _attr(f, "settings_hash"),
        )
        check_plan_support(f"the plan {f.name}", plans[d][0], params)
        check_plan_alignment(f"the plan {f.name}", plans[d][0], params)
    return plans[d]


def _prepare_unit(
    session: SiloSession,
    params: SiloParams,
    ex: SiloExecution,
    plans: dict,
    d: int,
    t: int,
    baseline_dir: str | Path | None = None,
) -> dict | None:
    """Prepare trial-path (d, t): its container, or its skip marker.

    Returns
    -------
    dict or None
        unit, file and seconds of a container written; None
        for a unit that is up to date or without data (marked skipped).

    Raises
    ------
    ValueError
        If loading the trial fails for a reason other than a lack of data.
    """
    from ..extraction.raster.container import write_container

    p, rois, ph = _path_plan(session, params, plans, d)
    base = _extraction_baseline(session, params, d, t, baseline_dir)
    h = _prepare_hash(session, params, ph, d, t, base)
    out = session.container_file(d, t)
    skip = session.skip_file(d, t)
    if not ex.overwrite and (_attr(out, "settings_hash") == h or skip_hash(skip) == h):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        trial = load_trial_for(session, params, p, d, t, rois, ex.loader_device)
    except ValueError as exc:
        if NO_DATA not in str(exc):
            raise
        _mark_skipped(session, d, t, str(exc), h, ph)
        return None
    if skip.exists():
        skip.unlink()
    tb = None if base is None else load_trial_baseline(session, params, trial, base, d, t)
    write_container(
        out,
        trial,
        np.column_stack([p.source_rows, p.source_cols]),
        [g.pixels for g in p.groups],
        [g.sources for g in p.groups],
        p.shape,
        params=_container_params(params, ph, d, t, tb, has_rois=bool(rois)),
        source={
            "raw": session.raw(d, t).name,
            "path": d + 1,
            "trial": t + 1,
        },
        baseline=tb,
        sources_rc_sub=getattr(p, "sources_rc_sub", None),
    )
    # the hash of the settings (not of the params JSON, see settings_hash)
    with h5py.File(out, "a") as f:
        f.attrs["settings_hash"] = h
    return {"unit": (d, t), "file": out, "seconds": time.perf_counter() - t0}


_WORKER_PLANS: dict = {}
"""Plans a prepare worker process has read (:func:`_prepare_job`), by plan
file and its identity: a worker reads each path's plan once."""


def _prepare_job(job: dict) -> dict | None:
    """Prepare one trial-path in a pool worker.

    This is :func:`prepare` with
    prepare_workers: :func:`_prepare_unit` with the worker's plans.

    Returns
    -------
    dict or None
        The result of :func:`_prepare_unit`.
    """
    session, d, t = job["session"], *job["unit"]
    f = session.plan_file(d)
    key = json.dumps([str(f), _file_id(f)], sort_keys=True)
    plans = _WORKER_PLANS.setdefault(key, {})
    return _prepare_unit(
        session,
        job["params"],
        job["execution"],
        plans,
        d,
        t,
        job["baseline_dir"],
    )


def prepare_threads(workers: int) -> int:
    """Return the threads of each of workers prepare processes.

    The cores are shared
    out, at most 4 (a loading trial uses few threads well) and at least
    1.

    Returns
    -------
    int
        The number of threads.
    """
    return max(1, min(4, (os.cpu_count() or 1) // max(1, workers)))


def _prepare_pending(
    session: SiloSession,
    params: SiloParams,
    ex: SiloExecution,
    units: Iterable[tuple[int, int]],
    baseline_dir: str | Path | None,
) -> list:
    """Return the selected valid units whose container or skip marker is not up to date.

    This is after checking each path's plan against its localizations.

    Returns
    -------
    list of tuple of int
        The (path, trial) pairs still to prepare.
    """
    todo, hashes = [], {}
    for d, t in units:
        if d not in hashes:
            check_plan_localizations(session, d)
            hashes[d] = _attr(session.plan_file(d), "settings_hash")
        base = _extraction_baseline(session, params, d, t, baseline_dir)
        h = _prepare_hash(session, params, hashes[d], d, t, base)
        if ex.overwrite or not (
            _attr(session.container_file(d, t), "settings_hash") == h
            or skip_hash(session.skip_file(d, t)) == h
        ):
            todo.append((d, t))
    return todo


def prepare(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution | None = None,
    units: Iterable[tuple[int, int]] | None = None,
    baseline_dir: str | Path | None = None,
) -> list:
    """Stage prepare: a container per extracted trial-path.

    The valid trials of each planned path are loaded at the plan's
    selected pixels (200 Hz, from the raw files) and written with the
    plan's subproblems, and, when the solver's baseline_mode uses it,
    the network's baseline at those pixels. A trial in which no selected
    pixel has data gets a ``*.skip.json`` marker instead.

    With execution.prepare_workers above 1 the trials are prepared in
    that many processes at once (each reads the path's plan and the
    recording's layout once, then loads one trial at a time with
    :func:`prepare_threads` threads); the containers are the same.

    Parameters
    ----------
    units : iterable of (int, int), optional
        Zero-based (path, trial) pairs (default: all valid trials).
    baseline_dir : str or Path, optional
        Folder of the network baseline files (default: the session's
        baselines folder).

    Returns
    -------
    list of dict
        Per unit: unit, file and seconds.
    """
    ex = execution or SiloExecution()
    units = _valid_units(session, units)
    if ex.prepare_workers > 1:
        todo = _prepare_pending(session, params, ex, units, baseline_dir)
        if len(todo) > 1:
            # The workers validate their own plans. Check paths that will
            # not reach a worker with the same validation as serial prepare.
            skipped_paths = {d for d, _ in units} - {d for d, _ in todo}
            for d in sorted(skipped_paths):
                _path_plan(session, params, {}, d)
            return _prepare_parallel(session, params, ex, todo, baseline_dir)
    done = []
    plans: dict = {}
    for d, t in units:
        made = _prepare_unit(session, params, ex, plans, d, t, baseline_dir)
        if made is not None:
            done.append(made)
    return done


def _prepare_parallel(
    session: SiloSession,
    params: SiloParams,
    ex: SiloExecution,
    todo: list,
    baseline_dir: str | Path | None,
) -> list:
    """Run :func:`prepare` of the trial-paths todo in ex.prepare_workers processes.

    The first failure is raised once the pool has stopped.

    Returns
    -------
    list of dict
        The containers written, as :func:`prepare` returns them.

    Raises
    ------
    pool_failure
        The :class:`RuntimeError` it returns, when a worker process died.
    """
    workers = min(ex.prepare_workers, len(todo))
    pool = None
    try:
        pool = make_pool(workers, prepare_threads(workers))
        futures = [
            pool.submit(
                _prepare_job,
                {
                    "session": session,
                    "params": params,
                    "execution": ex,
                    "unit": (d, t),
                    "baseline_dir": baseline_dir,
                },
            )
            for d, t in todo
        ]
        made = [f.result() for f in futures]
    except BrokenProcessPool as exc:
        units = "; ".join(f"path {d + 1}, trial {t + 1}" for d, t in todo)
        raise pool_failure(f"preparing trial-paths: {units}") from exc
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return [m for m in made if m is not None]


def _mark_skipped(
    session: SiloSession, d: int, t: int, reason: str, prepare_hash: str, plan_hash: str
) -> None:
    """Mark a trial-path as without data.

    Remove its earlier container and
    results files, so that no stage uses them.
    """
    write_skip(session.skip_file(d, t), reason, prepare_hash, plan_hash)
    stale = [session.container_file(d, t)]
    stem = f"path{d + 1}_trial{t + 1:04d}"
    if session.results_dir.exists():
        stale += [
            p
            for p in session.results_dir.glob(f"{stem}*.h5")
            if p.stem == stem or p.stem.startswith(stem + "_s")
        ]
    for p in stale:
        if p.exists():
            p.unlink()


def _container_params(
    params: SiloParams,
    plan_hash: str,
    d: int,
    t: int,
    baseline: TrialBaseline | None = None,
    has_rois: bool = True,
) -> dict:
    """Return what a container records of its settings.

    With the network: the
    baseline source, and the identity of the baseline mapped into it.

    Returns
    -------
    dict
        The settings record.
    """
    prep = dict(params.stage_settings("prepare"))
    if not has_rois:
        prep.pop("unmixing_matrix", None)
    out = {
        "prepare": prep,
        "plan": plan_hash,
        "path": d + 1,
        "trial": t + 1,
    }
    if params.baseline_source != "median":
        out["baseline_source"] = params.baseline_source
    if params.valid_kernel != 3:
        # the plan's zones were made for it; the solve stage checks it
        out["valid_kernel"] = params.valid_kernel
    if baseline is not None:
        out["baseline"] = baseline.identity
    return out


def _valid_units(session: SiloSession, units: Iterable[tuple[int, int]] | None = None) -> list:
    """Return the planned paths' valid trials (d, t) (of units or all).

    Returns
    -------
    list of tuple of int
        The (path, trial) pairs.
    """
    wanted = None if units is None else {(int(d), int(t)) for d, t in units}
    out = []
    for d in range(session.n_paths):
        f = session.plan_file(d)
        if not f.exists():
            continue
        with h5py.File(f, "r") as h:
            valid = h["alignment/valid_trials"][()].astype(int)
        for t in valid:
            if wanted is None or (d, int(t)) in wanted:
                out.append((d, int(t)))
    return out


# ---------------------------------------------------------------- streaming


@dataclass
class _Pending:
    """A loaded trial whose subproblems are being solved."""

    d: int
    t: int
    record: object
    placements: list
    futures: list
    results: list
    attrs: dict
    out: Path
    submitted: float = 0.0
    done: _Done | None = None


class _Done:
    """Completion times of a trial's subproblems, from done callbacks."""

    def __init__(self, n: int = 1) -> None:
        """Expect n completions (set by :func:`_submit`)."""
        self.n, self.times = n, []
        self.cond = threading.Condition()

    def add(self, _future: cf.Future | None = None) -> None:
        """Record one completion now (a done callback)."""
        with self.cond:
            self.times.append(time.perf_counter())
            self.cond.notify_all()

    def last(self, timeout: float = 60.0) -> float | None:
        """Return the last completion time once all n are in, or None.

        A future's result can be read before its callbacks have run.

        Returns
        -------
        float or None
            The last completion time; None when none was recorded in time.
        """
        with self.cond:
            self.cond.wait_for(lambda: len(self.times) >= self.n, timeout)
            return max(self.times) if self.times else None


def _finish(p: _Pending) -> float:
    """Wait for a trial's subproblems and write its results file.

    Returns
    -------
    float
        Seconds the wait and the write took.
    """
    from ..extraction.raster.results import write_results

    t0 = time.perf_counter()
    results = p.results or [f.result() for f in p.futures]
    solved = {k: (pix, src, r) for k, ((pix, src), r) in enumerate(zip(p.placements, results))}
    write_results(p.out, p.record, solved, p.attrs)
    return time.perf_counter() - t0


@dataclass
class _ContainerView:
    """Describe what :func:`~.silo_solve.results_attrs` reads of a container.

    This is from a loaded trial.
    """

    trial: object
    plan: object
    d: int
    t: int
    plan_hash: str = ""
    baseline: Optional[dict] = None
    noise_slope: Optional[float] = None

    @property
    def pixel_rc(self) -> np.ndarray:
        """The selected pixels."""
        return self.trial.pixel_rc

    @property
    def sources_rc(self) -> np.ndarray:
        """The path's sources."""
        return np.column_stack([self.plan.source_rows, self.plan.source_cols])

    @property
    def photon_scale(self) -> float:
        """Counts per unit of the data."""
        return self.trial.photon_scale

    @property
    def source(self) -> dict:
        """Path and trial, one-based."""
        return {"path": self.d + 1, "trial": self.t + 1}

    @property
    def params(self) -> dict:
        """What the container would record: its plan's hash and the baseline's identity."""
        out = {"plan": self.plan_hash}
        if self.baseline is not None:
            out["baseline"] = self.baseline
        return out


def _submit(
    subs: Sequence[Subproblem],
    sp: SolverParams,
    options: SolverOptions,
    pool: cf.ProcessPoolExecutor | None,
    done: _Done | None = None,
) -> tuple[list, list]:
    """Solve a trial's subproblems: futures from the pool (largest first), or results solved here.

    done gets each future's completion time (its done callback is
    attached as soon as the future exists, so a subproblem solved while the
    rest are still submitted keeps its own time), or the time the solve
    here returned.

    Returns
    -------
    futures : list
        The futures of the subproblems, in their order; empty when they were solved here.
    results : list
        The results solved here; empty when the subproblems went to the pool.
    """
    from ..extraction.raster.solver import solve_subproblems
    from .silo_solve import _solve_one, effective_batch

    done = done if done is not None else _Done()
    if not subs:
        done.add()
        return [], []
    if pool is None or effective_batch(options) is not None:
        results = solve_subproblems(subs, sp, options)
        done.add()
        return [], results
    order = np.argsort(
        [-s.n_pixels * s.n_frames * (s.n_sources + 1) for s in subs],
        kind="stable",
    )
    done.n = len(subs)
    by_index = {}
    for i in order:
        f = pool.submit(_solve_one, subs[i], sp, options)
        f.add_done_callback(done.add)
        by_index[int(i)] = f
    return [by_index[i] for i in range(len(subs))], []


def _save_container(
    folder: str | Path,
    session: SiloSession,
    params: SiloParams,
    plan: ExtractionPlan,
    ph: str,
    chash: str,
    trial: TrialData,
    d: int,
    t: int,
    baseline: TrialBaseline | None = None,
) -> None:
    """Write a loaded trial's container (--save-subproblems)."""
    from ..extraction.raster.container import write_container

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / session.container_file(d, t).name
    write_container(
        path,
        trial,
        np.column_stack([plan.source_rows, plan.source_cols]),
        [g.pixels for g in plan.groups],
        [g.sources for g in plan.groups],
        plan.shape,
        params=_container_params(params, ph, d, t, baseline, has_rois=trial.roi_f.shape[0] > 0),
        source={"raw": session.raw(d, t).name, "path": d + 1, "trial": t + 1},
        baseline=baseline,
        sources_rc_sub=getattr(plan, "sources_rc_sub", None),
    )
    with h5py.File(path, "a") as f:
        f.attrs["settings_hash"] = chash


def _held_bytes(subs: Iterable[Subproblem], record: TrialRecord) -> int:
    """Return the bytes of the arrays a loaded trial keeps until its results are written.

    These are its subproblems' data, variance multipliers and baselines,
    and its traces.

    Returns
    -------
    int
        The number of bytes.
    """
    total = 0
    for s in subs:
        for a in (s.y, s.finv, s.baseline):
            if a is not None:
                total += int(np.asarray(a).nbytes)
    for a in (record.global_f, record.roi_f, record.roi_fsvd):
        total += int(np.asarray(a).nbytes)
    rext = getattr(record, "roi_extracted", None)
    if rext is not None:
        from ..extraction.raster.roi_extract import _ROI_EXTRACT_FIELDS

        for fname in _ROI_EXTRACT_FIELDS:
            arr = getattr(rext, fname, None)
            if arr is not None:
                total += int(np.asarray(arr).nbytes)
    return total


@dataclass
class _Unit:
    """Describe a trial-path the streaming driver extracts.

    It holds where its results go and the hashes they get.
    """

    d: int
    t: int
    base: Path | None
    chash: str
    rhash: str
    out: Path
    skip: Path
    lines: float = 1.0


def _loaded(
    units: Iterable[_Unit], load: Callable[[_Unit], dict], execution: SiloExecution
) -> Iterator[tuple[_Unit, dict]]:
    """Yield (unit, load(unit)) in the units' order.

    units is an iterable, taken from only when a unit is about to be
    loaded (a generator can check each unit then). With
    execution.load_workers 1 each unit is taken and loaded when the
    caller asks for it (after it has handed on the previous one). With
    more, later units are loaded ahead in threads of this process, at most
    load_workers at a time and, with load_memory_gb, only while the
    data of the trials loaded and not yet handed on is estimated below it
    (from the bytes per line of the loads that reported their bytes,
    nbytes, so far; until one has, one load at a time). The loads are
    the same either way: one process, the same threads per operation. An
    error raised while taking a unit (its check) reaches the caller after
    the units before it, as with one worker.

    Yields
    ------
    tuple of (_Unit, dict)
        A unit and what its load returned.
    """
    if execution.load_workers <= 1:
        for u in units:
            yield u, load(u)
        return
    limit = execution.load_memory_gb
    yield from _loaded_ahead(
        iter(units),
        load,
        execution.load_workers,
        None if limit is None else limit * 1e9,
    )


def _fits(queued: list[_Unit], unit: _Unit, per_line: list[float], limit: float | None) -> bool:
    """Return whether unit may load while the queued units wait.

    Always
    when none waits or without a limit (bytes); otherwise only once a load
    has given a bytes-per-line estimate and the estimate fits.

    Returns
    -------
    bool
        True when the unit may load now.
    """
    if not queued or limit is None:
        return True
    if not per_line:
        return False
    lines = sum(u.lines for u in queued) + unit.lines
    return max(per_line) * lines <= limit


def _take(source: Iterator[_Unit]) -> tuple[_Unit | None, Exception | None]:
    """Return (unit, None) for the source's next unit.

    (None, None) at its
    end, or (None, error) if taking it raised (its check failed).

    Returns
    -------
    tuple of (_Unit or None, Exception or None)
        The next unit and the error raised in taking it, as described above.
    """
    try:
        return next(source, None), None
    except Exception as exc:  # handed on after the earlier units
        return None, exc


def _loaded_ahead(
    source: Iterator[_Unit],
    load: Callable[[_Unit], dict],
    workers: int,
    limit: float | None,
) -> Iterator[tuple[_Unit, dict]]:
    """Yield :func:`_loaded` with workers loader threads and a memory limit.

    The limit is in bytes (or None).

    Yields
    ------
    tuple of (_Unit, dict)
        A unit and what its load returned.

    Raises
    ------
    Exception
        The error raised in taking a unit, once the loads before it are handed on.
    """  # noqa: DOC502
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    per_line = []  # bytes per line of the loads that reported their bytes
    queue: deque = deque()
    taken = None  # the next unit, taken from the source, not yet submitted
    error = None  # a unit's failed check, raised after the loads before it
    pool = ThreadPoolExecutor(workers, thread_name_prefix="giant-load")
    try:
        while True:
            while len(queue) < workers:
                if taken is None and error is None:
                    taken, error = _take(source)
                if taken is None or not _fits([v for v, _ in queue], taken, per_line, limit):
                    break
                queue.append((taken, pool.submit(load, taken)))
                taken = None
            if not queue:
                if error is not None:
                    raise error
                return
            u, fut = queue.popleft()
            item = fut.result()
            if "nbytes" in item:
                per_line.append(item["nbytes"] / u.lines)
            yield u, item
    finally:
        for _, fut in queue:
            fut.cancel()
        pool.shutdown(wait=True)


def stream(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution,
    paths: Iterable[int] | None = None,
    pool: cf.ProcessPoolExecutor | None = None,
    save_subproblems: Path | None = None,
    clock0: float | None = None,
    baseline_dir: str | Path | None = None,
) -> list:
    """Load the paths' valid trials one ahead of the solver.

    As MATLAB's processAllTrials_Async: while one trial's subproblems
    are solved in pool, the next trial is loaded here (also across
    paths: a path's first trial is loaded while the previous path's last
    trial is solved). Each trial's results go to the results file that the
    staged run writes (results/path<d>_trial<tttt>.h5, with the same
    settings hash), so that :func:`~.silo_collect.collect` makes the
    summaries either way. Containers are written only to
    save_subproblems, if given.

    Parameters
    ----------
    paths : iterable of int, optional
        Zero-based paths, in the order to extract them; may be a generator
        that yields each path once it is planned (default: every planned
        path).
    clock0 : float, optional
        time.perf_counter() that submitted and solved count
        from (default: when this starts).
    baseline_dir : str or Path, optional
        Folder of the network baseline files, when the solver's mode uses
        them (default: the session's baselines folder).

    Returns
    -------
    list of dict
        Per trial: unit, load and wait seconds (the wait is
        for the previous trial's solve), load_phases (the loader's
        wall seconds per phase: setup, frames, roi_svd,
        finish, and layout, the part of setup spent reading the
        recording's layout), submitted and solved
        (seconds since clock0 when its subproblems went to the solver
        and when the last was solved; a trial solved in this process, with
        one solver process or batches, is solved when that returns), or
        skipped.
    """
    clock0 = time.perf_counter() if clock0 is None else clock0
    solve_times = {}
    from ..extraction.raster.plan import read_plan
    from ..extraction.raster.results import TrialRecord
    from .silo_solve import results_attrs, solve_hash, with_f0_frames

    sp = params.solver_params()
    options = execution.solver_options()
    report = []
    pending: _Pending | None = None
    if paths is None:
        paths = range(session.n_paths)
    try:
        for d in paths:
            pf = session.plan_file(d)
            if not pf.exists():
                continue
            plan = read_plan(pf)
            rois = read_user_rois(pf)[1]
            ph = _attr(pf, "settings_hash")
            check_plan_localizations(session, d)
            _check_same(
                f"the plan {pf.name}",
                _recorded(pf, "baseline_source"),
                params.baseline_source,
                "baseline_source",
            )
            check_plan_support(f"the plan {pf.name}", plan, params)
            check_plan_alignment(f"the plan {pf.name}", plan, params)
            placements = [(g.pixels, g.sources) for g in plan.groups]
            n_sub = len(plan.groups)

            def units(d: int = d, ph: str = ph, n_sub: int = n_sub) -> Iterator[_Unit]:
                """Yield the path's trial-paths to extract.

                Each is checked (baseline,
                hashes) when the loader takes it, so that a later trial's
                missing file does not stop the earlier ones.

                Yields
                ------
                _Unit
                    A trial-path to extract, with its hashes and file names.
                """
                for t in (int(x) for x in plan.valid_trials):
                    base = _extraction_baseline(session, params, d, t, baseline_dir)
                    chash = _prepare_hash(session, params, ph, d, t, base)
                    rhash = solve_hash(params, options, chash, (0, n_sub))
                    out = session.results_file(d, t)
                    skip = session.skip_file(d, t)
                    if not execution.overwrite and (
                        _attr(out, "settings_hash") == rhash or skip_hash(skip) == chash
                    ):
                        report.append({"unit": (d, t), "skipped": "up to date"})
                        continue
                    lines = session.last_line[d, t] - session.first_line[d, t]
                    yield _Unit(d, t, base, chash, rhash, out, skip, float(lines + 1))

            def load(u: _Unit) -> dict:
                """Load one trial and make its subproblems (a loader task).

                Returns
                -------
                dict
                    skipped (the reason) for a trial without data; otherwise load
                    seconds, load_phases, record, placements, subs,
                    attrs and, when it has subproblems, nbytes.

                Raises
                ------
                ValueError
                    If loading the trial fails for a reason other than a lack of data.
                """
                t0 = time.perf_counter()
                try:
                    trial = load_trial_for(
                        session,
                        params,
                        plan,
                        u.d,
                        u.t,
                        rois,
                        execution.loader_device,
                    )
                except ValueError as exc:
                    if NO_DATA not in str(exc):
                        raise
                    _mark_skipped(session, u.d, u.t, str(exc), u.chash, ph)
                    return {"skipped": str(exc)}
                if u.skip.exists():
                    u.skip.unlink()
                tb = (
                    None
                    if u.base is None
                    else load_trial_baseline(session, params, trial, u.base, u.d, u.t)
                )
                load_s = time.perf_counter() - t0
                phases = {k: round(float(v), 3) for k, v in trial.timings.items()}
                record = TrialRecord.from_trial(trial)
                if save_subproblems is not None:
                    _save_container(
                        save_subproblems,
                        session,
                        params,
                        plan,
                        ph,
                        u.chash,
                        trial,
                        u.d,
                        u.t,
                        tb,
                    )
                extracted = trial.frame_lines.size >= params.min_frames
                subs = (
                    with_f0_frames(
                        trial_subproblems(plan, trial, sp, tb),
                        trial.discard,
                        params,
                    )
                    if extracted
                    else []
                )
                attrs = results_attrs(
                    _ContainerView(
                        trial,
                        plan,
                        u.d,
                        u.t,
                        ph,
                        None if tb is None else tb.identity,
                        None if tb is None else tb.noise_slope,
                    ),
                    session.container_file(u.d, u.t).name,
                    u.chash,
                    (0, n_sub),
                    n_sub,
                    extracted,
                    u.rhash,
                    params,
                    options,
                )
                del trial, tb
                item = {
                    "load": load_s,
                    "load_phases": phases,
                    "record": record,
                    "placements": placements if extracted else [],
                    "subs": subs,
                    "attrs": attrs,
                }
                if subs:
                    # a trial too short to extract holds its traces only: its
                    # bytes per line would underestimate the next trials'
                    item["nbytes"] = _held_bytes(subs, record)
                return item

            for u, item in _loaded(units(), load, execution):
                if "skipped" in item:
                    report.append({"unit": (u.d, u.t), "skipped": item["skipped"]})
                    continue
                subs = item.pop("subs")
                submitted = time.perf_counter() - clock0
                done = _Done()
                futures, results = _submit(subs, sp, options, pool, done)
                del subs
                if pending is not None:
                    wait_s = _finish(pending)
                    solve_times[(pending.d, pending.t)] = _solve_span(pending, clock0)
                else:
                    wait_s = 0.0
                u.out.parent.mkdir(parents=True, exist_ok=True)
                pending = _Pending(
                    u.d,
                    u.t,
                    item["record"],
                    item["placements"],
                    futures,
                    results,
                    item["attrs"],
                    u.out,
                    submitted,
                    done,
                )
                load_s = item["load"]
                report.append({
                    "unit": (u.d, u.t),
                    "load": load_s,
                    "load_phases": item["load_phases"],
                    "wait": wait_s,
                })
                if execution.verbose:
                    print(
                        f"SILo path {u.d + 1} trial {u.t + 1}: loaded in "
                        f"{load_s:.1f} s (waited {wait_s:.1f} s for the "
                        "previous trial)",
                        flush=True,
                    )
    except Exception:
        # write what was solved before the error (a later trial's check
        # or load failed): the trial waiting for its results file
        if pending is not None:
            with contextlib.suppress(Exception):
                _finish(pending)
        raise
    if pending is not None:
        report.append({"unit": (pending.d, pending.t), "wait": _finish(pending)})
        solve_times[(pending.d, pending.t)] = _solve_span(pending, clock0)
    for entry in report:
        if "load" in entry and entry["unit"] in solve_times:
            entry["submitted"], entry["solved"] = solve_times[entry["unit"]]
    return report


def plan_subproblems(path: str | Path) -> int:
    """Return the number of subproblems (source groups) of a plan file.

    The plan is not read.

    Returns
    -------
    int
        The number of subproblems.
    """
    with h5py.File(path, "r") as f:
        return int(f["groups/origin"].shape[0])


def _local_units(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution,
    paths: Iterable[int],
    baseline_dir: str | Path | None,
    report: list,
) -> list:
    """Return the trial-paths the local staged run still has to extract.

    They are (d, t, container hash) in path and trial order; those up to date
    are reported as skipped.

    Returns
    -------
    list of tuple
        (d, t, container hash) of each trial-path to extract.
    """
    from .silo_solve import solve_hash

    options = execution.solver_options()
    units = []
    for d in paths:
        pf = session.plan_file(d)
        if not pf.exists():
            continue
        check_plan_localizations(session, d)
        _check_same(
            f"the plan {pf.name}",
            _recorded(pf, "baseline_source"),
            params.baseline_source,
            "baseline_source",
        )
        ph = _attr(pf, "settings_hash")
        n_sub = plan_subproblems(pf)
        for _, t in _valid_units(session, [(d, t) for t in range(session.n_trials)]):
            base = _extraction_baseline(session, params, d, t, baseline_dir)
            chash = _prepare_hash(session, params, ph, d, t, base)
            rhash = solve_hash(params, options, chash, (0, n_sub))
            if not execution.overwrite and (
                _attr(session.results_file(d, t), "settings_hash") == rhash
                or skip_hash(session.skip_file(d, t)) == chash
            ):
                report.append({"unit": (d, t), "skipped": "up to date"})
                continue
            units.append((d, t, chash))
    return units


def stream_local(
    session: SiloSession,
    params: SiloParams,
    execution: SiloExecution,
    paths: Iterable[int] | None = None,
    save_subproblems: Path | None = None,
    clock0: float | None = None,
    baseline_dir: str | Path | None = None,
) -> list:
    """Prepare and solve the paths' valid trials in processes of this machine.

    This is the staged run's prepare and solve, started and fed here.

    execution.local_workers gives the two pools. The prepare
    processes each load one trial at a time and write its container
    (:func:`prepare`'s work, :func:`prepare_threads` threads each); as a
    container arrives, a solver process reads it, solves its subproblems
    one after another with solver_threads threads and writes the
    trial's results file
    (:func:`~giant_python.pipeline.silo_solve.solve_trials`' work).
    Loading and solving therefore overlap, and neither waits on one
    process that handles every trial, as the streamed run's loader does.
    The results files are the staged run's, with the same settings hashes,
    so :func:`~.silo_collect.collect` makes the same summaries.

    A container is removed once its results are written (or moved to
    save_subproblems, if given). At most prepare + 2 x solver
    processes' worth of trial-paths are between the start of their
    preparation and their results, so the containers waiting on disk and
    the prepare processes' lead over the solver stay bounded.

    Parameters
    ----------
    paths : iterable of int, optional
        Zero-based paths, in the order to extract them (default: every
        planned path). A generator is drained first: the run starts when
        every path is planned.
    save_subproblems : str or Path, optional
        Keep the containers in this folder.
    clock0 : float, optional
        time.perf_counter() that submitted and solved count
        from (default: when this starts).
    baseline_dir : str or Path, optional
        Folder of the network baseline files.

    Returns
    -------
    list of dict
        Per trial: unit; prepare and solve (seconds of its
        prepare and solve tasks, None for a task that found its file up
        to date), submitted and solved (seconds since clock0
        when its container went to the solver and when its results were
        written); or skipped.

    Raises
    ------
    ValueError
        If save_subproblems is one of the stages' folders.
    pool_failure
        The :class:`RuntimeError` it returns, when a worker process died.
    """
    import queue

    from .silo_solve import _solve_container_job, trial_pool

    clock0 = time.perf_counter() if clock0 is None else clock0
    options = execution.solver_options()
    archive = None if save_subproblems is None else Path(save_subproblems).resolve()
    if archive is not None:
        # a container has the name of its trial's results and localization
        # files: moved into one of the stages' folders it would replace
        # them (the containers' own folder is fine: they stay where they
        # are)
        for folder in (
            session.results_dir,
            session.localize_file(0, 0).parent,
            session.plan_file(0).parent,
            session.jobs_dir,
        ):
            if archive == folder.resolve():
                raise ValueError(f"--save-subproblems cannot use the {folder.name} directory")
    report: list = []
    if paths is None:
        paths = range(session.n_paths)
    todo = _local_units(session, params, execution, list(paths), baseline_dir, report)
    if not todo:
        return report
    n_prep, n_solve = (min(n, len(todo)) for n in execution.local_workers)
    window = n_prep + 2 * n_solve
    events: queue.Queue = queue.Queue()
    entries = {}
    waiting = list(reversed(todo))  # popped in path and trial order
    in_flight = 0
    preparing = set()
    prep_pool = solve_pool = None
    try:
        prep_pool = make_pool(n_prep, prepare_threads(n_prep))
        solve_pool = trial_pool(replace(execution, trial_workers=n_solve), n_solve)

        def feed() -> None:
            """Start preparing trials while the window has room."""
            nonlocal in_flight
            while waiting and in_flight < window:
                d, t, chash = waiting.pop()
                job = {
                    "session": session,
                    "params": params,
                    "execution": execution,
                    "unit": (d, t),
                    "baseline_dir": baseline_dir,
                }
                preparing.add((d, t))
                fut = prep_pool.submit(_prepare_job, job)
                fut.add_done_callback(lambda f, u=(d, t, chash): events.put(("prepared", u, f)))
                in_flight += 1

        feed()
        while preparing or entries:
            kind, (d, t, chash), fut = events.get()
            name = f"path {d + 1}, trial {t + 1}"
            if kind == "prepared":
                made = fut.result()
                preparing.remove((d, t))
                if skip_hash(session.skip_file(d, t)) == chash:
                    in_flight -= 1
                    report.append({"unit": (d, t), "skipped": NO_DATA})
                    feed()
                    continue
                entries[(d, t)] = {
                    "unit": (d, t),
                    "prepare": None if made is None else made["seconds"],
                    "submitted": time.perf_counter() - clock0,
                }
                job = {
                    "container": session.container_file(d, t),
                    "results": session.results_file(d, t),
                    "params": params,
                    "options": options,
                    "span": None,
                    "overwrite": execution.overwrite,
                    "then": archive,
                    "remove": archive is None,
                }
                sfut = solve_pool.submit(_solve_container_job, job)
                sfut.add_done_callback(lambda f, u=(d, t, chash): events.put(("solved", u, f)))
                continue
            in_flight -= 1
            done = fut.result()
            entry = entries.pop((d, t))
            entry["solve"] = None if done is None else done["seconds"]
            entry["solved"] = time.perf_counter() - clock0
            report.append(entry)
            if execution.verbose:
                print(
                    f"SILo {name}: prepared in "
                    f"{entry['prepare'] or 0.0:.1f} s, solved in "
                    f"{entry['solve'] or 0.0:.1f} s",
                    flush=True,
                )
            feed()
    except BrokenProcessPool as exc:
        units = "; ".join(
            f"path {d + 1}, trial {t + 1}" for d, t in sorted(preparing | entries.keys())
        )
        affected = f"trial-paths in flight: {units}" if units else "starting a trial pool"
        raise pool_failure(affected) from exc
    finally:
        for pool in (prep_pool, solve_pool):
            if pool is not None:
                pool.shutdown(cancel_futures=True)
    return report


def _solve_span(p: _Pending, clock0: float) -> tuple:
    """Return when a finished trial went to the solver and when its last subproblem was solved.

    Both are in seconds since clock0.

    Returns
    -------
    tuple of float
        The seconds at which the trial was submitted and at which its last subproblem was solved.
    """
    end = p.done.last() if p.done is not None else None
    if end is None:
        end = time.perf_counter()
    return p.submitted, end - clock0


def _plan_ready(pending: dict, d: int, whole: bool) -> bool:
    """Return whether path ``d``'s plan can start, given the localizations still ``pending``.

    Returns
    -------
    bool
        True when its own trials are done, or with ``whole`` (the recording-scope censor,
        whose plan pools every path's records) when all paths' trials are done.
    """
    if whole:
        return not any(pending.values())
    return not pending[d]


def _ready_paths(
    session: SiloSession,
    params: SiloParams,
    ex: SiloExecution,
    seeds: list | None,
    baseline_dir: str | Path | None,
    timer: dict,
    peak_pool: cf.ProcessPoolExecutor | None,
    peak_futures: list,
    pools: list,
) -> Iterator[int]:
    """Localize and plan the paths; yield each path once it is planned.

    With several workers a path's plan starts as soon as its own trials
    are localized (every path's with the recording-scope censor, whose plan
    pools all of them), and its per-trial peak fits go to peak_pool
    (peak_futures) then; paths are yielded in the order their plans
    finish, so the first planned path is extracted while the other is
    still planned. With one worker everything runs here, in order.

    Yields
    ------
    int
        A zero-based path whose plan is written.
    """
    t0 = time.perf_counter()
    jobs = localize_jobs(session, params, None, baseline_dir, False, ex.overwrite)
    timer["localize_units"] = len(jobs)
    cpus = os.cpu_count() or 1
    paths = [d for d in range(session.n_paths) if session.keep[d].any()]
    seeds_of = (lambda d: None) if seeds is None else (lambda d: seeds[d])
    if ex.workers <= 1:
        timer["localize_trials"] = run_jobs(_localize_job, jobs, 1, cpus)
        timer["localize"] = time.perf_counter() - t0
        timer["plan_paths"] = {}
        for d in paths:
            t1 = time.perf_counter()
            plan_one(session, params, d, seeds_of(d), ex.overwrite)
            timer["plan_paths"][d + 1] = time.perf_counter() - t1
            yield d
        return
    loc_pool = None
    if jobs:
        loc_pool = make_pool(min(ex.workers, len(jobs)), max(1, cpus // ex.workers))
        pools.append(loc_pool)
    plan_pool = make_pool(
        max(1, len(paths)),
        max(1, cpus // max(1, len(paths))),
        blas_idle=True,
    )
    pools.append(plan_pool)
    pending = {d: 0 for d in paths}
    futures = {}
    for job in jobs:
        pending[job["unit"][0]] += 1
        futures[loc_pool.submit(_localize_job, job)] = job["unit"][0]
    planned, started = {}, set()
    timer["plan_paths"] = {}

    def start(d: int) -> None:
        """Plan path d and fit its trials' peaks in the background."""
        started.add(d)
        planned[
            plan_pool.submit(
                _plan_job,
                {
                    "session": session,
                    "params": asdict(params),
                    "d": d,
                    "seeds": seeds_of(d),
                    "overwrite": ex.overwrite,
                    "refine_workers": refine_workers(cpus // max(1, len(paths)), ex.workers),
                },
            )
        ] = d
        if peak_pool is not None:
            units = [(d, t) for t in range(session.n_trials)]
            for job in peaks_jobs(session, params, units):
                peak_futures.append(peak_pool.submit(_peaks_job, job))

    whole = params.censor_in_plan
    for d in paths:
        if _plan_ready(pending, d, whole):
            start(d)
    timer["localize_trials"] = []
    for f in cf.as_completed(futures):
        timer["localize_trials"].append(f.result())
        pending[futures[f]] -= 1
        for d in paths:
            if d not in started and _plan_ready(pending, d, whole):
                start(d)
    timer["localize"] = time.perf_counter() - t0
    if loc_pool is not None:
        loc_pool.shutdown()
    for f in cf.as_completed(planned):
        res = f.result()
        timer["plan_paths"][res["path"] + 1] = res["seconds"]
        timer.setdefault("first_plan_ready", time.perf_counter() - t0)
        yield res["path"]
    timer["plan"] = time.perf_counter() - t0


def run_silo(
    table: str | Path,
    params: SiloParams | dict | None = None,
    execution: SiloExecution | dict | None = None,
    *,
    moco_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
    annotations: str | Path | None = None,
    seeds_file: str | Path | None = None,
    baseline_dir: str | Path | None = None,
    save_subproblems: str | Path | None = None,
    update_table: bool = True,
    peak_workers: int | None = None,
    f0_ckpt: str | Path | None = None,
    f0_device: str = "cuda",
    f0_command: str | None = None,
    f0_out_frames: int | None = None,
    legacy_annotations: str = "import",
    require_soma_rois: bool = True,
    recording_indicator: str | None = None,
) -> dict:
    """SILo on one machine (giant silo), streaming as MATLAB's.

    0. With f0_ckpt: predict the network's baselines of the trial-paths
       that have none (slap2-f0 predict-registered, one process).
    1. Localize every kept trial-path (workers processes).
    2. Plan each path (one process per path) as soon as its trials are
       localized; its per-trial peak fits, which only the per-trial
       summary uses, start then in the background (peak_workers
       processes, one thread each).
    3. Per path, in the order the plans finish, load each valid trial at
       the plan's selected pixels while the previous trial's subproblems
       are solved (solver_workers processes of solver_threads
       threads); write each trial's results file. With
       execution.prepare_workers or trial_workers above 0, once
       every path is planned: prepare the trials in several processes and
       solve each whole in one of several solver processes
       (:func:`stream_local`); the results files are the same.
    4. Collect: kinetics test, experiment_summary.h5,
       per_trial_summary.h5, the trial table's fields.

    Units whose outputs exist and were made with the same settings are
    kept (unless execution.overwrite).

    Parameters
    ----------
    table : str or Path
        trial_table.h5 (or its folder).
    params : SiloParams or dict, optional
        Scientific settings (default: MATLAB's SILo for SLAP2). Given as a
        dict or None, baseline_source defaults to 'network' when
        baseline_dir or f0_ckpt is given (moving median otherwise).
    execution : SiloExecution or dict, optional
        How to run.
    moco_dir, data_dir, out_dir, work_dir, annotations : optional
        See :meth:`SiloSession.open`.
    seeds_file : str or Path, optional
        Seeds to use instead of the plan's seeding
        (:func:`~giant_python.extraction.raster.stage_files.read_seeds`).
    baseline_dir : str or Path, optional
        Folder of the network's baselines (default
        <work_dir>/baselines).
    save_subproblems : str or Path, optional
        Also write each trial-path's container to this folder.
    update_table : bool
        Write the trial table's source_extraction fields.
    peak_workers : int, optional
        Processes fitting per-trial peaks in the background (default: half
        of workers, at least 1).
    f0_ckpt : str or Path, optional
        A slap2-f0 checkpoint: predict the missing baselines into the
        baselines' folder first (needs slap2-f0).
    f0_device : str
        Device of the prediction ('cuda' by default, 'cpu', 'auto').
    f0_command : str, optional
        The slap2-f0 executable (default: slap2-f0 on the PATH).
    f0_out_frames : int, optional
        Frames per tile of the prediction (see
        :func:`~giant_python.pipeline.silo_baseline.predict_baselines`).
    legacy_annotations : {'import', 'ignore'}
        An ANNOTATIONS.mat of earlier SILo versions, without an
        annotations.h5 (see :meth:`SiloSession.resolve_user_rois`).
    require_soma_rois : bool
        Stop if the acquisition records a soma but the annotations hold no
        soma ROI (not checked when params.user_rois is off).
    recording_indicator : str, optional
        The recording's green-channel indicator ('none' if not recorded): with
        the network's baselines, warn if they or f0_ckpt were made for another
        indicator
        (:func:`~giant_python.pipeline.silo_baseline.check_session_baseline_indicator`).
        None (the default) does not check.

    Returns
    -------
    dict
        Seconds of each stage, per path and per trial.
    """
    from ..extraction.raster.stage_files import read_seeds
    from .silo_collect import collect
    from .silo_session import now

    params = default_baseline_source(params, baseline_dir is not None or f0_ckpt is not None)
    params, ex = resolve_silo_options(params, execution)
    start = now()
    timer: dict = {"start": start}
    t_all = time.perf_counter()
    session = SiloSession.open(
        table,
        moco_dir,
        data_dir,
        out_dir,
        work_dir,
        annotations,
        legacy_annotations=legacy_annotations,
        require_soma_rois=require_soma_rois and params.user_rois,
    )
    seeds = read_seeds(seeds_file, session.n_paths) if seeds_file else None
    bdir = baseline_folder(session, baseline_dir)
    if not params.needs_network_baseline and (baseline_dir or f0_ckpt):
        warnings.warn(
            "the network's baselines are not used: these settings localize "
            "and extract with the moving median (baseline_source='median')"
        )
    elif f0_ckpt is not None:
        from .silo_baseline import predict_baselines

        timer["predict_detail"] = predict_baselines(
            session,
            params,
            bdir,
            f0_ckpt,
            device=f0_device,
            command=f0_command,
            out_frames=f0_out_frames,
            verbose=ex.verbose,
            workers=ex.workers,
        )
        timer["predict"] = timer["predict_detail"]["seconds"]
    if params.needs_network_baseline:
        from .silo_baseline import check_baseline_unmixing, check_session_baseline_indicator

        check_baseline_unmixing(session, params, bdir)
        if recording_indicator is not None:
            check_session_baseline_indicator(session, bdir, recording_indicator, f0_ckpt)

    focus_stats = ensure_focus_statistics(session, params, ex.workers)
    if focus_stats:
        timer["focus_stats"] = focus_stats["seconds"]
    peak_futures: list = []
    peak_pool = None
    pools: list = []
    try:
        if ex.workers > 1:
            n_peak = peak_workers or max(1, ex.workers // 2)
            peak_pool = make_pool(n_peak, 1) if params.trial_peaks else None
        paths = _ready_paths(
            session,
            params,
            ex,
            seeds,
            bdir,
            timer,
            peak_pool,
            peak_futures,
            pools,
        )
        t0 = time.perf_counter()
        from .silo_solve import _pool

        if ex.local_stages:
            timer["trials"] = stream_local(
                session, params, ex, paths, save_subproblems, t_all, bdir
            )
        else:
            pool = _pool(ex, ex.solver_options())
            try:
                timer["trials"] = stream(
                    session,
                    params,
                    ex,
                    paths,
                    pool,
                    save_subproblems,
                    t_all,
                    bdir,
                )
            finally:
                if pool is not None:
                    pool.shutdown()
        timer["extract"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        timer["peaks"] = [f.result() for f in peak_futures]
        if peak_pool is None and params.trial_peaks:
            timer["peaks"] = run_jobs(_peaks_job, peaks_jobs(session, params), 1, 1)
        timer["peaks_wait"] = time.perf_counter() - t0
    finally:
        for p in pools + ([peak_pool] if peak_pool is not None else []):
            p.shutdown(cancel_futures=True)

    t0 = time.perf_counter()
    timer["collect_detail"] = collect(
        session,
        params,
        ex,
        update_table=update_table,
        start_time=start,
        save_subproblems_dir=str(save_subproblems or ""),
        baseline_dir=bdir,
    )
    timer["collect"] = time.perf_counter() - t0
    timer["total"] = time.perf_counter() - t_all
    return timer


def default_baseline_source(params: SiloParams | dict | None, network: bool) -> SiloParams | dict:
    """Return params with baseline_source 'network' when the network's baselines are given.

    This is when network is true and params (a dict or None)
    does not set it. A :class:`SiloParams` is returned as it is: its
    baseline_source was chosen when it was made.

    Returns
    -------
    SiloParams or dict
        params as a dict with baseline_source, or params itself.
    """
    if not network or isinstance(params, SiloParams):
        return params
    values = dict(params or {})
    values.setdefault("baseline_source", "network")
    return values
