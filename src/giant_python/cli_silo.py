"""``giant silo`` and its staged commands (raster SILo for SLAP2).

giant silo TABLE runs SILo on one machine, streaming as GIAnT-MATLAB's
SILo.m (or, with --prepare-workers / --trial-workers, with the
prepare and solve stages in several processes of the machine). The stages
also run on their own, for any subset of their units, so that they can be
scattered over machines:

* giant silo-localize TABLE: per-trial localization files;
* giant silo-plan TABLE: one extraction plan per path;
* giant silo-prepare TABLE: one container per trial-path
  (--prepare-workers N: N trials at once);
* giant silo-dispatch TABLE --machines N: solver job files;
* giant silo-solve JOB: one job's results files (needs only the job file
  and the containers it names; --trial-workers M: M trials at once);
* giant silo-collect TABLE: the kinetics test, experiment_summary.h5,
  per_trial_summary.h5 and the trial table's fields, and the spot
  annotation (:mod:`~giant_python.pipeline.silo_spots`);
* giant silo-spots TABLE: the spot annotation of an existing
  experiment_summary.h5 again (for example one made before it existed).

Scientific settings are :class:`~giant_python.models.params.SiloParams`
fields: a few have their own options, any can be set with --set
name=value or a JSON file (--params).

The indicator's decay: unless tau_s is set (--set tau_s=... or --params),
it follows the recording's green-channel indicator in its acquisition.json
(:mod:`~giant_python.calibration.indicators`: iGluSnFR4f 24 ms, the default,
iGluSnFR4s 153 ms); without one it is 24 ms, with a warning. Every stage
resolves it the same way; a stage that finds no acquisition.json takes the
decay an earlier stage recorded in the work folder (indicator_kinetics.json).
With the network's baselines, a baseline file or --f0-ckpt made for another
indicator than the recording's is reported with a warning. Both apply only
when the activity is channel 1 (green); with --activity-channel 2 tau_s
stays 0.024 s unless set, as before.

The baseline: --baseline network localizes and extracts with the F0
network's baselines (``*_BASELINE-80Hz.h5``) from --baseline-dir, or
predicts the missing ones with --f0-ckpt PATH (slap2-f0
predict-registered; GPU). It is the default when --baseline-dir or
--f0-ckpt is given, the moving median (MATLAB's) otherwise. Staged runs
give every stage the same settings: the stages without those options
(silo-plan, silo-dispatch, silo-collect) need --baseline
network too, and refuse to run on files made with another baseline.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import warnings
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING

from .calibration.indicators import DEFAULT_TAU_S, TauResolution, resolve_tau_s
from .calibration.unmixing import resolve_session_unmixing
from .models.params import PRECISION_MAP_SETTINGS, SiloExecution, SiloParams

if TYPE_CHECKING:
    from .pipeline.silo_session import SiloSession

SILO_COMMANDS = (
    "silo",
    "silo-localize",
    "silo-plan",
    "silo-prepare",
    "silo-dispatch",
    "silo-solve",
    "silo-collect",
    "silo-spots",
)


def parse_numbers(text: str | None) -> list | None:
    """Parse one-based numbers "1,3-5" into a list; None for None.

    Parameters
    ----------
    text : str or None
        Comma-separated numbers and ranges.

    Returns
    -------
    list or None
        The numbers as a list of int, or None if text is None.

    Raises
    ------
    ValueError
        If a range is empty or a number is below 1.
    """
    if text is None:
        return None
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"empty range {part!r}")
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    if any(n < 1 for n in out):
        raise ValueError("path and trial numbers start at 1")
    return out


def _add_science(parser: argparse.ArgumentParser) -> None:
    """Scientific settings (SiloParams)."""
    g = parser.add_argument_group("scientific settings (SiloParams)")
    g.add_argument(
        "--params",
        default=None,
        help="JSON file of SiloParams fields (others keep their defaults).",
    )
    g.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Set a SiloParams field (value as JSON, else as text); may be "
        "repeated, and applies after --params. tau_s (the activity indicator's "
        "decay, s) otherwise follows the recording's green-channel indicator: "
        "iGluSnFR4f 0.024, iGluSnFR4s 0.153, 0.024 without metadata.",
    )
    g.add_argument(
        "--activity-channel",
        type=int,
        default=None,
        help="One-based activity channel (default 1).",
    )
    g.add_argument(
        "--baseline",
        choices=("median", "network"),
        default=None,
        help="Baseline of the run (SiloParams.baseline_source): MATLAB's "
        "moving median, seeding and baseline fit, or the F0 network's baselines "
        "(no surround, bootstrap null, the shape censor decided on the recording, "
        "seeds where the recorded events exceed their local background, network "
        "baseline times one gain per pixel, calibrated event penalty lam_z 1.5 "
        "with the noise law's SD; --set lam_z=0 gives the fixed penalty lam). "
        "Default: network with --baseline-dir or --f0-ckpt, median "
        "otherwise.",
    )
    g.add_argument(
        "--peak-th",
        type=float,
        default=None,
        help="Threshold of the Gaussian seeding (the median baseline's) and of "
        "each trial's peaks, robust SDs (MATLAB peakth; default 3).",
    )
    g.add_argument(
        "--seed-threshold",
        type=float,
        default=None,
        help="Threshold of the precision map's seeds (with --set "
        "peak_method=precision_map) at five trials, events per px^2 per minute "
        "(default 1.1; it falls as (5 / trials)^0.3, 0.59 at 40 trials). Lower "
        "finds rarer sources and more false ones. The network baseline's own "
        "seeding has --set seed_min_rate=RATE (events per minute, default 2) and "
        "seed_weak_rate=RATE (default 1; Infinity: no separate weak seeds).",
    )
    g.add_argument(
        "--min-kinetic-score",
        type=float,
        default=None,
        help="Kinetics test threshold (default 0.2; 0 keeps all sources).",
    )
    g.add_argument(
        "--min-source-event-rate",
        type=float,
        default=None,
        help="Remove sources seeded below peak-th + 2 (evidence_margin) "
        "with fewer kinetics-test events per minute (default 0, off; it was 2 "
        "with the network's baseline until 2026-12-11).",
    )
    g.add_argument(
        "--footprint-variance",
        choices=("model", "fixed"),
        default=None,
        help="Variance term of the footprint fit (default 'fixed', the "
        "solver's; 'model' is MATLAB's).",
    )
    g.add_argument(
        "--f0-im-trim-s",
        type=float,
        default=None,
        help="Per-trial F0 images (each pixel's final baseline averaged "
        "over the trial's kept frames, for spine size): seconds left out "
        "at each end of a trial (default 1).",
    )
    g.add_argument(
        "--no-f0-images",
        action="store_true",
        help="No per-trial F0 images (GIAnT-MATLAB main's summaries).",
    )
    g.add_argument(
        "--valid-kernel",
        type=int,
        default=None,
        help="Side of the square around each source where its footprint "
        "may put intensity, pixels (odd; default 5; MATLAB's validKernel "
        "is 3, the setting to compare with MATLAB). Sets the plan's "
        "grouping zones and the solver's footprints together; give every "
        "stage the same value.",
    )
    g.add_argument(
        "--alignment",
        dest="inter_trial_alignment",
        choices=("rigid", "affine", "patchwise"),
        default=None,
        help="Across-trial alignment (MATLAB interTrialAlignment): a shift "
        "per trial, or refined to an affine map or a patchwise "
        "displacement field per valid trial (default patchwise).",
    )
    g.add_argument(
        "--align-patch-px",
        dest="align_patch_px",
        type=int,
        default=None,
        help="Imaged pixels per patch of the patchwise field (MATLAB alignPatchPx; default 1500).",
    )
    g.add_argument(
        "--localization-baseline",
        choices=("median", "network"),
        default=None,
        help="Localization baseline alone: MATLAB's moving median or the F0 "
        "network's *_BASELINE-80Hz.h5 files (default: that of --baseline).",
    )
    g.add_argument(
        "--photon-scale",
        type=_value,
        default=None,
        help="Raw counts per unit of the data (SiloParams.photon_scale): "
        "a positive number (MATLAB's default is 25), or 'auto' to measure "
        "each trial's physical single-photon pulse gain g2 = E[A^2]/E[A] "
        "(the default with --baseline network).",
    )
    g.add_argument(
        "--no-trial-peaks",
        action="store_true",
        help="Do not fit each trial's peaks (they feed only the per-trial "
        "summary's per_trial_act_im_peaks and per_trial_num_peaks).",
    )
    g.add_argument(
        "--auto-unmix",
        dest="auto_unmix",
        action="store_const",
        const=True,
        default=None,
        help="Look up the rig's 2x2 spectral mixing matrix from the unmixing "
        "registry using the session's instrument.json and acquisition.json, "
        "found in or above --moco-dir, the trial table's folder or --data-dir. "
        "On by default: without this flag a calibration is applied when the "
        "solver settings allow unmixing (fixed variance on all passes, as with "
        "the network baseline) and skipped with a warning otherwise; with the "
        "flag such settings are an error. Ignored if unmixing_matrix is set via "
        "--params/--set; no matching calibration means no unmixing.",
    )
    g.add_argument(
        "--no-auto-unmix",
        dest="auto_unmix",
        action="store_const",
        const=False,
        help="Do not unmix, even if the registry has a calibration for the rig.",
    )
    g.add_argument(
        "--unmixing-registry",
        default=None,
        metavar="PATH",
        help="Unmixing registry JSON path for --auto-unmix (implies --auto-unmix).",
    )


def _add_session(parser: argparse.ArgumentParser) -> None:
    """Add the trial table and folder overrides."""
    parser.add_argument("trial_table", help="trial_table.h5 (or the folder holding it).")
    g = parser.add_argument_group("folders")
    g.add_argument(
        "--moco-dir",
        default=None,
        help="Motion-correction folder (default <savedr>/motion_correction).",
    )
    g.add_argument(
        "--data-dir",
        default=None,
        help="Raw data folder (default: the table's datadr).",
    )
    g.add_argument(
        "--out-dir",
        default=None,
        help="Folder of the summaries (default <savedr>/source_extraction).",
    )
    g.add_argument(
        "--work-dir",
        default=None,
        help="Folder of the stages' files (default <out-dir>/silo).",
    )
    g.add_argument(
        "--annotations",
        default=None,
        help="annotations.h5 (default <savedr>/annotations/annotations.h5).",
    )
    g.add_argument(
        "--legacy-annotations",
        choices=("import", "ignore"),
        default="import",
        help="Without an annotations.h5, an ANNOTATIONS.mat of earlier SILo versions in savedr, "
        "the table's folder or datadr is placed in this registration and saved as "
        "<savedr>/annotations/annotations.h5 (import, the default), or not used (ignore).",
    )
    g.add_argument(
        "--allow-missing-soma-rois",
        action="store_true",
        help="Run even if the acquisition records a soma (the raw files' *.annotation.json) but "
        "the annotations hold no soma ROI; sources may then be seeded on the soma.",
    )


def _add_baseline_files(parser: argparse.ArgumentParser, predict: bool) -> None:
    """Add the network's baselines: their folder and the prediction of missing ones.

    The prediction options are added only if predict.
    """
    g = parser.add_argument_group("the F0 network's baselines")
    g.add_argument(
        "--baseline-dir",
        default=None,
        help="Folder of the network's *_BASELINE-80Hz.h5 files (default <work-dir>/baselines).",
    )
    if not predict:
        return
    g.add_argument(
        "--f0-ckpt",
        default=None,
        help="slap2-f0 checkpoint: predict the missing baselines with "
        "'slap2-f0 predict-registered' (needs slap2-F0-network installed).",
    )
    g.add_argument(
        "--f0-device",
        default="cuda",
        help="Device of the prediction: cuda (default), cpu (many times slower), auto.",
    )
    g.add_argument(
        "--f0-command",
        default=None,
        help="The slap2-f0 executable (default: slap2-f0 on the PATH).",
    )
    g.add_argument(
        "--f0-out-frames",
        type=int,
        default=None,
        help="Frames per tile of the prediction (default: as many as fit in "
        "the free GPU memory; 512 on a GPU that also drives a display, "
        "where more spills into system memory and runs several times "
        "slower).",
    )


def _add_execution(
    parser: argparse.ArgumentParser,
    solver: bool,
    fits: bool = True,
    prepare: bool = False,
    trials: bool = False,
) -> None:
    """Add how to run (SiloExecution).

    fits: the solver's device,
    precision and batches (a job file brings its own); prepare and
    trials: the processes that prepare and that solve whole trials.
    """
    d = SiloExecution
    g = parser.add_argument_group("execution (results do not depend on it)")
    staged = prepare and trials  # giant silo: either option stages the run
    if prepare:
        g.add_argument(
            "--prepare-workers",
            type=int,
            default=d.prepare_workers,
            help="Prepare this many trials at once, one process each "
            "(default 0: one after another in this process). Each process "
            "holds the trial it loads: several GB."
            + (
                " With this or --trial-workers, giant silo runs the "
                "prepare and solve stages in processes of this machine "
                "instead of streaming (the option left out takes the "
                "other's value); the results are the same."
                if staged
                else ""
            ),
        )
    if trials:
        g.add_argument(
            "--trial-workers",
            type=int,
            default=d.trial_workers,
            help="Solve this many trials at once, each whole in its own "
            "process of --solver-threads threads (default 0: one trial at "
            "a time, its subproblems spread over --solver-workers "
            "processes). Much faster on a many-core machine; each process "
            "holds one trial's container." + (" See --prepare-workers." if staged else ""),
        )
    g.add_argument(
        "--workers",
        type=int,
        default=d.workers,
        help=f"Trials localized at once (default {d.workers}). 1 also "
        "keeps the plan stage in this process, without child processes; "
        "with more, giant silo plans each path in a process of its own "
        "and silo-plan plans the paths in up to this many processes (one "
        "path: in this one), and each path's patchwise alignment refits "
        "its trials in up to 8 more.",
    )
    if solver:
        g.add_argument(
            "--solver-workers",
            type=int,
            default=d.solver_workers,
            help=f"Solver processes (default {d.solver_workers}).",
        )
        g.add_argument(
            "--solver-threads",
            type=int,
            default=d.solver_threads,
            help=f"Threads per solver process (default {d.solver_threads}).",
        )
    if solver and fits:
        g.add_argument(
            "--device",
            default=d.device,
            help="Solver device: cpu (default), cuda, cuda:N.",
        )
        g.add_argument(
            "--dtype",
            choices=("float64", "float32"),
            default=d.dtype,
            help="Solver precision (default float64).",
        )
        g.add_argument(
            "--batch-bytes",
            type=float,
            default=None,
            help="Solve subproblems in padded batches of this size (GPU).",
        )
    g.add_argument(
        "--loader-device",
        default=d.loader_device,
        help="Trial loader device (default cpu).",
    )
    g.add_argument(
        "--load-workers",
        type=int,
        default=d.load_workers,
        help="Trials the streamed run (giant silo) loads at once, ahead of "
        "the solver (threads; default 4; 1: each trial while the previous "
        "one is solved).",
    )
    g.add_argument(
        "--load-memory-gb",
        type=float,
        default=d.load_memory_gb,
        help="With --load-workers above 1: load ahead only while the loaded "
        "trials waiting for the solver are estimated below this many GB "
        "(default: no limit).",
    )
    g.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo units made with the same settings.",
    )
    g.add_argument("--verbose", action="store_true", help="Print progress.")


def add_silo_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add silo and the staged commands to giant's subparsers."""
    run = subparsers.add_parser(
        "silo",
        help="SILo source extraction of SLAP2 raster recordings on one machine (MATLAB's SILo.m).",
    )
    _add_session(run)
    _add_science(run)
    _add_execution(run, solver=True, prepare=True, trials=True)
    run.add_argument(
        "--seeds",
        default=None,
        help="Seeds file used instead of the plan's seeding (parity runs).",
    )
    _add_baseline_files(run, predict=True)
    run.add_argument(
        "--save-subproblems",
        default=None,
        metavar="DIR",
        help="Also write each trial-path's container to DIR (with "
        "--prepare-workers or --trial-workers: keep the containers there "
        "instead of removing each once it is solved).",
    )
    run.add_argument(
        "--peak-workers",
        type=int,
        default=None,
        help="Processes fitting per-trial peaks in the background.",
    )
    run.add_argument(
        "--no-table-update",
        action="store_true",
        help="Leave the trial table's source_extraction fields as they are.",
    )

    loc = subparsers.add_parser("silo-localize", help="SILo stage: per-trial localization files.")
    _add_session(loc)
    _add_science(loc)
    _add_execution(loc, solver=False)
    _add_units(loc)
    _add_baseline_files(loc, predict=True)

    pl = subparsers.add_parser("silo-plan", help="SILo stage: one extraction plan per path.")
    _add_session(pl)
    _add_science(pl)
    _add_execution(pl, solver=False)
    pl.add_argument("--paths", default=None, help="Paths, e.g. 1,2.")
    pl.add_argument(
        "--seeds",
        default=None,
        help="Seeds file used instead of the plan's seeding (parity runs).",
    )

    prep = subparsers.add_parser("silo-prepare", help="SILo stage: one container per trial-path.")
    _add_session(prep)
    _add_science(prep)
    _add_execution(prep, solver=False, prepare=True)
    _add_units(prep)
    _add_baseline_files(prep, predict=False)

    disp = subparsers.add_parser("silo-dispatch", help="SILo stage: solver job files.")
    _add_session(disp)
    _add_science(disp)
    _add_execution(disp, solver=True)
    disp.add_argument(
        "--machines",
        type=int,
        required=True,
        help="Number of jobs (solver instances).",
    )

    solve = subparsers.add_parser(
        "silo-solve",
        help="SILo stage: solve one job's subproblems (needs only the job "
        "file and its containers).",
    )
    solve.add_argument("job", help="A job file (silo-dispatch).")
    solve.add_argument(
        "--containers",
        default=None,
        help="Folder of the containers (default: ../containers of the job).",
    )
    solve.add_argument(
        "--results",
        default=None,
        help="Folder of the results files (default: ../results of the job).",
    )
    _add_execution(solve, solver=True, fits=False, trials=True)

    col = subparsers.add_parser(
        "silo-collect",
        help="SILo stage: kinetics test, experiment and per-trial summaries, trial table fields.",
    )
    _add_session(col)
    _add_science(col)
    _add_execution(col, solver=False)
    col.add_argument(
        "--no-table-update",
        action="store_true",
        help="Leave the trial table's source_extraction fields as they are.",
    )
    _add_baseline_files(col, predict=False)

    spots = subparsers.add_parser(
        "silo-spots",
        help="Annotate the spots (sources linked within spot_link_px) of an "
        "existing experiment_summary.h5: single / merge / continuum / "
        "close_pair / undecided, from event-train correlation and single "
        "events' positions in the registered movies. The signal settings "
        "(activity channel, motion discards, baselines) are the run's own, "
        "from the summary; the spot options apply.",
    )
    _add_session(spots)
    _add_science(spots)
    _add_execution(spots, solver=False)
    _add_baseline_files(spots, predict=False)


def _add_units(parser: argparse.ArgumentParser) -> None:
    """Add the selection of trial-paths."""
    parser.add_argument("--paths", default=None, help="Paths, e.g. 1,2 (default: all).")
    parser.add_argument(
        "--trials",
        default=None,
        help="Trials, one-based, e.g. 1-10,12 (default: all).",
    )


def _value(text: str) -> object:
    """Parse a --set value: JSON if it parses, else the text.

    Parameters
    ----------
    text : str
        The value as given.

    Returns
    -------
    object
        The parsed JSON value if text parses as JSON, else text.
    """
    try:
        return json.loads(text)
    except ValueError:
        return text


def _f0_image_options(args: argparse.Namespace, values: dict) -> None:
    """Put --f0-im-trim-s and --no-f0-images into values.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.
    values : dict
        SiloParams fields, updated in place.

    Raises
    ------
    ValueError
        If both --f0-im-trim-s and --no-f0-images are given.
    """
    trim = getattr(args, "f0_im_trim_s", None)
    if getattr(args, "no_f0_images", False):
        if trim is not None:
            raise ValueError("give --f0-im-trim-s or --no-f0-images, not both")
        values["f0_im_trim_s"] = None
    elif trim is not None:
        values["f0_im_trim_s"] = trim


def _metadata_dirs(args: argparse.Namespace) -> list[Path]:
    """Return the folders given on the command line that may hold the session's metadata.

    --moco-dir, the trial table's folder, and --data-dir with three folders
    above it (the raw files sit in <session>/slap2/dynamic_data), in that order.

    Returns
    -------
    list of Path
        The folders, in the order they are searched.
    """
    candidates: list[Path] = []
    moco = getattr(args, "moco_dir", None)
    if moco:
        candidates.append(Path(moco))
    tt = getattr(args, "trial_table", None)
    if tt:
        tt_path = Path(tt)
        candidates.append(tt_path if tt_path.is_dir() else tt_path.parent)
    data = getattr(args, "data_dir", None)
    if data:
        # the raw files sit in <session>/slap2/dynamic_data: the metadata a few levels up
        dp = Path(data).resolve()
        candidates += [dp, *list(dp.parents)[:3]]
    return candidates


def _table_dirs(args: argparse.Namespace) -> list[Path]:
    """Return the trial table's savedr and datadr (with three folders above it), if it records them.

    Returns
    -------
    list of Path
        The folders (none if the table cannot be read).
    """
    tt = getattr(args, "trial_table", None)
    if not tt:
        return []
    table = Path(tt)
    if table.is_dir():
        table = table / "trial_table.h5"
    if not table.is_file():
        return []
    import numpy as np

    try:
        import h5py

        from .pipeline.silo_session import _read

        with h5py.File(table, "r") as f:
            row_major = "row_major" in f and bool(np.asarray(f["row_major"][()]).ravel()[0])
            savedr = _read(f, "savedr", row_major)
            datadr = _read(f, "datadr", row_major)
    except Exception:  # noqa: BLE001 - only a place to look for the metadata
        return []
    out: list[Path] = []
    if savedr is not None and np.size(savedr):
        out.append(Path(str(np.ravel(savedr)[0])))
    if datadr is not None and np.size(datadr):
        dp = Path(str(np.ravel(datadr)[0]))
        out += [dp, *list(dp.parents)[:3]]
    return out


def _check_seeding_options(values: dict) -> None:
    """Refuse the precision map's settings where the default seeding would not use them.

    The network baseline seeded from the precision map until 2026-12-24: a command that sets
    its threshold must not silently get another seeding. With a peak_method given (as in a
    parameter file that holds every field) nothing is refused.

    Parameters
    ----------
    values : dict
        The settings given, by SiloParams field.

    Raises
    ------
    ValueError
        If the network baseline's default seeding is given a setting of the precision map.
    """
    if values.get("baseline_source") != "network" or values.get("peak_method") is not None:
        return
    given = sorted(set(values) & set(PRECISION_MAP_SETTINGS))
    if given:
        raise ValueError(
            f"{', '.join(given)}: only the precision map's seeding uses this, and the network "
            "baseline seeds above the local background since 2026-12-24. Add --set "
            "peak_method=precision_map, or set seed_min_rate (events per minute) instead."
        )


def params_from_args(args: argparse.Namespace) -> SiloParams:
    """Build SiloParams from --params, --set and the explicit options.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.

    Returns
    -------
    SiloParams
        The scientific settings of the run.

    Raises
    ------
    ValueError
        If a --set item lacks =, a field name is not a SiloParams field, or a setting of the
        precision map is given for the network's default seeding, which does not use it.
    """
    values: dict = {}
    if getattr(args, "params", None):
        values.update(json.loads(Path(args.params).read_text(encoding="utf-8")))
    for item in getattr(args, "set", []) or []:
        if "=" not in item:
            raise ValueError(f"--set needs NAME=VALUE, not {item!r}")
        name, text = item.split("=", 1)
        values[name.strip()] = _value(text.strip())
    for name in (
        "activity_channel",
        "peak_th",
        "seed_threshold",
        "photon_scale",
        "min_kinetic_score",
        "min_source_event_rate",
        "footprint_variance",
        "valid_kernel",
        "localization_baseline",
        "inter_trial_alignment",
        "align_patch_px",
    ):
        v = getattr(args, name, None)
        if v is not None:
            values[name] = v
    if getattr(args, "baseline", None) is not None:
        values["baseline_source"] = args.baseline
    if getattr(args, "no_trial_peaks", False):
        values["trial_peaks"] = False
    _f0_image_options(args, values)
    if getattr(args, "baseline_dir", None) or getattr(args, "f0_ckpt", None):
        # the network's baselines given: they are the default
        values.setdefault("baseline_source", "network")
    auto = getattr(args, "auto_unmix", None)
    # --no-auto-unmix wins over everything; --auto-unmix or --unmixing-registry ask for it
    explicit_unmix = auto is not False and (
        bool(auto) or bool(getattr(args, "unmixing_registry", None))
    )
    auto_mat = None
    metadata_found = False
    candidates = _metadata_dirs(args)
    # the indicator's decay: from the recording's green indicator unless set
    # (_share_indicator_kinetics reports it, and fills it in from the work folder's record
    # where no metadata is found); only when the activity is the green channel (1)
    tau_channel = int(values.get("activity_channel", SiloParams.activity_channel))
    tau_explicit = "tau_s" in values
    tau_res = None
    if tau_channel == 1:
        tau_res = resolve_tau_s(candidates + _table_dirs(args))
        if not tau_explicit and tau_res.tau_s != SiloParams.tau_s:
            # only a decay other than the default is written: the default's settings stay
            values["tau_s"] = tau_res.tau_s
    args._tau_resolution = tau_res
    args._tau_explicit = tau_explicit
    args._tau_activity_channel = tau_channel
    if auto is not False and "unmixing_matrix" not in values:
        act_ch = int(values.get("activity_channel", SiloParams.activity_channel))
        reg_arg = getattr(args, "unmixing_registry", None)
        for cand in candidates:
            mat = resolve_session_unmixing(cand, activity_channel=act_ch, registry_path=reg_arg)
            if mat is not None:
                auto_mat = mat
                break
        # whether the session's metadata is here at all (a registry miss is an answer;
        # metadata that is not on this machine is not): resolve_session_unmixing's search
        for cand in candidates:
            root = Path(cand).resolve()
            dirs = [root] + ([root.parent] if root.name == "motion_correction" else [])
            if any(
                (d / n).is_file() for d in dirs for n in ("acquisition.json", "instrument.json")
            ):
                metadata_found = True
                break
    known = {f.name for f in fields(SiloParams)}
    unknown = set(values) - known
    if unknown:
        from .models.params import removed_settings

        why = removed_settings(unknown)
        raise ValueError(
            f"unknown SiloParams fields: {sorted(unknown)}" + (f" ({why})" if why else "")
        )
    _check_seeding_options(values)
    # what the registry gave and what decided it, for the stages' record (_share_auto_unmixing)
    args._auto_unmix_matrix = auto_mat
    args._auto_unmix_eligible = auto is not False and "unmixing_matrix" not in values
    args._auto_unmix_metadata = metadata_found
    args._auto_unmix_explicit = explicit_unmix
    args._auto_unmix_channel = int(values.get("activity_channel", SiloParams.activity_channel))
    if auto_mat is None:
        return SiloParams(**values)
    if explicit_unmix:
        return SiloParams(**values, unmixing_matrix=auto_mat)
    # unmixing by default: only where the solver accepts it (the solver's own checks decide:
    # fixed variance on all passes, not OLS with the legacy variance model, ...)
    base = SiloParams(**values)
    try:
        return dataclasses.replace(base, unmixing_matrix=auto_mat)
    except ValueError as err:
        warnings.warn(
            f"the unmixing registry has this rig's calibration, but these settings cannot "
            f"unmix ({err}); running without unmixing (pass --auto-unmix to make this an "
            f"error, --no-auto-unmix to silence it)",
            stacklevel=2,
        )
        return base


def execution_from_args(args: argparse.Namespace) -> SiloExecution:
    """Build SiloExecution from the execution options.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.

    Returns
    -------
    SiloExecution
        How to run the command.
    """
    values = {"workers": args.workers, "overwrite": args.overwrite}
    values["verbose"] = args.verbose
    values["loader_device"] = args.loader_device
    for name in (
        "load_workers",
        "load_memory_gb",
        "prepare_workers",
        "trial_workers",
    ):
        if hasattr(args, name):
            values[name] = getattr(args, name)
    for name in (
        "solver_workers",
        "solver_threads",
        "device",
        "dtype",
        "batch_bytes",
    ):
        if hasattr(args, name):
            values[name] = getattr(args, name)
    return SiloExecution(**values)


AUTO_UNMIXING_FILE = "auto_unmixing.json"
"""The registry's matrix as a stage resolved it, in the work folder (_share_auto_unmixing)."""


def _work_dir(args: argparse.Namespace) -> Path | None:
    """Return the command's work folder (None if the session cannot be opened).

    Returns
    -------
    Path or None
        The folder the stages share.
    """
    from .pipeline.silo_session import SiloSession

    try:
        return SiloSession.open(
            args.trial_table,
            getattr(args, "moco_dir", None),
            getattr(args, "data_dir", None),
            getattr(args, "out_dir", None),
            getattr(args, "work_dir", None),
            getattr(args, "annotations", None),
            inputs="collect",
        ).work_dir
    except Exception:  # noqa: BLE001 - no shared record without a session; the run itself reports
        return None


AUTO_UNMIXING_WRITERS = ("silo", "silo-prepare")
"""The commands that build the solve problems, and so decide their unmixing."""


def _share_auto_unmixing(
    args: argparse.Namespace, params: SiloParams, work_dir: Path | None = None
) -> SiloParams:
    """Keep the stages' unmixing the same when only some of them find the session metadata.

    The stages that build the solve problems (giant silo, silo-prepare)
    record the unmixing they applied, or that they applied none, when they
    finish (_publish_auto_unmixing). A stage that unmixes by default but finds
    no session metadata at all (silo-collect on a machine without the raw
    session) applies the recorded matrix when the channel matches, so its
    solve settings match the solved results; a record of no unmixing keeps it
    off. This function only reads the record. An explicit unmixing_matrix
    (--params/--set) or --no-auto-unmix ignores it; with --auto-unmix or
    --unmixing-registry a recorded matrix that the settings cannot use is an
    error.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line, after params_from_args.
    params : SiloParams
        Its parameters.
    work_dir : Path, optional
        The work folder (found from the command line if None).

    Returns
    -------
    SiloParams
        params, with the recorded matrix where it applies.

    Raises
    ------
    ValueError
        With --auto-unmix or --unmixing-registry, if the recorded matrix does not
        suit the solver settings.
    """
    if (
        not getattr(args, "_auto_unmix_eligible", False)
        or getattr(args, "_auto_unmix_matrix", None) is not None
        or getattr(args, "_auto_unmix_metadata", False)
        or params.unmixing_matrix is not None
    ):
        return params
    work = work_dir if work_dir is not None else _work_dir(args)
    if work is None:
        return params
    record = Path(work) / AUTO_UNMIXING_FILE
    if not record.is_file():
        return params
    rec = json.loads(record.read_text(encoding="utf-8"))
    if rec.get("unmixing_matrix") is None:
        return params
    channel = int(getattr(args, "_auto_unmix_channel", params.activity_channel))
    if int(rec.get("activity_channel", -1)) != channel:
        warnings.warn(
            f"{record}: recorded for activity channel {rec.get('activity_channel')}, "
            f"not {channel}; running without unmixing",
            stacklevel=2,
        )
        return params
    mat = tuple(tuple(float(v) for v in r) for r in rec["unmixing_matrix"])
    try:
        out = dataclasses.replace(params, unmixing_matrix=mat)
    except ValueError as err:
        if getattr(args, "_auto_unmix_explicit", False):
            raise
        warnings.warn(
            f"{record}: its unmixing matrix does not suit these settings ({err})",
            stacklevel=2,
        )
        return params
    if getattr(args, "verbose", False):
        print(f"unmixing with the matrix an earlier stage resolved ({record})")
    return out


def _publish_auto_unmixing(
    args: argparse.Namespace, params: SiloParams, work_dir: Path | None = None
) -> None:
    """Record the unmixing a finished giant silo or silo-prepare applied, for later stages.

    Writes the matrix, or null for none, with the activity channel, to
    <work>/auto_unmixing.json (atomically), so a later preparation that finds
    no calibration, or runs with --no-auto-unmix, replaces an earlier matrix.
    Other commands write nothing: they do not decide what was solved.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line, after params_from_args.
    params : SiloParams
        The parameters the stage ran with.
    work_dir : Path, optional
        The work folder (found from the command line if None).
    """
    if getattr(args, "command", None) not in AUTO_UNMIXING_WRITERS or not hasattr(
        args, "_auto_unmix_eligible"
    ):
        return
    work = work_dir if work_dir is not None else _work_dir(args)
    if work is None:
        return
    record = Path(work) / AUTO_UNMIXING_FILE
    applied = params.unmixing_matrix
    record.parent.mkdir(parents=True, exist_ok=True)
    tmp = record.with_name(f"{record.name}.tmp{os.getpid()}")
    try:
        tmp.write_text(
            json.dumps({
                "activity_channel": int(params.activity_channel),
                "unmixing_matrix": None if applied is None else [list(r) for r in applied],
            }),
            encoding="utf-8",
        )
        os.replace(tmp, record)
    finally:
        tmp.unlink(missing_ok=True)


INDICATOR_KINETICS_FILE = "indicator_kinetics.json"
"""The indicator's decay as a stage took it from the session metadata, in the work folder."""

INDICATOR_KINETICS_WRITERS = ("silo", "silo-localize", "silo-prepare")
"""The commands that record the decay they took from the metadata (they read the session's data)."""


def _share_indicator_kinetics(
    args: argparse.Namespace, params: SiloParams, work_dir: Path | None = None
) -> SiloParams:
    """Report the indicator's decay of the run, and keep it the same across stages.

    params_from_args took tau_s from the recording's green-channel indicator
    (unless it was set explicitly). A stage that found no acquisition.json
    (silo-collect on a machine without the raw session) takes the decay and
    indicator that an earlier stage recorded in the work folder
    (_publish_indicator_kinetics), so that its settings match the solved
    results. The decay, its indicator and their source are printed to stderr;
    a decay that fell back to the default (24 ms) without an explicit setting
    is warned about.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line, after params_from_args.
    params : SiloParams
        Its parameters.
    work_dir : Path, optional
        The work folder (found from the command line if None).

    Returns
    -------
    SiloParams
        params, with the recorded decay where it applies.
    """
    res = getattr(args, "_tau_resolution", None)
    channel = int(getattr(args, "_tau_activity_channel", 1))
    if res is None:
        if channel != 1:
            print(
                f"giant {getattr(args, 'command', 'silo')}: activity channel {channel}: the "
                f"indicator table (green channel) is not applied; tau_s {params.tau_s:g} s",
                file=sys.stderr,
            )
        return params
    explicit = bool(getattr(args, "_tau_explicit", False))
    if res.source is None:
        work = work_dir if work_dir is not None else _work_dir(args)
        record = None if work is None else Path(work) / INDICATOR_KINETICS_FILE
        rec = None
        if record is not None and record.is_file():
            try:
                body = json.loads(record.read_text(encoding="utf-8"))
                rec = TauResolution(
                    float(body["tau_s"]), str(body.get("indicator", "none")), record, None
                )
            except (ValueError, KeyError, TypeError) as err:
                warnings.warn(f"{record} cannot be read ({err}); it is not used", stacklevel=2)
        if rec is not None:
            res = rec
            args._tau_resolution = res
            if not explicit and res.tau_s != params.tau_s:
                params = dataclasses.replace(params, tau_s=res.tau_s)
    command = getattr(args, "command", "silo")
    if explicit:
        where = f" ({res.source})" if res.source is not None else ""
        print(
            f"giant {command}: tau_s {params.tau_s:g} s (set explicitly; recording's "
            f"indicator {res.indicator}{where})",
            file=sys.stderr,
        )
        return params
    if res.warning:
        warnings.warn(res.warning, stacklevel=2)
    print(f"giant {command}: {res.describe()}", file=sys.stderr)
    return params


def _publish_indicator_kinetics(
    args: argparse.Namespace, params: SiloParams, work_dir: Path | None = None
) -> None:
    """Record a decay other than the default that a stage took from the metadata, for later stages.

    Writes the indicator, tau_s and the acquisition.json it came from to
    <work>/indicator_kinetics.json (atomically) after giant silo,
    silo-localize or silo-prepare. Nothing is written for the default decay
    (24 ms), which a stage without metadata uses anyway, for an explicit
    tau_s, or when the record already says the same. A writer that took the
    default decay from the metadata (iGluSnFR4f, GFP, an unknown indicator)
    removes an earlier record, so that a decay recorded before (say, before the
    metadata was corrected) does not outlive the stage that replaced it.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line, after params_from_args.
    params : SiloParams
        The parameters the stage ran with.
    work_dir : Path, optional
        The work folder (found from the command line if None).
    """
    res = getattr(args, "_tau_resolution", None)
    if (
        getattr(args, "command", None) not in INDICATOR_KINETICS_WRITERS
        or res is None
        or getattr(args, "_tau_explicit", False)
        or res.source is None
        or res.source.name == INDICATOR_KINETICS_FILE
        or params.tau_s != res.tau_s
    ):
        return
    work = work_dir if work_dir is not None else _work_dir(args)
    if work is None:
        return
    record = Path(work) / INDICATOR_KINETICS_FILE
    if res.tau_s == DEFAULT_TAU_S:
        record.unlink(missing_ok=True)
        return
    body = {"indicator": res.indicator, "tau_s": float(res.tau_s), "source": str(res.source)}
    if record.is_file():
        try:
            if json.loads(record.read_text(encoding="utf-8")) == body:
                return
        except ValueError:
            pass
    record.parent.mkdir(parents=True, exist_ok=True)
    tmp = record.with_name(f"{record.name}.tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(body), encoding="utf-8")
        os.replace(tmp, record)
    finally:
        tmp.unlink(missing_ok=True)


def _recording_indicator(args: argparse.Namespace) -> str | None:
    """Return the recording's green-channel indicator as params_from_args found it ('none' if not).

    Returns
    -------
    str or None
        The canonical indicator; None when the activity is not the green
        channel (no baseline-indicator check then).
    """
    if int(getattr(args, "_tau_activity_channel", 1)) != 1:
        return None
    res = getattr(args, "_tau_resolution", None)
    return res.indicator if res is not None else "none"


def _session(args: argparse.Namespace, params: SiloParams) -> SiloSession:
    """Open the session of the command's trial table and folders.

    Dispatch and collect need neither registered movies nor raw data. A
    recorded soma needs a soma ROI only when the run uses user ROIs
    (``params.user_rois``), as in :func:`~giant_python.pipeline.silo.run_silo`.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.
    params : SiloParams
        The run's scientific settings.

    Returns
    -------
    SiloSession
        The opened session.
    """
    from .pipeline.silo_session import SiloSession

    inputs = "collect" if args.command in ("silo-dispatch", "silo-collect", "silo-spots") else "all"
    return SiloSession.open(
        args.trial_table,
        args.moco_dir,
        args.data_dir,
        args.out_dir,
        args.work_dir,
        args.annotations,
        inputs=inputs,
        legacy_annotations=args.legacy_annotations,
        require_soma_rois=params.user_rois and not args.allow_missing_soma_rois,
    )


def _selected_units(session: SiloSession, args: argparse.Namespace) -> list | None:
    """Return zero-based (path, trial) pairs of --paths and --trials.

    Parameters
    ----------
    session : SiloSession
        The session (its path and trial counts apply to an omitted option).
    args : argparse.Namespace
        Parsed command line.

    Returns
    -------
    list or None
        The (path, trial) pairs, or None if neither option is given.
    """
    paths = parse_numbers(args.paths)
    trials = parse_numbers(args.trials)
    if paths is None and trials is None:
        return None
    paths = paths or list(range(1, session.n_paths + 1))
    trials = trials or list(range(1, session.n_trials + 1))
    return [(d - 1, t - 1) for d in paths for t in trials]


def _print(record: object) -> None:
    """Print a stage's report as JSON."""
    print(json.dumps(record, indent=1, default=str))


def run_silo_command(args: argparse.Namespace) -> int:
    """Run one of the SILo commands.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.

    Returns
    -------
    int
        The exit code (0).
    """
    from .pipeline import silo, silo_collect, silo_solve

    ex = execution_from_args(args)
    if args.command == "silo-solve":
        _print(silo_solve.solve_job(args.job, args.containers, args.results, ex))
        return 0
    params = _share_auto_unmixing(args, params_from_args(args))
    params = _share_indicator_kinetics(args, params)
    if args.command == "silo":
        _print(
            silo.run_silo(
                args.trial_table,
                params,
                ex,
                moco_dir=args.moco_dir,
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                work_dir=args.work_dir,
                annotations=args.annotations,
                seeds_file=args.seeds,
                baseline_dir=args.baseline_dir,
                save_subproblems=args.save_subproblems,
                update_table=not args.no_table_update,
                peak_workers=args.peak_workers,
                f0_ckpt=args.f0_ckpt,
                f0_device=args.f0_device,
                f0_command=args.f0_command,
                f0_out_frames=args.f0_out_frames,
                legacy_annotations=args.legacy_annotations,
                require_soma_rois=not args.allow_missing_soma_rois,
                recording_indicator=_recording_indicator(args),
            )
        )
        _publish_auto_unmixing(args, params)
        _publish_indicator_kinetics(args, params)
        return 0
    session = _session(args, params)
    if args.command == "silo-localize":
        units = _selected_units(session, args)
        report = {}
        if args.f0_ckpt and params.needs_network_baseline:
            # also when only extraction uses them (prepare needs the files)
            from .pipeline.silo_baseline import predict_baselines

            report["predict"] = predict_baselines(
                session,
                params,
                silo.baseline_folder(session, args.baseline_dir),
                args.f0_ckpt,
                units,
                args.f0_device,
                args.f0_command,
                ex.verbose,
                args.f0_out_frames,
                workers=ex.workers,
            )
        if params.needs_network_baseline:
            from .pipeline.silo_baseline import (
                check_baseline_unmixing,
                check_session_baseline_indicator,
            )

            folder = silo.baseline_folder(session, args.baseline_dir)
            check_baseline_unmixing(session, params, folder, units)
            if _recording_indicator(args) is not None:
                check_session_baseline_indicator(
                    session, folder, _recording_indicator(args), args.f0_ckpt, units
                )
        done = silo.localize(session, params, ex, units, args.baseline_dir)
        _publish_indicator_kinetics(args, params, session.work_dir)
        _print({**report, "localize": done} if report else done)
    elif args.command == "silo-plan":
        from .extraction.raster.stage_files import read_seeds

        seeds = read_seeds(args.seeds, session.n_paths) if args.seeds else None
        paths = parse_numbers(args.paths)
        _print(
            silo.plan(
                session,
                params,
                ex,
                None if paths is None else [p - 1 for p in paths],
                seeds,
                workers_from_here=True,
            )
        )
    elif args.command == "silo-prepare":
        if params.needs_network_baseline:
            from .pipeline.silo_baseline import (
                check_baseline_unmixing,
                check_session_baseline_indicator,
            )

            folder = silo.baseline_folder(session, args.baseline_dir)
            units = _selected_units(session, args)
            check_baseline_unmixing(session, params, folder, units)
            if _recording_indicator(args) is not None:
                check_session_baseline_indicator(
                    session, folder, _recording_indicator(args), units=units
                )
        _print(
            silo.prepare(
                session,
                params,
                ex,
                _selected_units(session, args),
                args.baseline_dir,
            )
        )
        _publish_auto_unmixing(args, params, session.work_dir)
        _publish_indicator_kinetics(args, params, session.work_dir)
    elif args.command == "silo-dispatch":
        files = silo_solve.dispatch(session, params, args.machines, ex)
        _print([str(f) for f in files])
    elif args.command == "silo-collect":
        _print(
            silo_collect.collect(
                session,
                params,
                ex,
                update_table=not args.no_table_update,
                baseline_dir=args.baseline_dir,
            )
        )
    elif args.command == "silo-spots":
        from .pipeline.silo_spots import annotate_spots

        _print(
            annotate_spots(
                session,
                params,
                baseline_dir=args.baseline_dir,
                verbose=ex.verbose,
                workers=ex.workers,
            )
        )
    return 0
