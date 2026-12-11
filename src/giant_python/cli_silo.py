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
import json
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING

from .models.params import SiloExecution, SiloParams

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
        "repeated, and applies after --params.",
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
        "moving median and baseline fit, or the F0 network's baselines "
        "(no surround, bootstrap null, min-source-event-rate 2 for seeds "
        "below peak-th + 2, network baseline times one gain per pixel, "
        "calibrated event penalty lam_z 1.5 with the noise law's SD; "
        "--set lam_z=0 gives the fixed penalty lam). "
        "Default: network with --baseline-dir or --f0-ckpt, median "
        "otherwise.",
    )
    g.add_argument(
        "--peak-th",
        type=float,
        default=None,
        help="Seed threshold, robust SDs (MATLAB peakth; default 3; 8 was "
        "the network baseline's default until 2026-11-28).",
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
        "with fewer kinetics-test events per minute (default 0, off; 2 "
        "with the network's baseline). --peak-th 8 "
        "--min-source-event-rate 0 gives the network's defaults before "
        "2026-11-28.",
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
        If a --set item lacks =, or a field name is not a SiloParams field.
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
    known = {f.name for f in fields(SiloParams)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown SiloParams fields: {sorted(unknown)}")
    return SiloParams(**values)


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


def _session(args: argparse.Namespace) -> SiloSession:
    """Open the session of the command's trial table and folders.

    Dispatch and collect need neither registered movies nor raw data.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.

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
    params = params_from_args(args)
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
            )
        )
        return 0
    session = _session(args)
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
            )
        done = silo.localize(session, params, ex, units, args.baseline_dir)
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
        _print(
            silo.prepare(
                session,
                params,
                ex,
                _selected_units(session, args),
                args.baseline_dir,
            )
        )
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
