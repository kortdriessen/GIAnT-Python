"""CLI for SLAP2 registration, annotation and band extraction.

giant trial-table builds a SLAP2 session's trial table;
giant register registers raster recordings (MultiRoiRegistration) and
computes each trial's summary statistics; giant reg-stats computes them
for trials registered earlier (GIAnT-MATLAB's included);
giant silo extracts sources from them (raster SILo; its stages also run
on their own as giant silo-localize, silo-plan, silo-prepare,
silo-dispatch, silo-solve and silo-collect, see
:mod:`giant_python.cli_silo`); giant annotate loads or draws ROIs;
giant extract runs BandSILo.
All delegate to the public workflow services with separate scientific,
execution and annotation options. GUI imports occur only when needed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import numpy.typing as npt

from .cli_silo import SILO_COMMANDS, add_silo_commands, run_silo_command
from .cli_spine import SPINE_COMMANDS, add_spine_commands, run_spine_command
from .models.params import (
    AnnotationOptions,
    BandSiloParams,
    ExecutionOptions,
    MultiRoiRegistrationParams,
)


def _add_silo_options(parser: argparse.ArgumentParser) -> None:
    """Attach the shared source-extraction options to a subparser."""
    for name, kind, help_text in (
        (
            "decay_tau_s",
            float,
            "Shared localization and trace decay time in seconds.",
        ),
        (
            "trace_beta_fraction",
            float,
            "Trial-relative nonnegative event penalty.",
        ),
        ("trace_max_iter", int, "Maximum iterations per transient fit stage."),
        ("trace_tolerance", float, "Transient optimizer tolerance."),
        (
            "trace_event_threshold",
            float,
            "Absolute event threshold for debias support.",
        ),
        (
            "random_seed",
            int,
            "Nonnegative seed for the localization motion order.",
        ),
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=kind,
            default=getattr(BandSiloParams, name),
            help=help_text,
        )
    parser.add_argument(
        "--trace-debias",
        action="store_true",
        help="Refit selected transient events without the L1 penalty.",
    )
    parser.add_argument(
        "--z-tol",
        type=float,
        default=BandSiloParams.z_tol,
        help="Z tolerance for motion-bin selection in microns (default: 1.5).",
    )
    parser.add_argument(
        "--microscope",
        choices=("slap2",),
        default="slap2",
        help="Acquisition type (currently only SLAP2 band is implemented).",
    )
    parser.add_argument(
        "--scan-mode",
        choices=("band",),
        default="band",
        help="Supported scan mode.",
    )
    parser.add_argument(
        "--draw-user-rois",
        action="store_true",
        help="Prompt for / use manual user ROIs.",
    )
    interactive = parser.add_mutually_exclusive_group()
    interactive.add_argument(
        "--interactive",
        dest="interactive",
        action="store_true",
        default=None,
        help="Force the ROI-drawing GUI when annotations are missing.",
    )
    interactive.add_argument(
        "--headless",
        dest="interactive",
        action="store_false",
        default=None,
        help="Never open a GUI; fail fast if annotations are missing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-stage status messages and progress bars.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=ExecutionOptions.max_workers,
        help="Positive worker count (default: 6).",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Positive debug trial limit per DMD (default: all trials).",
    )


def _add_register_options(parser: argparse.ArgumentParser) -> None:
    """Attach the registration options to a subparser."""
    defaults = MultiRoiRegistrationParams
    for name, kind, help_text in (
        ("align_hz", float, "Rate of the registered frames (default: 80)."),
        ("maxshift", int, "Largest motion in pixels (default: 40)."),
        ("clip_shift", int, "Smallest search radius per frame (default: 5)."),
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=kind,
            default=getattr(defaults, name),
            help=help_text,
        )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-register trials whose outputs exist.",
    )
    movie = parser.add_mutually_exclusive_group()
    movie.add_argument(
        "--tif",
        dest="save_tif",
        action="store_true",
        help="Save registered movies as TIFF, as GIAnT-MATLAB does, instead "
        "of deflated HDF5 (the default).",
    )
    movie.add_argument(
        "--h5",
        dest="save_tif",
        action="store_false",
        help="Save registered movies as deflated HDF5 (the default).",
    )
    parser.set_defaults(save_tif=defaults.save_tif)
    comp = parser.add_mutually_exclusive_group()
    comp.add_argument(
        "--compensate-online",
        dest="compensate_online",
        action="store_true",
        help="Undo the online motion correction line by line (the default).",
    )
    comp.add_argument(
        "--no-compensate-online",
        dest="compensate_online",
        action="store_false",
        help="Keep the online motion correction in the registration's "
        "motion, as GIAnT-MATLAB does by default.",
    )
    parser.set_defaults(compensate_online=defaults.compensate_online)
    parser.add_argument(
        "--schedule",
        choices=("sequential", "grow"),
        default=MultiRoiRegistrationParams.schedule,
        help="'sequential' (MATLAB's frame loop, default) or 'grow' "
        "(batched growth from seed frames, experimental).",
    )
    parser.add_argument(
        "--polish",
        action="store_true",
        help="With --schedule grow: rematch every frame to the final template.",
    )
    parser.add_argument(
        "--device",
        default=ExecutionOptions.device,
        help="'auto' (default), 'cpu', 'cuda' or 'cuda:N'.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=ExecutionOptions.max_workers,
        help="Parallel trials on the CPU (default: 6).",
    )
    parser.add_argument(
        "--gpu-workers",
        type=int,
        default=ExecutionOptions.gpu_workers,
        help="Trials registered at once on one CUDA device, each in its "
        "own process sharing the device's memory (default: 1).",
    )
    parser.add_argument(
        "--mps",
        choices=("auto", "on", "off"),
        default=ExecutionOptions.gpu_mps,
        help="With several --gpu-workers: share the device through "
        "NVIDIA's Multi-Process Service, so that the workers' calls run "
        "side by side instead of taking turns. 'auto' (default) starts a "
        "daemon for this run where that works and goes on without it "
        "otherwise; 'on' requires it; 'off' never starts it. With 'auto', "
        "the fallback reason is logged at INFO (shown with --verbose) "
        "on non-Linux systems, when the control program is missing or "
        "when several CUDA devices are visible (CUDA_VISIBLE_DEVICES "
        "chooses one), or at WARNING if the installed service fails to "
        "start or serve the GPU. The results are the same.",
    )
    parser.add_argument(
        "--no-stats",
        dest="stats",
        action="store_false",
        help="Do not compute the trials' summary statistics "
        "(<stem>_REGSTATS-<hz>Hz.h5 next to each movie).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress messages.",
    )


def _add_reg_stats_command(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """``giant reg-stats``: statistics of registered trials."""
    stats = subparsers.add_parser(
        "reg-stats",
        help="Summary statistics of registered trials (registration computes them for new ones).",
    )
    stats.add_argument("trial_table", help="Path to trial_table.h5.")
    stats.add_argument(
        "--out",
        default=None,
        help="Folder for the statistics files (default: next to each registered movie).",
    )
    stats.add_argument(
        "--datadr",
        default=None,
        help="Raw-data folder, if it moved since the table was written.",
    )
    stats.add_argument(
        "--moco",
        default=None,
        help="Motion-correction folder (default: <savedr>/motion_correction).",
    )
    stats.add_argument(
        "--device",
        default="auto",
        help="'auto' (default), 'cpu', 'cuda' or 'cuda:N'.",
    )
    stats.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel trials on the CPU (default: 1).",
    )
    stats.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute statistics that are up to date.",
    )
    for name in ("paths", "trials"):
        stats.add_argument(
            f"--{name}",
            type=lambda v: [int(x) for x in v.split(",") if x],
            default=None,
            help=f"One-based {name}, comma-separated (default: all).",
        )
    stats.add_argument("--verbose", action="store_true", help="Print progress messages.")


def build_parser() -> argparse.ArgumentParser:
    """Build the giant argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with trial-table, register, reg-stats,
        annotate, extract, the SILo subcommands (silo,
        silo-localize, silo-plan, silo-prepare,
        silo-dispatch, silo-solve, silo-collect) and
        view. Each
        subcommand stores its command name in the parsed namespace.
    """
    parser = argparse.ArgumentParser(prog="giant")
    subparsers = parser.add_subparsers(dest="command")

    table = subparsers.add_parser("trial-table", help="Build a SLAP2 session's trial_table.h5.")
    table.add_argument("dat_dir", help="Folder with the session's .dat and .meta files.")
    table.add_argument(
        "--save-dir",
        default=None,
        help="Where trial_table.h5 is written (default: dat_dir).",
    )
    table.add_argument(
        "--max-duration-s",
        type=float,
        default=None,
        help="Keep only the first seconds of the session.",
    )

    register = subparsers.add_parser("register", help="Register SLAP2 raster recordings.")
    register.add_argument("trial_table", help="Path to trial_table.h5.")
    _add_register_options(register)
    _add_reg_stats_command(subparsers)

    annotate = subparsers.add_parser("annotate", help="Draw / save user ROIs (standalone step).")
    annotate.add_argument("trial_table", help="Path to trial_table.h5.")
    _add_silo_options(annotate)

    extract = subparsers.add_parser("extract", help="Run source extraction.")
    extract.add_argument("trial_table", help="Path to trial_table.h5.")
    _add_silo_options(extract)

    add_silo_commands(subparsers)
    add_spine_commands(subparsers)
    _add_view_command(subparsers)
    _add_annotate_raster_command(subparsers)
    _add_export_f0_command(subparsers)
    _add_export_f0_injected_command(subparsers)
    _add_export_f0_layout_command(subparsers)
    return parser


def _add_export_f0_command(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """``giant export-f0``: F0 network training data from a SILo run."""
    from .export.f0_training import add_arguments

    export = subparsers.add_parser(
        "export-f0",
        help="Write training data for the SLAP2 F0 network (movie and "
        "SILo's fitted activity per trial, slap2-f0's format) from a "
        "giant silo run.",
    )
    add_arguments(export)


def _cmd_export_f0(args: argparse.Namespace) -> int:
    """Handle giant export-f0.

    Returns
    -------
    int
        Exit code of the export.
    """
    from .export.f0_training import run_command

    return run_command(args)


def _add_export_f0_injected_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """``giant export-f0-injected``: the GFP kind of the F0 training data."""
    from .export.f0_injected import add_arguments

    export = subparsers.add_parser(
        "export-f0-injected",
        help="Write the GFP kind of the SLAP2 F0 network's training data: "
        "a registered copy with injected events, whose activity is the "
        "injected photons as drawn (no SILo run).",
    )
    add_arguments(export)


def _cmd_export_f0_injected(args: argparse.Namespace) -> int:
    """Handle giant export-f0-injected.

    Returns
    -------
    int
        Exit code of the export.
    """
    from .export.f0_injected import run_command

    return run_command(args)


def _add_export_f0_layout_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """``giant export-f0-layout``: raster layouts for the F0 simulator."""
    from .export.f0_layout import add_arguments

    export = subparsers.add_parser(
        "export-f0-layout",
        help="Write each registered trial's raster layout, frame times, "
        "motion and single-photon pulse statistics, which the SLAP2 F0 "
        "network's simulator forms its frames with.",
    )
    add_arguments(export)


def _cmd_export_f0_layout(args: argparse.Namespace) -> int:
    """Handle giant export-f0-layout.

    Returns
    -------
    int
        Exit code of the export.
    """
    from .export.f0_layout import run_command

    return run_command(args)


def _add_view_command(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """``giant view``: a browser viewer of SILo runs."""
    from .viewer.server import add_arguments

    view = subparsers.add_parser(
        "view",
        help="Inspect SILo runs in the browser: activity images with "
        "their sources, and the aligned movie with the fitted activity "
        "and the residual.",
    )
    add_arguments(view)


def _cmd_view(args: argparse.Namespace) -> int:
    """Handle giant view.

    Returns
    -------
    int
        Exit code of the viewer server.
    """
    from .viewer.server import serve

    return serve(args)


def _add_annotate_raster_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """``giant annotate-raster``: soma and plain ROIs of a raster session."""
    from .annotator.server import add_arguments

    annotate = subparsers.add_parser(
        "annotate-raster",
        help="Draw soma ROIs and plain ROIs of a registered raster session "
        "in the browser, on images of the whole session; writes the "
        "annotations.h5 that giant silo reads.",
    )
    add_arguments(annotate)


def _cmd_annotate_raster(args: argparse.Namespace) -> int:
    """Handle giant annotate-raster.

    Returns
    -------
    int
        Exit code of the annotator server.
    """
    from .annotator.server import serve

    return serve(args)


def _options_from_args(
    args: argparse.Namespace,
) -> tuple[BandSiloParams, ExecutionOptions, AnnotationOptions]:
    """Build independent science, execution and annotation configuration.

    Returns
    -------
    tuple[BandSiloParams, ExecutionOptions, AnnotationOptions]
        The scientific parameters, the execution options and the
        annotation options, from the parsed arguments.
    """
    return (
        BandSiloParams(
            z_tol=args.z_tol,
            decay_tau_s=args.decay_tau_s,
            trace_beta_fraction=args.trace_beta_fraction,
            trace_max_iter=args.trace_max_iter,
            trace_tolerance=args.trace_tolerance,
            trace_debias=args.trace_debias,
            trace_event_threshold=args.trace_event_threshold,
            random_seed=args.random_seed,
        ),
        ExecutionOptions(
            max_workers=args.max_workers,
            verbose=args.verbose,
            max_trials=args.max_trials,
        ),
        AnnotationOptions(
            enabled=args.draw_user_rois or args.command == "annotate",
            interactive=args.interactive,
        ),
    )


def _cmd_annotate(
    args: argparse.Namespace,
) -> int:
    """Handle giant annotate (standalone ROI annotation).

    Returns
    -------
    int
        Exit code (0).
    """
    from .pipeline.annotate import annotate_rois

    params, execution, annotations = _options_from_args(args)
    annotate_rois(
        args.trial_table,
        params,
        microscope=args.microscope,
        scan_mode=args.scan_mode,
        execution=execution,
        annotations=annotations,
    )
    return 0


def _cmd_trial_table(args: argparse.Namespace) -> int:
    """Handle giant trial-table (buildTrialTableSLAP2).

    Returns
    -------
    int
        Exit code (0).
    """
    from .pipeline.trial_table import build_trial_table_slap2

    build_trial_table_slap2(args.dat_dir, args.save_dir, max_duration_s=args.max_duration_s)
    return 0


def _cmd_register(args: argparse.Namespace) -> int:
    """Handle giant register (MultiRoiRegistration).

    Returns
    -------
    int
        Exit code: 1 if any trial's registration raised, else 0.
    """
    import logging

    from .io.trial_table import read_trial_table
    from .pipeline.register import recorded_cells, register_multiroi

    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    fields = register_multiroi(
        args.trial_table,
        MultiRoiRegistrationParams(
            align_hz=args.align_hz,
            maxshift=args.maxshift,
            clip_shift=args.clip_shift,
            overwrite_existing=args.overwrite,
            save_tif=args.save_tif,
            compensate_online=args.compensate_online,
            schedule=args.schedule,
            polish=args.polish,
        ),
        execution=ExecutionOptions(
            max_workers=args.max_workers,
            verbose=args.verbose,
            device=args.device,
            gpu_workers=args.gpu_workers,
            gpu_mps=args.mps,
        ),
        stats=args.stats,
    )
    present = recorded_cells(read_trial_table(args.trial_table).filename)
    return _report_registration(fields, present)


def _cmd_reg_stats(args: argparse.Namespace) -> int:
    """Handle giant reg-stats; nonzero if a trial failed.

    Returns
    -------
    int
        Exit code: 1 if any trial failed, else 0.
    """
    import logging

    from .pipeline.reg_stats import reg_stats

    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    results = reg_stats(
        args.trial_table,
        args.out,
        datadr=args.datadr,
        moco=args.moco,
        device=args.device,
        max_workers=args.max_workers,
        overwrite=args.overwrite,
        paths=args.paths,
        trials=args.trials,
    )
    failed = [r for r in results if r["error"] is not None]
    print(f"giant reg-stats: {len(results) - len(failed)} of {len(results)} trials written.")
    for r in failed:
        print(f"  failed: {r['out']}: {r['error']}")
    return 1 if failed else 0


def _report_registration(fields: dict, present: npt.ArrayLike) -> int:
    """Summarize register_multiroi's outcome; nonzero if a trial raised.

    Trials flagged registrationFailed (too much motion, or too few
    frames with samples) have outputs and are listed; SILo skips them.
    Trials whose registration raised have no outputs (empty filenames).
    Cells of a ragged table without a recording are listed apart.

    Parameters
    ----------
    fields : dict
        What register_multiroi returned.
    present : ndarray of bool
        Which cells of the table name a recording.

    Returns
    -------
    int
        Exit code: 1 if any trial raised, else 0.
    """
    import numpy as np

    failed = np.asarray(fields["registration_failed"], dtype=bool)
    present = np.asarray(present, dtype=bool)
    unnamed = np.asarray(fields["fn_adata"], dtype=object) == ""
    raised = unnamed & present
    flagged = failed & ~unnamed

    def trials(mask: npt.ArrayLike) -> str:
        """Return trial t (path d) for each selected trial.

        Returns
        -------
        str
            The selected trials, comma-separated, one-based.
        """
        return ", ".join(f"trial {t + 1} (path {d + 1})" for d, t in zip(*np.nonzero(mask)))

    print(f"giant register: {(~unnamed).sum()} of {present.sum()} trials registered.")
    if not present.all():
        print(f"No recording (skipped): {trials(~present)}")
    if flagged.any():
        print(f"registrationFailed (excluded by SILo): {trials(flagged)}")
    if raised.any():
        print(
            f"Registration raised, no outputs (see the log): {trials(raised)}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    """Handle giant extract (source extraction).

    Returns
    -------
    int
        Exit code (0).
    """
    from .pipeline.extract import extract_sources

    params, execution, annotations = _options_from_args(args)
    extract_sources(
        args.trial_table,
        params,
        microscope=args.microscope,
        scan_mode=args.scan_mode,
        execution=execution,
        annotations=annotations,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the giant console script.

    Dispatches trial-table, register, annotate, extract
    and the SILo commands to their workflow services.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments (defaults to sys.argv[1:]).

    Returns
    -------
    int
        Process exit code (2 when no subcommand is given).

    Raises
    ------
    SystemExit
        Invalid options and unsupported workflows print an argparse error
        and exit with code two, without claiming the operation succeeded.
    """  # noqa: DOC502
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "trial-table": _cmd_trial_table,
        "register": _cmd_register,
        "reg-stats": _cmd_reg_stats,
        "annotate": _cmd_annotate,
        "extract": _cmd_extract,
        "view": _cmd_view,
        "annotate-raster": _cmd_annotate_raster,
        "export-f0": _cmd_export_f0,
        "export-f0-injected": _cmd_export_f0_injected,
        "export-f0-layout": _cmd_export_f0_layout,
    }
    handlers.update({name: run_silo_command for name in SILO_COMMANDS})
    handlers.update({name: run_spine_command for name in SPINE_COMMANDS})
    if args.command is None:
        parser.print_help()
        return 2
    try:
        return handlers[args.command](args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
