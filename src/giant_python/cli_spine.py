"""``giant spine``: spine-size readout from a SILo run.

giant spine readout RUN_DIR --table TABLE [--baseline-dir DIR --moco-dir
DIR] reads out every source's (and user ROI's) size in every trial and
writes a spine_summary_<key>.h5 file (:mod:`giant_python.spine`),
with the trend tests of the normalized sizes;
giant spine images only builds the network's per-trial F0 images (the
slow part), which readout then reuses from its cache. giant spine
view shows summaries in the browser (and writes marks), giant spine
export-html writes one self-contained page of a summary.
"""

from __future__ import annotations

import argparse
import json
import sys

SPINE_COMMANDS = ("spine",)


def _add_common(p: argparse.ArgumentParser) -> None:
    """Options shared by the spine commands."""
    p.add_argument("run_dir", help="Folder with experiment_summary.h5 (a SILo run).")
    p.add_argument("--table", required=True, help="The session's trial_table.h5.")
    p.add_argument(
        "--baseline-dir",
        default=None,
        help="Folder of the F0 network's <stem>_BASELINE-80Hz.h5 files.",
    )
    p.add_argument(
        "--moco-dir",
        default=None,
        help="Motion-correction folder the baselines were predicted from "
        "(its ALIGNMENTDATA files give the discarded frames).",
    )
    p.add_argument("--out-dir", required=True, help="Folder of the outputs.")
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Cache of the network's F0 images (default <out-dir>/cache).",
    )
    p.add_argument(
        "--paths",
        default=None,
        help="Imaging paths, e.g. 1,2 (default: all in the run).",
    )
    p.add_argument(
        "--trim-s",
        type=float,
        default=1.0,
        help="Seconds left out at each end of a trial (default 1).",
    )
    p.add_argument(
        "--align-hz",
        type=float,
        default=None,
        help="Frame rate of the registered movies (default: the run's alignHz, else 80).",
    )
    p.add_argument(
        "--motion-thresh",
        type=float,
        default=None,
        help="SiLo's motion threshold for discarded frames (default: the "
        "run's motionThresh, else 2).",
    )
    p.add_argument(
        "--discard-initial-s",
        type=float,
        default=None,
        help="Seconds discarded at the start of each trial (default: the "
        "run's discardInitial_s, else 0).",
    )
    p.add_argument(
        "--affine-base",
        type=int,
        choices=(0, 1),
        default=None,
        help="Index base of the run's affine trial maps: 0 (GIAnT-Python) "
        "or 1 (GIAnT-MATLAB); needed only for affine alignment.",
    )
    p.add_argument(
        "--gain-work-dir",
        default=None,
        help="Work folder of a run with the 'gain' baseline mode (N1): adds "
        "the network's F0 rescaled by the solver's per-pixel gains.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes for the network's per-trial F0 images and "
        "(readout) the permutations (default: up to 8; at most 61 on "
        "Windows; 1: all in this process; results do not depend on it).",
    )
    p.add_argument("--quiet", action="store_true", help="No progress lines.")


def _workers(asked: int | None) -> int:
    """Return the workers a spine command asks the readout for.

    Returns
    -------
    int
        The number given, else the default (up to 8, one per CPU;
        :func:`~giant_python.spine.parallel.n_workers`).
    """
    if asked is not None:
        return asked
    from .spine.parallel import n_workers

    return n_workers(None)


def add_spine_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add giant spine and its subcommands."""
    spine = subparsers.add_parser("spine", help="Spine-size readout from a SILo run.")
    sub = spine.add_subparsers(dest="spine_command")
    readout = sub.add_parser(
        "readout",
        help="Read out sizes in fixed windows; write spine_summary_<key>.h5.",
    )
    _add_common(readout)
    readout.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite an output that exists with the same key.",
    )
    readout.add_argument(
        "--unimaged-frac",
        type=float,
        default=0.5,
        help="Pixels below this share of their usual level (75th percentile "
        "over trials, each trial scaled for the field's brightness) in "
        "every mean channel, connected to a trial's missing pixels or the "
        "frame's border, count as not imaged in that trial and are left out "
        "(default 0.5; 0: off).",
    )
    readout.add_argument(
        "--unimaged-dilate",
        type=int,
        default=1,
        help="Pixels added around each trial's not-imaged band (default 1).",
    )
    readout.add_argument(
        "--unimaged-max-share",
        type=float,
        default=0.25,
        help="A trial whose dark band would cover more than this share of "
        "its imaged pixels gets nothing left out, with a note (default "
        "0.25).",
    )
    readout.add_argument(
        "--min-window",
        type=float,
        default=0.5,
        help="Sources whose window keeps less than this share of their "
        "footprint weight get NaN sizes (default 0.5).",
    )
    readout.add_argument(
        "--n-perm",
        type=int,
        default=20000,
        help="Random trial orders per source for the trend tests' p-values "
        "(default 20000; 0: statistics only).",
    )
    readout.add_argument(
        "--fdr-q",
        type=float,
        default=0.1,
        help="FDR level of the trend tests' counts (default 0.1).",
    )
    readout.add_argument(
        "--min-change",
        type=float,
        default=0.1,
        help="Smallest relative change beyond the shared trend that makes a "
        "call, with q <= --fdr-q (default 0.1).",
    )
    readout.add_argument(
        "--max-brief",
        type=int,
        default=3,
        help="Longest run of trials in the brief-change test (default 3).",
    )
    readout.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Seed of the random trial orders (default 1).",
    )
    images = sub.add_parser(
        "images",
        help="Only build the network's per-trial F0 images (cached).",
    )
    _add_common(images)
    from .spine.view import export, server

    view = sub.add_parser(
        "view",
        help="Inspect spine_summary files in the browser and mark spines.",
    )
    server.add_arguments(view)
    exp = sub.add_parser(
        "export-html",
        help="Write one self-contained page of a spine_summary file.",
    )
    export.add_arguments(exp)


def run_spine_command(args: argparse.Namespace) -> int:
    """Run a giant spine subcommand; print a JSON report.

    Returns
    -------
    int
        Process exit code (0 on success).

    Raises
    ------
    ValueError
        If no valid spine subcommand is given, or images is run without
        --baseline-dir.
    """
    from .spine.pipeline import make_spine_summary

    if args.spine_command == "view":
        from .spine.view.server import serve

        return serve(args)
    if args.spine_command == "export-html":
        from .spine.view.export import export_html_from_args

        return export_html_from_args(args)
    if args.spine_command not in ("readout", "images"):
        raise ValueError("give a spine subcommand: readout, images, view or export-html")
    if args.spine_command == "images" and args.baseline_dir is None:
        raise ValueError("giant spine images needs --baseline-dir")
    paths = [int(x) for x in args.paths.split(",") if x.strip()] if args.paths else None

    def say(msg: str) -> None:
        """Print a progress line to stderr."""
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    report = make_spine_summary(
        args.run_dir,
        args.table,
        args.out_dir,
        baseline_dir=args.baseline_dir,
        moco_dir=args.moco_dir,
        paths=paths,
        trim_s=args.trim_s,
        align_hz=args.align_hz,
        motion_thresh=args.motion_thresh,
        discard_initial_s=args.discard_initial_s,
        cache_dir=args.cache_dir,
        overwrite=getattr(args, "overwrite", False),
        images_only=args.spine_command == "images",
        affine_base=args.affine_base,
        gain_work_dir=args.gain_work_dir,
        unimaged_frac=getattr(args, "unimaged_frac", 0.5),
        unimaged_dilate=getattr(args, "unimaged_dilate", 1),
        unimaged_max_share=getattr(args, "unimaged_max_share", 0.25),
        min_window=getattr(args, "min_window", 0.5),
        n_perm=getattr(args, "n_perm", 20000),
        fdr_q=getattr(args, "fdr_q", 0.1),
        max_brief=getattr(args, "max_brief", 3),
        min_change=getattr(args, "min_change", 0.1),
        seed=getattr(args, "seed", 1),
        workers=_workers(getattr(args, "workers", None)),
        progress=say,
    )
    print(json.dumps(report, indent=1, default=str))
    return 0
