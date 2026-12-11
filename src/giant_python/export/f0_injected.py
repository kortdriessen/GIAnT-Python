"""GFP kind of the F0 network's training data.

Trials of a copy with injected events, whose activity is the injected
photons as drawn.

A copy made by :func:`giant_python.simulation.injection.inject_session`
and registered (giant register) holds the original recording plus
injected events. Its activity here is the copy's raw samples minus the
original's, formed into the copy's registered 80 Hz frames exactly as
registration forms the movie (kernel ceil(line rate / alignHz) lines,
resampling weights from channel 0's valid samples), so that movie -
activity is the original recording on the copy's grid, noise included:
the training target is the recording itself and the injected events are in
the input only. No SILo run is involved.

Per trial the file has the layout of :mod:`~giant_python.export.
f0_training` (slap2-f0's reader reads it unchanged), with:

* activity: the drawn injected photons at every pixel of the crop
  (activity channel; zero in other written channels);
* activity_expected (expected=True): the noiseless expectation of
  this trial's events (footprints rebuilt from the truth; image footprints
  cannot be and are refused);
* mask/footprint_support: pixels within each injected footprint's radius
  plus sqrt(2) px (bilinear interpolation); sources/peak_row, _col:
  each footprint's peak pixel;
* attributes kind = gfp_injected, injectionTruth,
  originalTrial, injectedSources, injectedEvents,
  movieDtLines (the kernel) and, with the expectation,
  drawnOverExpected (summed photons over frames whose kernel stays in
  the trial; 1 within Poisson noise). The SILo QC attributes are NaN.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from .. import __version__
from ..io.slap2_raster import RasterLayout
from ..viewer.trial import Session
from .f0_training import (
    EXPORTER,
    NO_KERNEL,
    NO_QC,
    ExportOptions,
    TrialJob,
    TrialSkipped,
    _arrays,
    _attr_value,
    _check_channels,
    _check_options,
    _crop_box,
    _frame_arrays,
    _load,
    _record,
    _remove_unscheduled,
    _write,
    write_summary,
)

if TYPE_CHECKING:
    from ..simulation.injection import GaussianFootprint, InjectionSettings

KIND = "gfp_injected"


def _injection_settings(truth: dict) -> InjectionSettings:
    """Build the truth's :class:`~giant_python.simulation.injection.InjectionSettings`.

    Returns
    -------
    InjectionSettings
        The injection settings recorded in truth["settings"].
    """
    from ..simulation import injection as inj

    return inj.InjectionSettings(**{
        k: tuple(v) if isinstance(v, list) else v for k, v in truth["settings"].items()
    })


def injected_footprints(truth_path: dict, need_model: bool) -> list[GaussianFootprint | None]:
    """Each injected source's footprint, rebuilt from the truth's recorded parameters (Gaussians).

    With need_model an image footprint, which the truth keeps only as a
    sampled patch, is refused.

    Returns
    -------
    list[GaussianFootprint | None]
        One footprint per injected source; None for a non-Gaussian footprint when
        need_model is not set.

    Raises
    ------
    ValueError
        If need_model is set and a footprint is not a Gaussian.
    """
    from ..simulation import injection as inj

    out = []
    for prm in truth_path["footprint"]["params"]:
        kind = prm.get("kind")
        if kind == "gaussian":
            sr, sc = (float(v) for v in prm["sigma_rc"])
            out.append(
                inj.GaussianFootprint(
                    sigma_px=sr,
                    radius_sigmas=float(prm["radius_px"]) / max(sr, sc),
                    sigma_c_px=sc,
                )
            )
        elif need_model:
            raise ValueError(
                f"footprint kind {kind!r} cannot be rebuilt from the truth: "
                "export without --expected"
            )
        else:
            out.append(None)
    return out


def kernel_lines(layout: RasterLayout, align_hz: float) -> int:
    """Return the registration's frame kernel in lines.

    The kernel is ceil(line rate / alignHz)
    (:func:`giant_python.registration.multiroi.open_trial`).

    Returns
    -------
    int
        The frame kernel, in lines.
    """
    return math.ceil((1.0 / layout.line_period_s) / float(align_hz))


def injected_frames(
    truth: dict,
    settings: InjectionSettings,
    copy_alignment: str | Path,
    d: int,
    t: int,
    flat: np.ndarray,
    ds_lines: np.ndarray,
    align_hz: float,
    device: str = "cpu",
    expected: bool = False,
    copy_raw: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int] | None, int]:
    """Return the injected photons of path d, original trial t, as drawn.

    The photons as drawn (copy minus original raw samples) and, with
    expected, their noiseless expectation (this trial's events), formed
    into the copy's registered frames as registration forms the movie (kernel
    :func:`kernel_lines`, resampling weights from channel 0's valid
    samples) at the frame lines ds_lines, read at full-frame pixels
    flat. Returns (drawn, expected or None, grid, dt): (frames,
    pixels) float32 arrays, the frame grid (rows, cols) and the
    kernel in lines.

    Returns
    -------
    drawn : np.ndarray
        The injected photons as drawn, (frames, pixels) float32.
    expected : np.ndarray or None
        Their noiseless expectation, (frames, pixels) float32; None unless expected.
    grid : tuple[int, int] or None
        The registered frame grid (rows, cols); None when no frame was formed.
    dt : int
        The registration's frame kernel in lines.
    """
    from ..io.slap2_raster import (
        INVALID_SAMPLE,
        raster_layout,
        read_raster_samples,
    )
    from ..simulation import injection as inj
    from ..simulation.render import iter_registered_frames

    detail = truth["paths"][d]["trials_detail"][t]
    data_dir = Path(truth["origin"]["data_dir"])
    # the copy's raw files where the copy is now (default: where injection
    # wrote them)
    copy_dir = Path(copy_raw or truth["origin"]["copy_dir"])
    layout = raster_layout(data_dir / detail["filename"])
    copy = replace(
        layout,
        files=tuple(str(copy_dir / Path(f).name) for f in layout.files),
    )
    dt = kernel_lines(layout, align_hz)
    times = np.asarray(ds_lines, np.int64)
    # only the cycles the frames' kernels reach (as expected_frames reads)
    pl = layout.lines_per_cycle
    reach = max(3 * dt, pl)
    c0 = max(0, (int(times.min()) - reach - 1) // pl)
    c1 = min(layout.num_cycles, (int(times.max()) + reach - 1) // pl + 1)
    ch = settings.channel
    # validity as the copy's registration read it: without the samples
    # behind the DMD curtain where it left them out (see io.slap2_raster)
    from ..registration.outputs import unlit_masked

    orig_all = read_raster_samples(layout, (c0, c1), mask_unlit=unlit_masked(copy_alignment))
    orig = orig_all[ch]
    new = read_raster_samples(copy, (c0, c1))[ch]
    bad = orig == INVALID_SAMPLE
    diff = np.where(bad, 0, new.astype(np.int64) - orig).astype(np.float32)
    del new
    layers = []
    if ch != 0:  # channel 0's valid samples set the resampling weights
        layers.append(np.where(orig_all[0] == INVALID_SAMPLE, INVALID_SAMPLE, 0.0))
    del orig_all
    layers.append(np.where(bad, INVALID_SAMPLE, diff))
    if expected:
        pth = truth["paths"][d]
        ev = pth["events"]
        sel = ev["trial"] == t
        fpk = pth["frame_peak"]
        events = inj.Events(
            ev["source"][sel],
            ev["trial"][sel],
            ev["onset_line"][sel],
            ev["size_class"][sel],
            ev["size"][sel] / fpk[ev["source"][sel]],
        )
        pos = detail["positions_rc"]
        fp = injected_footprints(pth, True)
        lo, hi = (int(v) for v in detail["lines"])
        al_orig = inj.read_alignment(detail["alignment"])
        geo = inj.trial_geometry(layout, al_orig, (lo, hi))
        traces = inj.event_traces(events, pos.shape[0], (lo, hi), layout.line_period_s, settings)
        model = inj.SampleModel(layout, geo, pos, fp, traces, settings.photon_scale)
        exp = np.zeros(orig.shape, np.float32)
        for a in range(c0, c1, 128):
            cyc = np.arange(a, min(c1, a + 128))
            exp[model.slots[:, None], (cyc - c0)[None, :]] = model.expected(cyc).T
        layers.append(np.where(bad, INVALID_SAMPLE, exp))
        del exp
    del orig, diff
    samples = np.stack(layers).astype(np.float32)
    del layers
    first = samples.shape[0] - (2 if expected else 1)  # the drawn layer
    al = inj.read_alignment(copy_alignment)
    out = np.full((samples.shape[0] - first, times.size, flat.size), np.nan, np.float32)
    grid = None
    for idx, frames, _ in iter_registered_frames(copy, samples, c0, al, times, dt, device, 64):
        f = frames.cpu().numpy()[first:]
        grid = (f.shape[2], f.shape[3])
        out[:, idx] = f.reshape(f.shape[0], f.shape[1], -1)[:, :, flat]
    return out[0], (out[1] if expected else None), grid, dt


def _settings(settings: InjectionSettings, alignment_file: str | Path) -> dict:
    """Return the exporter's frame settings for a copy.

    SILo's SLAP2 defaults; channels and frame rate from the trial's
    alignment file; the activity channel is the injected one.

    Returns
    -------
    dict
        The frame settings: num_channels, activity_channel (one-based), motion_thresh,
        discard_initial_s, nan_thresh, ratio, align_hz and photon_scale.
    """
    import h5py

    with h5py.File(alignment_file, "r") as f:
        n_ch = int(np.ravel(f["numChannels"][()])[0])
        hz = float(np.ravel(f["alignHz"][()])[0]) if "alignHz" in f else 80.0
    return {
        "num_channels": n_ch,
        "activity_channel": int(settings.channel) + 1,
        "motion_thresh": 2.0,
        "discard_initial_s": 0.0,
        "nan_thresh": 0.33,
        "ratio": 200.0 / hz,
        "align_hz": hz,
        "photon_scale": float(settings.photon_scale),
    }


def peak_positions(truth_path: dict, pos: np.ndarray) -> np.ndarray:
    """Each injected footprint's peak on the copy's grid (sources, 2).

    The peak is its position pos plus the recorded peak pixel's offset
    from the source (zero for Gaussians; image footprints may peak off centre).

    Returns
    -------
    np.ndarray
        The peak positions on the copy's grid, (sources, 2) float64.
    """
    pos = np.asarray(pos, np.float64).reshape(-1, 2)
    off = np.asarray(truth_path["peak_pixel_rc"], np.float64).reshape(-1, 2) - np.asarray(
        truth_path["positions_rc"], np.float64
    ).reshape(-1, 2)
    prm = truth_path["footprint"]["params"]
    gauss = np.array([q.get("kind") == "gaussian" for q in prm], dtype=bool)
    off[gauss] = 0.0
    return pos + off


def _support(
    pos: np.ndarray, radii: Sequence[float], crop: tuple, valid_crop: np.ndarray
) -> np.ndarray:
    """Crop pixels within each injected source's radius (valid ones).

    Returns
    -------
    np.ndarray
        Boolean mask over the crop, True for valid pixels within any source's radius.
    """
    r0, r1, c0, c1 = crop
    qr, qc = np.mgrid[r0:r1, c0:c1]
    sup = np.zeros(qr.shape, bool)
    for (r, c), rad in zip(np.asarray(pos, np.float64).reshape(-1, 2), radii):
        sup |= np.hypot(qr - r, qc - c) <= rad
    return sup & valid_crop


def _export_trial(
    job: TrialJob,
    truth: dict,
    settings: InjectionSettings,
    t_orig: int,
    device: str,
    expected: bool,
) -> dict:
    """One trial of the GFP kind (see the module's description).

    Returns
    -------
    dict
        The trial's record (as written to the summary), with drawnOverExpected when
        expected is set.

    Raises
    ------
    TrialSkipped
        If the copy's frame grid differs from the movie's.
    """
    st = job.settings
    stack, al, disc, valid = _load(job)
    T, _, R, C = stack.shape
    ach = st["activity_channel"]
    crop = _crop_box(valid)
    r0, r1, c0, c1 = crop
    Y = stack[:, ach - 1].reshape(T, R * C).copy()
    Y[disc] = np.nan
    arrays = _arrays(job, stack, Y, None, None, valid, crop, disc, None)
    del stack
    qr, qc = np.mgrid[r0:r1, c0:c1]
    flat = (qr * C + qc).ravel()
    ds = np.asarray(al["ds_lines"], np.float64)[:T]
    drawn, exp, grid, dt = injected_frames(
        truth,
        settings,
        job.alignment_file,
        job.path,
        t_orig,
        flat,
        ds,
        st["align_hz"],
        device,
        expected,
        job.provenance.get("copy_raw"),
    )
    if tuple(grid) != (R, C):
        raise TrialSkipped(f"copy frames {grid} differ from the movie's {(R, C)}")
    chans = list(job.options.channels or (ach,))
    act = arrays["activity"]
    for i, ch in enumerate(chans):  # every occurrence of the injected one
        if ch == ach:
            act[i] = np.nan_to_num(drawn).reshape(T, r1 - r0, c1 - c0)
    if exp is not None:
        arrays["activity_expected"] = (
            np.nan_to_num(exp).reshape(1, T, r1 - r0, c1 - c0).astype(np.float32)
        )
    pth = truth["paths"][job.path]
    detail = pth["trials_detail"][t_orig]
    pos = np.asarray(detail["positions_copy_rc"], np.float64).reshape(-1, 2)
    vc = valid[r0:r1, c0:c1]
    prm = pth["footprint"]["params"]
    # each footprint's extent plus sqrt(2) px: bilinear interpolation
    # reaches the diagonal neighbours
    radii = [float(q["radius_px"]) + math.sqrt(2.0) for q in prm]
    arrays["mask/footprint_support"] = _support(pos, radii, crop, vc).astype(np.uint8)
    peak = peak_positions(pth, pos)
    pr, pc = np.rint(peak[:, 0]).astype(int), np.rint(peak[:, 1]).astype(int)
    inside = (pr >= r0) & (pr < r1) & (pc >= c0) & (pc < c1)
    arrays["sources/peak_row"] = np.where(inside, pr - r0, -1).astype(np.int32)
    arrays["sources/peak_col"] = np.where(inside, pc - c0, -1).astype(np.int32)
    arrays.update(_frame_arrays(al, disc, Y, valid))
    q = _record(job, T, crop, valid, None, dict(NO_KERNEL), dict(NO_QC), disc)
    ev = truth["paths"][job.path]["events"]
    q.update(
        kind=KIND,
        nSources=int(pos.shape[0]),
        injectedSources=int(pos.shape[0]),
        injectedEvents=int(np.sum(ev["trial"] == t_orig)),
        originalTrial=int(t_orig),
        injectionTruth=str(job.provenance.get("truth", "")),
        movieDtLines=dt,
        labeledPixels=int((arrays["mask/labeled"].astype(bool) & vc).sum()),
    )
    if exp is not None:
        # frames whose kernel stays inside the trial: elsewhere the drawn
        # photons may include a neighbouring injected trial of the file,
        # which activity_expected (this trial's events) does not model
        lo, hi = (int(v) for v in detail["lines"])
        reach = max(3 * dt, int(job.lines_per_cycle or 0))
        inner = (ds - reach > lo) & (ds + reach < hi)
        ok = np.isfinite(drawn) & np.isfinite(exp) & (~disc & inner)[:, None]
        e = float(exp[ok].sum())
        q["drawnOverExpected"] = float(drawn[ok].sum()) / e if e > 0 else np.nan
    attrs = {k: _attr_value(v) for k, v in q.items() if k != "file"}
    _write(job, arrays, attrs)
    return q


def _reconcile(
    out_dir: Path,
    d: int,
    present: Sequence[int],
    summary: dict,
    label: str,
    log: Callable[[str], None],
) -> None:
    """Remove the path's earlier trial files a default export does not write.

    The reader finds files, not summaries; record them.
    """
    jobs = [SimpleNamespace(out_file=out_dir / f"Path{d}" / f"trial_{k:03d}.h5") for k in present]
    removed = _remove_unscheduled(out_dir, d, jobs)
    if removed:
        summary.setdefault("removed", {})[f"Path{d}"] = removed
        log(
            f"[export-f0-injected] {label} path {d}: removed earlier files "
            f"of trials not exported now: {', '.join(removed)}"
        )


def _run_trial(
    job: TrialJob,
    truth: dict,
    settings: InjectionSettings,
    t_orig: int,
    device: str,
    expected: bool,
) -> dict:
    """One trial's record.

    The record has error instead when the trial was not exported; a
    failed trial loses its earlier file.

    Returns
    -------
    dict
        The trial's record, with seconds when exported or error when not.
    """
    t0 = time.time()
    try:
        q = _export_trial(job, truth, settings, t_orig, device, expected)
        q["seconds"] = round(time.time() - t0, 1)
    except (TrialSkipped, OSError, ValueError, KeyError) as exc:
        q = {"path": job.path, "trial": job.trial, "error": str(exc)}
        if job.out_file.exists():
            job.out_file.unlink()
            q["error"] += "; the earlier file was removed"
    return q


def _selection(options: ExportOptions, truth: dict, originals: list) -> tuple:
    """Return the copy's paths and trial columns to export, each once.

    Refuses numbers the copy does not have.

    Returns
    -------
    paths : list[int]
        The copy's one-based paths to export, sorted.
    cols : list[int]
        The copy's one-based trial columns to export, sorted.

    Raises
    ------
    ValueError
        If a requested path or trial is not among the copy's.
    """
    paths = sorted(int(d) for d in truth["paths"])
    if options.paths:
        bad = sorted(set(options.paths) - set(paths))
        if bad:
            raise ValueError(f"paths {bad} are not among the copy's {paths}")
        paths = sorted(set(options.paths))
    cols = list(range(1, len(originals) + 1))
    if options.trials:
        bad = sorted(set(options.trials) - set(cols))
        if bad:
            raise ValueError(f"trials {bad} are not among the copy's {cols}")
        cols = sorted(set(options.trials))
    return paths, cols


def export_injected(
    copy_dir: str | Path,
    out_dir: str | Path,
    options: ExportOptions | None = None,
    device: str = "cpu",
    expected: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Export a registered injected copy as the GFP kind of F0 training data.

    See the module's description.

    Parameters
    ----------
    copy_dir : str or Path
        The copy's folder: trial_table.h5 (registered), raw/,
        motion_correction/ and injection_truth.h5.
    out_dir : str or Path
        Output folder (Path<k>/trial_<NNN>.h5 numbered by the copy's
        trials, export_summary.json).
    options : ExportOptions, optional
        channels, var_fac, deflate, label, giant_ref,
        paths and trials (the copy's one-based trials) apply; the
        kernel, placement, blur, mask and event options do not (no SILo).
    device : str
        Where the copy's frames are formed (cpu or cuda).
    expected : bool
        Also write activity_expected and drawnOverExpected.
    log : callable

    Returns
    -------
    dict
        The summary written to export_summary.json.
    """
    from ..simulation import injection as inj

    options = options or ExportOptions()
    _check_options(options)
    copy_dir, out_dir = Path(copy_dir), Path(out_dir)
    truth_path = copy_dir / inj.TRUTH_NAME
    truth = inj.read_truth(truth_path)
    settings = _injection_settings(truth)
    originals = [int(t) for t in truth["origin"]["trials"]]
    session = Session(
        copy_dir / "trial_table.h5",
        copy_dir / "motion_correction",
        None,
        copy_dir / "raw",
    )
    label = options.label or copy_dir.name
    summary = {
        "label": label,
        "kind": KIND,
        "injectionTruth": str(truth_path),
        "giantRef": options.giant_ref,
        "exporter": EXPORTER,
        "exporterVersion": __version__,
        "options": asdict(options),
        "trials": [],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, cols = _selection(options, truth, originals)
    if not options.paths and not options.trials:  # paths the copy lacks
        for folder in sorted(out_dir.glob("Path*")):
            k = folder.name[4:]
            if k.isdigit() and int(k) not in paths:
                _reconcile(out_dir, int(k), [], summary, label, log)
    for d in paths:
        detail = truth["paths"][d]["trials_detail"]
        present = [k for k in cols if originals[k - 1] in detail]
        for k in sorted(set(cols) - set(present)):  # a ragged copy
            log(f"[export-f0-injected] {label} path {d} trial {k}: no file")
        if not present:
            continue
        if not options.trials:  # a default export reconciles the path's files
            _reconcile(out_dir, d, present, summary, label, log)
        for k in present:
            # each column's own settings (copies may mix 1- and 2-channel
            # recordings)
            st = _settings(settings, session.alignment_file(d - 1, k - 1))
            _check_channels(options.channels, st["num_channels"])
            job = TrialJob(
                path=d,
                trial=k,
                out_file=out_dir / f"Path{d}" / f"trial_{k:03d}.h5",
                movie_file=session.movie_file(d - 1, k - 1),
                alignment_file=session.alignment_file(d - 1, k - 1),
                baseline_file=None,
                lines_per_cycle=session.lines_per_cycle(d - 1, k - 1),
                settings=st,
                options=options,
                provenance={
                    "label": label,
                    "truth": str(truth_path),
                    "copy_raw": str(copy_dir / "raw"),
                },
            )
            q = _run_trial(job, truth, settings, originals[k - 1], device, expected)
            summary["trials"].append(q)
            write_summary(out_dir, summary)
            log(
                f"[export-f0-injected] {label} path {d} trial {k} "
                f"(original {originals[k - 1]}): "
                + (q["error"] if "error" in q else f"{q['frames']} frames")
            )
    return summary


def add_arguments(p: argparse.ArgumentParser) -> None:
    """Add arguments for giant export-f0-injected."""
    p.add_argument(
        "copy",
        help="the injected copy's folder (trial_table.h5 registered, raw/, "
        "motion_correction/, injection_truth.h5)",
    )
    p.add_argument("out", help="output folder (Path<k>/trial_<NNN>.h5)")
    p.add_argument(
        "--device",
        default="cpu",
        help="where the copy's frames are formed: cpu (default) or cuda",
    )
    p.add_argument(
        "--expected",
        action="store_true",
        help="also write activity_expected (the noiseless injected signal)",
    )
    p.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=None,
        help="one-based channels to write (default: the injected channel)",
    )
    p.add_argument(
        "--var-fac",
        choices=("mean", "full"),
        default="mean",
        help="varFacDS: per-pixel mean (default) or every frame",
    )
    p.add_argument("--deflate", type=int, default=1, help="HDF5 gzip level (default 1)")
    p.add_argument("--label", default="", help="label (default: the copy's folder name)")
    p.add_argument("--giant-ref", default="", help="GIAnT version or commit (metadata)")
    p.add_argument("--paths", type=int, nargs="+", default=None, help="one-based paths")
    p.add_argument(
        "--trials",
        type=int,
        nargs="+",
        default=None,
        help="the copy's one-based trials (default all)",
    )


def run_command(args: argparse.Namespace) -> int:
    """Handle giant export-f0-injected; nonzero if any trial failed.

    Returns
    -------
    int
        1 if any trial failed to export, else 0.
    """
    options = ExportOptions(
        channels=tuple(args.channels) if args.channels else None,
        var_fac=args.var_fac,
        deflate=args.deflate,
        label=args.label,
        giant_ref=args.giant_ref,
        paths=tuple(args.paths) if args.paths else None,
        trials=tuple(args.trials) if args.trials else None,
    )
    summary = export_injected(
        args.copy,
        args.out,
        options,
        device=args.device,
        expected=args.expected,
    )
    return int(any("error" in q for q in summary["trials"]))
