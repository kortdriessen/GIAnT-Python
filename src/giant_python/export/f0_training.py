"""Training data for the SLAP2 F0 network from a giant silo run.

The Python counterpart of slap2-F0-network's exportF0TrainingData.m,
built on the renderer of giant view (:mod:`giant_python.viewer.render`).
For every imaging path and every trial that SILo analysed it writes
<out>/Path<k>/trial_<NNN>.h5 in the layout slap2_f0.io.TrialFile
reads, plus <out>/export_summary.json with each trial's QC. Arrays are
written so that h5py reads them in C order, on the trial's 80 Hz registered
grid cropped to the box around the valid pixels (pixel coordinates zero-based
in the crop, MATLAB's row and column orientation):

movie (channel, frame, row, col) float32
    The registered movie, NaN at discarded frames and where not imaged.
activity (channel, frame, row, col) float32
    SILo's fitted activity on the same grid and timing; the training target
    is movie - activity. Zero outside the footprints.
mean_image (channel, row, col) float32
    Mean over all frames of each written channel (the MATLAB exporter wrote
    every channel of the file, which the reader indexes like movie).
mask/valid, mask/labeled, mask/footprint_support (row, col) uint8
    Pixels missing in less than nanThresh of the frames (motion discards
    counted); pixels brighter than 3 x the 25th percentile of the 3 x 3
    median-filtered mean image; pixels any source's footprint covers.
frame/discard, frame/motion_row, frame/motion_col,
frame/rec_neg_err, frame/onlineMotion{X,Y,Z}shift,
frame/valid_mean (frame,)
    Discarded frames (SILo's motion discards and frames whose kernel weight
    lies mostly on SILo's discarded 200 Hz frames), the registration's
    motion and error, the online motion record, the mean of the valid
    pixels.
varfac (row, col), or (frame, row, col) with var_fac="full"
    SLAP2's variance factor (slap2/varFacDS), its per-pixel mean.
sources/peak_row, sources/peak_col (source,) int32
    Each kept source's peak pixel in the trial (-1: no footprint there).

The root attributes hold the QC (:mod:`~giant_python.export.f0_qc`) and the
provenance under the MATLAB exporter's names, plus exporter,
exporterVersion, kernel, kernelR, kernelDt200Lines,
alignmentMode, siloRun, baselineSource, baselineFile and
f0Network (SILo's record of the network baseline of the trial).

How the activity is rendered, and what differs from the MATLAB exporter:

* **Space.** Each trial's footprints are moved from SILo's consensus canvas
  into the trial's registered frame through SILo's own across-trial map
  (rigid, affine or patchwise; :func:`~giant_python.viewer.render.
  place_footprints`), not by an offset searched for the best movie-activity
  correlation.
* **Time.** The 200 Hz traces become 80 Hz frames with the exact kernel
  by default (:func:`~giant_python.viewer.render.exact_weights`); the MATLAB
  exporter's weights (kernel="exporter") smooth fast events twice and
  keep 0.93-0.95 of their 80 Hz peak.
* **Blur.** None by default (a fixed blur is an option); the MATLAB
  exporter chose a blur per trial by matching the movie's core and ring
  slopes. blurShapeRatio still reports that core / ring slope ratio for
  the activity as written.
* **Scale.** None: footprints (each summing to 1) times dF_denoised
  (activityGain 1), as the MATLAB exporter now writes it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.ndimage import median_filter

from .. import __version__
from ..extraction.raster.localization import matlab_prctile
from ..extraction.raster.trial import _read_tiff_pages, discard_frames
from ..viewer.render import (
    TrialMap,
    frame_dt200,
    kernel_dt,
    kernel_weights,
    place_footprints,
)
from ..viewer.run import PathData, SiloRun
from ..viewer.trial import Session, _marker_rc
from . import f0_events, f0_qc
from .f0_mask import MaskRule, activity_mask, source_noise, temporal_mask

EXPORTER = "giant_python.export.f0_training"
INTERP_ORDER = {"linear": 1, "cubic": 3}


@dataclass
class ExportOptions:
    """Settings of an F0 training export.

    Attributes
    ----------
    kernel : str
        Time kernel (exact, matched or exporter; see
        :func:`~giant_python.viewer.render.kernel_weights`).
    blur : float
        Gaussian blur (px) of the moved footprints (0: none).
    interp : str
        How footprints are moved into the trial (linear or cubic;
        :func:`~giant_python.viewer.render.place_footprints`).
    channels : tuple of int, optional
        One-based channels whose movie and activity are written (default:
        SILo's activity channel).
    var_fac : str
        mean (per-pixel mean of varFacDS) or full (every frame).
    deflate : int
        HDF5 gzip level of the arrays (with shuffle).
    label : str
        Session label stored with the data (default: the run folder's name).
    giant_ref : str
        Version or commit of the GIAnT that made the run (metadata).
    paths, trials : tuple of int, optional
        One-based paths and trials to export (default: all SILo analysed).
    workers : int
        Trials exported at once in separate processes (each needs a few GB).
    ignore_sources : bool
        Export as if SILo had found no sources (zero activity).
    activity_mask : MaskRule, optional
        Write mask/activity (frames where the fine-tuning loss is
        zeroed; :mod:`~giant_python.export.f0_mask`). None: not written.
    event_stats : bool
        Write event_statistics.json (:mod:`~giant_python.export.
        f0_events`).
    """

    kernel: str = "exact"
    blur: float = 0.0
    interp: str = "linear"
    channels: tuple | None = None
    var_fac: str = "mean"
    deflate: int = 1
    label: str = ""
    giant_ref: str = ""
    paths: tuple | None = None
    trials: tuple | None = None
    workers: int = 1
    ignore_sources: bool = False
    activity_mask: MaskRule | None = None
    event_stats: bool = False


@dataclass
class TrialJob:
    """Everything one trial's export needs (picklable for the workers).

    trial and path are one-based. x200 is (n200, channels,
    sources); footprints the trial's canvas footprints (rows, cols,
    sources, values); both None for a path without sources.
    """

    path: int
    trial: int
    out_file: Path
    movie_file: Path
    alignment_file: Path
    baseline_file: Path | None
    lines_per_cycle: int
    settings: dict
    options: ExportOptions
    n_sources: int = 0
    footprints: tuple | None = None
    tmap: TrialMap | None = None
    x200: np.ndarray | None = None
    lines200: np.ndarray | None = None
    discard200: np.ndarray | None = None
    provenance: dict = field(default_factory=dict)
    mask_sigma: np.ndarray | None = None
    mask_tau200: float = 4.8
    mask_tau_seconds: float = 0.024
    spots_rc: np.ndarray | None = None
    spots_unplaced: bool = False
    seeds_unknown: bool = False


class TrialSkipped(RuntimeError):
    """A trial that cannot be exported (no map or footprints in SILo)."""


def _settings(run: SiloRun) -> dict:
    """Return SILo's frame settings of a run (SILo's SLAP2 defaults).

    Returns
    -------
    dict
        Channel counts, motion and NaN thresholds, frame-rate ratio, rates and photon
        scale of the run.
    """
    return {
        "num_channels": int(run.param("numChannels", 2)),
        "activity_channel": int(run.param("activityChannel", 1)),
        "motion_thresh": float(run.param("motionThresh", 2.0)),
        "discard_initial_s": float(run.param("discardInitial_s", 0.0)),
        "nan_thresh": float(run.param("nanThresh", 0.33)),
        "ratio": float(run.param("analyzeHz", 200.0)) / float(run.param("alignHz", 80.0)),
        "align_hz": float(run.param("alignHz", 80.0)),
        "photon_scale": float(run.param("photonScale", np.nan)),
    }


def read_stack(path: Path, num_channels: int) -> np.ndarray:
    """Read a registered movie as (frames, channels, rows, cols) float32.

    The orientation is MATLAB's; channels are interleaved by frame.

    Returns
    -------
    np.ndarray
        The movie, (frames, channels, rows, cols) float32.
    """
    path = Path(path)
    if path.suffix == ".h5":
        with h5py.File(path, "r") as f:
            raw = f[next(iter(f.keys()))][()]  # (pages, cols, rows)
    else:
        raw = _read_tiff_pages(path)  # (pages, MATLAB col, MATLAB row)
    raw = np.asarray(raw, np.float32).transpose(0, 2, 1)
    n = raw.shape[0] // num_channels
    return raw[: n * num_channels].reshape(n, num_channels, raw.shape[1], raw.shape[2])


def _vec(f: h5py.File, name: str, n: int | None = None) -> np.ndarray | None:
    """Read a dataset of the alignment file as a flat float64 vector.

    Returns
    -------
    np.ndarray or None
        The first n values (all if n is None); None if the dataset is missing.
    """
    if name not in f:
        return None
    v = np.asarray(f[name][()], np.float64).ravel()
    return v if n is None else v[:n]


def read_alignment(path: Path, n_frames: int) -> dict:
    """Read the alignment file's frame lines, rate, error and motion records.

    Returns
    -------
    dict
        ds_lines, align_hz, rec_neg_err, motion_row, motion_col and
        online (the online motion shifts present, by name).
    """
    with h5py.File(path, "r") as f:
        out = {
            "ds_lines": _vec(f, "DSframes", n_frames),
            "align_hz": float(_vec(f, "alignHz")[0]),
            "rec_neg_err": _vec(f, "recNegErr"),
            "motion_row": _vec(f, "motionDSr"),
            "motion_col": _vec(f, "motionDSc"),
            "online": {
                k: _vec(f, f"slap2/{k}")
                for k in (
                    "onlineMotionXshift",
                    "onlineMotionYshift",
                    "onlineMotionZshift",
                )
                if f"slap2/{k}" in f
            },
        }
    return out


def read_varfac(
    path: Path,
    crop: tuple,
    mode: str,
    discard: np.ndarray | None = None,
) -> np.ndarray | None:
    """Read slap2/varFacDS in the crop.

    The per-pixel mean (rows, cols) over kept frames (when discard is
    given) or, with mode "full", every frame (frames, rows, cols).

    Returns
    -------
    np.ndarray or None
        The variance factor in the crop; None without it.
    """
    r0, r1, c0, c1 = crop
    with h5py.File(path, "r") as f:
        if "slap2/varFacDS" not in f:
            return None
        ds = f["slap2/varFacDS"]  # (frames, cols, rows): MATLAB R x C x T
        if mode == "full":
            out = np.ascontiguousarray(
                np.asarray(ds[:, c0:c1, r0:r1], np.float32).transpose(0, 2, 1)
            )
            if discard is not None:
                out[np.asarray(discard, bool)[: out.shape[0]]] = np.nan
            return out
        tot = np.zeros((c1 - c0, r1 - r0))
        cnt = np.zeros((c1 - c0, r1 - r0))
        disc = None if discard is None else np.asarray(discard, bool).ravel()[: ds.shape[0]]
        for a in range(0, ds.shape[0], 256):
            b = min(ds.shape[0], a + 256)
            blk = np.asarray(ds[a:b, c0:c1, r0:r1], np.float64)
            if disc is not None:
                blk = blk[~disc[a:b]]
            if blk.size == 0:
                continue
            ok = np.isfinite(blk)
            tot += np.where(ok, blk, 0).sum(0)
            cnt += ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan).T.astype(np.float32)


def labeled_mask(mean_act: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return the labeled pixels of a trial.

    The 3 x 3 median-filtered mean image (zero padding,
    as MATLAB's medfilt2) above 3 x its 25th percentile; for a dim trial
    where nearly every valid pixel would count, the percentile over the
    valid pixels instead.

    Returns
    -------
    np.ndarray
        Boolean mask of the labeled pixels, (rows, cols).
    """
    nan = np.isnan(mean_act)
    mf = median_filter(np.where(nan, np.inf, mean_act), 3, mode="constant")
    mf[~np.isfinite(mf)] = np.nan
    lab = ~nan & (mf > 3 * matlab_prctile(mf, 25))
    if (valid & ~lab).sum() < 0.05 * valid.sum():
        lab = ~nan & (mf > 3 * matlab_prctile(mf[valid], 25))
    return lab


def _nanmedian(x: npt.ArrayLike) -> float:
    """Return the median ignoring NaN (NaN when empty), without warnings.

    Returns
    -------
    float
        The median of the finite values; NaN if there are none.
    """
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def _crop_box(valid: np.ndarray) -> tuple:
    """Return (r0, r1, c0, c1) (end exclusive) of the box around the valid pixels.

    Returns
    -------
    tuple of int
        (r0, r1, c0, c1) of the box.

    Raises
    ------
    TrialSkipped
        If there are no valid pixels.
    """
    rows = np.flatnonzero(valid.any(1))
    cols = np.flatnonzero(valid.any(0))
    if rows.size == 0:
        raise TrialSkipped("no valid pixels")
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _render(
    job: TrialJob, ds_lines: np.ndarray, shape: tuple
) -> tuple[sparse.csr_matrix, list[np.ndarray], np.ndarray, dict[str, float]]:
    """Render the trial's footprints and the sources' 80 Hz traces.

    The footprints are in its frame, the traces per SILo channel; also the
    80 Hz discard share and the kernel's record.

    Returns
    -------
    H : sparse.csr_matrix
        The trial's footprints in its frame.
    x80 : list of np.ndarray
        The sources' 80 Hz traces, one array per SILo channel.
    share : np.ndarray
        The 80 Hz frames' discard share.
    info : dict
        The kernel's record.

    Raises
    ------
    TrialSkipped
        If SILo has no map, footprints or traces for the trial, or the kernel cannot
        match the movie.
    """
    if job.tmap is None:
        raise TrialSkipped("SILo has no across-trial map for this trial")
    if job.footprints is None or not len(job.footprints[0]):
        raise TrialSkipped("SILo has no footprints for this trial")
    # without traces the activity would be zero and the target the movie,
    # events included: refuse rather than write a misleading target
    if job.x200 is None:
        raise TrialSkipped("SILo wrote no dF_denoised traces for its sources")
    if np.asarray(job.x200).shape[0] == 0:
        raise TrialSkipped("SILo has no 200 Hz frames for this trial")
    o, st = job.options, job.settings
    dt80 = kernel_dt(ds_lines, job.lines200, st["ratio"])
    dt200 = frame_dt200(job.lines200, dt80)
    if o.kernel in ("exact", "matched") and dt200 > dt80:
        # (dt200 / dt80)**2 > 1: no kernel undoes the 200 Hz frames' own
        # smoothing, and the renderer's capped ratio would interpolate them
        # (the activity broader than the movie's events)
        raise TrialSkipped(
            f"SILo's 200 Hz frames are wider than the movie's (dt200 "
            f"{dt200:g} > dt80 {dt80:g} lines): the {o.kernel} kernel cannot "
            "match the movie"
        )
    w, share, info = kernel_weights(
        o.kernel,
        job.lines200,
        job.discard200,
        ds_lines,
        dt80,
        job.lines_per_cycle,
    )
    if o.kernel == "matched":  # the discard rule is the movie kernel's
        _, share, _ = kernel_weights(
            "exporter",
            job.lines200,
            job.discard200,
            ds_lines,
            dt80,
            job.lines_per_cycle,
        )
    x200 = np.nan_to_num(np.asarray(job.x200, np.float64))
    x80 = [np.asarray((w.T @ x200[:, c, :]).T, np.float64) for c in range(x200.shape[1])]
    H = place_footprints(
        job.footprints,
        job.n_sources,
        job.tmap,
        shape,
        o.blur,
        INTERP_ORDER[o.interp],
    )
    info["dt80"] = dt80
    return H, x80, share, info


def _qc(
    job: TrialJob,
    H: sparse.spmatrix,
    Xa: np.ndarray,
    Y: np.ndarray,
    valid: np.ndarray,
    crop: tuple,
    discard: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Compute the QC values of the activity as written.

    See :mod:`~giant_python.export.f0_qc`.

    Returns
    -------
    pk : np.ndarray
        Each source's flat peak pixel (-1 without footprint pixels).
    qc : dict
        The QC values, by their names in the trial file's attributes.
    """
    shape = valid.shape
    pk = f0_qc.peak_pixels(H)
    sl, r = f0_qc.peak_fit(H, Xa, Y, pk)
    dsl, dr = f0_qc.disk_fit(H, Xa, Y, pk, shape)
    pk0, act_slope = pk, _nanmedian(dsl)
    if job.options.blur > 0:  # the slope and the shape cores at blur 0
        H0 = place_footprints(
            job.footprints,
            job.n_sources,
            job.tmap,
            shape,
            0.0,
            INTERP_ORDER[job.options.interp],
        )
        pk0 = f0_qc.peak_pixels(H0)
        act_slope = _nanmedian(f0_qc.disk_fit(H0, Xa, Y, pk0, shape)[0])
    rho = f0_qc.shape_fit(H, Xa, Y, valid, pk0)
    frac, n_ev = f0_qc.event_residual(H, Xa, Y, pk)
    ring = _ring_qc(H, Xa, Y, valid, crop, pk, discard)
    return pk, {
        "blurShapeRatio": _nanmedian(rho),
        "activitySlope": act_slope,
        "peakSlope": _nanmedian(sl),
        "peakR": _nanmedian(r),
        "diskSlope": _nanmedian(dsl),
        "diskR": _nanmedian(dr),
        "eventResidualFraction": frac,
        "nEvents": int(n_ev),
        "eventRatioCore": ring.core,
        "eventRatio2px": ring.near,
        "eventRatioSources": ring.n_sources,
        "eventRatioEvents": ring.n_events,
        "eventRatioArtifactSources": ring.n_artifact_sources,
    }


def _ring_qc(
    H: sparse.spmatrix,
    Xa: np.ndarray,
    Y: np.ndarray,
    valid: np.ndarray,
    crop: tuple,
    pk: np.ndarray,
    discard: np.ndarray,
) -> f0_qc.RingEventRatios:
    """Compute the ring-event ratios on the cropped arrays.

    A source counts only when its 17 x 17 px box lies inside the crop, as in the
    MATLAB exporter.

    Returns
    -------
    f0_qc.RingEventRatios
        The ring-event ratios.
    """
    r0, r1, c0, c1 = crop
    R, C = valid.shape
    cc = c1 - c0

    def act_at(flat: np.ndarray) -> np.ndarray:
        """Return the activity at the crop's flat pixels, (frames, n).

        Returns
        -------
        np.ndarray
            The activity, (frames, n).
        """
        full = (flat // cc + r0) * C + flat % cc + c0
        return np.asarray(H[full] @ Xa).T

    mean_act = np.asarray(H @ Xa.mean(1)).reshape(R, C)[r0:r1, c0:c1]
    movie = Y.reshape(Y.shape[0], R, C)[:, r0:r1, c0:c1]
    far = -(10**6)
    pr = np.where(pk >= 0, pk // C - r0, far)
    pc = np.where(pk >= 0, pk % C - c0, far)
    return f0_qc.ring_event_ratios(movie, act_at, mean_act, valid[r0:r1, c0:c1], pr, pc, discard)


NO_QC = {
    "blurShapeRatio": np.nan,
    "activitySlope": np.nan,
    "peakSlope": np.nan,
    "peakR": np.nan,
    "diskSlope": np.nan,
    "diskR": np.nan,
    "eventResidualFraction": np.nan,
    "nEvents": 0,
    "eventRatioCore": np.nan,
    "eventRatio2px": np.nan,
    "eventRatioSources": 0,
    "eventRatioEvents": 0,
    "eventRatioArtifactSources": 0,
}


def _create(
    f: h5py.File, name: str, data: npt.ArrayLike, deflate: int, chunks: tuple | None = None
) -> None:
    """Write a dataset with gzip and shuffle (one chunk unless given)."""
    data = np.asarray(data)
    if data.size == 0:
        f.create_dataset(name, data=data)
        return
    f.create_dataset(
        name,
        data=data,
        chunks=chunks if chunks is not None else data.shape,
        compression="gzip",
        compression_opts=deflate,
        shuffle=True,
    )


def _movie_chunks(shape: tuple) -> tuple:
    """Return the chunks of a (channel, frame, row, col) array.

    As the MATLAB exporter's (one channel, 256 frames, 64 x 64 px).

    Returns
    -------
    tuple of int
        The chunk shape.
    """
    return (1, min(256, shape[1]), min(64, shape[2]), min(64, shape[3]))


def _load(job: TrialJob) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Load the movie stack, its alignment record, the motion discards and the valid pixels.

    Returns
    -------
    stack : np.ndarray
        The movie, (frames, channels, rows, cols).
    al : dict
        The alignment record (:func:`read_alignment`).
    disc : np.ndarray
        Boolean mask of the frames discarded for motion.
    valid : np.ndarray
        Boolean mask of the valid pixels, (rows, cols).
    """
    st = job.settings
    stack = read_stack(job.movie_file, st["num_channels"])
    T = stack.shape[0]
    al = read_alignment(job.alignment_file, T)
    disc = discard_frames(
        al["rec_neg_err"][:T],
        al["align_hz"],
        st["motion_thresh"],
        st["discard_initial_s"],
    )
    act = stack[:, st["activity_channel"] - 1]
    miss = np.isnan(act) | disc[:, None, None]
    valid = miss.mean(0) < st["nan_thresh"]
    return stack, al, disc, valid


def _activity(
    H: sparse.spmatrix | None,
    x80: list[np.ndarray] | None,
    chans: list,
    crop: tuple,
    shape: tuple,
    T: int,
) -> np.ndarray:
    """Compute the written channels' activity in the crop.

    The activity is (channels, frames, rows, cols) float32, computed at the
    footprint pixels (zero elsewhere).

    Returns
    -------
    np.ndarray
        The activity, (channels, frames, rows, cols) float32.
    """
    r0, r1, c0, c1 = crop
    C = shape[1]
    out = np.zeros((len(chans), T, r1 - r0, c1 - c0), np.float32)
    if H is None:
        return out
    qr, qc = np.mgrid[r0:r1, c0:c1]
    flat = (qr * C + qc).ravel()
    Hc = H[flat]
    sup = np.flatnonzero(np.asarray(Hc.getnnz(axis=1)) > 0)
    for k, ch in enumerate(chans):
        x = x80[min(ch, len(x80)) - 1]
        a = np.asarray(Hc[sup] @ x, np.float32)  # (pixels, frames)
        view = out[k].reshape(T, -1)
        view[:, sup] = a.T
    return out


def _write(job: TrialJob, arrays: dict, attrs: dict) -> None:
    """Write one trial file (through a temporary name, replacing an existing file)."""
    dfl = job.options.deflate
    out = Path(job.out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        for name, a in arrays.items():
            chunks = None
            if name in ("movie", "activity"):
                chunks = _movie_chunks(a.shape)
            elif name == "mask/activity" or name == "varfac" and np.ndim(a) == 3:
                chunks = (min(256, a.shape[0]),) + tuple(min(64, n) for n in a.shape[1:])
            _create(f, name, a, dfl, chunks)
        for k, v in attrs.items():
            f.attrs[k] = v
    tmp.replace(out)


def _provenance(job: TrialJob) -> dict:
    """Return the string attributes naming the run, the baseline and the exporter.

    Returns
    -------
    dict
        The attributes, by name.
    """
    p = job.provenance
    return {
        "label": p.get("label", ""),
        "giantRef": job.options.giant_ref,
        "exporter": EXPORTER,
        "exporterVersion": __version__,
        "siloRun": p.get("silo_run", ""),
        "baselineSource": p.get("baseline_source", ""),
        "alignmentMode": p.get("alignment", ""),
        "baselineFile": job.baseline_file.name if job.baseline_file else "",
        "f0Network": json.dumps(p.get("network", {}), sort_keys=True),
    }


def _attr_value(v: object) -> object:
    """Return an HDF5 attribute value (lists as float64 arrays).

    Returns
    -------
    object
        A float64 array for a list, tuple or array; v otherwise.
    """
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, np.float64)
    return v


def _map_shift(job: TrialJob) -> list:
    """Return the map's mean offset (trial minus canvas) over the footprint pixels.

    The counterpart of the MATLAB exporter's searched shiftRC.

    Returns
    -------
    list of float
        The mean row and column offset; NaN, NaN without a map or footprints.
    """
    if job.tmap is None or job.footprints is None:
        return [np.nan, np.nan]
    r = np.asarray(job.footprints[0], float)
    c = np.asarray(job.footprints[1], float)
    if r.size == 0:
        return [np.nan, np.nan]
    rt, ct = job.tmap.forward(r, c)
    return [float(np.mean(rt - r)), float(np.mean(ct - c))]


def _support(H: sparse.spmatrix | None, shape: tuple) -> np.ndarray:
    """Return the pixels any footprint covers, (rows, cols) bool.

    Returns
    -------
    np.ndarray
        Boolean mask of the pixels covered by a footprint.
    """
    if H is None:
        return np.zeros(shape, bool)
    return (np.asarray(H.getnnz(axis=1)) > 0).reshape(shape)


def _frame_arrays(al: dict, disc: np.ndarray, Y: np.ndarray, valid: np.ndarray) -> dict:
    """Build the per-frame datasets.

    Returns
    -------
    dict
        The datasets, by name in the trial file.
    """
    out = {"frame/discard": disc.astype(np.uint8)}
    for key in ("motion_row", "motion_col", "rec_neg_err"):
        if al[key] is not None:
            out[f"frame/{key}"] = al[key].astype(np.float32)
    for k, v in al["online"].items():
        out[f"frame/{k}"] = v.astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gm = np.nanmean(Y[:, valid.ravel()], axis=1)
    out["frame/valid_mean"] = gm.astype(np.float32)
    return out


def _baseline_qc(job: TrialJob, arrays: dict, crop: tuple) -> dict:
    """Compute QC from the trial's network baseline.

    The time-mean of the training
    target (movie - activity) over that of the baseline, at valid
    footprint pixels and at valid labeled pixels outside the footprints
    (targetOverBaselineSupport, targetOverBaselineLabeled; NaN
    without a baseline).

    Returns
    -------
    dict
        targetOverBaselineSupport and targetOverBaselineLabeled.
    """
    out = {
        "targetOverBaselineSupport": np.nan,
        "targetOverBaselineLabeled": np.nan,
    }
    ach = job.settings["activity_channel"]
    chans = list(job.options.channels or (ach,))
    if job.baseline_file is None or ach not in chans:
        return out
    k = chans.index(ach)
    r0, r1, c0, c1 = crop
    with h5py.File(job.baseline_file, "r") as f:
        b = np.asarray(f["baseline"][:, c0:c1, r0:r1], np.float32)
    b = b.transpose(0, 2, 1)  # (frames, rows, cols)
    if b.shape != arrays["movie"].shape[1:]:
        return out
    target = arrays["movie"][k] - arrays["activity"][k]
    valid = arrays["mask/valid"].astype(bool)
    sup = arrays["mask/footprint_support"].astype(bool) & valid
    lab = arrays["mask/labeled"].astype(bool) & valid & ~sup
    ok = np.isfinite(target) & np.isfinite(b)
    for key, m in (
        ("targetOverBaselineSupport", sup),
        ("targetOverBaselineLabeled", lab),
    ):
        sel = ok & m[None]
        if sel.any():
            out[key] = float(target[sel].mean() / b[sel].mean())
    return out


def _arrays(
    job: TrialJob,
    stack: np.ndarray,
    Y: np.ndarray,
    H: sparse.spmatrix | None,
    x80: list[np.ndarray] | None,
    valid: np.ndarray,
    crop: tuple,
    disc: np.ndarray,
    pk: np.ndarray,
) -> dict:
    """Build every dataset of the trial file but the per-frame ones.

    Returns
    -------
    dict
        The datasets, by name in the trial file.
    """
    st, o = job.settings, job.options
    ach = st["activity_channel"]
    chans = list(o.channels or (ach,))
    T, _, R, C = stack.shape
    r0, r1, c0, c1 = crop
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # over the kept frames (MATLAB's exporter averaged the discarded
        # frames too); written NaN outside the valid pixels, as slap2-f0
        # computes the mean image at inference (registered.ArrayTrial)
        mean_all = np.nanmean(stack[~disc], axis=0)  # (channels, rows, cols)
    movie = np.stack([stack[:, ch - 1, r0:r1, c0:c1] for ch in chans], 0)
    movie[:, disc] = np.nan
    lab = labeled_mask(mean_all[ach - 1], valid)
    mean_all[:, ~valid] = np.nan
    out = {
        "movie": movie,
        "activity": _activity(H, x80, chans, crop, (R, C), T),
        "mean_image": mean_all[[ch - 1 for ch in chans], r0:r1, c0:c1].astype(np.float32),
        "mask/valid": valid[r0:r1, c0:c1].astype(np.uint8),
        "mask/labeled": lab[r0:r1, c0:c1].astype(np.uint8),
        "mask/footprint_support": _support(H, (R, C))[r0:r1, c0:c1].astype(np.uint8),
    }
    vf = read_varfac(job.alignment_file, crop, o.var_fac, disc)
    if vf is None:
        vf = np.ones((r1 - r0, c1 - c0), np.float32)
    out["varfac"] = vf
    if H is not None:
        out["sources/peak_row"] = np.where(pk >= 0, pk // C - r0, -1).astype(np.int32)
        out["sources/peak_col"] = np.where(pk >= 0, pk % C - c0, -1).astype(np.int32)
    return out


NO_KERNEL = {
    "dt80": np.nan,
    "dt": np.nan,
    "reach": np.nan,
    "dt200": np.nan,
    "r": np.nan,
}


def registration_stem(movie_file: str | Path) -> str:
    """Return the stem that a trial's registration files share.

    E1T3DMD2 of E1T3DMD2_REGISTERED_DOWNSAMPLED-80Hz.h5 (and of its alignment
    data, statistics, layout and baseline files).

    Returns
    -------
    str
        The shared stem.
    """
    name = Path(movie_file).name
    cut = name.find("_REGISTERED")
    return name[:cut] if cut > 0 else Path(name).stem


def _record(
    job: TrialJob,
    T: int,
    crop: tuple,
    valid: np.ndarray,
    H: sparse.spmatrix | None,
    kern: dict,
    qc: dict,
    disc: np.ndarray,
) -> dict:
    """Build the trial's summary record (also its attributes, without file).

    Returns
    -------
    dict
        The record.
    """
    o, st = job.options, job.settings
    r0, r1, c0, c1 = crop
    ach = st["activity_channel"]
    return {
        "path": job.path,
        "trial": job.trial,
        "registrationStem": registration_stem(job.movie_file),
        "file": str(job.out_file),
        "frames": int(T),
        "rows": r1 - r0,
        "cols": c1 - c0,
        "cropOriginRC": [r0, c0],
        "nSources": int(job.n_sources if H is not None else 0),
        "validPixels": int(valid.sum()),
        "kernel": o.kernel,
        "kernelDtLines": kern["dt"],
        "kernelHalfWidthLines": kern["reach"],
        "kernelDt200Lines": kern["dt200"],
        "kernelR": kern["r"],
        "movieDtLines": kern["dt80"],
        "linesPerCycle": int(job.lines_per_cycle),
        "shiftRC": _map_shift(job) if H is not None else [np.nan, np.nan],
        "blurSigma": float(o.blur),
        "footprintInterp": o.interp,
        "activityGain": 1.0,
        **qc,
        "discardedFrames": int(disc.sum()),
        "channels": list(o.channels or (ach,)),
        "activityChannel": ach,
        "alignHz": st["align_hz"],
        "photonScale": st["photon_scale"],
        **_provenance(job),
    }


def _export_trial(job: TrialJob) -> dict:
    """Do the work of :func:`export_trial`.

    Returns
    -------
    dict
        The trial's summary record.
    """
    o, st = job.options, job.settings
    stack, al, disc, valid = _load(job)
    T, _, R, C = stack.shape
    ach = st["activity_channel"]
    H, x80, kern = None, None, dict(NO_KERNEL)
    if job.n_sources and not o.ignore_sources:
        H, x80, share, kern = _render(job, al["ds_lines"], (R, C))
        disc = disc | (share > 0.5)
    crop = _crop_box(valid)
    Y = stack[:, ach - 1].reshape(T, R * C).copy()
    Y[disc] = np.nan
    pk, qc = np.zeros(0, np.int64), dict(NO_QC)
    if H is not None:
        pk, qc = _qc(job, H, x80[min(ach, len(x80)) - 1], Y, valid, crop, disc)
    arrays = _arrays(job, stack, Y, H, x80, valid, crop, disc, pk)
    del stack
    arrays.update(_frame_arrays(al, disc, Y, valid))
    q = _record(job, T, crop, valid, H, kern, qc, disc)
    q["labeledPixels"] = int(
        (arrays["mask/labeled"].astype(bool) & arrays["mask/valid"].astype(bool)).sum()
    )
    q.update(_baseline_qc(job, arrays, crop))
    if o.activity_mask is not None:
        q.update(_mask(job, H, al["ds_lines"], (R, C), crop, disc, arrays, Y))
    attrs = {k: _attr_value(v) for k, v in q.items() if k != "file"}
    _write(job, arrays, attrs)
    return q


def _mask(
    job: TrialJob,
    H: sparse.spmatrix | None,
    ds_lines: np.ndarray,
    shape: tuple,
    crop: tuple,
    disc: np.ndarray,
    arrays: dict,
    Y: np.ndarray,
) -> dict:
    """Add mask/activity to the arrays; return the rule and the masked shares.

    The shares are of the finite activity-channel samples at valid pixels
    in kept frames, and at the footprint support, for the record.

    Returns
    -------
    dict
        The rule's attributes, the mask's time constant in seconds and the masked
        shares.

    Raises
    ------
    TrialSkipped
        If the mask cannot be made for the trial.
    """
    rule = job.options.activity_mask
    T = disc.size
    tm = None
    if H is not None:
        if job.mask_sigma is None:
            raise TrialSkipped("the activity mask needs SILo's dF_ls traces")
        ach = job.settings["activity_channel"]
        c = min(ach, job.x200.shape[1]) - 1
        x = np.asarray(job.x200[:, c, :], np.float64)
        kept200 = ~np.asarray(job.discard200, bool)
        active = (np.nan_to_num(x[kept200]) > 0).any(0)
        blind = np.flatnonzero(active & ~np.isfinite(job.mask_sigma))
        if blind.size:  # their activity would stay in the loss unmasked
            raise TrialSkipped(
                f"no noise estimate (dF_ls) for active source(s) "
                f"{blind.tolist()}: the activity mask cannot cover them"
            )
        tm = temporal_mask(
            job.x200[:, c, :],
            job.mask_sigma,
            job.lines200,
            job.discard200,
            np.asarray(ds_lines, np.float64)[:T],
            rule,
            job.mask_tau200,
        )
    if rule.spots == "seeds" and job.seeds_unknown:
        raise TrialSkipped(
            "the run kept no SILo plan file, so its seeds without a source "
            "are unknown: --mask-spots seeds would leave them unmasked"
        )
    if rule.spots == "seeds" and job.spots_unplaced:
        raise TrialSkipped(
            "the seeds without a source cannot be placed in this trial (no "
            "across-trial map): --mask-spots seeds would leave them unmasked"
        )
    am = activity_mask(H, tm, shape, crop, rule, job.spots_rc, n_frames=T)
    arrays["mask/activity"] = am
    valid = arrays["mask/valid"].astype(bool)
    sup = arrays["mask/footprint_support"].astype(bool) & valid
    r0, r1, c0, c1 = crop
    R, C = shape
    finite = np.isfinite(Y.reshape(T, R, C)[:, r0:r1, c0:c1])  # disc: NaN
    out = rule.attrs()
    # the decay constant the widening used, in seconds (not frames, whose
    # rate is the run's): the rule's widen_tau alone does not say how long
    # the widening was
    out["activityMaskTauSeconds"] = float(job.mask_tau_seconds)
    for key, m in (
        ("activityMaskFraction", valid),
        ("activityMaskFractionSupport", sup),
    ):
        ok = finite & m[None]
        n = int(ok.sum())
        out[key] = float(am[ok].sum() / n) if n else np.nan
    return out


def export_trial(job: TrialJob) -> dict:
    """Export one trial.

    Returns
    -------
    dict
        The trial's summary record (error instead when it could not be exported).
    """
    t0 = time.time()
    try:
        q = _export_trial(job)
    except (TrialSkipped, OSError, ValueError, KeyError) as exc:
        q = {"path": job.path, "trial": job.trial, "error": str(exc)}
        out = Path(job.out_file)
        if out.exists():  # the reader finds files, not summaries
            out.unlink()
            q["error"] += "; the earlier file was removed"
        return q
    q["seconds"] = round(time.time() - t0, 1)
    return q


# --------------------------------------------------------------- the run


def _denoised(run: SiloRun, d: int) -> np.ndarray | None:
    """Read dF_denoised of path d, (frames, channels, sources).

    Returns
    -------
    np.ndarray or None
        The traces; None if the run has none.
    """
    with h5py.File(run.experiment, "r") as f:
        key = f"Path{d}/sources/temporal/dF_denoised"
        if key not in f:
            return None
        return np.asarray(f[key][()], np.float32)


def _network_records(run: SiloRun) -> dict:
    """Return SILo's per-trial records of the network baseline (empty without).

    Returns
    -------
    dict
        The records, by path and trial.
    """
    try:
        return json.loads(run.attrs.get("network_baseline") or "{}")
    except (TypeError, ValueError):
        return {}


def _selection(
    options: ExportOptions, run: SiloRun, session: Session
) -> tuple[list[int], list[int] | None]:
    """Select the one-based paths and trials to export, each once.

    None trials: SILo's own. Refuses numbers the run or the trial table does
    not have. A repeated selector would have two workers write the same
    file.

    Returns
    -------
    paths : list of int
        The paths to export.
    trials : list of int or None
        The trials to export; None for SILo's own.

    Raises
    ------
    ValueError
        If a path is not among the run's paths or a trial is not in the trial table.
    """
    paths = sorted({int(d) for d in options.paths or run.paths})
    bad = [d for d in paths if d not in run.paths]
    if bad:
        raise ValueError(f"paths {bad} are not among the run's paths {run.paths}")
    if not options.trials:
        return paths, None
    n = session.fn_reg_ds.shape[1]
    trials = sorted({int(t) for t in options.trials})
    bad = [t for t in trials if not 1 <= t <= n]
    if bad:
        raise ValueError(f"trials {bad} are not among the trial table's trials 1..{n}")
    return paths, trials


_TRIAL_FILE = re.compile(r"trial_\d{3,}\.h5")


def _remove_unscheduled(out_dir: Path, d: int, jobs: list) -> list:
    """Remove the earlier trial_<NNN>.h5 files of path d that an export does not write.

    A default export does not write the files of a trial SILo no longer analyses:
    the reader finds files, not summaries.

    Returns
    -------
    list of str
        The names of the removed files.
    """
    keep = {Path(j.out_file).name for j in jobs}
    removed = []
    folder = Path(out_dir) / f"Path{d}"
    if not folder.is_dir():
        return removed
    for f in sorted(folder.iterdir()):
        if _TRIAL_FILE.fullmatch(f.name) and f.name not in keep:
            f.unlink()
            removed.append(f.name)
    return removed


def _path_jobs(
    run: SiloRun,
    session: Session,
    d: int,
    out_dir: str | Path,
    options: ExportOptions,
    prov: dict,
    trials: list[int] | None = None,
) -> list:
    """Build the trial jobs of one path.

    trials: one-based, checked by :func:`_selection`; None: the trials SILo
    analysed.

    Returns
    -------
    list of TrialJob
        The jobs, one per trial.
    """
    p = run.path(d)
    st = _settings(run)
    n = 0 if options.ignore_sources else p.sources.n
    fps = run.footprints(d) if n else [None] * p.n_frames.size
    x = _denoised(run, d) if n else None  # None: each trial is refused
    if trials:
        trials = [t - 1 for t in trials]
    elif (p.n_frames > 0).any():  # the trials SILo analysed
        trials = [t for t in range(p.n_frames.size) if p.n_frames[t] > 0]
    else:  # no frame counts (a path without sources): registered movies
        trials = [t for t in range(session.fn_reg_ds.shape[1]) if session.has_movie(d - 1, t)]
    recs = _network_records(run)
    mask = _mask_inputs(run, p, st, x) if options.activity_mask else {}
    jobs = []
    for t in trials:
        span = p.trial_span(t) if t < p.n_frames.size else slice(0, 0)
        job = TrialJob(
            path=d,
            trial=t + 1,
            out_file=Path(out_dir) / f"Path{d}" / f"trial_{t + 1:03d}.h5",
            movie_file=session.movie_file(d - 1, t),
            alignment_file=session.alignment_file(d - 1, t),
            baseline_file=session.baseline_file(d - 1, t),
            lines_per_cycle=session.lines_per_cycle(d - 1, t),
            settings=st,
            options=options,
            provenance=dict(
                prov,
                alignment=p.alignment,
                network=recs.get(f"path{d}_trial{t + 1:04d}", {}),
            ),
        )
        if n:
            job.n_sources = n
            job.footprints = fps[t] if t < len(fps) else None
            job.tmap = p.maps[t] if t < len(p.maps) else None
            job.x200 = x[span] if x is not None else None
            job.lines200 = p.lines[span]
            job.discard200 = p.discard[span]
            job.mask_sigma = mask.get("sigma")
        if mask:
            job.mask_tau200 = mask["tau200"]
            job.mask_tau_seconds = mask["tau_seconds"]
            job.seeds_unknown = mask["seeds_unknown"]
            tmap = p.maps[t] if t < len(p.maps) else None
            if len(mask["spots"]):
                if tmap is not None:
                    job.spots_rc = _marker_rc(tmap, mask["spots"])
                else:  # refused in _mask if the rule masks spots
                    job.spots_unplaced = True
        jobs.append(job)
    return jobs


def _mask_inputs(run: SiloRun, p: PathData, st: dict, x: np.ndarray | None) -> dict:
    """Collect what the activity mask needs from the path.

    Each source's noise
    (activity channel; None without traces), the activity channel's decay
    constant in 200 Hz frames (SILo's tau_full, else tau_s times the
    frame rate; not channel 2's tau2) and the canvas positions of seeds
    without a source (kinetics-rejected sources and the plan's unused
    seeds).

    Returns
    -------
    dict
        sigma, tau200, tau_seconds, spots and seeds_unknown.
    """
    out = {"sigma": None, "spots": np.zeros((0, 2))}
    hz = float(run.param("analyzeHz", 200.0) or 200.0)
    tau = run.param("tau_full", None)
    out["tau200"] = float(tau) if tau else float(run.param("tau_s", 0.024)) * hz
    out["tau_seconds"] = out["tau200"] / hz
    if x is not None and p.sources.n:
        ach = st["activity_channel"]
        c = min(ach, x.shape[1]) - 1
        ls = _ls_trace(run, p.path, c)
        if ls is not None:
            out["sigma"] = source_noise(ls, x[:, c, :], p.discard)
    spots = [np.asarray(p.sources.rejected_rc, float).reshape(-1, 2)]
    if p.sources.unused_seeds is not None:
        spots.append(np.asarray(p.sources.unused_seeds, float).reshape(-1, 2))
    out["spots"] = np.concatenate(spots)
    # the unused seeds come from SILo's plan file, which a run that kept only
    # its summaries does not have: unknown, not empty
    out["seeds_unknown"] = p.sources.unused_seeds is None
    return out


def _ls_trace(run: SiloRun, d: int, c: int) -> np.ndarray | None:
    """Read dF_ls of path d, channel index c, (frames, sources).

    Returns
    -------
    np.ndarray or None
        The traces; None without them.
    """
    with h5py.File(run.experiment, "r") as f:
        key = f"Path{d}/sources/temporal/dF_ls"
        if key not in f:
            return None
        ds = f[key]
        return np.asarray(ds[:, min(c, ds.shape[1] - 1), :], np.float32)


def _json_safe(v: object) -> object:
    """Return NaN and infinities as None, NumPy values as Python ones.

    Returns
    -------
    object
        v with NaN and infinities replaced by None and NumPy values by Python ones.
    """
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_json_safe(x) for x in np.asarray(v, dtype=object).tolist()]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    return v


def write_summary(out_dir: Path, summary: dict) -> None:
    """Write export_summary.json (NaN written as null, as MATLAB's jsonencode)."""
    path = Path(out_dir) / "export_summary.json"
    path.write_text(json.dumps(_json_safe(summary), indent=1))


def export_run(
    run_dir: str | Path,
    out_dir: str | Path,
    table: str | Path | None = None,
    moco_dir: str | Path | None = None,
    baseline_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    options: ExportOptions | None = None,
    log: Callable[[str], object] = print,
) -> dict:
    """Export a SILo run as F0 training data.

    Parameters
    ----------
    run_dir : str or Path
        The giant silo run (its folder or source_extraction).
    out_dir : str or Path
        Output folder (Path<k>/trial_<NNN>.h5, export_summary.json).
    table, moco_dir, baseline_dir, data_dir : str or Path, optional
        As giant view: the trial table (default: in or above the run),
        the registered movies and alignment files (default: the table's
        savedr/motion_correction), the network baselines (optional;
        provenance and the target-over-baseline QC), the raw files (for
        the lines per cycle; without them the kernels reach 3 dt).
    options : ExportOptions, optional
    log : callable
        Progress lines.

    Returns
    -------
    dict
        The summary written to export_summary.json.
    """
    options = options or ExportOptions()
    _check_options(options)
    run = SiloRun(run_dir)
    _check_channels(options.channels, _settings(run)["num_channels"])
    session = Session(table or find_table(Path(run_dir)), moco_dir, baseline_dir, data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = options.label or Path(run_dir).name
    prov = {
        "label": label,
        "silo_run": str(Path(run_dir)),
        "baseline_source": str(run.param("baselineSource", "median")),
    }
    summary = {
        "label": label,
        "giantRef": options.giant_ref,
        "exporter": EXPORTER,
        "exporterVersion": __version__,
        "options": asdict(options),
        "trials": [],
    }
    paths, trials = _selection(options, run, session)
    jobs = []
    for d in paths:
        path_jobs = _path_jobs(run, session, d, out_dir, options, prov, trials)
        if trials is None:  # a default export reconciles the path's files
            removed = _remove_unscheduled(out_dir, d, path_jobs)
            if removed:
                summary.setdefault("removed", {})[f"Path{d}"] = removed
                log(
                    f"[export-f0] {label} path {d}: removed earlier files "
                    f"of trials not exported now: {', '.join(removed)}"
                )
        jobs += path_jobs
    for q in _run_jobs(jobs, options.workers):
        summary["trials"].append(q)
        write_summary(out_dir, summary)
        log(_line(label, q))
    summary["trials"].sort(key=lambda q: (q["path"], q["trial"]))
    write_summary(out_dir, summary)
    stats_file = out_dir / "event_statistics.json"
    if options.event_stats:
        write_event_statistics(out_dir, run, paths, label, options)
    elif stats_file.exists():  # an earlier export's: not this run's
        stats_file.unlink()
        log(f"[export-f0] {label}: removed the earlier event_statistics.json")
    return summary


def write_event_statistics(
    out_dir: str | Path, run: SiloRun, paths: list[int], label: str, options: ExportOptions
) -> dict:
    """Write event_statistics.json: per path, SILo's event statistics.

    See :func:`~giant_python.export.f0_events.path_statistics`.

    Returns
    -------
    dict
        The statistics written.
    """
    stats = {
        "label": label,
        "giantRef": options.giant_ref,
        "exporterVersion": __version__,
        "paths": [f0_events.path_statistics(run, d) for d in paths if not options.ignore_sources],
    }
    out = Path(out_dir) / "event_statistics.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(stats), indent=1))
    tmp.replace(out)
    return stats


def _check_options(o: ExportOptions) -> None:
    """Refuse invalid options before any trial.

    A trial that fails
    removes its earlier file, so an option every trial would trip on
    must not get that far.

    Raises
    ------
    ValueError
        If an option is invalid.
    """
    if o.kernel not in ("exact", "matched", "exporter"):
        raise ValueError(f"unknown kernel {o.kernel!r}")
    if o.interp not in INTERP_ORDER:
        raise ValueError(f"unknown interpolation {o.interp!r}")
    if o.var_fac not in ("mean", "full"):
        raise ValueError(f"unknown var_fac {o.var_fac!r} (mean or full)")
    if isinstance(o.deflate, bool) or not (
        isinstance(o.deflate, (int, np.integer)) and 0 <= o.deflate <= 9
    ):
        raise ValueError(f"deflate {o.deflate!r} is not a gzip level 0..9")
    try:
        blur = float(o.blur)
    except (TypeError, ValueError):
        blur = math.nan
    if not (math.isfinite(blur) and blur >= 0):
        raise ValueError(f"blur {o.blur!r} is not a finite width >= 0 px")
    if o.activity_mask is not None:
        if not isinstance(o.activity_mask, MaskRule):
            raise ValueError("activity_mask must be a MaskRule or None")
        o.activity_mask.check()


def _check_channels(channels: tuple[int, ...] | None, num_channels: int) -> None:
    """Refuse channels outside the movie's one-based 1..numChannels.

    Raises
    ------
    ValueError
        If a channel is outside 1..num_channels.
    """
    bad = [c for c in channels or () if not 1 <= int(c) <= num_channels]
    if bad:
        raise ValueError(f"channels {bad} are not among the movie's channels 1..{num_channels}")


def _run_jobs(jobs: list, workers: int) -> Iterator[dict]:
    """Yield each job's record, in order of completion with several workers.

    Yields
    ------
    dict
        The record of one exported trial.
    """
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield export_trial(job)
        return
    ctx = get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=ctx) as ex:
        yield from ex.map(export_trial, jobs)


def _line(label: str, q: dict) -> str:
    """Return one progress line for a trial record.

    Returns
    -------
    str
        The line: the trial's error, or its frame and source counts and QC figures.
    """
    head = f"[export-f0] {label} path {q['path']} trial {q['trial']}: "
    if "error" in q:
        return head + q["error"]
    return (
        f"{head}{q['frames']} frames, {q['nSources']} sources, peak r "
        f"{q['peakR']:.2f}, disk slope {q['diskSlope']:.2f}, event "
        f"residual {q['eventResidualFraction']:.2f}, ring core "
        f"{q['eventRatioCore']:.2f} ({q['seconds']} s)"
    )


def find_table(run_dir: Path) -> Path:
    """Find the trial_table.h5 in or above a run folder.

    Returns
    -------
    Path
        The first trial_table.h5 found in run_dir or its parents.

    Raises
    ------
    FileNotFoundError
        If there is no trial_table.h5 in or above run_dir.
    """
    for d in (run_dir, *run_dir.parents):
        if (d / "trial_table.h5").exists():
            return d / "trial_table.h5"
    raise FileNotFoundError(f"no trial_table.h5 in or above {run_dir}: give --table")


# ------------------------------------------------------------------ CLI


def add_arguments(p: argparse.ArgumentParser) -> None:
    """``giant export-f0``'s arguments."""
    p.add_argument("run", help="the giant silo run folder")
    p.add_argument("out", help="output folder (Path<k>/trial_<NNN>.h5)")
    p.add_argument(
        "--table",
        default=None,
        help="the session's trial_table.h5 (default: in or above the run)",
    )
    p.add_argument(
        "--moco-dir",
        default=None,
        help="registered movies and alignment files (default: the "
        "table's savedr/motion_correction)",
    )
    p.add_argument(
        "--baseline-dir",
        default=None,
        help="F0 network baselines (<stem>_BASELINE-80Hz.h5): provenance "
        "and the target-over-baseline QC",
    )
    p.add_argument(
        "--data-dir",
        default=None,
        help="raw .dat/.meta folder, for the lines per cycle (default: "
        "the table's datadr; without it the kernels reach 3 dt)",
    )
    p.add_argument(
        "--kernel",
        choices=("exact", "matched", "exporter"),
        default="exact",
        help="200 Hz traces to 80 Hz frames: exact (default; r x200 + "
        "(1 - r) exporter's, r = (dt200/dt80)^2), matched "
        "(sqrt(dt80^2 - dt200^2)) or exporter (the MATLAB exporter's dt80, "
        "smooths fast events twice)",
    )
    p.add_argument(
        "--blur",
        type=float,
        default=0.0,
        help="Gaussian blur (px) of the footprints (default 0)",
    )
    p.add_argument(
        "--interp",
        choices=tuple(INTERP_ORDER),
        default="linear",
        help="how footprints move into the trial: linear (default) or cubic",
    )
    p.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=None,
        help="one-based channels to write (default: SILo's activity channel)",
    )
    p.add_argument(
        "--var-fac",
        choices=("mean", "full"),
        default="mean",
        help="varFacDS: per-pixel mean (default) or every frame",
    )
    p.add_argument("--deflate", type=int, default=1, help="HDF5 gzip level (default 1)")
    p.add_argument(
        "--label",
        default="",
        help="session label (default: the run folder's name)",
    )
    p.add_argument(
        "--giant-ref",
        default="",
        help="GIAnT version or commit of the run (metadata)",
    )
    p.add_argument(
        "--paths",
        type=int,
        nargs="+",
        default=None,
        help="one-based paths (default all)",
    )
    p.add_argument(
        "--trials",
        type=int,
        nargs="+",
        default=None,
        help="one-based trials (default: all SILo analysed; a default "
        "export removes earlier trial files of the exported paths it does "
        "not write)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="trials exported at once (default 1)",
    )
    p.add_argument(
        "--ignore-sources",
        action="store_true",
        help="export with zero activity (raw residual checks)",
    )
    d = MaskRule()
    p.add_argument(
        "--activity-mask",
        action="store_true",
        help="write mask/activity: frames x pixels where the fine-tuning "
        "loss is zeroed, from SILo's source-level fit (off by default)",
    )
    p.add_argument(
        "--mask-k",
        type=float,
        default=d.k,
        help=f"mask threshold on dF_denoised in noise SDs (default {d.k:g})",
    )
    p.add_argument(
        "--mask-margin",
        type=float,
        default=d.margin_px,
        help=f"mask dilation of each footprint (px, default {d.margin_px:g})",
    )
    p.add_argument(
        "--mask-widen",
        type=float,
        default=d.widen_tau,
        help=f"mask widening after each crossing, in decay constants (default {d.widen_tau:g})",
    )
    p.add_argument(
        "--mask-share",
        type=int,
        default=d.share_frames,
        help="mask frames added on both sides (samples shared by "
        f"neighbouring frames; default {d.share_frames})",
    )
    p.add_argument(
        "--mask-spots",
        choices=("none", "seeds"),
        default=d.spots,
        help=f"also mask seeds without a source in every frame (default {d.spots})",
    )
    p.add_argument(
        "--event-stats",
        action="store_true",
        help="write event_statistics.json (SILo's event rates, sizes, "
        "widths and synchrony per path; off by default)",
    )


def run_command(args: argparse.Namespace) -> int:
    """Handle giant export-f0; nonzero if any trial failed.

    Returns
    -------
    int
        1 if any trial failed, otherwise 0.
    """
    options = ExportOptions(
        kernel=args.kernel,
        blur=args.blur,
        interp=args.interp,
        channels=tuple(args.channels) if args.channels else None,
        var_fac=args.var_fac,
        deflate=args.deflate,
        label=args.label,
        giant_ref=args.giant_ref,
        paths=tuple(args.paths) if args.paths else None,
        trials=tuple(args.trials) if args.trials else None,
        workers=args.workers,
        ignore_sources=args.ignore_sources,
        activity_mask=(
            MaskRule(
                k=args.mask_k,
                margin_px=args.mask_margin,
                widen_tau=args.mask_widen,
                share_frames=args.mask_share,
                spots=args.mask_spots,
            )
            if args.activity_mask
            else None
        ),
        event_stats=args.event_stats,
    )
    summary = export_run(
        args.run,
        args.out,
        args.table,
        args.moco_dir,
        args.baseline_dir,
        args.data_dir,
        options,
    )
    return int(any("error" in q for q in summary["trials"]))
