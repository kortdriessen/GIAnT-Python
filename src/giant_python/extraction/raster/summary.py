"""SILo's output files in GIAnT-MATLAB's schema.

Port of what SILo.m (GIAnT-MATLAB main 5a0673b) does after extraction:
the kinetics test (:mod:`~giant_python.extraction.raster.kinetics`), the
experiment summary (saveExperimentSummaryH5.m), the per-trial summary
(savePerTrialSummaryH5.m) and the trial table's source_extraction
fields. The files have MATLAB's names, sizes, orientation (column-major:
h5py shows MATLAB's dimensions reversed), classes and /row_major = 0,
so that MATLAB's h5read and GIAnT-Python's
:func:`~giant_python.io.hdf5.load_struct_h5` read them as MATLAB's.

Trials are processed one at a time: a path's trials may be given as
:class:`~giant_python.extraction.raster.results.TrialOutcome` objects or
as functions that load them (from results files), so that a session's
traces need not all be in memory. The sources' traces are written to their
datasets trial by trial; per-trial footprints are kept (pixels x sources
per trial) to write the profile images.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import h5py
import numpy as np
import numpy.typing as npt

from ...io.hdf5 import write_matlab_value
from .kinetics import (
    KineticsTest,
    mean_snr,
    reject_fast_sources,
    source_minutes,
    weak_sources,
)
from .plan import ExtractionPlan
from .results import TrialOutcome, TrialShape
from .seeding import seed_heights
from .trial_data import upsample_motion

TrialSource = Union[None, TrialOutcome, Callable[[], TrialOutcome]]


@dataclass
class AlignmentRecord:
    """The registration's per-frame motion of one trial (MATLAB's aData).

    It is as the experiment summary's frame_info uses it.

    Attributes
    ----------
    ds_frames : ndarray
        One-based line of each registered frame (DSframes).
    motion_r, motion_c : ndarray
        Row and column motion of each registered frame (motionDSr,
        motionDSc).
    motion_z : ndarray or None
        motionDSz, when the file has it.
    online_x, online_y, online_z : ndarray or None
        The online motion correction (slap2.onlineMotion?shift).
    z_depth : float
        slap2.Z_depths (NaN when missing).
    """

    ds_frames: np.ndarray
    motion_r: np.ndarray
    motion_c: np.ndarray
    motion_z: np.ndarray | None = None
    online_x: np.ndarray | None = None
    online_y: np.ndarray | None = None
    online_z: np.ndarray | None = None
    z_depth: float = math.nan


def read_alignment_record(path: str | Path) -> AlignmentRecord:
    """Read what the summary needs from a ``*_ALIGNMENTDATA.h5``.

    Parameters
    ----------
    path : str or Path
        The alignment file (MATLAB's or GIAnT-Python's).

    Returns
    -------
    AlignmentRecord
    """

    def vec(f: h5py.File, name: str) -> np.ndarray | None:
        """Return a dataset as a flat float64 vector, or None.

        Parameters
        ----------
        f : h5py.File
            The open file.
        name : str
            The dataset's path in the file.

        Returns
        -------
        ndarray or None
            The dataset's values as a flat float64 vector; None when the file has no such
            dataset.
        """
        if name not in f:
            return None
        return np.asarray(f[name][()], dtype=np.float64).ravel()

    with h5py.File(path, "r") as f:
        z = vec(f, "slap2/Z_depths")
        return AlignmentRecord(
            ds_frames=vec(f, "DSframes"),
            motion_r=vec(f, "motionDSr"),
            motion_c=vec(f, "motionDSc"),
            motion_z=vec(f, "motionDSz"),
            online_x=vec(f, "slap2/onlineMotionXshift"),
            online_y=vec(f, "slap2/onlineMotionYshift"),
            online_z=vec(f, "slap2/onlineMotionZshift"),
            z_depth=float(z[0]) if z is not None and z.size else math.nan,
        )


@dataclass
class PathResult:
    """Everything the summaries need of one imaging path.

    Attributes
    ----------
    plan : ExtractionPlan
        The path's plan (images, alignment, sources, selected pixels,
        per-trial peaks).
    trials : list
        One entry per trial of the trial table: None (not extracted), a
        TrialOutcome, or a function returning it.
    alignment : list
        One AlignmentRecord (or None) per trial; needed for the trials
        that have an outcome.
    roi_labels : list of str
        The user ROIs' labels.
    roi_masks : list of ndarray of bool
        Their masks in the consensus frame.
    z_depth : float
        The path's Z_depths (NaN: not written).
    trial_peaks : list or None
        Each trial's own peaks (zero-based [amplitude, row, col,
        sigma] in its registered frame, or None); None uses the plan's.
    kinetics : KineticsTest or None
        Set by :func:`kinetics_test`.
    """

    plan: ExtractionPlan
    trials: list
    alignment: list
    roi_labels: list = field(default_factory=list)
    roi_masks: list = field(default_factory=list)
    z_depth: float = math.nan
    trial_peaks: list | None = None
    kinetics: KineticsTest | None = None

    def outcome(self, t: int) -> TrialOutcome | None:
        """Return trial t's outcome (loaded if given as a function).

        Parameters
        ----------
        t : int
            Zero-based trial index.

        Returns
        -------
        TrialOutcome or None
            The trial's outcome; None when the trial has none (not extracted, or beyond
            trials).
        """
        entry = self.trials[t] if t < len(self.trials) else None
        return entry() if callable(entry) else entry

    def sizes(self, t: int) -> TrialShape | None:
        """Return trial t's sizes (None without an outcome).

        They come from its loader's sizes() when it has one (reading no traces), else
        from its outcome.

        Parameters
        ----------
        t : int
            Zero-based trial index.

        Returns
        -------
        TrialShape or None
            The trial's sizes; None without an outcome.
        """
        entry = self.trials[t] if t < len(self.trials) else None
        if hasattr(entry, "sizes"):
            return entry.sizes()
        out = self.outcome(t)
        return None if out is None else TrialShape.of(out)

    def activity_ls(self, t: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Return trial t's activity-channel least-squares traces and SNR.

        They are (ls[0], snr) of its outcome (None without activity): from its
        loader's activity_ls() when it has one (reading only those),
        else from its outcome.

        Parameters
        ----------
        t : int
            Zero-based trial index.

        Returns
        -------
        tuple of (ndarray, ndarray) or None
            The activity channel's least-squares traces ls[0] and the sources' SNR;
            None without activity.
        """
        entry = self.trials[t] if t < len(self.trials) else None
        if hasattr(entry, "activity_ls"):
            return entry.activity_ls()
        out = self.outcome(t)
        if out is None or out.activity is None:
            return None
        return out.activity.ls[0], out.activity.snr


def kinetics_test(
    result: PathResult,
    tau_s: float,
    analyze_hz: float,
    min_score: float,
    min_snr: float = 0.0,
    min_event_rate: float = 0.0,
    judge_below: float | None = None,
) -> KineticsTest:
    """Run the kinetics test on a path (rejectFastSources).

    The activity channel's least-squares traces of every extracted trial
    are scored; the result is stored in result.kinetics. With
    min_snr or min_event_rate (events per minute) above 0 the
    evidence test
    (:func:`~giant_python.extraction.raster.kinetics.weak_sources`, not in
    MATLAB) removes the weak sources too. The event criterion is skipped
    when the kinetics test counts no events at all: no trial has traces,
    or the sensor's decay is under 3 frames. With judge_below the
    evidence test judges only the sources whose seed height in the plan's
    combined image
    (:func:`~giant_python.extraction.raster.seeding.seed_heights`, robust
    SDs) is below it, or unknown; stronger seeds are kept whatever their
    evidence.

    Returns
    -------
    KineticsTest
        The kinetics test, also stored in result.kinetics.
    """
    traces, snrs = [], []
    for t in range(len(result.trials)):
        got = result.activity_ls(t)
        if got is not None:
            traces.append(np.asarray(got[0], dtype=np.float64))
            snrs.append(got[1])
    n = result.plan.n_sources
    kin = reject_fast_sources(traces, n, tau_s, analyze_hz, min_score)
    if min_snr > 0 or min_event_rate > 0:
        counted = any(np.size(t) for t in traces) and (int(np.floor(tau_s * analyze_hz + 0.5)) >= 3)
        kin.snr = mean_snr(snrs, n)
        kin.event_rate = np.full(n, np.nan)
        if counted:
            minutes = source_minutes(traces, n, analyze_hz)
            ok = minutes > 0
            kin.event_rate[ok] = kin.n_events[ok] / minutes[ok]
        kin.weak = weak_sources(
            kin.snr,
            kin.event_rate,
            min_snr,
            min_event_rate if counted else 0.0,
        )
        if judge_below is not None:
            plan = result.plan
            kin.seed_height = seed_heights(plan.act_im, plan.source_rows, plan.source_cols)
            kin.weak &= ~(kin.seed_height >= judge_below)
        kin.keep = kin.keep & ~kin.weak
    result.kinetics = kin
    return result.kinetics


def _ordered(num_channels: int, activity_channel: int) -> np.ndarray:
    """Return the zero-based file channels in analysis order (activity first).

    Returns
    -------
    ndarray
        The channels' file indices (int64), the activity channel first.
    """
    a = activity_channel - 1
    return np.r_[np.arange(a, num_channels), np.arange(a)].astype(np.int64)


def _nearest(ds: np.ndarray, values: np.ndarray, lines: npt.ArrayLike) -> np.ndarray:
    """Return MATLAB interp1(ds, values, lines, 'nearest', 'extrap').

    Ties go to the right; one registered frame: its value throughout.

    Returns
    -------
    ndarray
        The nearest values at each of lines.
    """
    lines = np.asarray(lines, dtype=np.float64)
    if ds.size == 1:
        return np.full(lines.shape, float(values[0]))
    right = np.clip(np.searchsorted(ds, lines, side="right"), 1, ds.size - 1)
    left = right - 1
    take_right = (lines - ds[left]) >= (ds[right] - lines)
    return values[np.where(take_right, right, left)]


def _pchip(ds: np.ndarray, values: np.ndarray, lines: npt.ArrayLike) -> np.ndarray:
    """Return interp1(..., 'pchip', 'extrap') as the loader upsamples motion.

    Returns
    -------
    ndarray
        The motion values interpolated at each of lines.
    """
    return upsample_motion(ds, values, np.asarray(lines, dtype=np.float64))


class _Writer:
    """Values written into an HDF5 file as saveStructToH5.m would."""

    def __init__(self, f: h5py.File) -> None:
        """Wrap an open file."""
        self.f = f

    def put(self, path: str, value: object) -> None:
        """Write a value (MATLAB orientation) at /a/b/name.

        Empty values are skipped and groups exist only above datasets, as in MATLAB.
        """
        parent, name = path.rsplit("/", 1)
        if np.ndim(value) and np.size(value) == 0:
            return
        grp = self.f.require_group(parent) if parent else self.f
        write_matlab_value(grp, name, value)

    def create(
        self, path: str, size: tuple, dtype: npt.DTypeLike, compressed: bool = False
    ) -> h5py.Dataset:
        """Create an empty dataset of MATLAB size size.

        It is contiguous, or with compressed deflated in chunks of one column of images
        (the first HDF5 axis, along which :func:`_profile_blocks` writes and readers take
        blocks), split along the last axis if a column exceeds 1 GiB.

        Returns
        -------
        h5py.Dataset
            The new dataset.
        """
        parent, name = path.rsplit("/", 1)
        grp = self.f.require_group(parent) if parent else self.f
        shape = tuple(size[::-1])
        options = {}
        if compressed and all(shape):
            chunk = [1] + list(shape[1:])
            item = np.dtype(dtype).itemsize
            while np.prod(chunk) * item > 2**30 and chunk[-1] > 1:
                chunk[-1] = (chunk[-1] + 1) // 2
            options = {
                "chunks": tuple(chunk),
                "compression": "gzip",
                "compression_opts": 1,
                "shuffle": True,
            }
        return grp.create_dataset(name, shape=shape, dtype=dtype, **options)


def _profile_blocks(
    ds: h5py.Dataset,
    images: Callable[[int, int], np.ndarray],
    cols_per_block: int = 64,
    reversed_order: bool = False,
) -> None:
    """Write images (..., rows, cols) as MATLAB's (..., rows, cols) array.

    The array (h5py: reversed) is written in blocks of columns.

    images(c0, c1) returns the block's array in MATLAB orientation,
    (lead..., rows, c1 - c0), or with reversed_order already in the
    file's (h5py's) orientation, (c1 - c0, rows, ...lead reversed),
    which saves transposing a large block. A block that
    :func:`_deflated_by_column` allows is written by
    :func:`_write_deflated` (the same stored bytes, deflated in threads),
    any other through h5py.
    """
    n_cols = ds.shape[0]
    for c0 in range(0, n_cols, cols_per_block):
        c1 = min(n_cols, c0 + cols_per_block)
        block = images(c0, c1)
        block = np.ascontiguousarray(block) if reversed_order else np.ascontiguousarray(block.T)
        level = _deflated_by_column(ds, block, c1 - c0)
        if level is not None:
            _write_deflated(ds, c0, block, level)
        else:
            ds[c0:c1] = block


_DEFLATE_THREADS = 8
"""Most threads that deflate a block's chunks at once (zlib releases the
GIL)."""

_DEFLATE_MEMORY = 4 * 2**30
"""What :func:`_write_deflated`'s scheduling aims its buffers at, bytes:
a target for choosing the threads (:func:`_deflate_threads`), not a hard
limit; the true peak can exceed it by about a chunk (up to the 1 GiB that
:meth:`_Writer.create` makes), besides the block itself."""


def _deflated_by_column(ds: h5py.Dataset, block: np.ndarray, n_cols: int) -> int | None:
    """Return the deflate level when block can be written by :func:`_write_deflated`.

    That is when block (n_cols indices of the first
    axis, the file's orientation, contiguous) can be written into ds
    by :func:`_write_deflated` with the bytes that writing it through
    HDF5 stores; None otherwise (it is then written through h5py).

    That needs the dataset as :meth:`_Writer.create` makes a compressed
    one: at least two-dimensional, of a fixed-width numeric type (booleans,
    integers, floats), in chunks of one index of the first axis, whole
    along the middle axes; the filters shuffle then deflate, and no
    other; the block of the dataset's type and of its shape there (no
    conversion, no broadcasting). Where the chunks overhang the last
    axis, HDF5 completes the last one with the fill value, as
    :func:`_write_deflated` with zeros: the fill value must be zero and
    written (fill time not 'never'), which also makes an extended dataset
    read zeros there as it would.

    Returns
    -------
    int or None
        The deflate level; None when the block cannot be written by
        :func:`_write_deflated`.
    """
    chunks = ds.chunks
    if (
        chunks is None
        or ds.ndim < 2
        or ds.dtype.kind not in "biuf"
        or chunks[0] != 1
        or tuple(chunks[1:-1]) != tuple(ds.shape[1:-1])
        or block.dtype != ds.dtype
        or block.shape != (n_cols,) + tuple(ds.shape[1:])
        or not block.flags.c_contiguous
    ):
        return None
    plist = ds.id.get_create_plist()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    if [f[0] for f in filters] != [
        h5py.h5z.FILTER_SHUFFLE,
        h5py.h5z.FILTER_DEFLATE,
    ]:
        return None
    if ds.shape[-1] % chunks[-1]:
        zero_fill = (
            plist.fill_value_defined() != h5py.h5d.FILL_VALUE_UNDEFINED
            and plist.get_fill_time() != h5py.h5d.FILL_TIME_NEVER
            and not np.asarray(ds.fillvalue, ds.dtype).tobytes().strip(b"\0")
        )
        if not zero_fill:
            return None
    return int(filters[1][2][0])


def _shuffled(data: np.ndarray, chunks: tuple) -> np.ndarray:
    """Return one chunk as HDF5's shuffle filter passes it on.

    That is the first byte of
    every element, then the second, ...; data is the chunk's part of
    the block (a view, all of the chunk but the end of the last axis
    where the chunk overhangs it, completed here with zeros).

    Returns
    -------
    ndarray
        The shuffled chunk, ``(itemsize, *chunks)`` bytes (uint8).
    """
    size = data.dtype.itemsize
    out = np.empty((size,) + tuple(chunks), np.uint8)
    n = data.shape[-1]
    # the elements' bytes, (..., n, bytes): a view (the last axis of
    # the block is contiguous)
    as_bytes = data.view(np.uint8).reshape(data.shape + (size,))
    out[..., :n] = np.moveaxis(as_bytes, -1, 0)
    out[..., n:] = 0
    return out


def _deflate_threads(chunk_bytes: int) -> int:
    """Return the threads for :func:`_write_deflated`, 1 to _DEFLATE_THREADS.

    As
    many as fit _DEFLATE_MEMORY at the estimate of about four chunk
    sizes per thread (see there). The estimate is what the scheduling
    aims at, not a bound: the true peak can exceed it by about a chunk.

    Returns
    -------
    int
        The number of threads.
    """
    fit = _DEFLATE_MEMORY // (4 * max(int(chunk_bytes), 1))
    return int(max(1, min(_DEFLATE_THREADS, fit)))


def _write_deflated(ds: h5py.Dataset, c0: int, block: np.ndarray, level: int) -> None:
    """Write block at index c0 of the first axis of a dataset, deflated in threads.

    The dataset is one that
    :func:`_deflated_by_column` allows, its chunks shuffled and deflated
    at level in threads and written as they are stored
    (write_direct_chunk), in order: the file holds the bytes that
    writing the block through HDF5's filters stores (zlib's compress
    at the same level is HDF5's deflate filter), but one core's deflating
    no longer sets the time. A chunk that overhangs the last axis is
    completed with zeros, as HDF5 completes it with the zero fill value.

    Memory: at most 2 x threads chunks are given to the threads and
    not yet written (the queue is bounded; a slow write holds back the
    deflating). The buffers are estimated at about four chunk sizes per
    thread: a chunk being deflated holds its shuffled copy and the
    compressed output zlib is making (for data that do not compress,
    about the chunk, more while zlib grows it), while earlier results
    are still held until they are written (their compressed bytes, at
    most about a chunk each). :func:`_deflate_threads` chooses the
    threads so that this estimate fits _DEFLATE_MEMORY (4 GiB). It is
    what the scheduling aims at, not a bound: the true peak can exceed it
    by about a chunk (a result held while the next output is made),
    besides the block itself. Footprint images are mostly zeros and
    compress far below a chunk.
    """
    import zlib
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    chunks = ds.chunks
    depth = chunks[-1]
    threads = _deflate_threads(int(np.prod(chunks)) * block.dtype.itemsize)
    zero = (0,) * (block.ndim - 2)

    def deflate(i: int, t0: int) -> bytes:
        """Return the stored bytes of one chunk.

        Returns
        -------
        bytes
            The chunk, shuffled and deflated.
        """
        data = block[i : i + 1, ..., t0 : t0 + depth]
        return zlib.compress(_shuffled(data, chunks), level)

    def store(item: tuple[int, int, Future[bytes]]) -> None:
        """Write one deflated chunk."""
        i, t0, future = item
        ds.id.write_direct_chunk((c0 + i,) + zero + (t0,), future.result())

    pending: deque = deque()
    with ThreadPoolExecutor(threads) as pool:
        for i in range(block.shape[0]):
            for t0 in range(0, block.shape[-1], depth):
                if len(pending) >= 2 * threads:
                    store(pending.popleft())
                pending.append((i, t0, pool.submit(deflate, i, t0)))
        while pending:
            store(pending.popleft())


def _footprint_images(
    footprints: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple,
    c0: int,
    c1: int,
) -> np.ndarray:
    """Return footprints (pixels, sources) as images (sources, rows, c1 - c0).

    The images are of columns c0:c1 (zero elsewhere).

    Returns
    -------
    ndarray
        The images, float32.
    """
    sel = (cols >= c0) & (cols < c1)
    out = np.zeros((footprints.shape[1], shape[0], c1 - c0), np.float32)
    out[:, rows[sel], cols[sel] - c0] = footprints[sel].T
    return out


def _write_path(
    ew: _Writer,
    pw: _Writer,
    name: str,
    result: PathResult,
    n_trials: int,
    num_channels: int,
    activity_channel: int,
) -> None:
    """Write one path's groups of both summaries.

    Raises
    ------
    ValueError
        If a trial's traces and frames differ in number.
    """
    plan = result.plan
    frame_offset = None if plan.frame_offset is None else np.asarray(plan.frame_offset)
    kin = result.kinetics
    n_src_all = plan.n_sources
    keep = kin.keep if kin is not None else np.ones(n_src_all, bool)
    kept = np.flatnonzero(keep)
    ordered = _ordered(num_channels, activity_channel)
    h, w = plan.shape
    sel_rows, sel_cols = plan.selected_pixels()

    if not math.isnan(result.z_depth):
        ew.put(f"{name}/Z_depths", np.array([[float(result.z_depth)]]))

    # first pass: frame counts and which trials have sources
    counts = np.zeros(n_trials, dtype=np.int64)
    has_sources = np.zeros(n_trials, bool)
    has_core = False
    n_analyzed = 0
    n_global = 0
    for t in range(n_trials):
        size = result.sizes(t)
        if size is None:
            continue
        counts[t] = size.n_frames
        n_global = n_global or size.n_global
        if size.trace_shape is not None:
            if size.trace_shape[-1] != counts[t]:
                raise ValueError(f"trial {t}: traces and frames differ")
            has_sources[t] = True
            has_core = has_core or bool(getattr(size, "has_core", False))
            n_analyzed = n_analyzed or size.trace_shape[0]
    total = int(counts.sum())
    n_kept = kept.size
    write_sources = bool(has_sources.any()) and n_kept > 0

    # rejected sources (before any early return, as MATLAB)
    if kin is not None and (~keep).any():
        rej = np.flatnonzero(~keep)
        ew.put(
            f"{name}/sources/rejected/seed_coords",
            np.column_stack([
                np.zeros(rej.size),
                plan.source_rows[rej].astype(np.float64),
                plan.source_cols[rej].astype(np.float64),
            ]),
        )
        ew.put(
            f"{name}/sources/rejected/kinetic_score",
            kin.score[rej].reshape(-1, 1).astype(np.float64),
        )
        ew.put(
            f"{name}/sources/rejected/kinetic_n_events",
            kin.n_events[rej].reshape(-1, 1).astype(np.int32),
        )
        if kin.weak is not None:
            # not in MATLAB's schema: which were removed by the evidence
            # test (1) rather than the kinetics test (0), and their SNR
            ew.put(
                f"{name}/sources/rejected/weak",
                kin.weak[rej].reshape(-1, 1).astype(np.int8),
            )
            ew.put(
                f"{name}/sources/rejected/SNR",
                kin.snr[rej].reshape(-1, 1).astype(np.float64),
            )
            ew.put(
                f"{name}/sources/rejected/event_rate",
                kin.event_rate[rej].reshape(-1, 1).astype(np.float64),
            )

    # frame_info, global and user-ROI traces, and the sources' traces
    fi = {k: np.full(total, np.nan) for k in ("oX", "oY", "oZ", "nX", "nY", "nZ")}
    lines = np.zeros(total)
    discard = np.zeros(total, bool)
    n_rois = len(result.roi_masks)
    gf = np.full((n_global, total), np.nan) if n_global else None
    rf = np.full((n_rois, num_channels, total), np.nan)
    rfs = np.full((n_rois, num_channels, total), np.nan)
    temporal = {}
    if write_sources and total and n_analyzed:
        # F0_core (not in MATLAB's schema): when the trials' results have
        # core baselines; NaN in a trial whose results have none
        keys = ("dF_ls", "dF_denoised", "events", "F0")
        for key in keys + (("F0_core",) if has_core else ()):
            temporal[key] = ew.create(
                f"{name}/sources/temporal/{key}",
                (n_kept, num_channels, total),
                np.float64,
            )
    analyzed = ordered[:n_analyzed]
    snr = np.full((n_kept, n_trials), np.nan)
    profile_sum = np.zeros((sel_rows.size, n_kept))
    n_profile = 0
    per_trial_fp: dict = {}
    f0_trials: dict = {}
    off = 0
    for t in range(n_trials):
        n = int(counts[t])
        if n == 0:
            continue
        out = result.outcome(t)
        rec = out.record
        idx = slice(off, off + n)
        discard[idx] = rec.discard
        fl = np.asarray(rec.frame_lines, dtype=np.float64)
        lines[idx] = fl
        al = result.alignment[t] if t < len(result.alignment) else None
        if al is not None and al.ds_frames is not None:
            dr, dc = plan.shifts[t]
            if frame_offset is not None and t < frame_offset.shape[0]:
                # the shifts include the trial's frame offset; without it
                # the motion does not jump where the ROIs changed
                dr, dc = dr + frame_offset[t, 0], dc + frame_offset[t, 1]
            if al.motion_c is not None:
                fi["oX"][idx] = _pchip(al.ds_frames, al.motion_c, fl) + dc
            if al.motion_r is not None:
                fi["oY"][idx] = _pchip(al.ds_frames, al.motion_r, fl) + dr
            if al.motion_z is not None:
                fi["oZ"][idx] = _pchip(al.ds_frames, al.motion_z, fl)
            for key, values in (
                ("nX", al.online_x),
                ("nY", al.online_y),
                ("nZ", al.online_z),
            ):
                if values is not None:
                    fi[key][idx] = _nearest(al.ds_frames, values, fl)
        if gf is not None and rec.global_f.size:
            gf[:, idx] = rec.global_f
        if n_rois:
            if rec.roi_f.size:
                rf[:, ordered[: rec.roi_f.shape[1]], idx] = rec.roi_f
            if rec.roi_fsvd.size:
                rfs[:, ordered[: rec.roi_fsvd.shape[1]], idx] = rec.roi_fsvd
        act = out.activity
        if act is not None and act.f0_image is not None:
            f0_trials[t] = act.f0_image
        if act is None and temporal:
            # a trial loaded but not extracted: NaN, as MATLAB's arrays
            slab = np.full((n, num_channels, n_kept), np.nan)
            for key in temporal:
                temporal[key][idx] = slab
        if act is not None and write_sources:
            if temporal:
                for key, arr in (
                    ("dF_ls", act.ls),
                    ("dF_denoised", act.denoised),
                    ("events", act.events),
                    ("F0", act.f0),
                    ("F0_core", act.f0_core),
                ):
                    if key not in temporal:
                        continue
                    slab = np.full((n, num_channels, n_kept), np.nan)
                    if arr is not None:
                        for c, ch in enumerate(analyzed):
                            slab[:, ch, :] = arr[c][kept].T
                    temporal[key][idx] = slab
            if np.size(act.snr) == n_src_all:
                snr[:, t] = np.asarray(act.snr, dtype=np.float64)[kept]
            fp = np.asarray(act.footprints)[:, kept]
            fp32 = np.where(np.isnan(fp), 0, fp).astype(np.float32)
            profile_sum += fp32
            n_profile += 1
            per_trial_fp[t] = np.asarray(fp, dtype=np.float32)
        off += n

    ew.put(
        f"{name}/frame_info/trial_num_frames",
        counts.reshape(-1, 1).astype(np.int32),
    )
    ew.put(f"{name}/frame_info/offlineXshifts", fi["oX"].reshape(-1, 1))
    ew.put(f"{name}/frame_info/offlineYshifts", fi["oY"].reshape(-1, 1))
    if not np.isnan(fi["oZ"]).all():
        ew.put(f"{name}/frame_info/offlineZshifts", fi["oZ"].reshape(-1, 1))
    ew.put(
        f"{name}/frame_info/frame_line_idxs",
        lines.reshape(-1, 1).astype(np.int32),
    )
    ew.put(f"{name}/frame_info/discard_frames", discard.reshape(-1, 1))
    ew.put(f"{name}/frame_info/onlineXshifts", fi["nX"].reshape(-1, 1))
    ew.put(f"{name}/frame_info/onlineYshifts", fi["nY"].reshape(-1, 1))
    ew.put(f"{name}/frame_info/onlineZshifts", fi["nZ"].reshape(-1, 1))
    affine = np.full((n_trials, 2, 3), np.nan)
    m = min(n_trials, plan.warp.affine.shape[0])
    affine[:m] = plan.warp.affine[:m]
    ew.put(f"{name}/frame_info/trial_alignment_affine", affine)
    if frame_offset is not None and frame_offset.any():
        # where each trial's registered image starts on the raster,
        # relative to the earliest (the maps above include it)
        off = np.zeros((n_trials, 2), np.int32)
        m = min(n_trials, frame_offset.shape[0])
        off[:m] = frame_offset[:m]
        ew.put(f"{name}/frame_info/trial_frame_offset", off)
    if plan.warp.is_patchwise:
        # the full map as a displacement field: consensus pixel (r, c) is
        # read from the trial's registered image at (r, c) + displacement
        # (the same in zero- and one-based pixels)
        h, w = plan.shape
        disp = np.full((n_trials, 2, h, w), np.nan, np.float32)
        rr = np.arange(h, dtype=np.float64)[:, None]
        cc = np.arange(w, dtype=np.float64)[None, :]
        for t in np.flatnonzero(plan.warp.aligned[:m]):
            r_t, c_t = plan.warp.grid_coords(int(t), (h, w))
            disp[t, 0] = r_t - rr
            disp[t, 1] = c_t - cc
        ew.put(f"{name}/frame_info/trial_alignment_displacement", disp)

    # visualizations
    mean_im = np.asarray(plan.mean_im, dtype=np.float64)
    ew.put(
        f"{name}/visualizations/mean_im",
        mean_im.transpose(2, 0, 1)[:, None],
    )
    f0_vals = _f0_values(f0_trials, n_trials, sel_rows.size, num_channels, ordered)
    if f0_vals is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f0_mean = np.nanmean(f0_vals, axis=0)  # all-NaN pixels: NaN
        f0_im = np.full((num_channels, h, w), np.nan, np.float32)
        f0_im[:, sel_rows, sel_cols] = f0_mean
        ew.put(f"{name}/visualizations/F0_im", f0_im[:, None])
    ew.put(
        f"{name}/visualizations/act_im",
        np.asarray(plan.act_im, dtype=np.float64)[None],
    )
    if n_kept:
        ew.put(
            f"{name}/visualizations/act_im_peaks",
            np.column_stack([
                np.zeros(n_kept),
                plan.source_rows[kept].astype(np.float64),
                plan.source_cols[kept].astype(np.float64),
            ]),
        )
    if gf is not None and total:
        ew.put(f"{name}/global/F", gf)
    if n_rois:
        ew.put(
            f"{name}/user_rois/labels",
            np.array(result.roi_labels, dtype=object).reshape(-1, 1),
        )
        masks = np.zeros((n_rois, 1, h, w), np.uint8)
        for r, mask in enumerate(result.roi_masks):
            masks[r, 0] = mask
        ew.put(f"{name}/user_rois/mask", masks)
        if total:
            ew.put(f"{name}/user_rois/F", rf)
            ew.put(f"{name}/user_rois/Fsvd", rfs)

    if write_sources:
        mean_fp = (profile_sum / n_profile).astype(np.float32)
        ds = ew.create(f"{name}/sources/spatial/profiles", (n_kept, 1, h, w), np.float32)
        _profile_blocks(
            ds,
            lambda c0, c1: _footprint_images(mean_fp, sel_rows, sel_cols, (h, w), c0, c1)[:, None],
        )
        ew.put(
            f"{name}/sources/spatial/coords",
            _centroids(mean_fp, sel_rows, sel_cols, zero_if_empty=True),
        )
        if (~np.isnan(snr)).any():
            ok = ~np.isnan(snr)
            mean_snr = np.full(n_kept, np.nan)
            some = ok.any(axis=1)
            mean_snr[some] = np.where(ok, snr, 0).sum(1)[some] / ok.sum(1)[some]
            ew.put(f"{name}/sources/temporal/SNR", mean_snr.reshape(-1, 1))
        if kin is not None and kin.score.size == n_src_all:
            ew.put(
                f"{name}/sources/temporal/kinetic_score",
                kin.score[kept].reshape(-1, 1).astype(np.float64),
            )
            ew.put(
                f"{name}/sources/temporal/kinetic_n_events",
                kin.n_events[kept].reshape(-1, 1).astype(np.int32),
            )

    _write_per_trial(
        pw,
        name,
        result,
        n_trials,
        kept,
        per_trial_fp,
        snr,
        write_sources,
        f0_vals,
        int(ordered[0]),
    )


def _centroids(
    fp: np.ndarray, rows: np.ndarray, cols: np.ndarray, zero_if_empty: bool
) -> np.ndarray:
    """Return zero-based [0, row, col] centroid of each footprint (pixels, sources).

    It is 0 (experiment summary) or NaN (per trial) where a
    footprint sums to 0 or less.

    Returns
    -------
    ndarray
        The centroids (sources, 3).
    """
    fp = np.where(np.isnan(fp), 0.0, np.asarray(fp, dtype=np.float64))
    wsum = fp.sum(axis=0)
    out = np.zeros((fp.shape[1], 3))
    fill = 0.0 if zero_if_empty else np.nan
    out[:, 1:] = fill
    ok = wsum > 0
    out[ok, 1] = (fp[:, ok] * rows[:, None]).sum(0) / wsum[ok]
    out[ok, 2] = (fp[:, ok] * cols[:, None]).sum(0) / wsum[ok]
    return out


def _peaks_to_consensus(plan: ExtractionPlan, t: int, peaks: np.ndarray) -> np.ndarray:
    """Return a trial's own peaks (found in its registered image) in the consensus frame.

    They are (n, 2) rows and columns: through the inverse of the trial's
    map, or minus its shift (MATLAB's savePerTrialSummaryH5).

    Returns
    -------
    ndarray
        The peaks' rows and columns in the consensus frame, (n, 2).
    """
    warp = plan.warp
    if t < warp.n_trials and warp.aligned[t] and not warp.is_shift(t):
        rows, cols = warp.inverse(t, peaks[:, 1], peaks[:, 2])
        return np.column_stack([rows, cols])
    shift = plan.shifts[t] if t < plan.shifts.shape[0] else np.full(2, np.nan)
    return peaks[:, 1:3] - shift


def _f0_values(
    f0_trials: dict,
    n_trials: int,
    n_pixels: int,
    num_channels: int,
    ordered: np.ndarray,
) -> np.ndarray | None:
    """Return the trials' F0 values at the selected pixels (trials, channels, pixels).

    They are float32, in file channel order, from each trial's f0_image
    (analyzed channels in analysis order x selected pixels); NaN for
    channels not analyzed and trials without one. None when no trial has
    one. Only the selected pixels are kept, so the images are written in
    blocks (:func:`_write_f0`).

    Returns
    -------
    ndarray or None
        The F0 values; None when no trial has an F0 image.

    Raises
    ------
    ValueError
        If a trial's F0 image does not have n_pixels pixels.
    """
    if not f0_trials:
        return None
    vals = np.full((n_trials, num_channels, n_pixels), np.nan, np.float32)
    for t, img in f0_trials.items():
        img = np.asarray(img, dtype=np.float64)
        if img.shape[1] != n_pixels:
            raise ValueError(
                f"trial {t}: an F0 image of {img.shape[1]} pixels; the plan selects {n_pixels}"
            )
        for c in range(img.shape[0]):
            vals[t, int(ordered[c])] = img[c]
    return vals


def _user_roi_f0(
    masks: Sequence[np.ndarray],
    f0_vals: np.ndarray,
    pixels: tuple[np.ndarray, np.ndarray],
    shape: tuple[int, int],
    activity_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return each user ROI's mean F0 over its mask per channel and trial, and its coverage.

    The mean is (rois, channels, trials) and the coverage is the share of its mask
    pixels with an
    F0 value in the activity channel (rois, trials)
    (GIAnT-MATLAB's user_rois/per_trial_F0 and
    per_trial_F0_coverage); mask pixels that are not selected have no
    value.

    Returns
    -------
    tuple of (ndarray, ndarray)
        The mean F0 (rois, channels, trials) and the coverage (rois, trials).
    """
    n_trials, n_ch, _ = f0_vals.shape
    rows, cols = pixels
    h, w = shape
    n_rois = len(masks)
    mean = np.full((n_rois, n_ch, n_trials), np.nan)
    coverage = np.zeros((n_rois, n_trials))
    for r, mask in enumerate(masks):
        m = np.asarray(mask, dtype=bool)
        if m.shape != (h, w) or not m.any():
            continue
        inside = m[rows, cols]  # selected pixels in the mask
        vals = f0_vals[:, :, inside].astype(np.float64)  # trials, ch, px
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean[r] = np.nanmean(vals, axis=2).T
        coverage[r] = np.isfinite(vals[:, activity_index, :]).sum(axis=1) / m.sum()
    return mean, coverage


def _write_f0(
    pw: _Writer,
    name: str,
    masks: Sequence[np.ndarray],
    f0_vals: np.ndarray | None,
    pixels: tuple[np.ndarray, np.ndarray],
    shape: tuple[int, int],
    activity: int,
) -> None:
    """Write the per-trial summary's F0 images, in blocks of columns.

    Also the user ROIs' F0 (nothing without F0 images).
    """
    if f0_vals is None:
        return
    n_trials, n_ch, _ = f0_vals.shape
    rows, cols = pixels
    h, w = shape
    ds = pw.create(
        f"{name}/visualizations/per_trial_F0_im",
        (n_trials, n_ch, 1, h, w),
        np.float32,
    )

    def block(c0: int, c1: int) -> np.ndarray:
        """Return columns c0:c1 of every trial's F0 images.

        Returns
        -------
        ndarray
            The block of F0 images in the file's orientation.
        """
        out = np.full((n_trials, n_ch, 1, h, c1 - c0), np.nan, np.float32)
        sel = (cols >= c0) & (cols < c1)
        out[:, :, 0, rows[sel], cols[sel] - c0] = f0_vals[:, :, sel]
        return out

    _profile_blocks(ds, block)
    if masks:
        roi_f0, coverage = _user_roi_f0(masks, f0_vals, pixels, shape, activity)
        pw.put(f"{name}/user_rois/per_trial_F0", roi_f0)
        pw.put(f"{name}/user_rois/per_trial_F0_coverage", coverage)


def _write_per_trial(
    pw: _Writer,
    name: str,
    result: PathResult,
    n_trials: int,
    kept: np.ndarray,
    per_trial_fp: dict,
    snr: np.ndarray,
    write_sources: bool,
    f0_vals: np.ndarray | None = None,
    activity_index: int = 0,
) -> None:
    """Write one path's group of the per-trial summary.

    The trials'
    F0 images and the user ROIs' F0 are written when f0_vals is given, see
    :func:`_f0_values`; activity_index is the zero-based file channel
    of the activity.
    """
    plan = result.plan
    h, w = plan.shape
    act_aligned = np.full((n_trials, h, w), np.nan)
    mean_aligned = np.full((n_trials, h, w, plan.mean_aligned.shape[3]), np.nan)
    m = min(n_trials, plan.act_aligned.shape[0])
    act_aligned[:m] = plan.act_aligned[:m]
    mean_aligned[:m] = plan.mean_aligned[:m]
    imaged = ~np.isnan(act_aligned).all(axis=(1, 2))
    mean_aligned[~imaged] = np.nan
    pw.put(
        f"{name}/visualizations/per_trial_mean_im",
        mean_aligned.transpose(0, 3, 1, 2)[:, :, None],
    )
    pw.put(f"{name}/visualizations/per_trial_act_im", act_aligned[:, None])
    _write_f0(
        pw,
        name,
        result.roi_masks,
        f0_vals,
        plan.selected_pixels(),
        (h, w),
        activity_index,
    )
    peaks = plan.trial_peaks if result.trial_peaks is None else result.trial_peaks
    if any(p is not None for p in peaks):
        n_peaks = np.zeros(n_trials, dtype=np.int32)
        for t in range(min(n_trials, len(peaks))):
            if peaks[t] is not None:
                n_peaks[t] = np.asarray(peaks[t]).reshape(-1, 4).shape[0]
        pw.put(
            f"{name}/visualizations/per_trial_num_peaks",
            n_peaks.reshape(-1, 1),
        )
        most = int(n_peaks.max(initial=0))
        if most:
            out = np.full((n_trials, most, 3), np.nan)
            for t in np.flatnonzero(n_peaks):
                p = np.asarray(peaks[t]).reshape(-1, 4)
                out[t, : p.shape[0], 0] = 0
                out[t, : p.shape[0], 1:] = _peaks_to_consensus(plan, t, p)
            pw.put(f"{name}/visualizations/per_trial_act_im_peaks", out)
    if not write_sources:
        return
    n_kept = kept.size
    rows, cols = plan.selected_pixels()
    coords = np.full((n_trials, n_kept, 3), np.nan)
    coords[:, :, 0] = 0
    for t, fp in per_trial_fp.items():
        coords[t] = _centroids(fp, rows, cols, zero_if_empty=False)
    _write_trial_profiles(pw, name, per_trial_fp, rows, cols, (h, w), n_trials, n_kept)
    pw.put(f"{name}/sources/spatial/per_trial_coords", coords)
    pw.put(f"{name}/sources/temporal/per_trial_SNR", snr.T.copy())


def _write_trial_profiles(
    pw: _Writer,
    name: str,
    per_trial_fp: dict,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
    n_trials: int,
    n_kept: int,
) -> None:
    """Write the per-trial summary's per_trial_profiles.

    Each trial's
    footprints per_trial_fp (pixels x kept sources, at the selected
    pixels rows, cols; their NaN are set to 0 here, in place) as
    images of shape, NaN for trials without.
    """
    h, w = shape
    # every trial's footprints as images: almost all zeros, and trials x
    # sources x rows x cols values (100 GB per path for 200 trials of a
    # 0.6 megapixel field if stored as they are), so they are deflated
    ds = pw.create(
        f"{name}/sources/spatial/per_trial_profiles",
        (n_trials, n_kept, 1, h, w),
        np.float32,
        compressed=True,
    )

    # NaN (outside a subproblem) as 0, once per trial and in place (the
    # centroids above are taken; a session's footprints take GBs)
    fp32 = {}
    for t, fp in per_trial_fp.items():
        fp = np.asarray(fp, dtype=np.float32)
        fp[np.isnan(fp)] = 0
        fp32[t] = fp
    fill = np.full(n_trials, np.nan, np.float32)
    fill[list(fp32)] = 0

    def block(c0: int, c1: int) -> np.ndarray:
        """Return columns c0:c1 of every trial's profiles.

        They are in the file's
        orientation (cols, rows, 1, sources, trials): MATLAB's (trials,
        sources, 1, rows, cols) reversed, built in place rather than
        transposed (a block of a long session is GBs).

        Returns
        -------
        ndarray
            The block of profiles in the file's orientation.
        """
        out = np.empty((c1 - c0, h, 1, n_kept, n_trials), np.float32)
        out[...] = fill  # 0 in the trials with profiles, NaN in the others
        sel = (cols >= c0) & (cols < c1)
        r, c = rows[sel], cols[sel] - c0
        for t, fp in fp32.items():
            out[c, r, 0, :, t] = fp[sel]
        return out

    _profile_blocks(ds, block, reversed_order=True)


def write_summaries(
    experiment_path: str | Path,
    per_trial_path: str | Path,
    paths: Sequence[PathResult | None],
    params: dict,
    n_trials: int,
    num_channels: int,
    activity_channel: int,
) -> None:
    """Write experiment_summary.h5 and per_trial_summary.h5.

    Ports of saveExperimentSummaryH5.m and savePerTrialSummaryH5.m;
    both files are written under temporary names and moved into place when
    complete. Run :func:`kinetics_test` on each path first (a path without
    it keeps every source and gets no kinetics fields).

    Parameters
    ----------
    experiment_path, per_trial_path : str or Path
        The two files (replaced).
    paths : sequence of (PathResult or None)
        One entry per imaging path of the trial table; None for a path
        without valid trials (it is left out, as in MATLAB).
    params : dict
        The params struct (:meth:`SiloParams.to_matlab`).
    n_trials : int
        Trials of the trial table (the trial axis of the per-trial file).
    num_channels : int
        Channels of the recording.
    activity_channel : int
        One-based activity channel.
    """
    targets = [Path(experiment_path), Path(per_trial_path)]
    tmps = [p.with_name(f"{p.name}.{os.getpid()}.partial") for p in targets]
    try:
        with h5py.File(tmps[0], "w") as fe, h5py.File(tmps[1], "w") as fp:
            ew, pw = _Writer(fe), _Writer(fp)
            for d, result in enumerate(paths):
                if result is None:
                    continue
                _write_path(
                    ew,
                    pw,
                    f"Path{d + 1}",
                    result,
                    n_trials,
                    num_channels,
                    activity_channel,
                )
            for key, value in params.items():
                ew.put(f"params/{key}", value)
            for f in (fe, fp):
                f.create_dataset("row_major", data=np.zeros((1, 1), np.uint8))
        for tmp, target in zip(tmps, targets):
            os.replace(tmp, target)
    except BaseException:
        for tmp in tmps:
            if tmp.exists():
                tmp.unlink()
        raise
