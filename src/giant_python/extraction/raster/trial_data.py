"""A SLAP2 trial's raw data at the selected pixels, at the extraction rate.

Port of the SLAP2 branch of loadTrial in GIAnT-MATLAB's
processAllTrials_Async.m and of its helpers slap2FramesAt,
rawFramesAt, compensationPad, onlineCompensation and
blockCompensation, with the 'Pixels' mode of slap2FrameSums:

* frames are formed from the raw file at analyze_hz (200 Hz), with
  getImages' exponential kernel but without invalid samples, only at the
  raster pixels that the wanted points' bilinear neighbours fall on;
* each wanted point of the consensus frame is read at its position in the
  trial's registered frame (the across-trial warp) plus the within-trial
  motion, which is the registration's motion interpolated to the frames;
* with registration's compensateOnline, frames are formed with the
  online motion correction undone, block by block;
* besides the data and its variance multiplier at the selected pixels, the
  loader returns the global trace (labeled pixels) and the user-ROI traces
  (plain and denoised by a rank-3 SVD, nansvd.m).

Conventions: images are (rows, cols) in MATLAB's orientation; lines are
one-based, as in MATLAB and :mod:`giant_python.registration`; pixel and
frame indices are zero-based. Selected pixels are listed in MATLAB's
column-major order of the map (find(selPix)). The warp takes and returns
zero-based (row, col) coordinates.
"""

from __future__ import annotations

import math
import os
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Union

import h5py
import numpy as np
import numpy.typing as npt
import torch
from scipy.interpolate import PchipInterpolator

from ...io.slap2_raster import (
    INVALID_SAMPLE,
    RasterLayout,
    raster_exclusion,
    raster_layout,
    read_raster_samples,
)
from ...registration.compensation import LineOffsets, line_offsets
from ...registration.frames import PixelFormer
from ...registration.multiroi import matlab_colon
from ...registration.outputs import matlab_round
from .localization import matlab_prctile

SVD_COMPONENTS = 3
"""Rank of the user-ROI denoising (nansvd(D, 3, 10, nanThresh))."""

SVD_ITERATIONS = 10
"""Most gap-filling iterations of the user-ROI denoising."""


@dataclass(frozen=True)
class TrialLoadParams:
    """The parameters of SILo that the trial loader uses.

    Attributes
    ----------
    analyze_hz : float
        Frame rate of the extraction (analyzeHz).
    activity_channel : int
        One-based channel of the activity signal (activityChannel); it
        becomes channel 0 of the data.
    photon_scale : float or None
        Raw counts per unit of the data (``photonScale``; 25 for SLAP2).
        ``None`` measures the trial's physical single-photon pulse gain
        ``g2 = E[A^2] / E[A]`` on the activity channel.
    baseline_window_s : float
        Window of the moving mean that fills missing samples
        (baselineWindow_Glu_s; baselineWindow_samps frames).
    nan_thresh : float
        Largest share of missing samples of a pixel or frame used in the
        user-ROI denoising (nanThresh).
    block_frames : int
        Frames formed around one online offset (MATLAB's blocksize).
    variance_mode : {'freshness', 'kernel'}
        Per-sample variance multiplier finv: MATLAB's reciprocal summed
        weights 1 / sum(c * F1) ('freshness'), or the
        pooling-conserved exponential-kernel variance factor
        kappa_dt * sum(c * F2) / sum(c * F1)^2 ('kernel').
    unmixing_matrix : tuple of ((float, float), (float, float)), optional
        2x2 forward spectral mixing matrix in analysis order. When set,
        paired user-ROI pixel traces are dynamically unmixed before SVD
        denoising so ``roi_fsvd`` denoises the true unmixed channels.
    roi_extract : bool
        When True, run principled user-ROI extraction (non-negative spatial
        footprint + ``finv`` WLS, asymmetric B-spline baseline with Z-motion
        regression, fixed-time ``Fsvd`` baseline, and OASIS AR(1)
        deconvolution).
    roi_baseline_window_s : float
        Physical baseline window in seconds for user-ROI B-spline and ``Fsvd``
        detrending when ``roi_extract`` is True (default 15.0).
    roi_tau_s : float
        Activity-channel decay constant in seconds for user-ROI AR(1)
        deconvolution (default 0.03).
    roi_tau2_s : float
        Secondary-channel decay constant in seconds for user-ROI AR(1)
        deconvolution (default 0.35).
    roi_lam_z : float
        OASIS L1 event penalty multiplier in noise-SD units (default 2.0).
    """

    analyze_hz: float = 200.0
    activity_channel: int = 1
    photon_scale: Optional[float] = 25.0
    baseline_window_s: float = 4.0
    nan_thresh: float = 0.33
    block_frames: int = 600
    variance_mode: str = "freshness"
    unmixing_matrix: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
    roi_extract: bool = False
    roi_baseline_window_s: float = 15.0
    roi_tau_s: float = 0.024
    roi_tau2_s: float = 0.15
    roi_lam_z: float = 2.0

    def __post_init__(self) -> None:
        """Validate variance_mode and photon_scale.

        Raises
        ------
        ValueError
            If variance_mode is not 'freshness' or 'kernel'.
        """
        if self.variance_mode not in ("freshness", "kernel"):
            raise ValueError(
                f"variance_mode must be 'freshness' or 'kernel', not {self.variance_mode!r}"
            )
        if self.photon_scale is not None:
            if isinstance(self.photon_scale, bool):
                raise ValueError(
                    f"photon_scale must be positive and finite, not {self.photon_scale!r}"
                )
            ps = float(self.photon_scale)
            if not (math.isfinite(ps) and ps > 0):
                raise ValueError(
                    f"photon_scale must be positive and finite, not {self.photon_scale!r}"
                )

    @property
    def baseline_window_samps(self) -> float:
        """``baselineWindow_samps``: the fill window in frames."""
        return self.baseline_window_s * self.analyze_hz

    def ordered_channels(self, num_channels: int) -> list:
        """Zero-based file channels in analysis order (activity first).

        Parameters
        ----------
        num_channels : int
            The recording's number of channels.

        Returns
        -------
        list of int
            The zero-based channels: the activity channel, those after it,
            then those before it.

        Raises
        ------
        ValueError
            If activity_channel is not an integer, or not one of the
            recording's 1-based channels.
        """
        a = self.activity_channel
        if isinstance(a, bool) or not isinstance(a, (int, np.integer)):
            raise ValueError(f"activity_channel must be an integer, not {a!r}")
        a = int(a)
        if not 1 <= a <= num_channels:
            raise ValueError(
                f"activity_channel {a} is not one of the {num_channels} channels (1-based)"
            )
        return list(range(a - 1, num_channels)) + list(range(a - 1))


@dataclass(frozen=True)
class RigidShift:
    """An across-trial shift: the default warp of a trial.

    Maps the consensus position (row, col) to (row + row_shift,
    col + col_shift) of the trial's registered frame (SILo's
    motOutput). The loader adds a shift to the frames' motion, as MATLAB
    does; any other callable is evaluated at every wanted pixel.
    """

    row: float = 0.0
    col: float = 0.0

    def __call__(self, rows: npt.ArrayLike, cols: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Return the trial-frame position of consensus points.

        Parameters
        ----------
        rows, cols : array-like
            Zero-based consensus rows and columns of the points.

        Returns
        -------
        tuple of np.ndarray
            The points' zero-based rows and columns in the trial's
            registered frame.
        """
        return np.asarray(rows) + self.row, np.asarray(cols) + self.col


@dataclass(frozen=True)
class OnlineCompensation:
    """How frames are formed with the online motion correction undone.

    Attributes
    ----------
    offsets : LineOffsets
        Online offsets of the recording's lines.
    ref_offset : ndarray
        Header offset [x, y] whose lines stay in place.
    mapping : ndarray
        2 x 2 matrix taking an offset difference [dx; dy] to the
        [row; col] displacement of the samples.
    """

    offsets: LineOffsets
    ref_offset: np.ndarray
    mapping: np.ndarray

    def displacement(self, lines: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Integer (rows, cols) displacement of the samples of lines.

        Parameters
        ----------
        lines : ndarray of int
            One-based lines (any shape; clipped to the recording).

        Returns
        -------
        tuple of np.ndarray
            The row and column displacement of each line's samples, in
            pixels, with the shape of lines.

        Raises
        ------
        ValueError
            If the mapping gives a displacement that is not whole pixels.
        """
        idx = np.clip(np.asarray(lines), 1, self.offsets.x.size) - 1
        dx = self.offsets.x[idx] - self.ref_offset[0]
        dy = self.offsets.y_eff[idx] - self.ref_offset[1]
        m = self.mapping
        dr = m[0, 0] * dx + m[0, 1] * dy
        dc = m[1, 0] * dx + m[1, 1] * dy
        if np.any(dr != np.round(dr)) or np.any(dc != np.round(dc)):
            raise ValueError("the mapping must give integer shifts")
        return dr.astype(np.int64), dc.astype(np.int64)


@dataclass
class TrialAlignment:
    """What the loader reads from a trial's ``*_ALIGNMENTDATA.h5``.

    Attributes
    ----------
    ds_frames : ndarray
        One-based line of each registered frame (DSframes).
    motion_r, motion_c : ndarray
        Row and column motion of each registered frame.
    align_hz : float
        Frame rate of the registration.
    view_r, view_c : ndarray
        Row and column of the trimmed raster image (one-based, before
        motion) that each row and column of the registered frame reads
        (slap2.viewR(:, 1), slap2.viewC(1, :)).
    trim_rows, trim_cols : ndarray of int
        One-based DMD rows and columns of the trimmed raster image.
    compensation : dict or None
        The slap2/onlineCompensation record when registration undid the
        online motion correction (refOffset, frameRefX,
        frameRefY, mapping, yLead).
    """

    ds_frames: np.ndarray
    motion_r: np.ndarray
    motion_c: np.ndarray
    align_hz: float
    view_r: np.ndarray
    view_c: np.ndarray
    trim_rows: np.ndarray
    trim_cols: np.ndarray
    compensation: dict | None = None
    motion_z: np.ndarray | None = None

    @property
    def view_shape(self) -> tuple:
        """``(rows, cols)`` of the trial's registered frame."""
        return self.view_r.size, self.view_c.size


def _matlab_2d(ds: h5py.Dataset, row_major: bool) -> np.ndarray:
    """Return a 2-D dataset in MATLAB's orientation.

    Parameters
    ----------
    ds : h5py.Dataset
        The dataset.
    row_major : bool
        Whether the file stores arrays in row-major order (so no transpose).

    Returns
    -------
    np.ndarray
        The dataset as float64, transposed unless row_major.
    """
    a = np.asarray(ds[()], dtype=np.float64)
    return a if row_major else a.T


def _compensation_record(grp: h5py.Group, row_major: bool) -> dict | None:
    """Return the enabled onlineCompensation record of an alignment file.

    Parameters
    ----------
    grp : h5py.Group
        The file's slap2 group.
    row_major : bool
        Whether the file stores arrays in row-major order.

    Returns
    -------
    dict or None
        refOffset, frameRefX, frameRefY, mapping and
        yLead; None if the record is missing or not enabled.
    """
    if "onlineCompensation" not in grp:
        return None
    oc = grp["onlineCompensation"]
    if "enabled" not in oc or not np.asarray(oc["enabled"]).any():
        return None
    return {
        "refOffset": np.asarray(oc["refOffset"], np.float64).ravel(),
        "frameRefX": np.asarray(oc["frameRefX"], np.float64).ravel(),
        "frameRefY": np.asarray(oc["frameRefY"], np.float64).ravel(),
        "mapping": _matlab_2d(oc["mapping"], row_major),
        "yLead": np.asarray(oc["yLead"], np.float64).ravel(),
    }


def read_alignment(path: str | Path) -> TrialAlignment:
    """Read the loader's part of a trial's alignment file.

    Parameters
    ----------
    path : str or Path
        <trial>_ALIGNMENTDATA.h5 of MultiRoiRegistration (MATLAB or
        :mod:`giant_python.registration`). The per-frame variance factor is
        not read.

    Returns
    -------
    TrialAlignment
    """
    with h5py.File(path, "r") as f:
        row_major = "row_major" in f and bool(np.asarray(f["row_major"]).any())
        s2 = f["slap2"]
        mz = None
        if "onlineMotionZshift" in s2:
            mz = np.asarray(s2["onlineMotionZshift"], np.float64).ravel()
        elif "motionDSz" in f:
            mz = np.asarray(f["motionDSz"], np.float64).ravel()
        elif "onlineZshift" in f:
            mz = np.asarray(f["onlineZshift"], np.float64).ravel()
        return TrialAlignment(
            ds_frames=np.asarray(f["DSframes"], np.float64).ravel(),
            motion_r=np.asarray(f["motionDSr"], np.float64).ravel(),
            motion_c=np.asarray(f["motionDSc"], np.float64).ravel(),
            align_hz=float(np.asarray(f["alignHz"]).ravel()[0]),
            view_r=_matlab_2d(s2["viewR"], row_major)[:, 0].copy(),
            view_c=_matlab_2d(s2["viewC"], row_major)[0, :].copy(),
            trim_rows=np.asarray(s2["trimRows"]).ravel().astype(np.int64),
            trim_cols=np.asarray(s2["trimCols"]).ravel().astype(np.int64),
            compensation=_compensation_record(s2, row_major),
            motion_z=mz,
        )


def online_compensation(
    alignment: TrialAlignment,
    layout: RasterLayout,
    line_range: tuple[float, float],
    kernel_lines: int,
) -> tuple[OnlineCompensation | None, np.ndarray, np.ndarray]:
    """Return the compensation registration used and the motion to interpolate.

    Port of onlineCompensation. If registration undid the online motion
    correction, each registered frame's motion is relative to the DMD
    coordinates of its own offset; adding that offset (mapped to rows and
    columns, relative to the reference) gives the continuous tissue motion,
    which is what can be interpolated in time.

    Parameters
    ----------
    alignment : TrialAlignment
        The trial's alignment.
    layout : RasterLayout
        The recording's layout.
    line_range : (float, float)
        First and last line of the trial and its registered frames.
    kernel_lines : int
        The wider of the registration and extraction kernels, in lines.

    Returns
    -------
    comp : OnlineCompensation or None
        None when registration did not compensate.
    motion_r, motion_c : ndarray
        Motion of the registered frames: as saved, or with compensation
        relative to the frame of the reference offset.
    """
    motion_r = alignment.motion_r.astype(np.float64).copy()
    motion_c = alignment.motion_c.astype(np.float64).copy()
    oc = alignment.compensation
    if oc is None:
        return None, motion_r, motion_c
    margin = 2 * max(3 * kernel_lines, layout.lines_per_cycle) + 8
    lead = tuple(int(v) for v in oc["yLead"])
    offsets = line_offsets(layout, (line_range[0] - margin, line_range[1] + margin), lead)
    mapping = np.asarray(oc["mapping"], np.float64)
    ref = np.asarray(oc["refOffset"], np.float64)
    d = mapping @ (np.stack([oc["frameRefX"], oc["frameRefY"]]) - ref[:, None])
    comp = OnlineCompensation(offsets, ref, mapping)
    return comp, motion_r + d[0], motion_c + d[1]


def block_compensation(
    comp: OnlineCompensation | None, lines: npt.ArrayLike
) -> tuple[OnlineCompensation | None, tuple[float, float]]:
    """Compensation of a block of frames, around the block's median offset.

    Port of blockCompensation: forming a block around its own typical
    offset keeps the motion to apply, motion - shift, as small as
    without compensation.

    Parameters
    ----------
    comp : OnlineCompensation or None
        The trial's compensation.
    lines : ndarray of int
        One-based lines of the block's frames.

    Returns
    -------
    comp_block : OnlineCompensation or None
        comp with the block's reference offset.
    shift : (float, float)
        (rows, cols) of the block's frame relative to the trial's
        reference frame; (0, 0) without compensation.
    """
    if comp is None:
        return None, (0.0, 0.0)
    idx = np.asarray(lines, dtype=np.int64) - 1
    ref = matlab_round([np.median(comp.offsets.x[idx]), np.median(comp.offsets.y_eff[idx])])
    shift = comp.mapping @ (ref - comp.ref_offset)
    return replace(comp, ref_offset=ref), (float(shift[0]), float(shift[1]))


def compensation_pad(
    comp: OnlineCompensation | None, layout: RasterLayout, times: npt.ArrayLike, dt: int
) -> int:
    """Largest shift that compensation applies to the lines of some frames.

    Port of compensationPad: samples of lines on another offset than
    the reference move by up to this many pixels, possibly past the trimmed
    raster. 0 without compensation.

    Parameters
    ----------
    comp : OnlineCompensation or None
        The trial's compensation.
    layout : RasterLayout
        The recording's layout.
    times : array-like of int
        One-based line times of the frames.
    dt : int
        Kernel time constant in lines.

    Returns
    -------
    int
        The largest shift in pixels.
    """
    if comp is None:
        return 0
    times = np.asarray(times, dtype=np.int64)
    reach = max(3 * dt, layout.lines_per_cycle)
    lines = np.arange(
        max(1, int(times.min()) - reach),
        min(comp.offsets.x.size, int(times.max()) + reach) + 1,
    )
    dr, dc = comp.displacement(lines)
    return int(max(np.abs(dr).max(), np.abs(dc).max()))


class RasterPixelFrames:
    """getImages' frames of a block of times at chosen raster pixels.

    Port of rawFramesAt (slap2FrameSums with Boundary =
    'exclusive', MaskInvalid = true and Pixels): only the raster
    slots that can land on the wanted pixels are read and summed. Unlike
    getImages, invalid samples are left out, so a frame's value is the mean
    of each channel's valid samples.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    ids : ndarray of int
        One-based raster pixel IDs to form (sorted, unique). With
        compensation they are positions in the frame of the reference
        offset.
    times : ndarray of int
        One-based line times that will be requested (sets what is read).
    dt : int
        Kernel time constant in lines.
    channels : sequence of int
        Zero-based file channels, in the order of the output.
    comp : OnlineCompensation, optional
        Undo the online motion correction around comp.ref_offset.
    device : str or torch.device
        Where sums are formed.
    band : int
        Cycles per matrix product (see :class:`FrameFormer`).
    """

    def __init__(
        self,
        layout: RasterLayout,
        ids: np.ndarray,
        times: npt.ArrayLike,
        dt: int,
        channels: Sequence[int],
        comp: OnlineCompensation | None = None,
        device: str | torch.device = "cpu",
        band: int = 16,
    ) -> None:
        """Read the samples of the slots that land on the wanted pixels."""
        times = np.asarray(times, dtype=np.int64)
        self.dt = int(dt)
        self.channels = list(channels)
        self.comp = comp
        self.n_ids = int(ids.size)
        self._shape = (layout.n_rows, layout.n_cols)
        self._lut = np.full(layout.n_rows * layout.n_cols + 1, -1, np.int64)
        self._lut[ids] = np.arange(ids.size)
        p = layout.lines_per_cycle
        reach = max(3 * self.dt, p)
        lo = max(1, int(times.min()) - reach)
        hi = min(layout.total_lines, int(times.max()) + reach)
        shifts = np.zeros((1, 2), dtype=np.int64)
        if comp is not None:
            dr, dc = comp.displacement(np.arange(lo, hi + 1))
            shifts = np.unique(np.stack([dr, dc], 1), axis=0)
        slot_r = (layout.slot_pixel - 1) // layout.n_cols
        slot_c = (layout.slot_pixel - 1) % layout.n_cols
        keep = np.zeros(slot_r.size, dtype=bool)
        for dr, dc in shifts:
            keep |= self._landing(slot_r, slot_c, int(dr), int(dc)) >= 0
        sub = replace(
            layout,
            slot_line=layout.slot_line[keep],
            slot_pos=layout.slot_pos[keep],
            slot_pixel=layout.slot_pixel[keep],
        )
        c0, c1 = (lo - 1) // p, (hi - 1) // p + 1
        # samples behind the DMD curtain get no weight, as in registration
        samples = read_raster_samples(sub, (c0, c1), mask_unlit=True)
        self.former = PixelFormer(sub, samples, c0, 1, device, exclusive=True, band=band)

    def _landing(self, rows: np.ndarray, cols: np.ndarray, dr: int, dc: int) -> np.ndarray:
        """Index into ids of pixels moved by (dr, dc); -1 if none.

        Parameters
        ----------
        rows, cols : ndarray of int
            Zero-based raster rows and columns of the pixels.
        dr, dc : int
            Row and column shift.

        Returns
        -------
        np.ndarray
            For each pixel, the index into ids of the pixel it lands on
            after the shift; -1 where it lands on none.
        """
        n_rows, n_cols = self._shape
        r, c = rows + dr, cols + dc
        inside = (r >= 0) & (r < n_rows) & (c >= 0) & (c < n_cols)
        return self._lut[np.where(inside, r * n_cols + c + 1, 0)]

    def _group_index(
        self, dr: int, dc: int, sel: np.ndarray, n_frames: int, dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Where a displacement group's sums go in the (pixels, frames) totals.

        Parameters
        ----------
        dr, dc : int
            The group's displacement.
        sel : ndarray of int
            The frames with samples in the group.
        n_frames : int
            Frames in the totals.
        dev : torch.device
            Where the sums are formed.

        Returns
        -------
        flat : torch.Tensor of int64
            (kept pixels * len(sel),) flat index into a (n_ids + 1, n_frames)
            total of each kept pixel's sums in the group's frames, row-major.
        keep : torch.Tensor of int64 or None
            The former's pixels that land on a wanted pixel, None when all do.
        """
        dest = self._landing(self.former.rows, self.former.cols, dr, dc)
        landed = dest >= 0
        flat = (dest[landed][:, None] * n_frames + np.asarray(sel, np.int64)[None, :]).ravel()
        keep = None if landed.all() else torch.from_numpy(np.flatnonzero(landed)).to(dev)
        return torch.from_numpy(flat).to(dev), keep

    def _accum_shifted_w2(
        self, times: np.ndarray, size: tuple[int, int, int], dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accumulate shifted num, den, and den2 across groups.

        Parameters
        ----------
        times : ndarray of int
            One-based line times of the frames.
        size : tuple of int
            (channels, n_ids + 1, frames), the shape of the values.
        dev : torch.device
            Where the sums are formed.

        Returns
        -------
        values : torch.Tensor of float64
            (channels, n_ids + 1, frames) mean of each channel's valid
            samples (NaN in the last row).
        weight : torch.Tensor of float64
            (n_ids + 1, frames) summed kernel weight of the first
            channel's valid samples (NaN in the last row).
        den2 : torch.Tensor of float64
            (n_ids + 1, frames) summed squared weights (NaN in the last
            row).
        """
        num = torch.zeros(size, dtype=torch.float64, device=dev)
        den = torch.zeros_like(num)
        den2 = torch.zeros(size[1:], dtype=torch.float64, device=dev)
        for (dr, dc), sel, s_num, s_den, s_d2 in self.former.pixel_sums(
            times, self.dt, self.channels, self.comp.displacement, True
        ):
            flat, keep = self._group_index(dr, dc, sel, times.size, dev)
            _add_group(num, s_num, flat, keep)
            _add_group(den, s_den, flat, keep)
            _add_group(den2[None], s_d2[None], flat, keep)
        values = num.div_(den)
        weight = den[0]
        values[:, self.n_ids] = float("nan")
        weight[self.n_ids] = float("nan")
        den2[self.n_ids] = float("nan")
        return values, weight, den2

    def frames(self, times: npt.ArrayLike, return_w2: bool = False) -> tuple[torch.Tensor, ...]:
        """Frame values and weights at the wanted pixels.

        Parameters
        ----------
        times : array_like of int
            One-based line times, among those given at construction.
        return_w2 : bool
            Also return summed squared weights weight2 (n_ids + 1,
            frames).

        Returns
        -------
        values : torch.Tensor of float64
            (channels, n_ids + 1, frames): the mean of each channel's
            valid samples, NaN where a frame has none.
        weight : torch.Tensor of float64
            (n_ids + 1, frames): the summed kernel weight of the first
            channel's valid samples (0 where there are none).

        The last row of both is NaN: it stands for a pixel outside the
        image when frames are interpolated.
        """
        times = np.asarray(times, dtype=np.int64).ravel()
        f = self.former
        dev = f.device
        size = (len(self.channels), self.n_ids + 1, times.size)
        if self.comp is None:
            # one group: each sampled pixel's sums go to its own row
            (got,) = f.pixel_sums(times, self.dt, self.channels, None, return_w2)
            s_num, s_den = got[2], got[3]
            rows = torch.from_numpy(self._landing(f.rows, f.cols, 0, 0))
            rows = rows.to(dev)
            values = torch.full(size, float("nan"), dtype=torch.float64, device=dev)
            weight = torch.zeros(size[1:], dtype=torch.float64, device=dev)
            values.index_copy_(1, rows, s_num.div_(s_den))
            weight.index_copy_(0, rows, s_den[0])
            weight[self.n_ids] = float("nan")
            if not return_w2:
                return values, weight
            weight2 = torch.zeros(size[1:], dtype=torch.float64, device=dev)
            weight2.index_copy_(0, rows, got[4])
            weight2[self.n_ids] = float("nan")
            return values, weight, weight2
        if return_w2:
            return self._accum_shifted_w2(times, size, dev)
        num = torch.zeros(size, dtype=torch.float64, device=dev)
        den = torch.zeros_like(num)
        for (dr, dc), sel, s_num, s_den in f.pixel_sums(
            times, self.dt, self.channels, self.comp.displacement
        ):
            flat, keep = self._group_index(dr, dc, sel, times.size, dev)
            _add_group(num, s_num, flat, keep)
            _add_group(den, s_den, flat, keep)
        values = num.div_(den)
        weight = den[0]
        values[:, self.n_ids] = float("nan")
        weight[self.n_ids] = float("nan")
        return values, weight


def _add_group(
    total: torch.Tensor, part: torch.Tensor, flat: torch.Tensor, keep: torch.Tensor | None
) -> None:
    """Add a displacement group's sums into the totals (in place).

    Each kept pixel lands on its own wanted pixel and each of the group's frames once, so every
    element of the totals receives at most one addition: the result equals adding the group's sums
    widened to all frames with zeros, without forming them.

    Parameters
    ----------
    total : torch.Tensor
        (channels, n_ids + 1, frames) totals, contiguous; updated.
    part : torch.Tensor
        (channels, pixels, len(sel)) the group's sums at the former's pixels.
    flat, keep : torch.Tensor
        From :meth:`RasterPixelFrames._group_index`.
    """
    if keep is not None:
        part = part.index_select(1, keep)
    total.view(total.shape[0], -1).index_add_(1, flat, part.reshape(part.shape[0], -1))


def _kernel_scale(dt: int, lines_per_cycle: int, exclusive: bool = True) -> float:
    """Dense-line sum(w) / sum(w^2) scaling F2 / D^2 to 1 / D.

    Parameters
    ----------
    dt : int
        Kernel time constant in lines.
    lines_per_cycle : int
        Lines per scan cycle of the recording.
    exclusive : bool
        Whether the kernel's reach is one line shorter (exclusive boundary).

    Returns
    -------
    float
        sum(w) / sum(w^2) of the dense-line kernel weights w.
    """
    reach = max(3 * int(dt), int(lines_per_cycle)) - (1 if exclusive else 0)
    u = np.arange(-reach, reach + 1, dtype=np.float64)
    w = np.exp(-np.abs(u) / float(dt))
    return float(w.sum() / (w * w).sum())


def _freshness_scale(dt: int, lines_per_cycle: int, exclusive: bool = True) -> float:
    """Cycle-mean 1 / mean(F2 / F1) scaling 1 / D to F2 / D^2.

    Parameters
    ----------
    dt : int
        Kernel time constant in lines.
    lines_per_cycle : int
        Lines per scan cycle of the recording.
    exclusive : bool
        Whether the kernel's reach is one line shorter (exclusive boundary).

    Returns
    -------
    float
        1 / mean(F2 / F1) over the positions in a cycle where F1 is
        positive; 1 where there is none.
    """
    p = max(int(lines_per_cycle), 1)
    reach = max(3 * int(dt), p) - (1 if exclusive else 0)
    m_max = reach // p + 1
    m = np.arange(-m_max, m_max + 1, dtype=np.float64)[:, None]
    phi = np.arange(p, dtype=np.float64)[None, :]
    u = np.abs(m * p + phi)
    w = np.where(u <= reach, np.exp(-u / float(dt)), 0.0)
    f1 = w.sum(0)
    f2 = (w * w).sum(0)
    ok = f1 > 0
    return float(1.0 / np.mean(f2[ok] / f1[ok])) if ok.any() else 1.0


def _weighted_sum(
    values: torch.Tensor,
    weight: torch.Tensor,
    neighbours: Iterable[tuple[torch.Tensor, torch.Tensor]],
    weight2: torch.Tensor | None = None,
    kernel_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted bilinear sums of frames at points.

    values is (channels, pixels, frames) and weight (pixels,
    frames). neighbours yields, for each of the four neighbours, the
    row of values and weight that holds it for every point and
    frame, (points, frames), and its bilinear coefficient (broadcast to
    that shape). The coefficient times the neighbour's weight is its share;
    the result is NaN where a neighbour is. When weight2 is given,
    fq is kernel_scale * sum(c * weight2) / sum(c * weight)^2
    (pooling-conserved temporal kernel variance).

    Returns
    -------
    y : torch.Tensor
        (channels, points, frames) values.
    fq : torch.Tensor
        (points, frames) variance multiplier: the reciprocal of the
        summed shares, or the kernel-weighted factor (NaN where undefined).
    """
    n_f = values.shape[2]
    cols = torch.arange(n_f, device=values.device)[None, :]
    num = den = num2 = None
    for k, (row, coef) in enumerate(neighbours):
        # torch.take walks the flattened array in order, which is several
        # times faster than gather along the first axis
        flat = row * n_f + cols
        wf = torch.take(weight, flat).mul_(coef)
        if weight2 is not None:
            w2f = torch.take(weight2, flat).mul_(coef)
            num2 = w2f if num2 is None else num2.add_(w2f)
        if num is None:
            num = torch.empty(
                (values.shape[0],) + tuple(flat.shape),
                dtype=torch.float64,
                device=values.device,
            )
        for ch in range(values.shape[0]):
            term = torch.take(values[ch], flat).mul_(wf)
            if k == 0:
                num[ch] = term
            else:
                num[ch].add_(term)
        den = wf if den is None else den.add_(wf)
    num.div_(den)
    if num2 is not None:
        fq = num2.mul_(float(kernel_scale)).div_(den.mul(den))
        fq.masked_fill_(~(den > 0), float("nan"))
        return num, fq.masked_fill_(torch.isinf(fq), float("nan"))
    den.reciprocal_()
    return num, den.masked_fill_(torch.isinf(den), float("nan"))


def _jit_ok(*tensors: torch.Tensor | None) -> bool:
    """Return whether the compiled loader kernels can take these tensors (numba, CPU, 64-bit).

    Returns
    -------
    bool
        True when numba is available (:mod:`.jit_kernels`) and every tensor given is on the CPU
        as float64 (positions, values, weights) or int64 (the pixel table).
    """
    from . import jit_kernels

    if not jit_kernels.AVAILABLE:
        return False
    return all(
        t is None or (t.device.type == "cpu" and t.dtype in (torch.float64, torch.int64))
        for t in tensors
    )


def _interpolate(
    values: torch.Tensor,
    weight: torch.Tensor,
    tpos: torch.Tensor,
    shape: tuple[int, int],
    r_d: torch.Tensor,
    c_d: torch.Tensor,
    m_r: torch.Tensor,
    m_c: torch.Tensor,
    weight2: torch.Tensor | None = None,
    kernel_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear interpolation of frames at moving points (interpFrames).

    Point q is read in frame f at row r_d[q] + m_r[f] and column
    c_d[q] + m_c[f] (one-based) of the trimmed image of shape. Each
    of the four neighbours is weighted by its bilinear coefficient times its
    weight; a neighbour outside the image, or without valid samples, makes
    the result NaN. tpos maps the one-based row-major pixel index (0:
    outside) to the row of values (channels, pixels, frames) and
    weight (pixels, frames).

    Returns
    -------
    y : torch.Tensor
        (channels, points, frames) values.
    fq : torch.Tensor
        (points, frames) variance multiplier, the reciprocal of the
        summed weights (NaN where that is 0 or undefined).
    """
    n1, n2 = shape
    if _jit_ok(values, weight, weight2, tpos, r_d, c_d, m_r, m_c):
        from .jit_kernels import interpolate_points

        y, fq = interpolate_points(
            values.numpy(),
            weight.numpy(),
            None if weight2 is None else weight2.numpy(),
            tpos.numpy(),
            shape,
            r_d.numpy(),
            c_d.numpy(),
            m_r.numpy(),
            m_c.numpy(),
            kernel_scale,
        )
        return torch.from_numpy(y), torch.from_numpy(fq)
    r = r_d[:, None] + m_r[None, :]
    c = c_d[:, None] + m_c[None, :]
    rf, cf = torch.floor(r), torch.floor(c)
    fr, fc = r - rf, c - cf
    rc, cc = torch.ceil(r), torch.ceil(c)

    def neighbours() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Rows and coefficients of the four neighbours.

        Yields
        ------
        tuple of torch.Tensor
            The row of values and weight that holds the neighbour for
            every point and frame, and its bilinear coefficient.
        """
        for rk, ck, w in (
            (rf, cf, (1 - fc) * (1 - fr)),
            (rf, cc, fc * (1 - fr)),
            (rc, cf, (1 - fc) * fr),
            (rc, cc, fc * fr),
        ):
            ok = (rk >= 1) & (rk <= n1) & (ck >= 1) & (ck <= n2)
            yield tpos[(((rk - 1) * n2 + ck) * ok).long()], w

    return _weighted_sum(values, weight, neighbours(), weight2, kernel_scale)


class _WholePixels:
    """Neighbour lookup for points at whole pixels of the trimmed image.

    With points at whole pixels (a rigid across-trial shift, which is added
    to the motion), all points of a frame share their neighbours' offsets
    and bilinear coefficients. The pixel-to-row table is padded so that any
    neighbour of any point within the block's motion has a place in it
    (those outside the image map to the NaN row): a neighbour's row is then
    one table lookup at the point's place plus the frame's offset.

    Parameters
    ----------
    tpos : ndarray of int
        Row of each pixel of the trimmed image (row-major, after a leading
        entry for "outside").
    shape : (int, int)
        The trimmed image.
    r_d, c_d : ndarray
        The points' one-based rows and columns (whole numbers).
    m_r, m_c : ndarray
        The block's motion.
    device : torch.device
        Where frames are interpolated.
    """

    def __init__(
        self,
        tpos: np.ndarray,
        shape: tuple[int, int],
        r_d: np.ndarray,
        c_d: np.ndarray,
        m_r: np.ndarray,
        m_c: np.ndarray,
        device: torch.device,
    ) -> None:
        """Pad the table by the points' and the motion's reach."""
        n1, n2 = shape
        r_i, c_i = r_d.astype(np.int64), c_d.astype(np.int64)
        reach_r = (math.floor(m_r.min()), math.ceil(m_r.max()))
        reach_c = (math.floor(m_c.min()), math.ceil(m_c.max()))
        pad = max(
            0,
            1 - (int(r_i.min()) + reach_r[0]),
            int(r_i.max()) + reach_r[1] - n1,
            1 - (int(c_i.min()) + reach_c[0]),
            int(c_i.max()) + reach_c[1] - n2,
        )
        self.pad = pad
        self.width = n2 + 2 * pad
        table = np.full((n1 + 2 * pad, self.width), tpos[0], dtype=np.int64)
        table[pad : pad + n1, pad : pad + n2] = tpos[1:].reshape(n1, n2)
        self.table = torch.from_numpy(table.ravel()).to(device)
        base = (r_i - 1 + pad) * self.width + (c_i - 1 + pad)
        self.base = torch.from_numpy(base).to(device)[:, None]

    def interpolate(
        self,
        values: torch.Tensor,
        weight: torch.Tensor,
        m_r: np.ndarray,
        m_c: np.ndarray,
        weight2: torch.Tensor | None = None,
        kernel_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """:func:`_interpolate` for these points (equal to rounding).

        m_r and m_c are NumPy arrays of the frames' motion.

        Returns
        -------
        y : torch.Tensor
            (channels, points, frames) values.
        fq : torch.Tensor
            (points, frames) variance multiplier.
        """
        dev = values.device
        lo_r, lo_c = np.floor(m_r), np.floor(m_c)
        hi_r, hi_c = np.ceil(m_r), np.ceil(m_c)
        fr, fc = m_r - lo_r, m_c - lo_c
        coef = np.stack([(1 - fc) * (1 - fr), fc * (1 - fr), (1 - fc) * fr, fc * fr])
        off = np.stack([
            lo_r * self.width + lo_c,
            lo_r * self.width + hi_c,
            hi_r * self.width + lo_c,
            hi_r * self.width + hi_c,
        ]).astype(np.int64)
        coef = torch.from_numpy(coef).to(dev)
        off = torch.from_numpy(off).to(dev)
        neighbours = ((self.table[self.base + off[k][None, :]], coef[k]) for k in range(4))
        return _weighted_sum(values, weight, neighbours, weight2, kernel_scale)


def _whole_pixel_frames(m_r: np.ndarray, m_c: np.ndarray) -> bool:
    """Whether whole-pixel points share their neighbours in these frames.

    Not when a motion is within rounding of a whole pixel without being
    one: MATLAB's floor(point + motion) then depends on the point.

    Parameters
    ----------
    m_r, m_c : ndarray
        Row and column motion of the frames.

    Returns
    -------
    bool
        False if some motion is within rounding of a whole pixel without
        being one; True otherwise.
    """
    for m in (m_r, m_c):
        f = m - np.floor(m)
        if np.any((f != 0) & ((f < 1e-9) | (f > 1 - 1e-9))):
            return False
    return True


def _mark_pixels(
    shape: tuple[int, int],
    r_d: np.ndarray,
    c_d: np.ndarray,
    m_r: np.ndarray,
    m_c: np.ndarray,
) -> np.ndarray:
    """Pixels of the trimmed image within a block's motion of each point.

    Parameters
    ----------
    shape : tuple of int
        (rows, cols) of the trimmed image.
    r_d, c_d : ndarray
        One-based row and column of each point in the trimmed image.
    m_r, m_c : ndarray
        Motion of the block's frames.

    Returns
    -------
    np.ndarray
        Boolean image of shape, True at the pixels that a neighbour of a
        point can fall on within the block's motion.
    """
    n1, n2 = shape
    mark = np.zeros(shape, dtype=bool)
    r0 = np.floor(r_d + m_r.min()).astype(np.int64)
    c0 = np.floor(c_d + m_c.min()).astype(np.int64)
    for dr in range(math.ceil(m_r.max() - m_r.min()) + 2):
        for dc in range(math.ceil(m_c.max() - m_c.min()) + 2):
            r, c = r0 + dr, c0 + dc
            ok = (r >= 1) & (r <= n1) & (c >= 1) & (c <= n2)
            mark[r[ok] - 1, c[ok] - 1] = True
    return mark


def frames_at(
    layout: RasterLayout,
    channels: Sequence[int],
    times: npt.ArrayLike,
    dt: int,
    trim_rows: np.ndarray,
    trim_cols: np.ndarray,
    r_d: np.ndarray,
    c_d: np.ndarray,
    m_r: np.ndarray,
    m_c: np.ndarray,
    comp: OnlineCompensation | None = None,
    device: str | torch.device = "cpu",
    chunk: int = 128,
    band: int = 16,
    whole_pixels: bool = True,
    variance_mode: str = "freshness",
) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
    """Motion-corrected frames at points of the trimmed raster image.

    Port of slap2FramesAt: the frames getImages returns (without its
    invalid samples), trimmed to trim_rows x trim_cols and interpolated
    as interpFrames does, at rows r_d + m_r[f] and columns c_d +
    m_c[f] of frame f. Frames are formed only at the raster pixels
    that these points' neighbours can fall on.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    channels : sequence of int
        Zero-based file channels, in the order of the output.
    times : array_like of int
        One-based line times of the frames.
    dt : int
        Kernel time constant in lines.
    trim_rows, trim_cols : ndarray of int
        One-based DMD rows and columns of the trimmed image (contiguous).
    r_d, c_d : ndarray
        One-based row and column of each point in the trimmed image.
    m_r, m_c : ndarray
        Motion of each frame. With comp, motion estimated on frames
        formed around comp.ref_offset.
    comp : OnlineCompensation, optional
        Form the frames with the online motion correction undone.
    device : str or torch.device
        Where frames are formed and interpolated.
    chunk : int
        Frames interpolated at a time.
    band : int
        Cycles per matrix product (see :class:`FrameFormer`).
    whole_pixels : bool
        Use the faster interpolation for points at whole pixels (the same
        to rounding).

    Yields
    ------
    frames : slice
        The frames of this part.
    y : torch.Tensor of float64
        (channels, points, frames) values.
    fq : torch.Tensor of float64
        (points, frames) variance multiplier.
    """
    times = np.asarray(times, dtype=np.int64).ravel()
    m_r = np.asarray(m_r, dtype=np.float64)
    m_c = np.asarray(m_c, dtype=np.float64)
    r_d, c_d = np.asarray(r_d, np.float64), np.asarray(c_d, np.float64)
    pad = compensation_pad(comp, layout, times, dt)
    if pad > 0:
        # samples moved past the trimmed raster are read too
        r1 = max(1, int(trim_rows[0]) - pad)
        c1 = max(1, int(trim_cols[0]) - pad)
        r_d = r_d + (int(trim_rows[0]) - r1)
        c_d = c_d + (int(trim_cols[0]) - c1)
        trim_rows = np.arange(r1, min(layout.n_rows, trim_rows[-1] + pad) + 1)
        trim_cols = np.arange(c1, min(layout.n_cols, trim_cols[-1] + pad) + 1)
    shape = (trim_rows.size, trim_cols.size)
    mark = _mark_pixels(shape, r_d, c_d, m_r, m_c)
    rt, ct = np.nonzero(mark)
    ids = trim_cols[ct] + layout.n_cols * (trim_rows[rt] - 1)
    raw = RasterPixelFrames(layout, ids, times, dt, channels, comp, device, band)
    dev = raw.former.device
    tpos = np.full(shape[0] * shape[1] + 1, ids.size, dtype=np.int64)
    tpos[np.flatnonzero(mark) + 1] = np.arange(ids.size)
    whole = None
    if whole_pixels and r_d.size and np.all(r_d == np.round(r_d)) and np.all(c_d == np.round(c_d)):
        whole = _WholePixels(tpos, shape, r_d, c_d, m_r, m_c, dev)
    use_w2 = variance_mode == "kernel"
    k_scale = _kernel_scale(dt, layout.lines_per_cycle, exclusive=True) if use_w2 else 1.0
    tpos = torch.from_numpy(tpos).to(dev)
    r_t, c_t = torch.from_numpy(r_d).to(dev), torch.from_numpy(c_d).to(dev)
    for a in range(0, times.size, chunk):
        part = slice(a, min(times.size, a + chunk))
        if use_w2:
            values, weight, weight2 = raw.frames(times[part], True)
        else:
            values, weight = raw.frames(times[part], False)
            weight2 = None
        if whole is not None and _whole_pixel_frames(m_r[part], m_c[part]):
            y, fq = whole.interpolate(values, weight, m_r[part], m_c[part], weight2, k_scale)
        else:
            y, fq = _interpolate(
                values,
                weight,
                tpos,
                shape,
                r_t,
                c_t,
                torch.from_numpy(m_r[part]).to(dev),
                torch.from_numpy(m_c[part]).to(dev),
                weight2,
                k_scale,
            )
        yield part, y, fq


def _linspace(a: float, b: float, n: int) -> np.ndarray:
    """MATLAB's linspace: a + (0:n-1) * (b - a) / (n - 1).

    Parameters
    ----------
    a, b : float
        First and last value.
    n : int
        Number of values.

    Returns
    -------
    np.ndarray
        n evenly spaced values from a to b.
    """
    if n == 1:
        return np.array([float(b)])
    y = a + (np.arange(n) * (b - a)) / (n - 1)
    y[0], y[-1] = a, b
    return y


def frame_lines(first_line: float, last_line: float, dt: float) -> np.ndarray:
    """One-based line of each extraction frame: ceil(first:dt:last).

    Parameters
    ----------
    first_line, last_line : float
        One-based line range of the trial.
    dt : float
        Lines per extraction frame.

    Returns
    -------
    np.ndarray
        One-based line of each frame.
    """
    return np.ceil(matlab_colon(first_line, dt, last_line)).astype(np.int64)


def block_edges(n_frames: int, block: int) -> np.ndarray:
    """First frame of each block, and n_frames (zero-based).

    MATLAB's round(linspace(1, nFrames + 1, nBlocks + 1)).

    Parameters
    ----------
    n_frames : int
        Number of frames.
    block : int
        Frames per block (at most).

    Returns
    -------
    np.ndarray
        Zero-based first frame of each block, followed by n_frames.
    """
    n_blocks = math.ceil(n_frames / block)
    edges = matlab_round(_linspace(1, n_frames + 1, n_blocks + 1))
    return edges.astype(np.int64) - 1


def upsample_motion(ds_frames: np.ndarray, motion: np.ndarray, lines: npt.ArrayLike) -> np.ndarray:
    """Motion of the registered frames interpolated to other lines.

    MATLAB's interp1(DSframes, motion, lines, 'pchip', 'extrap'); the
    motion of a single registered frame is used throughout. Registered
    frames without motion (NaN: frames without samples in
    :mod:`giant_python.registration`) are left out; MATLAB's registration
    gives every frame a motion.

    Parameters
    ----------
    ds_frames : ndarray
        One-based line of each registered frame.
    motion : ndarray
        Motion of each registered frame (NaN where it has none).
    lines : array-like
        Lines to interpolate to.

    Returns
    -------
    np.ndarray
        The motion at lines, with the shape of lines.

    Raises
    ------
    ValueError
        If no registered frame has a motion.
    """
    ok = np.isfinite(motion)
    lines = np.asarray(lines, dtype=np.float64)
    if ok.sum() > 1:
        return PchipInterpolator(ds_frames[ok], motion[ok], extrapolate=True)(lines)
    if not ok.any():
        raise ValueError("the trial's registration has no motion")
    return np.full(lines.shape, float(motion[ok][0]))


def upsample_discard(discard: npt.ArrayLike, n_frames: int) -> np.ndarray:
    """Discarded registered frames at the extraction's frames.

    MATLAB's interp1(1:n, double(discard), linspace(1, n, nFrames)) > 0:
    a frame is discarded if either registered frame around it is.

    Parameters
    ----------
    discard : array-like of bool
        Registered frames discarded for motion.
    n_frames : int
        Number of extraction frames.

    Returns
    -------
    np.ndarray
        Boolean array of n_frames: the discarded extraction frames.
    """
    d = np.asarray(discard, dtype=bool).ravel()
    if d.size <= 1:
        return np.full(n_frames, bool(d.any()))
    x = _linspace(1.0, float(d.size), n_frames)
    lo = np.clip(np.floor(x).astype(np.int64), 1, d.size)
    hi = np.clip(np.ceil(x).astype(np.int64), 1, d.size)
    return d[lo - 1] | d[hi - 1]


def medfilt3(a: np.ndarray) -> np.ndarray:
    """Filter an image like MATLAB's medfilt2(a, [3 3]).

    Zeros outside the image count as values, and the result is NaN wherever
    the window holds a NaN.

    Parameters
    ----------
    a : ndarray
        The image.

    Returns
    -------
    np.ndarray
        The 3 x 3 median filter of a.
    """
    p = np.pad(np.asarray(a, dtype=np.float64), 1)
    win = np.lib.stride_tricks.sliding_window_view(p, (3, 3))
    return np.median(win.reshape(a.shape + (9,)), axis=-1)


def labeled_pixels(mean_activity: np.ndarray) -> np.ndarray:
    """Select the pixels of the global trace.

    These are brighter than three times the 25th percentile of the
    median-filtered mean image of the activity channel.

    Parameters
    ----------
    mean_activity : ndarray
        Mean image (rows, cols) of the activity channel.

    Returns
    -------
    np.ndarray
        Boolean mask of the labeled pixels (False where mean_activity
        is NaN).
    """
    lab = medfilt3(mean_activity)
    with np.errstate(invalid="ignore"):
        bright = lab > 3 * matlab_prctile(lab, 25)
    return ~np.isnan(mean_activity) & bright


def _fit(a: np.ndarray, shape: tuple[int, int], fill: float | bool) -> np.ndarray:
    """Crop or pad the leading two axes to shape, corner in place.

    Parameters
    ----------
    a : ndarray
        The array.
    shape : tuple of int
        (rows, cols) to fit.
    fill : float or bool
        Value of the padding.

    Returns
    -------
    np.ndarray
        a cropped or padded to shape on its first two axes.
    """
    out = np.full(tuple(shape) + a.shape[2:], fill, dtype=a.dtype)
    r, c = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:r, :c] = a[:r, :c]
    return out


def _mean_bilinear_q(
    r_sel: np.ndarray,
    c_sel: np.ndarray,
    mot_r: np.ndarray,
    mot_c: np.ndarray,
    keep: np.ndarray,
    block: int = 512,
) -> np.ndarray:
    """Mean 2-D bilinear variance attenuation Q(fr) Q(fc) per pixel.

    Parameters
    ----------
    r_sel, c_sel : ndarray
        One-based row and column of each pixel.
    mot_r, mot_c : ndarray
        Row and column motion of each frame.
    keep : ndarray of bool
        Frames to average over (all frames if none is kept).
    block : int
        Frames processed at a time.

    Returns
    -------
    np.ndarray
        The attenuation of each pixel, averaged over the kept frames.
    """
    n_px = r_sel.size
    if n_px == 0:
        return np.zeros(0, dtype=np.float64)
    mr = mot_r[keep] if keep.any() else mot_r
    mc = mot_c[keep] if keep.any() else mot_c
    if mr.size == 0:
        return np.ones(n_px, dtype=np.float64)
    acc = np.zeros(n_px, dtype=np.float64)
    for a in range(0, mr.size, block):
        b = min(mr.size, a + block)
        fr = np.mod(r_sel[:, None] + mr[None, a:b], 1.0)
        fc = np.mod(c_sel[:, None] + mc[None, a:b], 1.0)
        qr = (1.0 - fr) ** 2 + fr * fr
        qc = (1.0 - fc) ** 2 + fc * fc
        acc += (qr * qc).sum(1)
    return acc / float(mr.size)


def _window_reach(window: float) -> tuple:
    """Return the frames a moving window reaches back and ahead.

    That is i - w/2 <= j < i + w/2, as MATLAB places windows of even,
    odd or fractional length.

    Parameters
    ----------
    window : float
        Length of the window in frames.

    Returns
    -------
    tuple of int
        Frames reached back and ahead of a frame.
    """
    return math.floor(window / 2), math.ceil(window / 2) - 1


def movmean(a: np.ndarray, window: float) -> np.ndarray:
    """MATLAB smoothdata(a, 2, 'movmean', window, 'omitmissing').

    The mean of the values in each window along the last axis; the window
    shrinks at the ends; NaN where it holds no value.

    Parameters
    ----------
    a : ndarray
        The data, NaN where missing.
    window : float
        Length of the window in frames.

    Returns
    -------
    np.ndarray
        The moving mean of a, with its shape.
    """
    back, ahead = _window_reach(window)
    ok = ~np.isnan(a)
    n = a.shape[-1]
    zero = np.zeros(a.shape[:-1] + (1,))
    hi = np.minimum(np.arange(n) + ahead + 1, n)
    lo = np.maximum(np.arange(n) - back, 0)
    if ok.all():  # the same sums and counts, without the bookkeeping
        s = np.concatenate([zero, np.cumsum(a, -1)], -1)
        return (s[..., hi] - s[..., lo]) / (hi - lo).astype(np.float64)
    s = np.concatenate([zero, np.cumsum(np.where(ok, a, 0.0), -1)], -1)
    cnt = np.concatenate([zero, np.cumsum(ok, -1, dtype=np.float64)], -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s[..., hi] - s[..., lo]) / (cnt[..., hi] - cnt[..., lo])


def _fill_passes(ok: np.ndarray, window: float) -> int:
    """Moving-mean passes until rows with these valid samples are full.

    Parameters
    ----------
    ok : ndarray of bool
        (rows, frames) valid samples.
    window : float
        Length of the moving mean in frames.

    Returns
    -------
    int
        The number of passes that fill every row.

    Raises
    ------
    ValueError
        If a pass fills nothing: the window is too short to reach across a
        gap (one of fewer than three frames reaches no frame ahead, so it
        never fills a gap at the start). MATLAB's loop would not end.
    """
    back, ahead = _window_reach(window)
    n = ok.shape[-1]
    hi = np.minimum(np.arange(n) + ahead + 1, n)
    lo = np.maximum(np.arange(n) - back, 0)
    passes = 0
    ok = ok[~ok.all(1)]
    while ok.size:
        cnt = np.concatenate(
            [np.zeros((ok.shape[0], 1), np.int32), np.cumsum(ok, 1, np.int32)],
            1,
        )
        filled = cnt[:, hi] > cnt[:, lo]
        if np.array_equal(filled, ok):
            raise ValueError(
                f"a moving mean over {window:g} frames cannot fill the "
                "missing samples; use a longer baseline window"
            )
        passes += 1
        ok = filled[~filled.all(1)]
    return passes


def _start_at_zero(ok: np.ndarray) -> np.ndarray:
    """Return the valid samples of rows, starting from frame 0 where none is.

    A row without any valid sample is given one at frame 0 (MATLAB sets the
    first frame of such a pixel to 0 before filling).

    Parameters
    ----------
    ok : ndarray of bool
        (rows, frames) valid samples.

    Returns
    -------
    np.ndarray
        A copy of ok with frame 0 valid in each row that had no valid
        sample.
    """
    ok = ok.copy()
    ok[~ok.any(1), 0] = True
    return ok


def _nan_std(a: np.ndarray) -> np.ndarray:
    """MATLAB std(a, 0, 2, 'omitmissing') (N - 1; 0 for one value).

    Parameters
    ----------
    a : ndarray
        (rows, frames) data, NaN where missing.

    Returns
    -------
    np.ndarray
        Standard deviation of each row (NaN for a row without values).
    """
    ok = ~np.isnan(a)
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(ok, a, 0.0).sum(1) / n
        ss = (np.where(ok, a - m[:, None], 0.0) ** 2).sum(1)
        s = np.sqrt(ss / np.maximum(n - 1, 1))
    s[n == 0] = np.nan
    return s


def _threads() -> int:
    """Return the threads for row-wise NumPy work (which releases the GIL).

    Returns
    -------
    int
        Between 1 and 8: half the CPUs.
    """
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def _drop_outliers(part: np.ndarray, common: np.ndarray, window: float) -> tuple[int, bool]:
    """Set a block of rows' aberrantly negative samples to NaN, in place.

    Parameters
    ----------
    part : ndarray
        (rows, frames) block of data; modified in place.
    common : ndarray of bool
        Valid samples of a row that misses only the discarded frames.
    window : float
        Length of the moving mean in frames.

    Returns
    -------
    passes : int
        The moving-mean passes that fill these rows.
    shared : bool
        Whether any row misses only the frames that common misses.
    """
    v = part.astype(np.float64)
    with np.errstate(invalid="ignore"):
        low = v < -2 * _nan_std(v)[:, None]
    part[low] = np.nan
    ok = _start_at_zero(~(np.isnan(v) | low))
    other = (ok != common).any(1)
    return _fill_passes(ok[other], window), not other.all()


def _fill_rows(
    part: np.ndarray,
    finv_part: np.ndarray | None,
    passes: int,
    window: float,
    fill_finv: float,
    filled_out: Optional[np.ndarray] = None,
) -> None:
    """Fill a block of rows' missing samples, in place.

    ``finv_part`` (the rows' variance multiplier, or None for channels
    other than the activity channel) gets ``fill_finv`` where missing;
    ``filled_out``, when given, records the missing-sample mask.
    """
    nans = np.isnan(part)
    if filled_out is not None:
        filled_out[...] = nans
    if finv_part is not None:
        finv_part[nans] = fill_finv
    if not nans.any():
        return
    v = part.astype(np.float64)
    v[nans.all(1), 0] = 0.0
    for _ in range(passes):
        v = movmean(v, window)
    part[nans] = v[nans]


def _compute_fill_finv(finv: np.ndarray, rows: int = 512) -> Optional[float]:
    """Compute ``1000 * mean(finv)`` over valid samples, summed in row blocks.

    Returns
    -------
    float or None
        The value, or None when ``finv`` has no valid sample.
    """
    n_px = finv.shape[0]
    total, count = 0.0, 0
    for a in range(0, n_px, rows):
        part = finv[a : a + rows]
        total += float(np.nansum(part, dtype=np.float64))
        count += int((~np.isnan(part)).sum())
    return None if count == 0 else 1000.0 * total / count


def finish_pixels(
    y: np.ndarray,
    finv: np.ndarray,
    discard: np.ndarray,
    window: float,
    rows: int = 512,
    *,
    extra_filled: Optional[np.ndarray] = None,
) -> None:
    """Finish loadTrial in place: discards, outliers, gap filling.

    Discarded frames and samples below minus twice the pixel's standard
    deviation become missing. Missing samples are filled by repeated moving
    means over window frames (as many passes over the whole array as its
    longest gap needs; a pixel without any sample starts from 0 at its
    first frame), and get 1000 times the mean variance multiplier where the
    activity channel is missing.

    Parameters
    ----------
    y : ndarray
        (channels, pixels, frames) data, NaN where missing.
    finv : ndarray
        (pixels, frames) variance multiplier.
    discard : ndarray of bool
        Discarded frames.
    window : float
        Length of the moving mean in frames.
    rows : int
        Pixels processed at a time.
    extra_filled : ndarray of bool, shape (n_ch - 1, pixels, frames), optional
        Receives the missing-sample mask (after discards and outlier drops,
        before filling) of each non-activity channel ``ch >= 1``.

    Raises
    ------
    ValueError
        If no pixel has a sample (MATLAB would give every sample a NaN
        variance multiplier), or if the window is too short to fill the
        gaps (MATLAB's loop would not end).
    """
    n_ch, n_px, n_f = y.shape
    if extra_filled is not None and n_ch > 1:
        if extra_filled.shape != (n_ch - 1, n_px, n_f):
            raise ValueError(
                f"extra_filled must have shape {(n_ch - 1, n_px, n_f)}, not {extra_filled.shape}"
            )
    y[:, :, discard] = np.nan
    if n_px == 0:
        return
    blocks = [(ch, slice(a, a + rows)) for ch in range(n_ch) for a in range(0, n_px, rows)]
    # most pixels miss only the discarded frames: count their passes once
    common = _start_at_zero(~np.asarray(discard, dtype=bool)[None, :])
    common_passes = _fill_passes(common, window)
    fill_finv = _compute_fill_finv(finv, rows)
    if fill_finv is None:
        raise ValueError("none of the selected pixels has a sample")
    with ThreadPoolExecutor(_threads()) as pool:
        found = list(
            pool.map(
                lambda b: _drop_outliers(y[b[0], b[1]], common, window),
                blocks,
            )
        )
        passes = max([n for n, _ in found], default=0)
        if any(shared for _, shared in found):
            passes = max(passes, common_passes)
        list(
            pool.map(
                lambda b: _fill_rows(
                    y[b[0], b[1]],
                    finv[b[1]] if b[0] == 0 else None,
                    passes,
                    window,
                    fill_finv,
                    (
                        extra_filled[b[0] - 1, b[1]]
                        if extra_filled is not None and b[0] >= 1
                        else None
                    ),
                ),
                blocks,
            )
        )


def leading_svd(x: np.ndarray, k: int) -> tuple:
    """Return the k leading singular triplets of x.

    numpy.linalg.svd computes every component, which for a soma ROI
    (thousands of pixels by thousands of frames) takes seconds per call,
    and :func:`nansvd` calls it up to ten times per ROI and channel while
    using three components. Here the leading eigenvectors of the smaller
    Gram matrix give the same components (to rounding, and up to their
    signs, which the callers do not depend on). Where two of the k + 1
    leading singular values agree to 1e-7 of the largest, the data do not
    determine how the components split between them, and an eigensolver may
    split them otherwise than the SVD does; the full SVD is used then, as
    for a component at the rounding level of the Gram matrix (a singular
    value under 1e-7 of the largest) and for data that are not float64.
    The Gram matrix squares the condition number: the reconstruction from
    the k components agrees with the full SVD's to about 1e-15 of the
    largest singular value for well-conditioned data and to about 1e-11
    where the smallest of the k is 1e-6 of the largest.

    Parameters
    ----------
    x : ndarray of shape (m, n)
        Finite data (float64 for the Gram-matrix path; :func:`nansvd`
        passes float64).
    k : int
        Components, 0 to min(m, n).

    Returns
    -------
    u : ndarray of shape (m, k)
    s : ndarray of shape (k,)
        Descending.
    vt : ndarray of shape (k, n)
    """
    m, n = x.shape
    if k < 1 or k >= min(m, n) or min(m, n) < 64 or np.asarray(x).dtype != np.float64:
        # also data of lower precision: the Gram matrix squares the
        # condition number, and the limits below are those of float64
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return u[:, :k], s[:k], vt[:k]
    from scipy.linalg import eigh

    small = x.T if m > n else x  # rows: the smaller side
    r = small.shape[0]
    # one component more than asked for, to see a tie at the last one
    w, vec = eigh(small @ small.T, subset_by_index=[r - k - 1, r - 1])
    s_more = np.sqrt(np.maximum(w[::-1], 0.0))
    s, vec = s_more[:k], vec[:, ::-1][:, :k]
    if not np.all(s > s[0] * 1e-7) or np.any(s_more[:-1] - s_more[1:] <= s[0] * 1e-7):
        # a component at the rounding level of the Gram matrix, which the
        # eigenvectors do not resolve; or two (nearly) equal singular
        # values, whose components the eigenvectors may split otherwise
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return u[:, :k], s[:k], vt[:k]
    other = (vec.T @ small) / s[:, None]
    return (other.T, s, vec.T) if m > n else (vec, s, other)


WARM_SVD_OVERSAMPLE = 5
"""Extra columns of :func:`warm_leading_svd`'s subspace beyond the components asked for."""
WARM_SVD_MAX_ITER = 200
"""Most subspace iterations of :func:`warm_leading_svd` before it falls back to
:func:`leading_svd`."""
WARM_SVD_MIN_ITER = 30
"""Fewest subspace iterations of :func:`warm_leading_svd` that must cost no more than one
:func:`leading_svd` for it to iterate at all (estimated from operation counts,
:func:`warm_svd_budget`); smaller data go to :func:`leading_svd` at once."""
WARM_SVD_EIGH_WEIGHT = 4.0
"""Cost of one operation of the Gram matrix's eigendecomposition in matrix-product operations
(the eigendecomposition runs at a fraction of a matrix product's speed), for
:func:`warm_svd_budget`."""
WARM_SVD_TOL = 1e-10
"""Accuracy of :func:`warm_leading_svd`: the largest residual of the k leading components over
the gap to the next singular value, a Davis-Kahan bound on the sine of the largest angle between
the k leading singular subspaces and the exact ones."""


def warm_svd_budget(m: int, n: int, width: int) -> int:
    """Return how many subspace iterations on an (m, n) matrix cost no more than one Gram SVD.

    :func:`leading_svd` forms the Gram matrix of the smaller side r (2 m n r operations) and
    eigendecomposes it (about 4/3 r^3, weighted by ``WARM_SVD_EIGH_WEIGHT``); an iteration of
    :func:`warm_leading_svd` with a block of width columns takes two products with x (4 m n
    width) and small factorizations. The Gram SVD's cost grows with r, an iteration's does not:
    for a few hundred pixels or frames a handful of iterations cost as much as the Gram SVD,
    for thousands (a soma ROI) hundreds do.

    Parameters
    ----------
    m, n : int
        The matrix's shape.
    width : int
        Columns of the block.

    Returns
    -------
    int
        The number of iterations, at most ``WARM_SVD_MAX_ITER``.
    """
    r = min(m, n)
    gram = 2.0 * m * n * r + WARM_SVD_EIGH_WEIGHT * 4.0 / 3.0 * r**3
    per = 4.0 * m * n * width + 2.0 * max(m, n) * width**2
    return int(min(WARM_SVD_MAX_ITER, gram // per))


def warm_leading_svd(
    x: np.ndarray, k: int, start: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return the k leading singular triplets of x by subspace iteration from a starting subspace.

    :func:`nansvd` refills its gaps and takes the leading components again, up to ten times, while
    only the gap values change; :func:`leading_svd` eigendecomposes the whole Gram matrix each time
    (thousands of frames for a soma ROI: seconds per call). Block subspace iteration with a
    Rayleigh-Ritz step converges in a few dozen products with x instead. Its block holds the
    previous call's subspace, which is close to the answer, and b seeded Gaussian columns: a warm
    block alone can miss a leading direction entirely (it then converges to the wrong components
    without noticing), while Gaussian columns hold every direction with overwhelming probability
    (Halko, Martinsson and Tropp 2011). The iteration stops on accuracy, not on progress: when the
    largest residual of the k leading components, ``||x v_i - s_i u_i||`` (``x' u_i = s_i v_i``
    holds exactly after the Rayleigh-Ritz step), is at most ``WARM_SVD_TOL`` times the gap between
    the k-th singular value and an estimate of the next one from above (its Ritz value plus its
    residual). That ratio bounds the sine of the largest angle between the computed and exact
    subspaces (Davis-Kahan, for the symmetric matrix [[0, x], [x', 0]]), given that the block
    holds each of the k + 1 leading directions: its Gaussian columns ensure that with probability
    one, and to any useful degree with overwhelming probability (Halko, Martinsson and Tropp,
    section 10); an upper bound on the next singular value that needs no such condition takes a
    norm of all of x outside the k components, and the cheap one (Frobenius) is far too loose
    for noisy ROI data ever to be met. A slowly converging iteration whose subspace barely moves
    is not taken for converged. Within the subspace, the Rayleigh-Ritz step separates the
    individual components exactly: their coupling to the rest (the residuals, at most 1e-10 of
    the gap) is far below any gap between them that is not taken for a tie (1e-7 of the
    largest), so each component is as accurate as the subspace (Saad, Numerical Methods for
    Large Eigenvalue Problems, theorem 4.6), within the Gram matrix's own rounding error even at
    close singular values (their signs may differ, which the callers do not depend on).

    Where :func:`leading_svd` would not use its Gram matrix (small, low-precision or
    rank-deficient data) or is cheaper (fewer than ``WARM_SVD_MIN_ITER`` iterations cost as much
    as it: below roughly a thousand pixels and frames, :func:`warm_svd_budget`), two of the k + 1
    leading Ritz values agree to 1e-7 of the largest (their split is not determined) or one is at
    the rounding level, on any iteration (zero or rank-deficient data thus fall back after one
    product), or the bound is not met within the iterations that cost one :func:`leading_svd`
    (at most ``WARM_SVD_MAX_ITER``; close singular values), :func:`leading_svd` is used, so a
    call costs at most about twice what :func:`leading_svd` alone would.

    Parameters
    ----------
    x : ndarray of shape (m, n)
        Finite data.
    k : int
        Components.
    start : ndarray of shape (n, b), optional
        Orthonormal starting subspace (the previous call's fourth result), used beside the b
        Gaussian columns; ignored when of the wrong shape.

    Returns
    -------
    u : ndarray of shape (m, k)
    s : ndarray of shape (k,)
        Descending.
    vt : ndarray of shape (k, n)
    subspace : ndarray of shape (n, b) or None
        The subspace to start the next call from (None after a fallback).
    """
    m, n = x.shape
    b = min(k + WARM_SVD_OVERSAMPLE, min(m, n) - 1)
    if (
        k < 1
        or b <= k
        or min(m, n) < 64
        or np.asarray(x).dtype != np.float64
        or warm_svd_budget(m, n, 2 * b) < WARM_SVD_MIN_ITER  # cheaper as a Gram SVD
    ):
        u, s, vt = leading_svd(x, k)
        return u, s, vt, None
    # seeded: the same components on every run
    q = np.random.default_rng(0).standard_normal((n, b))
    if start is not None and start.shape == (n, b):
        q = np.hstack([start, q])
    q, _ = np.linalg.qr(q)
    y = x @ q
    # at most the iterations that cost one Gram SVD: with the fallback, at most twice its cost
    for _ in range(warm_svd_budget(m, n, q.shape[1])):
        z, _ = np.linalg.qr(y)
        ub, s_all, vt_all = np.linalg.svd(z.T @ x, full_matrices=False)
        s_more = s_all[: k + 1]
        if not np.all(s_more[:k] > s_more[0] * 1e-7) or np.any(
            s_more[:-1] - s_more[1:] <= s_more[0] * 1e-7
        ):
            # as leading_svd: a component at the rounding level, or a split that the data do not
            # determine (two nearly equal singular values). Tested on every iteration, not only on
            # the last: the residual bound can never be met for zero, rank-deficient or tied data
            break
        u_all = z @ ub
        # the next iteration's product, and the residuals of these components
        y = x @ vt_all.T
        res = y[:, : k + 1] - u_all[:, : k + 1] * s_more
        gap = s_all[k - 1] - s_all[k] - np.linalg.norm(res[:, k])
        if gap > 0 and np.linalg.norm(res[:, :k], 2) <= WARM_SVD_TOL * gap:
            return u_all[:, :k], s_all[:k], vt_all[:k], np.ascontiguousarray(vt_all[:b].T)
    u, s, vt = leading_svd(x, k)
    return u, s, vt, None


def nansvd(
    d: np.ndarray,
    num_comps: int = 3,
    max_iter: int = 20,
    nan_frac: float = 0.3,
    *,
    exclude_cols: np.ndarray | None = None,
    baseline_window_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the truncated SVD of data with gaps (nansvd.m).

    Rows and columns with at least nan_frac of their values missing are
    left out, repeatedly, until the choice no longer changes (nansvd.m
    stops when the numbers of rows and columns no longer change, which is
    the same unless a pass exchanges rows or columns); a moving mean over a
    fifth of the columns is subtracted; the remaining gaps are filled
    iteratively with the rank-num_comps estimate.

    Parameters
    ----------
    d : ndarray
        (pixels, timepoints) data, NaN where missing.
    num_comps : int
        Number of components.
    max_iter : int
        Most gap-filling iterations.
    nan_frac : float
        Share of missing values at which a row or column is left out.
    exclude_cols : ndarray of bool, optional
        Columns (frames) excluded from both missing-data counts, the moving
        mean, and the SVD fit while preserving the original frame grid.
    baseline_window_frames : int, optional
        When set, subtract a fixed-time rolling 20th-percentile baseline of
        this width in frames (instead of the trial-length-dependent ``T / 5``
        moving mean) so slow calcium bursts are not absorbed into ``bg``.

    Returns
    -------
    u : ndarray
        (pixels, num_comps) left singular vectors, NaN in the rows left
        out and in components that the data are too small for.
    s : ndarray
        (num_comps,) singular values (0 for missing components).
    v : ndarray
        (timepoints, num_comps) right singular vectors.
    bg : ndarray
        (pixels, timepoints) subtracted moving mean (NaN where left
        out).
    """
    d = np.asarray(d, dtype=np.float64)
    missing = np.isnan(d)
    excl = None if exclude_cols is None else np.asarray(exclude_cols, dtype=bool)
    rows = np.ones(d.shape[0], dtype=bool)
    cols = np.ones(d.shape[1], dtype=bool) if excl is None else ~excl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty means
        for _ in range(sum(d.shape) + 2):  # ends, even if the choice cycles
            kept = (rows, cols)
            rows = missing[:, cols].mean(1) < nan_frac
            cols = missing[rows, :].mean(0) < nan_frac
            if excl is not None:
                cols = cols & (~excl)
            if np.array_equal(rows, kept[0]) and np.array_equal(cols, kept[1]):
                break
    u = np.full((d.shape[0], num_comps), np.nan)
    v = np.full((d.shape[1], num_comps), np.nan)
    s = np.zeros(num_comps)
    bg = np.full(d.shape, np.nan)
    x = d[np.ix_(rows, cols)]
    if x.size == 0:
        return u, s, v, bg
    if baseline_window_frames is not None and int(baseline_window_frames) > 0:
        from ...calibration.estimate import slow_baseline_rows

        win = int(baseline_window_frames)
        d_rows = d[rows].copy()
        d_rows[:, ~cols] = np.nan
        bg_full = slow_baseline_rows(d_rows, win, 0.2)
        bg_x = bg_full[:, cols]
    elif excl is not None and np.any(excl):
        d_rows = d[rows].copy()
        d_rows[:, ~cols] = np.nan
        bg_x = movmean(d_rows, d.shape[1] / 5)[:, cols]
    else:
        bg_x = movmean(x, d.shape[1] / 5)
    x = x - bg_x
    gaps = np.isnan(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
        estimate = np.repeat(np.nanmean(x, 1)[:, None], x.shape[1], 1)
    k = min(num_comps, min(x.shape))
    start = None  # the previous iteration's right subspace: only the gaps change between them
    for _ in range(max_iter):
        x[gaps] = estimate[gaps]
        uu, ss, vt, start = warm_leading_svd(x, k, start)
        if not gaps.any():
            break  # nothing to fill: further iterations change nothing
        estimate = (uu * ss) @ vt
        with np.errstate(invalid="ignore", divide="ignore"):
            crit = np.max(((estimate[gaps] - x[gaps]) / x[gaps]) ** 2)
        if crit < 1e-6:
            break
    u[rows, :k] = uu
    v[cols, :k] = vt.T
    s[:k] = ss
    bg[np.ix_(rows, cols)] = bg_x
    return u, s, v, bg


def roi_svd_trace(
    d: np.ndarray,
    nan_thresh: float,
    *,
    exclude_cols: np.ndarray | None = None,
    baseline_window_frames: int | None = None,
) -> np.ndarray:
    """Return a user ROI's trace denoised with the SVD, as loadTrial does.

    Of the three leading components of the ROI's pixels, the one that
    weights the pixels most evenly (times its singular value) is kept; the
    trace is the mean over pixels of that component plus the slow part.

    Parameters
    ----------
    d : ndarray
        (pixels, frames) data of the ROI's pixels, NaN where missing.
    nan_thresh : float
        nanThresh.
    exclude_cols : ndarray of bool, optional
        Frames excluded from the moving mean, missing-data counts, and SVD.
    baseline_window_frames : int, optional
        Fixed-time rolling 20th-percentile baseline window in frames.

    Returns
    -------
    ndarray
        (frames,) trace; NaN where the ROI has no usable data.
    """
    out = np.full(d.shape[1], np.nan)
    if d.size == 0 or np.isnan(d).all():
        return out
    u, s, v, bg = nansvd(
        d,
        SVD_COMPONENTS,
        SVD_ITERATIONS,
        nan_thresh,
        exclude_cols=exclude_cols,
        baseline_window_frames=baseline_window_frames,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # padded components
        likeness = np.abs(np.nanmean(u, 0)) / np.sqrt(np.nanmean(u**2, 0)) * s
        if np.isnan(likeness).all():
            return out
        pc = int(np.nanargmax(likeness))
        return np.nanmean(bg + np.outer(u[:, pc] * s[pc], v[:, pc]), 0)


@dataclass
class TrialData:
    """One trial's data for source extraction (MATLAB's CD).

    Attributes
    ----------
    y : ndarray
        (channels, pixels, frames) data in counts / photon_scale,
        channel 0 the activity channel; missing samples are filled in.
    finv : ndarray
        (pixels, frames) variance multiplier (large where filled in).
    frame_lines : ndarray of int
        One-based line of each frame.
    motion_r, motion_c : ndarray
        Row and column motion applied at each frame, including the trial's
        shift (for another warp: the displacement at the image centre).
    discard : ndarray of bool
        Frames discarded for motion.
    global_f : ndarray
        (channels, frames) global trace of the labeled pixels, in counts
        and in the file's channel order (CD.global.F).
    roi_f, roi_fsvd : ndarray
        (rois, channels, frames) user-ROI traces, plain and denoised, in
        counts and in analysis channel order (CD.ROIs.F, Fsvd).
    pixel_rc : ndarray of int
        (pixels, 2) zero-based consensus row and column of each pixel,
        in column-major order of the map.
    trial_rc : ndarray
        (pixels, 2) zero-based position of each pixel in the trial's
        registered frame.
    photon_scale : float
        Counts per unit of y.
    timings : dict
        Wall time in seconds of each phase (setup, frames,
        roi_svd, finish; layout, the part of setup spent
        reading the recording's layout).
    q_spatial : ndarray, optional
        Mean 2-D bilinear variance attenuation per pixel.
    kernel_scale : float
        Temporal kernel variance calibration factor.
    pulse_skew : float
        Dimensionless pulse-height skewness ``g3 / g2^2`` clipped to
        ``[1.0, 3.0]``.
    dt_lines : float, optional
        Extraction frame spacing / kernel time constant in lines.
    lines_per_cycle : int, optional
        Raster lines per cycle of the recording.
    ch2_filled : ndarray of bool, optional
        ``(pixels, frames)`` mask of filled samples on channel 2.
    """

    y: np.ndarray
    finv: np.ndarray
    frame_lines: np.ndarray
    motion_r: np.ndarray
    motion_c: np.ndarray
    discard: np.ndarray
    global_f: np.ndarray
    roi_f: np.ndarray
    roi_fsvd: np.ndarray
    pixel_rc: np.ndarray
    trial_rc: np.ndarray
    photon_scale: float
    timings: dict = field(default_factory=dict)
    q_spatial: np.ndarray | None = None
    kernel_scale: float = 1.0
    pulse_skew: float = 1.35
    dt_lines: Optional[float] = None
    lines_per_cycle: Optional[int] = None
    ch2_filled: Optional[np.ndarray] = None
    roi_extracted: Optional[object] = None
    _fill_finv: Optional[float] = field(default=None, repr=False)


class _Traces:
    """The global and user-ROI traces, accumulated block by block."""

    def __init__(
        self,
        mean_px: np.ndarray,
        labeled: np.ndarray,
        masks: list[np.ndarray],
        order: list[int],
        n_frames: int,
        qpos: np.ndarray,
        dev: torch.device,
        keep_finv: bool = False,
    ) -> None:
        """Index the labeled and ROI pixels among the sampled points.

        mean_px is the view's mean image (rows, cols, channels) in
        analysis channel order; qpos maps a view pixel to its point.
        """
        n_ch = mean_px.shape[2]
        self.order = order
        with np.errstate(invalid="ignore"):
            self.sum_f = np.nansum(mean_px.reshape(-1, n_ch), 0)

        def tensor(a: np.ndarray) -> torch.Tensor:
            """Return a NumPy array on the device.

            Parameters
            ----------
            a : ndarray
                The array.

            Returns
            -------
            torch.Tensor
                a as a tensor on dev.
            """
            return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

        self.q_lab = tensor(qpos[labeled])
        self.m_lab = tensor(mean_px[labeled])
        self.q_roi = [tensor(qpos[m]) for m in masks]
        self.m_roi = [tensor(mean_px[m]) for m in masks]
        self.sum_roi = [np.nansum(mean_px[m], 0) for m in masks]
        self.global_f = np.full((n_ch, n_frames), np.nan)
        self.roi_f = np.full((len(masks), n_ch, n_frames), np.nan)
        self.roi_px = [np.full((n_ch, q.numel(), n_frames), np.nan) for q in self.q_roi]
        self.roi_finv = (
            [np.full((q.numel(), n_frames), np.nan) for q in self.q_roi] if keep_finv else None
        )

    def add(self, frames: slice, y: torch.Tensor, finv: torch.Tensor | None = None) -> None:
        """Add the frames of one part: y is (channels, points, frames)."""
        for k in range(y.shape[0]):
            g = _ratio(y[k].index_select(0, self.q_lab), self.m_lab[:, k], False)
            self.global_f[self.order[k], frames] = g.cpu().numpy() * self.sum_f[k]
            for r, q in enumerate(self.q_roi):
                t = y[k].index_select(0, q)
                f = _ratio(t, self.m_roi[r][:, k], True).cpu().numpy()
                self.roi_px[r][k][:, frames] = t.cpu().numpy()
                with np.errstate(invalid="ignore"):
                    self.roi_f[r, k, frames] = f * self.sum_roi[r][k]
        if finv is not None and self.roi_finv is not None:
            for r, q in enumerate(self.q_roi):
                self.roi_finv[r][:, frames] = finv.index_select(0, q).cpu().numpy()

    def unmix_roi_pixels(
        self,
        unmixing_matrix: tuple[tuple[float, float], tuple[float, float]],
        *,
        discard: np.ndarray | None = None,
        analyze_hz: float = 200.0,
        block_frames: int = 600,
    ) -> bool:
        """Dynamically unmix paired user-ROI pixel traces in place and recompute ``roi_f``.

        Unmixing paired pixels before missing-pixel rescaling (``_ratio``) and
        SVD denoising avoids channel-dependent scale distortion when pixels are
        missing and avoids introducing negative bleedthrough copies in
        ``roi_fsvd``. Processes 64 pixel rows at a time and recomputes ``roi_f``
        in ``block_frames`` slices to bound CPU and GPU memory.

        Parameters
        ----------
        unmixing_matrix : tuple of ((float, float), (float, float))
            2x2 forward mixing matrix in analysis order.
        discard : np.ndarray, optional
            Boolean mask of discarded frames excluded from baseline estimation.
        analyze_hz : float
            Analysis frame rate in Hz (used to size the 5 s rolling baseline).
        block_frames : int
            Frame block size used when recomputing ``roi_f`` on the loader device.

        Returns
        -------
        bool
            True if at least one 2-channel ROI was unmixed, False otherwise.

        Raises
        ------
        ValueError
            If ``discard`` is provided and does not match the frame count.
        """
        m = np.asarray(unmixing_matrix, dtype=np.float64)
        if np.array_equal(m, np.eye(2)):
            return False
        n_frames = self.roi_f.shape[2]
        if discard is not None:
            bad_arr = np.asarray(discard, dtype=bool)
            if bad_arr.shape != (n_frames,):
                raise ValueError(f"discard mask must have shape ({n_frames},), got {bad_arr.shape}")
        from ...numerics.unmixing import invert_mixing_matrix, unmix_traces_1d

        w_inv = invert_mixing_matrix(m)
        eye2 = np.eye(2)
        changed_ch = tuple(k for k in (0, 1) if not np.array_equal(w_inv[k], eye2[k]))
        hz = float(analyze_hz) if np.isfinite(analyze_hz) and analyze_hz > 0 else 200.0
        win = max(1, int(round(5.0 * hz)))
        step = max(1, int(block_frames))
        batch_rows = 64
        unmixed_any = False
        for r, px in enumerate(self.roi_px):
            if px.shape[0] < 2 or px.shape[1] == 0 or px.shape[2] == 0:
                continue
            unmixed_any = True
            n_px = px.shape[1]
            for i0 in range(0, n_px, batch_rows):
                i1 = min(i0 + batch_rows, n_px)
                u0, u1 = unmix_traces_1d(
                    px[0, i0:i1],
                    px[1, i0:i1],
                    m,
                    baseline_window_frames=win,
                    quantile=0.2,
                    bad=discard,
                )
                if 0 in changed_ch:
                    px[0, i0:i1] = u0
                if 1 in changed_ch:
                    px[1, i0:i1] = u1
            kept_frames = None if discard is None else ~np.asarray(discard, dtype=bool)
            for k in changed_ch:
                m_ref = self.m_roi[r][:, k]
                m_ref_np = m_ref.cpu().numpy()
                valid_ref = np.isfinite(m_ref_np)
                m_unmix = np.full(n_px, np.nan, dtype=np.float64)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    for i0 in range(0, n_px, batch_rows):
                        i1 = min(i0 + batch_rows, n_px)
                        blk = px[k, i0:i1] if kept_frames is None else px[k][i0:i1][:, kept_frames]
                        if blk.shape[1] > 0:
                            m_unmix[i0:i1] = np.nanpercentile(blk, 20, axis=1)
                m_unmix = np.where(
                    valid_ref, np.where(np.isfinite(m_unmix), m_unmix, m_ref_np), np.nan
                )
                sum_unmix = float(np.nansum(m_unmix))
                if not np.isfinite(sum_unmix) or sum_unmix == 0.0:
                    m_unmix = np.where(valid_ref, m_ref_np, np.nan)
                    sum_unmix = float(np.nansum(m_unmix))
                if not np.isfinite(sum_unmix) or sum_unmix == 0.0:
                    m_unmix = np.where(valid_ref, 1.0, np.nan)
                    sum_unmix = float(np.nansum(m_unmix))
                m_k = torch.from_numpy(np.ascontiguousarray(m_unmix)).to(
                    device=m_ref.device, dtype=m_ref.dtype
                )
                n_valid_ref = int(valid_ref.sum())
                for f0 in range(0, n_frames, step):
                    f1 = min(f0 + step, n_frames)
                    blk_k = px[k, :, f0:f1]
                    t_k = torch.from_numpy(np.ascontiguousarray(blk_k)).to(m_k.device)
                    f = _ratio(t_k, m_k, True).cpu().numpy()
                    with np.errstate(invalid="ignore"):
                        res = f * sum_unmix
                    if n_valid_ref > 0:
                        complete = np.all(np.isfinite(blk_k[valid_ref]), axis=0)
                        if np.any(complete):
                            res[complete] = np.sum(blk_k[valid_ref][:, complete], axis=0)
                    self.roi_f[r, k, f0:f1] = res
        return unmixed_any

    def roi_fsvd(
        self,
        nan_thresh: float,
        *,
        discard: np.ndarray | None = None,
        exclude_discard_ch01: bool = False,
        baseline_window_frames: int | None = None,
    ) -> np.ndarray:
        """Return the ROI traces denoised by the SVD of their pixels.

        Parameters
        ----------
        nan_thresh : float
            nanThresh.
        discard : np.ndarray, optional
            Boolean mask of discarded frames.
        exclude_discard_ch01 : bool
            When True and an ROI has at least two channels, fit SVD only on
            kept (non-discarded) frames for channels 0 and 1 so unmixed
            discarded-frame motion spikes cannot distort kept frames.
        baseline_window_frames : int, optional
            Fixed-time rolling 20th-percentile baseline window in frames.

        Returns
        -------
        np.ndarray
            (rois, channels, frames) denoised ROI traces.

        Raises
        ------
        ValueError
            If ``discard`` is provided and does not match the frame count.
        """
        excl = None
        if exclude_discard_ch01 and discard is not None:
            bad_arr = np.asarray(discard, dtype=bool)
            if bad_arr.shape != (self.roi_f.shape[2],):
                raise ValueError(
                    f"discard mask must have shape ({self.roi_f.shape[2]},), got {bad_arr.shape}"
                )
            if np.any(bad_arr):
                excl = bad_arr
        out = np.full(self.roi_f.shape, np.nan)
        for r, px in enumerate(self.roi_px):
            use_excl = excl is not None and px.shape[0] >= 2
            for k in range(px.shape[0]):
                if use_excl and k < 2:
                    out[r, k] = roi_svd_trace(
                        px[k],
                        nan_thresh,
                        exclude_cols=excl,
                        baseline_window_frames=baseline_window_frames,
                    )
                else:
                    out[r, k] = roi_svd_trace(
                        px[k],
                        nan_thresh,
                        baseline_window_frames=baseline_window_frames,
                    )
        return out


def _ratio(t: torch.Tensor, m: torch.Tensor, mean_gaps: bool) -> torch.Tensor:
    """Return the summed data over the summed mean image of the same pixels.

    t is (pixels, frames), m the pixels' mean image. Pixels
    whose sample is missing are left out of both sums; a pixel whose mean
    is missing is left out of both for the ROI traces (mean_gaps) and
    only out of the mean's sum for the global trace, as in MATLAB.

    Parameters
    ----------
    t : torch.Tensor
        (pixels, frames) data.
    m : torch.Tensor
        (pixels,) mean image of the pixels.
    mean_gaps : bool
        Whether a pixel whose mean is missing is left out of both sums.

    Returns
    -------
    torch.Tensor
        (frames,) ratio of the summed data to the summed mean.
    """
    gap = torch.isnan(t)
    either = gap | torch.isnan(m)[:, None]
    num = t.masked_fill(either if mean_gaps else gap, 0.0).sum(0)
    den = m[:, None].expand_as(t).masked_fill(either, 0.0).sum(0)
    return num / den


def _continued(view: np.ndarray, n: int) -> np.ndarray:
    """Return the view's positions for n rows or columns of the consensus frame.

    Beyond the trial's registered frame, the positions are continued by unit
    steps.

    Parameters
    ----------
    view : ndarray
        Positions of the rows or columns of the registered frame.
    n : int
        Number of rows or columns of the consensus frame.

    Returns
    -------
    np.ndarray
        n positions.
    """
    extra = np.arange(1, max(0, n - view.size) + 1)
    return np.concatenate([view, view[-1] + extra])[:n]


def _points(
    need: np.ndarray,
    alignment: TrialAlignment,
    warp: Callable[..., tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float], np.ndarray]:
    """Where the wanted pixels are read in the trimmed raster image.

    need marks the wanted pixels of the consensus frame, which shares
    its top left corner with the trial's registered frame and may be
    larger: a pixel beyond the registered frame is read where the frame's
    grid, continued, or the warp puts it.

    Returns
    -------
    r_d, c_d : ndarray
        One-based row and column of each point in the trimmed image.
    shift : (float, float)
        Motion to add to every frame (a rigid warp's shift).
    centre : (float, float)
        Displacement that the warp adds at the image centre.
    qpos : ndarray of int
        Point of each pixel of need (-1: not read).

    Raises
    ------
    ValueError
        If the registered frame's rows or columns are not in unit steps
        and the warp is not a :class:`RigidShift`.
    """
    rq, cq = np.nonzero(need)
    qpos = np.full(need.shape, -1, dtype=np.int64)
    qpos[rq, cq] = np.arange(rq.size)
    if isinstance(warp, RigidShift):
        r_d = _continued(alignment.view_r, need.shape[0])[rq]
        c_d = _continued(alignment.view_c, need.shape[1])[cq]
        return r_d, c_d, (warp.row, warp.col), (0.0, 0.0), qpos
    for v in (alignment.view_r, alignment.view_c):
        if np.any(np.diff(v) != 1):
            raise ValueError("expected unit-step viewR and viewC")
    r_t, c_t = warp(rq.astype(np.float64), cq.astype(np.float64))
    r_d = alignment.view_r[0] + np.asarray(r_t, dtype=np.float64)
    c_d = alignment.view_c[0] + np.asarray(c_t, dtype=np.float64)
    shape = alignment.view_shape
    x0 = ((shape[0] - 1) / 2, (shape[1] - 1) / 2)
    r_c, c_c = warp(np.array([x0[0]]), np.array([x0[1]]))
    centre = (float(r_c[0]) - x0[0], float(c_c[0]) - x0[1])
    return r_d, c_d, (0.0, 0.0), centre, qpos


_LAYOUTS: dict = {}
_LAYOUTS_LOCK = threading.Lock()
_LAYOUTS_KEPT = 4
"""Recording layouts read by :func:`recording_layout` (the last few)."""


def _layout_path(dat_path: str | Path) -> str:
    """Return the .dat path a layout is kept under.

    That is its directory resolved (links followed before any .., as
    the system opens it) and its name as given (the name decides whether the
    reader opens one file or the CYCLE group).

    Parameters
    ----------
    dat_path : str or Path
        The recording's .dat path.

    Returns
    -------
    str
        The path with its directory resolved.
    """
    folder, name = os.path.split(os.fspath(dat_path))
    return os.path.join(os.path.realpath(folder or os.curdir), name)


def _layout_inputs(dat_path: str | Path) -> tuple:
    """Return (name, size, modification time) of every file the reader opens.

    These are the files the reader of dat_path opens, as slap2_utils
    finds them: the .dat file or, for a CYCLE-split recording, every
    segment of its group (the .dat files of its directory whose names
    start with its stem), and the metadata file of each (<name without
    -TRIAL and -CYCLE>.meta); a missing file has size and time None.

    Parameters
    ----------
    dat_path : str or Path
        The recording's .dat path.

    Returns
    -------
    tuple of tuple
        (name, size, modification time) of each file, sorted by name.
    """
    import re

    from ...io.slap2 import is_cycle_split

    path = _layout_path(dat_path)
    folder, name = os.path.split(path)
    stem = os.path.splitext(name)[0]
    names = [name]
    if is_cycle_split(path):
        group = re.sub(r"-CYCLE-?[0-9]+$", "", stem, flags=re.IGNORECASE)
        names = [
            f
            for f in os.listdir(folder)
            if f.lower().endswith(".dat") and os.path.splitext(f)[0].startswith(group)
        ]
    metas = set()
    for f in names:
        base = re.sub(r"-TRIAL\d+", "", os.path.splitext(f)[0], flags=re.IGNORECASE)
        metas.add(re.sub(r"-CYCLE-?\d+", "", base, flags=re.IGNORECASE) + ".meta")
    out = []
    for f in sorted(set(names) | metas):
        try:
            st = os.stat(os.path.join(folder, f))
            out.append((f, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((f, None, None))
    return tuple(out)


def recording_layout(dat_path: str | Path) -> RasterLayout:
    """Return :func:`~giant_python.io.slap2_raster.raster_layout` of a recording.

    The layout is read once per recording.

    The trials of a continuous (CYCLE-split) recording are line ranges of
    the same .dat file, and reading its layout opens every file of the
    recording and parses its metadata: tens of seconds per trial on a
    network mount, the same for every trial. The layout is kept for the
    last few recordings, keyed by the path (its directory resolved, its
    name as given: the name decides whether the reader takes one file or
    the group) and the name, size and
    modification time of every file the reader opens (the group's segments
    and their metadata, :func:`_layout_inputs`), so that a changed, added
    or removed file is read again. One reader at a time, so concurrent
    loads of one recording read it once. The layout is read through that
    absolute path, so its file names do not depend on the working
    directory. A .dat file that cannot be found is read every time (the
    reader reports it).

    Parameters
    ----------
    dat_path : str or Path
        The recording's .dat file.

    Returns
    -------
    RasterLayout
        The recording's layout, from the cache when the files are unchanged.
    """
    if not os.path.isfile(dat_path):
        return raster_layout(dat_path)  # the reader reports it
    try:
        inputs = _layout_inputs(dat_path)
    except OSError:
        return raster_layout(dat_path)
    if any(size is None for f, size, _ in inputs if f.endswith(".dat")):
        return raster_layout(dat_path)
    path = _layout_path(dat_path)
    # the reader too: tests replace it; and the pixels it is to leave out
    key = (raster_layout, path, inputs, raster_exclusion(path)[1])
    with _LAYOUTS_LOCK:
        layout = _LAYOUTS.get(key)
        if layout is None:
            # read through the absolute path, so that the layout's files
            # stay right if the working directory changes
            layout = raster_layout(path)
            _LAYOUTS[key] = layout
            while len(_LAYOUTS) > _LAYOUTS_KEPT:
                _LAYOUTS.pop(next(iter(_LAYOUTS)))
        return layout


def _check_layout(layout: RasterLayout) -> None:
    """Reject recordings that the loader does not support.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.

    Raises
    ------
    ValueError
        If the recording has several fast-z planes.
    """
    if layout.fast_zs.size != 1:
        raise ValueError("only single-plane acquisitions are supported")


def _regstats_candidates(
    alignment_path: Optional[Union[str, Path]],
) -> list[Path]:
    """Return the ordered candidate ``*_REGSTATS*.h5`` files for ``alignment_path``.

    Returns
    -------
    list of Path
        The existing candidate files, in order of preference.
    """
    if alignment_path is None or not isinstance(alignment_path, (str, Path)):
        return []
    ap = Path(alignment_path)
    if ap.name.endswith("_ALIGNMENTDATA.h5"):
        stem = ap.name[: -len("_ALIGNMENTDATA.h5")]
        cands: list[Path] = []
        cand80 = ap.with_name(f"{stem}_REGSTATS-80Hz.h5")
        if cand80.is_file():
            cands.append(cand80)
        if ap.parent.is_dir():
            for m in sorted(ap.parent.glob(f"{stem}_REGSTATS-*.h5")):
                if m not in cands and m.is_file():
                    cands.append(m)
        plain = ap.with_name(f"{stem}_REGSTATS.h5")
        if plain.is_file():
            cands.append(plain)
        return cands
    if ap.is_file() and "_REGSTATS" in ap.name and ap.suffix == ".h5":
        return [ap]
    from ...registration.stats.io import stats_path

    sp = stats_path(ap)
    return [sp] if sp.is_file() else []


def _verify_regstats_digest(sf: h5py.File, alignment_path: Path) -> bool:
    """Verify ``sf``'s ``alignment_digest`` attribute against alignment.

    Returns
    -------
    bool
        True when the digest matches the alignment file.
    """
    if "alignment_digest" not in sf.attrs:
        return False
    if not alignment_path.is_file():
        return False
    if alignment_path.resolve() == Path(sf.filename).resolve():
        return True
    got = sf.attrs["alignment_digest"]
    if isinstance(got, bytes):
        got = got.decode("utf-8", "replace")
    from ...registration.stats.io import alignment_digest

    with h5py.File(alignment_path, "r") as af:
        ds = np.asarray(af["DSframes"], np.float64).ravel()
        mr = np.asarray(af["motionDSr"], np.float64).ravel()
        mc = np.asarray(af["motionDSc"], np.float64).ravel()
    return str(got) == alignment_digest(ds, mr, mc)


def _channel_curve(ds: h5py.Dataset, channel: int) -> Optional[np.ndarray]:
    """Read 1-D gain curve for ``channel`` from a 1-D or 2-D dataset.

    Returns
    -------
    np.ndarray or None
        The channel's curve, or None when the dataset has none for ``channel``.
    """
    arr = np.asarray(ds[()], dtype=np.float64)
    if arr.ndim == 1:
        return arr if channel == 0 else None
    if arr.ndim == 2 and 0 <= channel < arr.shape[0]:
        return arr[channel]
    return None


def _weighted_mid_gain(
    g2_c: np.ndarray, g3_c: np.ndarray, ns_c: np.ndarray
) -> Optional[tuple[float, float]]:
    """Compute the weighted mean ``(g2, pulse_skew)`` over the middle 50% of groups.

    Returns
    -------
    tuple of (float, float) or None
        The gain ``g2`` and the pulse skew, or None when no group is usable.
    """
    has_slots = np.isfinite(ns_c) & (ns_c > 0)
    g2_c, g3_c, ns_c = g2_c[has_slots], g3_c[has_slots], ns_c[has_slots]
    n = g2_c.size
    if n == 0:
        return None
    lo, hi = n // 4, max(n // 4 + 1, (3 * n) // 4)
    g2_m, g3_m, ns_m = g2_c[lo:hi], g3_c[lo:hi], ns_c[lo:hi]
    ok = np.isfinite(g2_m) & (g2_m > 0) & (ns_m > 0)
    if not ok.any():
        return None
    w = ns_m[ok]
    g2_val = float((w * g2_m[ok]).sum() / w.sum())
    if not (math.isfinite(g2_val) and g2_val > 0):
        return None
    ok3 = ok & np.isfinite(g3_m)
    g3_val = float((ns_m[ok3] * g3_m[ok3]).sum() / ns_m[ok3].sum()) if ok3.any() else float("nan")
    skew = (
        float(np.clip(g3_val / (g2_val * g2_val), 1.0, 3.0))
        if math.isfinite(g3_val) and g3_val > 0
        else 1.35
    )
    return g2_val, skew


def _gain_from_regstats_file(sf: h5py.File, channel: int) -> Optional[tuple[float, float]]:
    """Extract ``(g2, pulse_skew)`` for ``channel`` from open regstats.

    Returns
    -------
    tuple of (float, float) or None
        The gain ``g2`` and the pulse skew, or None when unavailable.
    """
    grp = sf["gain"]
    g2_c = _channel_curve(grp["g2"], channel)
    g3_c = _channel_curve(grp["g3"], channel)
    ns_c = _channel_curve(grp["n_slots"], channel)
    if g2_c is None or g3_c is None or ns_c is None:
        return None
    return _weighted_mid_gain(g2_c, g3_c, ns_c)


def _select_regstats_gain(
    alignment_path: Optional[Union[str, Path]], channel: int = 0
) -> tuple[Optional[Path], Optional[tuple[float, float]]]:
    """Return the first sidecar verified for ``alignment_path`` and ``channel``.

    Returns
    -------
    tuple of (Path or None, tuple of (float, float) or None)
        The sidecar and its ``(g2, pulse_skew)``, or ``(None, None)`` when none verifies.
    """
    if alignment_path is None or not isinstance(alignment_path, (str, Path)):
        return None, None
    ap = Path(alignment_path)
    for sp in _regstats_candidates(ap):
        try:
            with h5py.File(sp, "r") as sf:
                if not _verify_regstats_digest(sf, ap):
                    continue
                gain = _gain_from_regstats_file(sf, channel)
                if gain is not None:
                    return sp, gain
        except (OSError, KeyError, ValueError):
            continue
    return None, None


def regstats_sidecar(
    alignment_path: Optional[Union[str, Path]], channel: int = 0
) -> Optional[Path]:
    """Return the verified ``*_REGSTATS*.h5`` sidecar used for ``channel``, or None.

    Returns
    -------
    Path or None
        The sidecar, or None when none verifies.
    """
    return _select_regstats_gain(alignment_path, channel)[0]


def _read_regstats_gain(
    alignment_path: Optional[Union[str, Path]], channel: int
) -> Optional[tuple[float, float]]:
    """Read ``(g2, pulse_skew)`` for ``channel`` from verified regstats.

    Returns
    -------
    tuple of (float, float) or None
        The gain ``g2`` and the pulse skew, or None when no sidecar verifies.
    """
    return _select_regstats_gain(alignment_path, channel)[1]


def _raw_cycle_range(
    layout: RasterLayout,
    first_line: Optional[float],
    last_line: Optional[float],
    max_cycles: int,
) -> tuple[int, int]:
    """Return the fully illuminated cycle range ``[c0, c1)`` for raw gain measurement.

    Returns
    -------
    tuple of (int, int)
        The first cycle and the cycle after the last.
    """
    p_cyc = max(1, int(layout.lines_per_cycle))
    c0 = max(0, int(math.ceil((float(first_line) - 1.0) / p_cyc))) if first_line is not None else 0
    c_lim = layout.num_cycles
    if last_line is not None:
        c_end = int(float(last_line) // p_cyc)
        c_lim = min(c_lim, max(0, c_end))
    c1 = min(c_lim, c0 + int(max_cycles))
    if c1 - c0 < 3:
        # Fallback for short synthetic test layouts spanning partial cycles
        c0_fb = max(0, int((float(first_line) - 1.0) // p_cyc)) if first_line is not None else 0
        c1_fb = min(layout.num_cycles, c0_fb + int(max_cycles))
        if last_line is not None:
            c_fb_end = int((float(last_line) - 1.0) // p_cyc) + 1
            c1_fb = min(c1_fb, max(0, c_fb_end))
        return c0_fb, c1_fb
    return c0, c1


def _lit_cycles_mask(raw: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return a boolean mask over cycles excluding shutter/illumination drop-outs.

    Returns
    -------
    np.ndarray
        The mask of the cycles that are lit and have valid samples.
    """
    n_v = valid.sum(axis=0)
    has_v = n_v > 0
    if not has_v.any():
        return has_v
    means = np.zeros(raw.shape[1], dtype=np.float64)
    means[has_v] = np.where(valid, raw.astype(np.float64), 0.0)[:, has_v].sum(axis=0) / n_v[has_v]
    pos = means[has_v & (means > 0)]
    if pos.size == 0:
        return has_v
    return has_v & (means >= 0.5 * float(np.median(pos)))


def _measure_raw_photon_scale(
    layout: RasterLayout,
    channel: int,
    first_line: Optional[float],
    last_line: Optional[float],
    max_cycles: int,
) -> Optional[tuple[float, float]]:
    """Measure ``(g2, pulse_skew)`` from raw raster second differences.

    Returns
    -------
    tuple of (float, float) or None
        The gain ``g2`` and the pulse skew, or None when they cannot be measured.
    """
    n_slots = layout.slot_line.size
    if (
        n_slots == 0
        or layout.lines_per_cycle <= 0
        or not (0 <= channel < layout.num_channels)
        or max_cycles < 3
    ):
        return None
    c0, c1 = _raw_cycle_range(layout, first_line, last_line, max_cycles)
    if c1 - c0 < 3:
        return None
    cnt = np.zeros(n_slots, dtype=np.int64)
    s1 = np.zeros(n_slots, dtype=np.float64)
    d2_s = np.zeros(n_slots, dtype=np.float64)
    d3_s = np.zeros(n_slots, dtype=np.float64)
    for a in range(0, n_slots, 8192):
        b = min(n_slots, a + 8192)
        raw = read_raster_samples(layout, (c0, c1), slots=np.arange(a, b))[channel]
        valid = raw != INVALID_SAMPLE
        lit = _lit_cycles_mask(raw, valid)
        valid = valid & lit[None, :]
        ok3 = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
        x = raw.astype(np.float64)
        d = np.where(ok3, 2.0 * x[:, 1:-1] - x[:, :-2] - x[:, 2:], 0.0)
        cnt[a:b] = ok3.sum(axis=1)
        s1[a:b] = np.where(ok3, x[:, 1:-1], 0.0).sum(axis=1)
        d2_s[a:b] = (d * d).sum(axis=1)
        d3_s[a:b] = (d * d * d).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt >= 10, s1 / cnt, np.nan)
    usable = (cnt >= 10) & np.isfinite(mean) & (mean > 0)
    if not usable.any():
        return None
    lo, hi = np.percentile(mean[usable], [25.0, 75.0])
    mid = usable & (mean >= lo) & (mean <= hi)
    denom = 6.0 * float(s1[mid].sum())
    if not (denom > 0):
        return None
    g2 = float(d2_s[mid].sum()) / denom
    g3 = float(d3_s[mid].sum()) / denom
    if not (np.isfinite(g2) and g2 > 0):
        return None
    skew = float(np.clip(g3 / (g2 * g2), 1.0, 3.0)) if np.isfinite(g3) and g3 > 0 else 1.35
    return float(g2), skew


def measure_trial_photon_scale(
    layout: RasterLayout,
    alignment_path: Optional[Union[str, Path]] = None,
    channel: int = 0,
    first_line: Optional[float] = None,
    last_line: Optional[float] = None,
    max_cycles: int = 500,
) -> tuple[float, float]:
    """Measure physical single-photon pulse gain and skewness for a trial.

    Reads from the sibling ``*_REGSTATS-80Hz.h5`` file when present and
    digest-verified, else measures directly from drift-immune second
    differences across cycles of ``layout``'s raw raster samples.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    alignment_path : str or Path, optional
        The trial's ``*_ALIGNMENTDATA.h5`` (used to find and verify the
        sibling ``*_REGSTATS*.h5`` file).
    channel : int
        Zero-based file channel to measure.
    first_line, last_line : float, optional
        One-based line range of the trial.
    max_cycles : int
        Maximum cycles read when measuring directly from raw samples.

    Returns
    -------
    photon_scale : float
        ``g2 = E[A^2] / E[A]`` in raw counts per noise-equivalent photon
        (``NaN`` when unavailable).
    pulse_skew : float
        Dimensionless ``g3 / g2^2`` clipped to ``[1.0, 3.0]`` (``1.35``
        when unavailable).
    """
    reg = _read_regstats_gain(alignment_path, int(channel))
    if reg is not None:
        return reg
    try:
        raw = _measure_raw_photon_scale(layout, int(channel), first_line, last_line, max_cycles)
    except OSError:
        raw = None
    if raw is not None:
        return raw
    return float("nan"), 1.35


def _resolve_trial_photon_scale(
    params: TrialLoadParams,
    layout: RasterLayout,
    align_path: Optional[Path],
    channel: int,
    first_line: float,
    last_line: float,
    y: np.ndarray,
    finv: np.ndarray,
    q_sp: np.ndarray,
    k_scale: float,
) -> tuple[float, float]:
    """Resolve ``(photon_scale, pulse_skew)`` for :func:`load_trial`.

    Returns
    -------
    tuple of (float, float)
        The photon scale and the pulse skew.
    """
    if params.photon_scale is not None:
        return float(params.photon_scale), 1.35
    scale, skew = measure_trial_photon_scale(layout, align_path, channel, first_line, last_line)
    if not (np.isfinite(scale) and scale > 0) and y.shape[1] > 0:
        from .solver import estimate_photon_scale

        scale = estimate_photon_scale(y[0], finv, q_sp, kernel_scale=k_scale, deattenuate=True)
    if not (np.isfinite(scale) and scale > 0):
        scale = 25.0
    return float(scale), float(skew)


def load_trial(
    dat_path: str | Path,
    first_line: float,
    last_line: float,
    alignment: TrialAlignment | str | Path,
    sel_pix: np.ndarray,
    warp: Callable,
    discard_frames: npt.ArrayLike,
    mean_image: np.ndarray,
    roi_masks: Sequence[np.ndarray] = (),
    params: TrialLoadParams | None = None,
    device: str | torch.device = "cpu",
    dtype: npt.DTypeLike = np.float32,
) -> TrialData:
    """Read one SLAP2 trial at the selected pixels (loadTrial).

    Parameters
    ----------
    dat_path : str or Path
        The trial's raw .dat file.
    first_line, last_line : float
        One-based line range of the trial (trial table first_line and
        last_line; may be fractional).
    alignment : TrialAlignment, str or Path
        The trial's alignment, or its ``*_ALIGNMENTDATA.h5``.
    sel_pix : ndarray of bool
        (rows, cols) selected pixels of the path, in the consensus
        frame. The trial's registered frame shares its top left corner; a
        selected pixel beyond it is read where the warp puts it (and is
        without samples, hence filled in, if that is off the raster).
    warp : RigidShift or callable
        The trial's warp: warp(rows, cols) gives the zero-based position
        in the trial's registered frame of zero-based consensus points.
    discard_frames : array_like of bool
        Registered frames discarded for motion (from localization).
    mean_image : ndarray
        (rows, cols, channels) mean image of the trial aligned to the
        consensus frame, in the file's channel order (labeled pixels and
        the traces' normalization).
    roi_masks : sequence of ndarray of bool
        User-ROI masks in the consensus frame.
    params : TrialLoadParams, optional
        Settings (default: SILo's for SLAP2).
    device : str or torch.device
        Where frames are formed and interpolated.
    dtype : numpy dtype
        Precision of y and finv (float64 reproduces MATLAB to
        rounding error; float32 halves the memory).

    Returns
    -------
    TrialData

    Raises
    ------
    ValueError
        For recordings with several fast-z planes, an activity channel
        outside the recording's, or a mean image without all channels; if
        none of the selected pixels has a sample in this trial; or if the
        baseline window is too short to fill the missing samples.
    """
    p = params or TrialLoadParams()
    dev = torch.device(device)
    t0 = time.perf_counter()
    timings = {}
    layout = recording_layout(dat_path)
    timings["layout"] = time.perf_counter() - t0
    _check_layout(layout)
    align_path = Path(alignment) if isinstance(alignment, (str, Path)) else None
    if not isinstance(alignment, TrialAlignment):
        alignment = read_alignment(align_path)
    n_ch = layout.num_channels
    order = p.ordered_channels(n_ch)
    mean_image = np.asarray(mean_image, dtype=np.float64)
    if mean_image.ndim != 3 or mean_image.shape[2] != n_ch:
        raise ValueError(f"the mean image must have {n_ch} channels")
    line_rate = 1.0 / layout.line_period_s
    dt = line_rate / p.analyze_hz
    dtk = math.ceil(dt)
    lines = frame_lines(float(first_line), float(last_line), dt)
    n_f = lines.size

    ds = alignment.ds_frames
    kernel = max(math.ceil(line_rate / alignment.align_hz), dtk)
    comp, mot_r, mot_c = online_compensation(
        alignment,
        layout,
        (min(first_line, ds[0]), max(last_line, ds[-1])),
        kernel,
    )

    # the mean image and the ROI masks are cropped to the trial's registered
    # frame, as in MATLAB; selected pixels beyond it stay (see _points)
    shape = alignment.view_shape
    sel = np.asarray(sel_pix, dtype=bool)
    mean_view = _fit(mean_image, shape, np.nan)[:, :, order]
    masks = [_fit(np.asarray(m, dtype=bool), shape, False) for m in roi_masks]
    labeled = labeled_pixels(mean_view[:, :, 0])
    canvas = (max(shape[0], sel.shape[0]), max(shape[1], sel.shape[1]))
    need = _fit(sel, canvas, False)
    for m in [labeled] + masks:
        need[: shape[0], : shape[1]] |= m
    r_d, c_d, shift, centre, qpos = _points(need, alignment, warp)
    motion_r = upsample_motion(ds, mot_r, lines) + shift[0]
    motion_c = upsample_motion(ds, mot_c, lines) + shift[1]

    cols_s, rows_s = np.nonzero(sel.T)  # column-major order of the map
    y = np.full((n_ch, rows_s.size, n_f), np.nan, dtype=dtype)
    finv = np.full((rows_s.size, n_f), np.nan, dtype=dtype)
    traces = _Traces(
        mean_view,
        labeled,
        masks,
        order,
        n_f,
        qpos[: shape[0], : shape[1]],
        dev,
        keep_finv=bool(p.roi_extract),
    )
    q_sel = torch.from_numpy(qpos[rows_s, cols_s]).to(dev)
    as_stored = torch.from_numpy(np.empty(0, dtype)).dtype
    timings["setup"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    edges = block_edges(n_f, p.block_frames)
    for b in range(edges.size - 1):
        fb = np.arange(edges[b], edges[b + 1])
        comp_b, d_b = block_compensation(comp, lines[fb])
        for part, yq, fq in frames_at(
            layout,
            order,
            lines[fb],
            dtk,
            alignment.trim_rows,
            alignment.trim_cols,
            r_d,
            c_d,
            motion_r[fb] - d_b[0],
            motion_c[fb] - d_b[1],
            comp_b,
            device,
            variance_mode=p.variance_mode,
        ):
            fr = slice(fb[part][0], fb[part][-1] + 1)
            y[:, :, fr] = yq.index_select(1, q_sel).to(as_stored).cpu().numpy()
            finv[:, fr] = fq.index_select(0, q_sel).to(as_stored).cpu().numpy()
            traces.add(fr, yq, fq if p.roi_extract else None)
    timings["frames"] = time.perf_counter() - t0

    discard = upsample_discard(discard_frames, n_f)
    t0 = time.perf_counter()
    unmixed_rois = False
    if p.unmixing_matrix is not None:
        unmixed_rois = traces.unmix_roi_pixels(
            p.unmixing_matrix,
            discard=discard,
            analyze_hz=p.analyze_hz,
            block_frames=p.block_frames,
        )
    fsvd_win = max(1, int(round(p.roi_baseline_window_s * p.analyze_hz))) if p.roi_extract else None
    roi_fsvd = traces.roi_fsvd(
        p.nan_thresh,
        discard=discard,
        exclude_discard_ch01=unmixed_rois,
        baseline_window_frames=fsvd_win,
    )
    timings["roi_svd"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pixel_rc = np.stack([rows_s, cols_s], 1)
    r_t, c_t = warp(rows_s.astype(np.float64), cols_s.astype(np.float64))
    q_idx = qpos[rows_s, cols_s]
    q_sp = _mean_bilinear_q(r_d[q_idx], c_d[q_idx], motion_r, motion_c, ~discard)
    k_scale = (
        _kernel_scale(dtk, layout.lines_per_cycle, exclusive=True)
        if p.variance_mode == "kernel"
        else _freshness_scale(dtk, layout.lines_per_cycle, exclusive=True)
    )
    extra_filled = np.zeros((n_ch - 1, rows_s.size, n_f), dtype=bool) if n_ch > 1 else None
    fill_finv = _compute_fill_finv(finv)
    finish_pixels(y, finv, discard, p.baseline_window_samps, extra_filled=extra_filled)
    scale, pulse_skew = _resolve_trial_photon_scale(
        p,
        layout,
        align_path,
        order[0],
        first_line,
        last_line,
        y,
        finv,
        q_sp,
        k_scale,
    )
    y /= scale
    roi_extracted = None
    if p.roi_extract and len(traces.roi_px) > 0:
        from .roi_extract import extract_user_rois

        mot_z = (
            upsample_motion(ds, alignment.motion_z, lines)
            if alignment.motion_z is not None and alignment.motion_z.size == ds.size
            else None
        )
        roi_finv_phys = (
            [f / float(k_scale) for f in traces.roi_finv]
            if (traces.roi_finv is not None and k_scale > 0.0)
            else traces.roi_finv
        )
        roi_extracted = extract_user_rois(
            traces.roi_px,
            roi_finv_phys,
            discard=discard,
            analyze_hz=p.analyze_hz,
            tau_s=p.roi_tau_s,
            tau2_s=p.roi_tau2_s,
            baseline_window_s=p.roi_baseline_window_s,
            unmixing_matrix=p.unmixing_matrix,
            photon_scale=float(scale),
            motion_z=mot_z,
            lam_z=p.roi_lam_z,
        )
    for a in (traces.global_f, traces.roi_f, roi_fsvd):
        a[..., discard] = np.nan
    timings["finish"] = time.perf_counter() - t0

    return TrialData(
        y=y,
        finv=finv,
        frame_lines=lines,
        motion_r=motion_r + centre[0],
        motion_c=motion_c + centre[1],
        discard=discard,
        global_f=traces.global_f,
        roi_f=traces.roi_f,
        roi_fsvd=roi_fsvd,
        pixel_rc=pixel_rc,
        trial_rc=np.stack([np.asarray(r_t), np.asarray(c_t)], 1),
        photon_scale=float(scale),
        timings=timings,
        q_spatial=q_sp,
        kernel_scale=k_scale,
        pulse_skew=float(pulse_skew),
        dt_lines=float(dt),
        lines_per_cycle=int(layout.lines_per_cycle),
        ch2_filled=extra_filled[0] if extra_filled is not None else None,
        roi_extracted=roi_extracted,
        _fill_finv=fill_finv,
    )
