"""Experiment summary model (exptSummary / experiment_summary.h5).

The model holds what BandSILo and raster SILo write. Fields that only raster
SILo writes are optional and None (or empty) for BandSILo output: per
source kinetic_score, kinetic_n_events and spot_id; per path
rejected, spots, visualizations.f0_im and the across-trial maps
in frame_info; the file's root attributes in ExperimentSummary.attrs.
Arrays have the dimension order of the README's field table (MATLAB's
size()), whichever program wrote the file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np


@dataclass
class Source:
    """A single extracted source (bouton/spine) with spatial + temporal data.

    Mirrors one entry of the sources struct array in GIAnT-MATLAB.

    Attributes
    ----------
    profile : ndarray or None
        Spatial profile, shaped (fastz, rows, cols).
    coords : ndarray or None
        0-indexed [z, y, x] location.
    df_ls, df_denoised, events : ndarray or None
        Least-squares dF after baseline re-estimation, the fitted convolution
        trace (without another baseline subtraction), and nonnegative event
        amplitudes, shaped (channels, frames). Missing observations and
        unprocessed channels are NaN. Events exclude each trial's initial
        state.
    f0 : ndarray or None
        Per-channel baseline.
    f0_core : ndarray or None
        Raster SILo's baseline of the source's core in footprint units
        (sources/temporal/F0_core), shaped (channels, frames):
        df_ls / f0_core is the dF/F of the 3 x 3 pixels around the
        footprint's peak, which does not depend on the footprint's support.
        None in files without it.
    snr : float or None
        Signal-to-noise ratio.
    kinetic_score, kinetic_n_events : float, int or None
        Raster SILo's kinetics test (sources/temporal/kinetic_score,
        kinetic_n_events).
    spot_id : int or None
        Raster SILo's spot annotation (sources/spatial/spot_id): the
        spot, numbered from 1 as in the file (row spot_id - 1 of the
        path's spots).
    """

    profile: np.ndarray | None = None
    coords: np.ndarray | None = None
    df_ls: np.ndarray | None = None
    df_denoised: np.ndarray | None = None
    events: np.ndarray | None = None
    f0: np.ndarray | None = None
    f0_core: np.ndarray | None = None
    snr: float | np.floating | None = None
    kinetic_score: float | None = None
    kinetic_n_events: int | None = None
    spot_id: int | None = None


@dataclass
class UserRoi:
    """A manually drawn ROI (annotations.h5) and its extracted traces.

    Mirrors one entry of the Path{n}/roi_### group in annotations.h5
    (geometry) together with the corresponding user_rois entry in
    experiment_summary.h5 (traces).

    Attributes
    ----------
    type : str
        "polygon", "circle", or "ellipse".
    label : str
        User label (e.g. "SOMA").
    mask : ndarray or None
        Binary mask. 2-D (rows, cols) in annotations.h5; (fastz, rows,
        cols) in experiment_summary.h5.
    position : ndarray or None
        Polygon vertices [y, x] (polygon ROIs); 0-indexed when the source
        file sets coords_zero_indexed.
    center : ndarray or None
        Center [y, x] (circle/ellipse ROIs).
    radius : float or None
        Radius (circle ROIs).
    semi_axes : ndarray or None
        Semi-axes (ellipse ROIs).
    rotation_angle : float or None
        Rotation angle (ellipse ROIs).
    fsvd : ndarray or None
        ROI signal after SVD / projection, shaped (channels, total frames)
        (experiment_summary.h5 user_rois/Fsvd). Band extraction does
        not compute this signal; the writer uses NaN when unavailable.
    f : ndarray or None
        Raw or baseline-corrected ROI fluorescence, shaped
        (channels, total frames)
        (experiment_summary.h5 user_rois/F).
    """

    type: str = "polygon"
    label: str = ""
    mask: np.ndarray | None = None
    position: np.ndarray | None = None
    center: np.ndarray | None = None
    radius: float | None = None
    semi_axes: np.ndarray | None = None
    rotation_angle: float | None = None
    fsvd: np.ndarray | None = None
    f: np.ndarray | None = None


@dataclass
class Visualizations:
    """Summary images for QC/display (exptSummary.visualizations).

    Attributes
    ----------
    mean_im : ndarray or None
        Mean registered image, shaped (channels, fastz, rows, cols).
    act_im : ndarray or None
        Activity / localization summary image, shaped (fastz, rows, cols).
    act_im_peaks : ndarray or None
        Activity-image peak locations, shaped (peaks, 3) as 0-indexed
        [z_loc, y_loc, x_loc]; raster SILo writes none without kept
        sources.
    f0_im : ndarray or None
        Raster SILo's baseline image (F0_im), shaped (channels, fastz,
        rows, cols).
    """

    mean_im: np.ndarray | None = None
    act_im: np.ndarray | None = None
    act_im_peaks: np.ndarray | None = None
    f0_im: np.ndarray | None = None


@dataclass
class FrameInfo:
    """Eager, typed frame bookkeeping.

    Offline shifts carry saved MATLAB displacement, NOT private band
    reference offsets. No conversion occurs in this model or its codec.
    Frame line indexes remain 1-based; emitted vectors retain rank two.
    to_dict returns a shallow mapping, sharing the original arrays.
    A field the file lacks is None: raster SILo writes offlineZshifts
    only when the registration estimated axial motion, and only raster SILo
    writes trial_alignment_affine (trials, 2, 3) and, with
    patchwise alignment, trial_alignment_displacement (trials, 2,
    rows, cols). Raster SILo writes trial_frame_offset (trials, 2)
    (rows, columns) only when the trials' registered images start at
    different raster positions (the ROIs changed between acquisitions).
    """

    trial_num_frames: np.ndarray | None = None
    discard_frames: np.ndarray | None = None
    frame_line_idxs: np.ndarray | None = None
    offlineXshifts: np.ndarray | None = None
    offlineYshifts: np.ndarray | None = None
    offlineZshifts: np.ndarray | None = None
    onlineXshifts: np.ndarray | None = None
    onlineYshifts: np.ndarray | None = None
    onlineZshifts: np.ndarray | None = None
    trial_alignment_affine: np.ndarray | None = None
    trial_alignment_displacement: np.ndarray | None = None
    trial_frame_offset: np.ndarray | None = None

    def to_dict(self) -> dict:
        """Return all frame fields without copying or changing their arrays.

        Returns
        -------
        dict
            Mapping from each frame field's name to its array (or None), sharing
            the original arrays.
        """
        return {item.name: getattr(self, item.name) for item in fields(self)}


FRAME_INFO_KEYS = tuple(item.name for item in fields(FrameInfo))


@dataclass
class PathSummary:
    """All eager output for one imaging path, identified by a 0-based index.

    Arrays remain NumPy-backed in memory; Source/UserRoi entries may be views
    of assembled arrays. annotation_enabled distinguishes disabled from
    enabled-but-empty annotations (saved as an ROI group attribute). Private
    empty-array templates retain dimensions and dtypes that cannot be inferred
    from empty lists; they never duplicate populated source or ROI tensors.

    Raster SILo's per-path extras are kept as the file has them: rejected
    holds sources/rejected (seed_coords (removed, 3),
    kinetic_score, kinetic_n_events and, with the evidence test,
    weak, SNR, event_rate, each (removed, 1)), empty when no
    source was removed; spots holds sources/spots (each array
    (spots, 1)) with its attributes as labels (list of names) and
    settings (dict), None without the annotation. global_f and
    z_depths are None when the file lacks them (raster SILo without
    frames, or with an unknown depth). A private flag records that a file's
    sources had no SNR dataset (raster SILo when no trial gave one), so
    that writing the path again leaves it out instead of writing NaN.
    """

    path_index: int = 0
    sources: list[Source] = field(default_factory=list)
    user_rois: list[UserRoi] = field(default_factory=list)
    visualizations: Visualizations = field(default_factory=Visualizations)
    frame_info: FrameInfo = field(default_factory=FrameInfo)
    global_f: np.ndarray | None = None
    z_depths: np.ndarray | None = None
    annotation_enabled: bool = False
    _empty_source_arrays: dict = field(default_factory=dict, repr=False)
    _empty_roi_arrays: dict = field(default_factory=dict, repr=False)
    _snr_absent: bool = field(default=False, repr=False)
    rejected: dict = field(default_factory=dict)
    spots: dict | None = None

    def __post_init__(self) -> None:
        """Validate path identity without copying any numerical arrays.

        Raises
        ------
        ValueError
            If path_index is not a nonnegative integer.
        """
        if not isinstance(self.path_index, (int, np.integer)) or self.path_index < 0:
            raise ValueError("path_index must be a nonnegative, 0-based integer")


@dataclass
class ExperimentSummary:
    """Eager, in-memory extraction output with explicit per-path ownership.

    This is not a lazy or disk-backed model. All imaging data belongs to
    entries in paths; only extraction parameters are shared. attrs
    holds the file's root attributes (raster SILo's baseline records:
    baseline_source, baseline_mode, localization_baseline and
    the JSON strings network_baseline, localization_network_baseline).
    """

    paths: list[PathSummary] = field(default_factory=list)
    params: dict | None = None
    attrs: dict = field(default_factory=dict)

    @classmethod
    def from_h5(cls, path: str | Path) -> ExperimentSummary:
        """Read an experiment summary eagerly.

        The file comes from BandSILo (row_major 1) or raster SILo
        (row_major 0); see
        :func:`~giant_python.io.experiment_summary.read_summary`.

        Parameters
        ----------
        path : str or Path
            Path of the experiment_summary.h5 file.

        Returns
        -------
        ExperimentSummary
            The experiment summary read from the file.
        """
        from ..io.experiment_summary import read_summary

        return read_summary(path)

    def to_h5(self, path: str | Path) -> None:
        """Write band-schema output using the shared IO codec; return None.

        See :func:`~giant_python.io.experiment_summary.write_summary`.

        Parameters
        ----------
        path : str or Path
            Path of the experiment_summary.h5 file to write.
        """
        from ..io.experiment_summary import write_summary

        write_summary(self, path)
