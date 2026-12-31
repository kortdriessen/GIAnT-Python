"""SiLo's path-level plan: alignment, sources, pixels and subproblems.

Port of what GIAnT-MATLAB's SILo.m (main at 5a0673b) does for one imaging
path between the per-trial localizations and the extraction of the trials,
and of the grouping at the top of extractTrial.m:

1. the trials' mean and activity images are put on one canvas and aligned
   (:mod:`~giant_python.extraction.raster.alignment`): a shift per trial,
   refined for the valid trials to an affine map or a patchwise field
   (inter_trial_alignment);
2. valid trials are those whose mean image matches the template and whose
   activity image covers enough pixels; their aligned activity images are
   averaged into the combined activity image, minus its local median;
3. sources are seeded in the combined image or by whitened matched
   filtering of the aligned trials, and each gets a disk of selected pixels
   (:mod:`~giant_python.extraction.raster.seeding`);
4. sources whose zones touch are grouped into subproblems
   (:func:`group_sources`), which are the same in every trial.

The result is an :class:`ExtractionPlan`, stored with :func:`write_plan` and
:func:`read_plan` (extraction_plan.h5).

Conventions shared with the trial loader and the subproblem solver. The
consensus frame is the across-trial aligned pixel grid (rows, cols) of
the path, in MATLAB's orientation and zero-based. The selected pixels are
listed in MATLAB's column-major order of the selected-pixel map
(find(selPix)), so that index k of the list is row k of MATLAB's
data and footprints. A subproblem (:class:`SubproblemGroup`) holds indices
into that list and into the path's source list, and a crop of the map.
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from numbers import Real
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from ...parallel import check_workers
from .alignment import (
    AlignmentInfo,
    TrialWarp,
    align_trials,
    align_trials_affine,
    align_trials_patchwise,
    mask_to_consensus,
    matlab_round,
    warp_trial_image,
)
from .background_seeds import SEED_MIN_RATE, SEED_WEAK_RATE, background_seeds
from .localization import RasterLocalization, nanmedfilt2
from .peaks import AMPLITUDE_RULES, SEED_FITS
from .precision_map import (
    DEFAULT_THRESHOLD,
    MERGE_PX,
    NARROW_SHARE,
    PROMINENCE_SHARE,
    TRIAL_EXPONENT,
    precision_map_seeds,
)
from .residual_seeds import SECOND_ROUND_GAIN
from .seeding import (
    EVENT_METHODS,
    SEEDING_METHODS,
    disk_strel,
    seed_sources,
    select_source_pixels,
    sources_from_seeds,
)
from .solver_setup import Subproblem
from .trial import RegisteredTrial
from .trial_data import RigidShift
from .wmf import find_sources_wmf

ALIGNMENT_MODES = ("rigid", "affine", "patchwise")
PLAN_FORMAT = "giant-python extraction plan"
PLAN_VERSION = 1


@dataclass(frozen=True)
class PlanParams:
    """Parameters of the plan stage (GIAnT-MATLAB names in brackets).

    Attributes
    ----------
    nan_thresh : float
        Largest fraction of valid trials in which a pixel may be missing
        (nanThresh).
    max_shift : int
        Search range of the across-trial alignment and margin of its
        template (maxshift in SILo.m).
    align_clip : float
        clip of the whole-pixel estimate (80 in SILo.m).
    template_trials : int
        Largest number of trials the template is made from (20).
    max_corr_thresh : float
        Upper limit of the correlation a valid trial must exceed (0.90).
    inter_trial_alignment : str
        "rigid" (a shift per trial), "affine" (an affine map per
        valid trial) or "patchwise" (a smooth displacement field per
        valid trial on top of its affine plane; the default)
        (interTrialAlignment).
    align_patch_px : float
        Imaged pixels per patch of the patchwise field (alignPatchPx).
    peak_method : str
        "precision_map" seeds at the maxima of the recorded events'
        precision map (needs the recording-scope censor; see
        :mod:`~giant_python.extraction.raster.precision_map`).
        "local_background" seeds where these events exceed their local
        background (needs the same censor; see
        :mod:`~giant_python.extraction.raster.background_seeds`).
        "getactimpeaks" fits Gaussian peaks in the combined image
        (MATLAB's; the default here). "wmf" uses whitened matched filtering
        of the aligned activity images when at least four valid trials
        have data (peakMethod).
    seed_min_rate : float
        peak_method="local_background": the weakest source that counts,
        events per minute above the local background (2).
    seed_weak_rate : float
        peak_method="local_background": weaker sources, above this rate, are
        added where they stand apart from all others, with their own spot in
        the map of the events (1; not below seed_min_rate, or infinity:
        none is added).
    seed_threshold : float
        peak_method="precision_map": the map's seed threshold at five
        trials, events / px² / min (1.1); it falls as
        (5 / trials) ** seed_trial_exponent with the trials the plan
        combines.
    seed_trial_exponent : float
        peak_method="precision_map": how the threshold falls with the
        trials (0.3; 0 keeps the same rate at any session length).
    seed_map_merge_px : float
        peak_method="precision_map": a seed closer than this to a higher
        one is dropped, and a second-round candidate this close to a seed
        is not tested (1.25 px).
    seed_prominence_share : float
        peak_method="precision_map": the smallest prominence of a maximum
        that is a first-round seed, as a share of its height (0.1; between
        0 and 1).
    seed_second_round_gain : float
        peak_method="precision_map": the log-likelihood gain of its events
        at which a place is a second-round seed (50; infinity: first round
        only; see :mod:`~giant_python.extraction.raster.residual_seeds`).
    seed_max_narrow_share : float
        The methods that seed from events: a seed is removed before the
        solve when more than this share of what is recorded at it was
        censored as narrow (0.5; 1: off). "precision_map" takes the share of
        the maxima near the seed
        (:func:`~giant_python.extraction.raster.precision_map.narrow_seeds`),
        "local_background" that of the narrow and kept maxima in excess of
        the seed's surroundings
        (:func:`~giant_python.extraction.raster.background_seeds.narrow_excess`).
    wmf_peak_th, wmf_dip, wmf_deblend_th : float
        Minimum matched-filter peak, intervening dip and residual peak in
        robust SDs (wmfPeakth, wmfDip, wmfDeblendth). Positive
        infinity skips the deblending fit.
    seed_fit : str
        "local" (the default: local Gaussian fits run to convergence,
        seconds per path) or "matlab" (MATLAB's capped joint fits). See
        :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks`.
    seed_merge_px : float
        Reject a residual peak that ends closer than this to another peak
        (default 1.5; 0: MATLAB's rule only).
    peak_th : float
        Seed threshold in robust SDs of the combined activity image
        (peakth: 3 for SLAP2, 8 otherwise).
    seed_amplitude_rule : str
        The seeding's final test of each fitted peak: "matlab" (the
        default) or "pixel" (its value on its own pixel; see
        :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks`).
    min_peak_distance : int
        minPeakDistance.
    d_xy : float
        How large sources can be, in pixels (dXY).
    sigma_px : float
        Gaussian sigma of the PSF in pixels (sigma_px).
    valid_kernel : int
        Side of the footprints' support (validKernel; 5 by default,
        MATLAB's is 3), which widens the zones that group sources.
    min_source_pixels : int
        A source needs more selected pixels than this (5).
    warp_interp : {'linear', 'cubic', 'cubic_clamped'}
        Interpolation of trial activity, null, and mean images into the
        consensus frame (MATLAB's: 'linear').
    """

    nan_thresh: float = 0.33
    max_shift: int = 5
    align_clip: float = 80.0
    template_trials: int = 20
    max_corr_thresh: float = 0.90
    inter_trial_alignment: str = "patchwise"
    align_patch_px: float = 1500.0
    peak_method: str = "getactimpeaks"
    seed_threshold: float = DEFAULT_THRESHOLD
    seed_trial_exponent: float = TRIAL_EXPONENT
    seed_min_rate: float = SEED_MIN_RATE
    seed_weak_rate: float = SEED_WEAK_RATE
    seed_map_merge_px: float = MERGE_PX
    seed_prominence_share: float = PROMINENCE_SHARE
    seed_second_round_gain: float = SECOND_ROUND_GAIN
    seed_max_narrow_share: float = NARROW_SHARE
    seed_fit: str = "local"
    seed_merge_px: float = 1.5
    peak_th: float = 3.0
    seed_amplitude_rule: str = "matlab"
    min_peak_distance: int = 1
    d_xy: float = 3.0
    sigma_px: float = 1.33
    valid_kernel: int = 5
    min_source_pixels: int = 5
    warp_interp: str = "linear"
    wmf_peak_th: float = 3.0
    wmf_dip: float = 3.0
    wmf_deblend_th: float = 8.0

    def __post_init__(self) -> None:
        """Validate the option values.

        Raises
        ------
        ValueError
            If an option has a value that is not allowed.
        """
        if self.warp_interp not in ("linear", "cubic", "cubic_clamped"):
            raise ValueError(
                "warp_interp must be 'linear', 'cubic', or 'cubic_clamped', "
                f"not {self.warp_interp!r}"
            )
        if self.inter_trial_alignment not in ALIGNMENT_MODES:
            raise ValueError(
                f"inter_trial_alignment must be one of {ALIGNMENT_MODES}, "
                f"not {self.inter_trial_alignment!r}"
            )
        if self.peak_method not in SEEDING_METHODS:
            raise ValueError(
                f"peak_method must be one of {SEEDING_METHODS}, not {self.peak_method!r}"
            )
        if self.seed_fit not in SEED_FITS:
            raise ValueError(f"seed_fit must be one of {SEED_FITS}, not {self.seed_fit!r}")
        if not self.seed_merge_px >= 0:
            raise ValueError("seed_merge_px must be nonnegative")
        if isinstance(self.seed_threshold, bool) or not 0 < self.seed_threshold < math.inf:
            raise ValueError("seed_threshold must be finite and positive")
        object.__setattr__(self, "seed_threshold", float(self.seed_threshold))
        self._check_map_settings()
        self._check_acceptance()
        for name in (
            "d_xy",
            "sigma_px",
            "template_trials",
            "valid_kernel",
            "align_patch_px",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.max_shift < 0:
            raise ValueError("max_shift must not be negative")
        if not self.align_patch_px >= 1:
            raise ValueError("align_patch_px must be at least 1 pixel")

    def _check_map_settings(self) -> None:
        """Validate the settings of the seeding from events (the precision map's, the rate).

        Raises
        ------
        ValueError
            If a setting has a value that is not allowed.
        """
        for name, infinite_ok in (
            ("seed_min_rate", False),
            ("seed_weak_rate", True),
            ("seed_trial_exponent", False),
            ("seed_second_round_gain", True),
            ("seed_map_merge_px", False),
        ):
            v = getattr(self, name)
            if (
                isinstance(v, bool)
                or not isinstance(v, Real)
                or not v >= 0
                or (v == math.inf and not infinite_ok)
            ):
                bound = "nonnegative" if infinite_ok else "finite and nonnegative"
                raise ValueError(f"{name} must be {bound}")
            object.__setattr__(self, name, float(v))
        share = self.seed_prominence_share
        if isinstance(share, bool) or not isinstance(share, Real) or not 0 < share < 1:
            raise ValueError("seed_prominence_share must be between 0 and 1")
        object.__setattr__(self, "seed_prominence_share", float(share))
        _check_seed_tests(self)

    def _check_acceptance(self) -> None:
        """Validate the seed threshold's settings.

        Raises
        ------
        ValueError
            If a setting has a value that is not allowed.
        """
        for name in ("wmf_peak_th", "wmf_dip"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, float(getattr(self, name)))
        if not self.wmf_deblend_th >= 0:
            raise ValueError("wmf_deblend_th must be nonnegative")
        object.__setattr__(self, "wmf_deblend_th", float(self.wmf_deblend_th))
        if self.seed_amplitude_rule not in AMPLITUDE_RULES:
            raise ValueError(
                f"seed_amplitude_rule must be one of {AMPLITUDE_RULES}, "
                f"not {self.seed_amplitude_rule!r}"
            )

    @property
    def sel_radius(self) -> int:
        """Radius of a source's selected pixels (selRadius)."""
        return math.ceil(2 * self.d_xy)

    @property
    def zone_radius(self) -> int:
        """Radius of the zones whose overlap groups sources."""
        return math.ceil(1.5 * self.sigma_px + (self.valid_kernel - 1) / 2)


@dataclass
class TrialImages:
    """What the plan stage uses of one localized trial.

    Attributes
    ----------
    mean_im : ndarray of shape (rows, cols, channels)
        The trial's mean image (RegisteredTrial.mean_im).
    act_im : ndarray of shape (rows, cols)
        The trial's activity image (RasterLocalization.act_im).
    peaks : ndarray of shape (n, 4), optional
        The trial's own seeds, carried into the plan.
    discard : ndarray of bool, optional
        The trial's discarded frames, carried into the plan.
    half_ims : ndarray of shape (2, rows, cols, channels), optional
        Mean images of two halves of the trial's frames, which weight the
        patchwise alignment's patches (only that mode uses them).
    """

    mean_im: np.ndarray
    act_im: np.ndarray
    peaks: np.ndarray | None = None
    discard: np.ndarray | None = None
    half_ims: np.ndarray | None = None

    @classmethod
    def from_localization(
        cls, localization: RasterLocalization, trial: RegisteredTrial
    ) -> TrialImages:
        """Build the images from the two results of localize_trial.

        The two results are those of
        :func:`~giant_python.extraction.raster.trial.localize_trial`.

        Returns
        -------
        TrialImages
            The trial's images, peaks, discarded frames and half images.
        """
        return cls(
            trial.mean_im,
            localization.act_im,
            localization.peaks,
            trial.discard,
            trial.half_ims,
        )


@dataclass
class SubproblemGroup:
    """One connected group of sources: a subproblem of every trial.

    Attributes
    ----------
    sources : ndarray of int
        The group's sources, as indices into the path's source list.
    pixels : ndarray of int
        The group's pixels, as sorted indices into the selected-pixel list.
    row0, col0 : int
        Origin of the crop in the consensus frame.
    sel : ndarray of bool, shape (crop rows, crop cols)
        The group's pixels within the crop (MATLAB's selPix_p); its
        column-major order is the order of pixels.
    sources_rc : ndarray of int, shape (n, 2)
        The sources' positions within the crop.
    sources_rc_sub : ndarray of float64, shape (n, 2), optional
        Continuous zero-based seed coordinates within the crop.
    """

    sources: np.ndarray
    pixels: np.ndarray
    row0: int
    col0: int
    sel: np.ndarray
    sources_rc: np.ndarray
    sources_rc_sub: Optional[np.ndarray] = None

    def subproblem(
        self,
        y: np.ndarray,
        finv: np.ndarray,
        baseline: np.ndarray | None = None,
    ) -> Subproblem:
        """Return the group's subproblem in one trial.

        Parameters
        ----------
        y : ndarray of shape (channels, pixels, frames)
            The trial's data at all of the path's selected pixels
            (TrialData.y).
        finv : ndarray of shape (pixels, frames)
            Its variance multiplier (TrialData.finv).
        baseline : ndarray of shape (pixels, frames), optional
            The group's external baseline (Subproblem.baseline), at the
            group's pixels only.

        Returns
        -------
        Subproblem
            The solver's input, with the group's pixels, sources and crop.
        """
        extra = {}
        if self.sources_rc_sub is not None and "sources_rc_sub" in Subproblem.__dataclass_fields__:
            extra["sources_rc_sub"] = self.sources_rc_sub
        return Subproblem(
            y=y[:, self.pixels],
            finv=finv[self.pixels],
            sel=self.sel,
            sources_rc=self.sources_rc,
            pixels=np.asarray(self.pixels, dtype=np.int64),
            sources=np.asarray(self.sources, dtype=np.int64),
            row0=int(self.row0),
            col0=int(self.col0),
            baseline=baseline,
            **extra,
        )


def loader_warp(
    warp: TrialWarp, trial: int
) -> RigidShift | Callable[[npt.ArrayLike, npt.ArrayLike], tuple[np.ndarray, np.ndarray]]:
    """Return a trial's across-trial map in the form the trial loader takes.

    Parameters
    ----------
    warp : TrialWarp
        The plan's alignment (ExtractionPlan.warp).
    trial : int
        Zero-based trial; it must have been aligned.

    Returns
    -------
    RigidShift or callable
        The trial's shift (added to its motion, MATLAB's isShift path),
        or, for an affine map or a patchwise field, a function from
        zero-based consensus (rows, cols) to zero-based positions in
        the trial's registered frame (MATLAB's trialWarpCoords path).

    Raises
    ------
    ValueError
        If the trial was not aligned across trials.
    """
    if not warp.aligned[trial]:
        raise ValueError(f"trial {trial} was not aligned across trials")
    if warp.is_shift(trial):
        row, col = warp.shift(trial)
        return RigidShift(float(row), float(col))

    def coords(rows: npt.ArrayLike, cols: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Return the trial-frame positions (zero-based) of consensus points.

        Returns
        -------
        rows_t, cols_t : ndarray
            The points' coordinates in the trial's registered frame.
        """
        return warp.coords(trial, rows, cols)

    return coords


def _matlab_order_labels(zones: np.ndarray) -> tuple[np.ndarray, int]:
    """Label the 4-connected components as MATLAB's bwconncomp(z, 4) does.

    They are numbered by their first pixel in column-major order (labels from 1).

    Returns
    -------
    labels : np.ndarray
        The label of each pixel of zones (0 outside the components).
    n : int
        The number of components.
    """
    labels, n = ndimage.label(zones.T)
    flat = labels.ravel()  # column-major order of zones
    _, first = np.unique(flat, return_index=True)
    first = first[1:] if flat.size and (flat == 0).any() else first
    rank = np.zeros(n + 1, dtype=np.int64)
    rank[1 + np.argsort(first)] = np.arange(1, n + 1)
    return rank[labels].T, n


def _group_pixels(
    rows: np.ndarray, cols: np.ndarray, sel: np.ndarray, nhood: np.ndarray
) -> tuple[np.ndarray, int, int]:
    """Return a group's selected pixels (cropped) and the crop's origin.

    The disks of nhood around the group's sources, within sel.

    Returns
    -------
    crop : np.ndarray
        The group's selected pixels within the crop.
    row0, col0 : int
        The crop's origin in the consensus frame.

    Raises
    ------
    ValueError
        If the group has no selected pixels.
    """
    h, w = sel.shape
    half = (nhood.shape[0] - 1) // 2
    r_lo, r_hi = max(0, rows.min() - half), min(h - 1, rows.max() + half)
    c_lo, c_hi = max(0, cols.min() - half), min(w - 1, cols.max() + half)
    seed = np.zeros((r_hi - r_lo + 1, c_hi - c_lo + 1), bool)
    seed[rows - r_lo, cols - c_lo] = True
    mask = ndimage.binary_dilation(seed, structure=nhood)
    mask &= sel[r_lo : r_hi + 1, c_lo : c_hi + 1]
    if not mask.any():
        raise ValueError("a group of sources has no selected pixels")
    in_rows = np.flatnonzero(mask.any(axis=1))
    in_cols = np.flatnonzero(mask.any(axis=0))
    crop = mask[in_rows[0] : in_rows[-1] + 1, in_cols[0] : in_cols[-1] + 1]
    return crop, r_lo + int(in_rows[0]), c_lo + int(in_cols[0])


def group_sources(
    rows: np.ndarray,
    cols: np.ndarray,
    sel: np.ndarray,
    zone_radius: int,
    sel_radius: int,
    sources_rc_sub: Optional[np.ndarray] = None,
) -> list[SubproblemGroup]:
    """Group sources into separable subproblems (as extractTrial.m).

    A disk of zone_radius is put on every source; sources whose disks
    are 4-connected form a group. A group's pixels are the selected pixels
    within sel_radius disks of its sources, cropped to their bounding
    box. Groups are in MATLAB's order (bwconncomp: by the first pixel of
    their zone, column by column), and so are each group's sources and
    pixels.

    Parameters
    ----------
    rows, cols : ndarray of int
        The sources' pixels in the consensus frame (zero-based).
    sel : ndarray of bool, shape (rows, cols)
        The path's selected pixels.
    zone_radius : int
        Radius of the grouping zones (:attr:`PlanParams.zone_radius`).
    sel_radius : int
        Radius of a source's selected pixels
        (:attr:`PlanParams.sel_radius`).
    sources_rc_sub : ndarray of float, shape (N, 2), optional
        Continuous zero-based consensus coordinates of the sources.

    Returns
    -------
    list of SubproblemGroup
        The groups, in MATLAB's order.

    Raises
    ------
    ValueError
        If ``sources_rc_sub`` does not have one row per source, or a group of sources has no
        selected pixels.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    sel = np.asarray(sel, dtype=bool)
    rc_sub = (
        None
        if sources_rc_sub is None
        else np.asarray(sources_rc_sub, dtype=np.float64).reshape(-1, 2)
    )
    if rc_sub is not None and rc_sub.shape[0] != rows.size:
        raise ValueError(f"sources_rc_sub has {rc_sub.shape[0]} sources, expected {rows.size}")
    if rows.size == 0:
        return []
    zones = np.zeros(sel.shape, bool)
    zones[rows, cols] = True
    zones = ndimage.binary_dilation(zones, structure=disk_strel(zone_radius))
    labels, n_groups = _matlab_order_labels(zones)
    source_label = labels[rows, cols]
    sel_index = np.full(sel.shape, -1, dtype=np.int64)
    sel_index.T[sel.T] = np.arange(sel.sum())  # column-major list index
    nhood = disk_strel(sel_radius)
    groups = []
    for g in range(1, n_groups + 1):
        src = np.flatnonzero(source_label == g)
        crop, row0, col0 = _group_pixels(rows[src], cols[src], sel, nhood)
        index = sel_index[row0 : row0 + crop.shape[0], col0 : col0 + crop.shape[1]]
        sub_rc = None if rc_sub is None else rc_sub[src] - np.array([row0, col0], dtype=np.float64)
        groups.append(
            SubproblemGroup(
                sources=src,
                pixels=index.T[crop.T],
                row0=row0,
                col0=col0,
                sel=crop,
                sources_rc=np.column_stack([rows[src] - row0, cols[src] - col0]),
                sources_rc_sub=sub_rc,
            )
        )
    return groups


@dataclass
class ExtractionPlan:
    """The plan of one imaging path: what every trial's extraction shares.

    Images are in MATLAB's orientation; trials, sources and pixels are
    zero-based. T trials, (H, W) consensus frame, C channels,
    N sources, P selected pixels.

    Attributes
    ----------
    params : PlanParams
        The parameters the plan was made with.
    keep_trials : ndarray of bool, shape (T,)
        Trials that were given (those that passed file verification).
    template : ndarray of shape (H + 2 * max_shift, W + 2 * max_shift)
        The consensus template of the summed-channel mean images.
    template_trials : ndarray of int
        Trials the template was made from.
    shifts : ndarray of shape (T, 2)
        Each trial's shift (rows, cols): consensus pixel (r, c) is
        at (r, c) + shift in the trial's registered image; NaN for
        trials that were not aligned (MATLAB's motOutput). For an
        affine or patchwise alignment, the displacement at the canvas
        centre (the offsets of the motion records); warp holds the
        maps.
    corr : ndarray of shape (T,)
        Correlation of each trial's mean image with the template.
    corr_thresh : float
        The correlation a valid trial exceeds.
    act_valid_pix : ndarray of shape (T,)
        Fraction of the frame each aligned activity image covers.
    valid_trials : ndarray of int
        Trials that are extracted and that the images below average.
    warp : TrialWarp
        Each trial's map from the consensus frame to its registered image.
    mean_ims : ndarray of shape (T, H, W, C)
        The trials' mean images on the common canvas, before alignment.
    act_ims : ndarray of shape (T, H, W)
        The trials' activity images, before alignment.
    mean_aligned : ndarray of shape (T, H, W, C)
        The mean images in the consensus frame (NaN for trials not aligned).
    act_aligned : ndarray of shape (T, H, W)
        The activity images in the consensus frame.
    mean_im : ndarray of shape (H, W, C)
        Mean of the valid trials' aligned mean images, NaN ignored.
    act_im : ndarray of shape (H, W)
        The combined activity image (the scaled mean of the valid trials'
        activity images, minus its 5 x 5 NaN-median). Gaussian seeding uses
        this image, including on WMF fallback. WMF filters the aligned trials.
    soma_mask : ndarray of bool, shape (H, W)
        Pixels in which no source was seeded.
    px_always_valid : ndarray of bool, shape (H, W)
        Pixels imaged in enough of the valid trials.
    seeds : ndarray of shape (n_seeds, 4)
        [value, row, col, sigma] of every seed. WMF stores the filtered
        peak value and NaN for the Gaussian width.
    source_rows, source_cols : ndarray of int, shape (N,)
        The sources' pixels.
    source_values : ndarray of shape (N,)
        The sources' seed values (sources.V). Gaussian seeding stores
        fitted amplitudes, including on fallback. WMF stores matched-filter
        scores of the peaks or deblending residual peaks.
    sel : ndarray of bool, shape (H, W)
        The selected pixels (the union over the sources).
    source_pixels : list of ndarray of int
        Each source's selected pixels, as sorted indices into the
        selected-pixel list.
    groups : list of SubproblemGroup
        The subproblems.
    trial_peaks : list of (ndarray or None)
        Each trial's own seeds, when given.
    trial_discard : list of (ndarray or None)
        Each trial's discarded frames, when given.
    frame_offset : ndarray of int, shape (T, 2), optional
        Where each trial's registered image starts on the raster, relative
        to the earliest kept trial (rows, columns; zero unless the ROIs
        changed between acquisitions). shifts and warp include it.
        None in plans made before it existed (all zero).
    sources_rc_sub : ndarray of float64, shape (N, 2), optional
        Continuous zero-based consensus seed coordinates of the sources.
    """

    params: PlanParams
    keep_trials: np.ndarray
    template: np.ndarray
    template_trials: np.ndarray
    shifts: np.ndarray
    corr: np.ndarray
    corr_thresh: float
    act_valid_pix: np.ndarray
    valid_trials: np.ndarray
    warp: TrialWarp
    mean_ims: np.ndarray
    act_ims: np.ndarray
    mean_aligned: np.ndarray
    act_aligned: np.ndarray
    mean_im: np.ndarray
    act_im: np.ndarray
    soma_mask: np.ndarray
    px_always_valid: np.ndarray
    seeds: np.ndarray
    source_rows: np.ndarray
    source_cols: np.ndarray
    source_values: np.ndarray
    sel: np.ndarray
    source_pixels: list
    groups: list
    trial_peaks: list = field(default_factory=list)
    trial_discard: list = field(default_factory=list)
    frame_offset: np.ndarray | None = None
    sources_rc_sub: Optional[np.ndarray] = None

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the consensus frame."""
        return self.sel.shape

    @property
    def n_trials(self) -> int:
        """Number of trials (kept or not)."""
        return self.shifts.shape[0]

    @property
    def n_sources(self) -> int:
        """Number of sources."""
        return self.source_rows.size

    @property
    def n_pixels(self) -> int:
        """Number of selected pixels."""
        return int(self.sel.sum())

    @property
    def aligned_trials(self) -> np.ndarray:
        """Trials that have a map to the consensus frame."""
        return np.flatnonzero(self.warp.aligned)

    def selected_pixels(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the rows and columns of the selected-pixel list.

        The order is that of MATLAB's find(selPix): column by column.

        Returns
        -------
        rows, cols : np.ndarray
            The row and the column of each selected pixel, in list order.
        """
        cols, rows = np.nonzero(self.sel.T)
        return rows, cols

    def source_mask(self, source: int) -> np.ndarray:
        """Return one source's selected pixels as a map.

        The map is a slice of MATLAB's selPix.

        Returns
        -------
        np.ndarray
            A boolean map of the consensus frame, True at the source's selected pixels.
        """
        rows, cols = self.selected_pixels()
        mask = np.zeros(self.shape, bool)
        index = self.source_pixels[source]
        mask[rows[index], cols[index]] = True
        return mask


def read_frame_origins(alignment_files: Sequence) -> np.ndarray:
    """Where each trial's registered image starts on the raster.

    Port of trialFrameOrigins.m (GIAnT-MATLAB wisc_dev). A
    registered image covers the bounding box of the imaged ROIs plus the
    motion margin, so its start is the same in every trial unless the ROIs
    changed between acquisitions: deleting the leftmost ROIs moves it
    right, and the same tissue then sits further left in the later trials'
    images.

    Parameters
    ----------
    alignment_files : sequence of (str, Path or None)
        Each trial's _ALIGNMENTDATA.h5 (None for a trial without one).

    Returns
    -------
    ndarray of shape (trials, 2)
        [row, col] of the raster (slap2/cropRow, slap2/cropCol);
        NaN where the file or the fields are missing.
    """
    out = np.full((len(alignment_files), 2), np.nan)
    for t, name in enumerate(alignment_files):
        if name is None:
            continue
        try:
            with h5py.File(name, "r") as f:
                out[t, 0] = float(np.ravel(f["slap2/cropRow"][()])[0])
                out[t, 1] = float(np.ravel(f["slap2/cropCol"][()])[0])
        except (OSError, KeyError, IndexError, ValueError):
            out[t] = np.nan
    return out


def frame_offsets(origins: npt.ArrayLike | None, n_trials: int) -> np.ndarray:
    """Return each trial's start relative to the earliest of the path.

    The offsets are whole pixels (trials, 2); zero for trials without a known origin (and
    for all trials when origins is None).

    Returns
    -------
    np.ndarray
        Each trial's offset [row, col], of shape (n_trials, 2) and dtype int64.
    """
    off = np.zeros((n_trials, 2), np.int64)
    if origins is None:
        return off
    o = np.asarray(origins, dtype=np.float64).reshape(n_trials, 2)
    if not np.isfinite(o).any():
        return off
    with np.errstate(invalid="ignore"):
        rel = o - np.nanmin(o, axis=0)
    rel[~np.isfinite(rel)] = 0
    return np.round(rel).astype(np.int64)


def _trial_size(trial: TrialImages) -> tuple[int, int]:
    """Return the rows and columns that a trial's images take on the canvas.

    Returns
    -------
    tuple[int, int]
        The larger of the mean image's and the activity image's rows, and of their columns.
    """
    return (
        max(trial.mean_im.shape[0], trial.act_im.shape[0]),
        max(trial.mean_im.shape[1], trial.act_im.shape[1]),
    )


def _place_trials(
    mean_sum: np.ndarray, trials: Sequence, keep: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    """Return the trials' images moved to where they start on the raster.

    They serve the template and the rigid alignment (Mplaced in SILo.m).

    When no trial is offset and all images have one size this is
    mean_sum itself. Otherwise the trials image different areas (the
    ROIs changed), and only the pixels that at least 90% of the kept
    trials imaged are left: areas imaged in some trials only (deleted
    ROIs) would otherwise set the template and the shifts.

    Returns
    -------
    np.ndarray
        The placed images, of the shape of mean_sum.
    """
    sizes = {_trial_size(t) for t, k in zip(trials, keep) if k}
    if not offset[keep].any() and len(sizes) <= 1:
        return mean_sum
    placed = np.full(mean_sum.shape, np.nan)
    for k, trial in enumerate(trials):
        if not keep[k]:
            continue
        h, w = _trial_size(trial)
        r0, c0 = offset[k]
        placed[k, r0 : r0 + h, c0 : c0 + w] = mean_sum[k, :h, :w]
    common = (~np.isnan(placed[keep])).mean(axis=0) >= COMMON_FRACTION
    placed[:, ~common] = np.nan
    return placed


def _canvas(
    trials: Sequence, keep: np.ndarray, offset: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the trials' mean and activity images on one canvas (top left).

    NaN elsewhere and for trials that are not kept. With offset the
    canvas also holds every trial moved by its offset.

    Returns
    -------
    mean_ims : np.ndarray
        The mean images, of shape (trials, rows, cols, channels).
    act_ims : np.ndarray
        The activity images, of shape (trials, rows, cols).

    Raises
    ------
    ValueError
        If the kept trials' mean images differ in channels.
    """
    kept = [t for t, k in zip(trials, keep) if k]
    off = (np.zeros((len(trials), 2), np.int64) if offset is None else np.asarray(offset))[
        np.asarray(keep, dtype=bool)
    ]
    h = max(_trial_size(t)[0] + o[0] for t, o in zip(kept, off))
    w = max(_trial_size(t)[1] + o[1] for t, o in zip(kept, off))
    n_channels = np.atleast_3d(kept[0].mean_im).shape[2]
    for t in kept:
        if np.atleast_3d(t.mean_im).shape[2] != n_channels:
            raise ValueError("the trials' mean images differ in channels")
    mean_ims = np.full((len(trials), h, w, n_channels), np.nan)
    act_ims = np.full((len(trials), h, w), np.nan)
    for k, trial in enumerate(trials):
        if not keep[k]:
            continue
        m = np.atleast_3d(trial.mean_im)
        mean_ims[k, : m.shape[0], : m.shape[1]] = m
        a = np.asarray(trial.act_im)
        act_ims[k, : a.shape[0], : a.shape[1]] = a
    return mean_ims, act_ims


def _valid_trials(
    corr: np.ndarray, act_aligned: np.ndarray, max_corr_thresh: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return SiLo's valid trials: outliers of alignment quality and coverage out.

    Returns
    -------
    valid : np.ndarray
        The valid trials.
    thresh : float
        The correlation threshold.
    covered : np.ndarray
        Each trial's covered fraction.
    """
    known = corr[~np.isnan(corr)]
    thresh = max_corr_thresh
    if known.size:
        spread = np.std(known, ddof=1) if known.size > 1 else 0.0
        thresh = min(max_corr_thresh, np.median(known) - 2 * spread)
    covered = np.mean(~np.isnan(act_aligned), axis=(1, 2))
    with np.errstate(invalid="ignore"):
        valid = (corr > thresh) & (covered > covered.mean() / 2)
    return np.flatnonzero(valid), float(thresh), covered


def combined_activity_image(
    act_aligned: np.ndarray, nan_thresh: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the combined activity image, from aligned activity images.

    It is the image the Gaussian seeding works in; WMF seeds from the aligned trials
    themselves.

    The mean over the trials (NaN where any is NaN), scaled so that its
    maximum is between 10 and 100, minus its 5 x 5 NaN-median.

    Parameters
    ----------
    act_aligned : ndarray of shape (trials, rows, cols)
        The valid trials' aligned activity images.
    nan_thresh : float
        Pixels missing in more than this fraction of trials are NaN.

    Returns
    -------
    act_im, med_im, nan_frac : ndarray of shape (rows, cols)
        The combined image, the local median that was subtracted, and the
        fraction of trials in which each pixel is NaN.
    """
    shape = act_aligned.shape[1:]
    if act_aligned.shape[0] == 0:
        nan = np.full(shape, np.nan)
        return nan, nan.copy(), nan.copy()
    act_im = act_aligned.mean(axis=0)
    top = np.nanmax(act_im) if not np.isnan(act_im).all() else np.nan
    if top > 0:
        act_im = act_im / 10.0 ** (math.floor(math.log10(top)) - 1)
    nan_frac = np.isnan(act_aligned).mean(axis=0)
    act_im[nan_frac > nan_thresh] = np.nan
    med_im = nanmedfilt2(act_im, 5)
    return act_im - med_im, med_im, nan_frac


#: Share of the kept trials that must have imaged a pixel for it to take
#: part in the template and the rigid alignment when the trials image
#: different areas (``SILo.m``)
COMMON_FRACTION = 0.9


def _check_seed_tests(params: object) -> None:
    """Validate the narrow seed test's setting of PlanParams or SiloParams (and make it a float).

    Raises
    ------
    ValueError
        If seed_max_narrow_share is not above 0 and at most 1.
    """
    share = params.seed_max_narrow_share
    if isinstance(share, bool) or not isinstance(share, Real) or not 0 < share <= 1:
        raise ValueError("seed_max_narrow_share must be above 0 and at most 1 (1: off)")
    object.__setattr__(params, "seed_max_narrow_share", float(share))


# fields added to PlanParams after plans were first written, or whose
# default changed, with the value that describes plans written before them
# (MATLAB's seed fit, no merging, its patch size, its 3 x 3 support, the
# image's own threshold)
_PLAN_FIELDS_ADDED = {
    "seed_trial_exponent": TRIAL_EXPONENT,
    "seed_map_merge_px": MERGE_PX,
    "seed_prominence_share": PROMINENCE_SHARE,
    # plans made before the second round (2026-12) had the shoulder test instead: none of
    # residual re-seeding
    "seed_second_round_gain": math.inf,
    "seed_max_narrow_share": 1.0,
    # plans made before the weak sources (2026-12-31) have none
    "seed_weak_rate": math.inf,
    "seed_fit": "matlab",
    "seed_merge_px": 0.0,
    "align_patch_px": 1500.0,
    "valid_kernel": 3,
    "seed_amplitude_rule": "matlab",
    "warp_interp": "linear",
}

# the seeding's fields that the precision map uses, and those that the local background uses: a
# plan is written without the fields that its seeding did not use
_PRECISION_MAP_FIELDS = (
    "seed_threshold",
    "seed_trial_exponent",
    "seed_map_merge_px",
    "seed_prominence_share",
    "seed_second_round_gain",
    "seed_max_narrow_share",
)
_LOCAL_BACKGROUND_FIELDS = ("seed_min_rate", "seed_weak_rate", "seed_max_narrow_share")
_EVENT_FIELDS = {
    "precision_map": _PRECISION_MAP_FIELDS,
    "local_background": _LOCAL_BACKGROUND_FIELDS,
}
"""Per seeding method, the fields of PlanParams that only the seeding from events uses."""

# fields that plans were once written with and PlanParams no longer has: the null seed
# thresholds (removed 2026-12-11) and the shoulder test's gain (removed 2026-12-23, replaced by
# the second round); a plan seeded with them keeps its seeds
_PLAN_FIELDS_REMOVED = ("seed_acceptance", "seed_false_per_field", "seed_shoulder_gain")


def _used_params(params: PlanParams) -> dict:
    """Return a plan's parameters without those that its seeding did not use.

    Returns
    -------
    dict
        The parameters by field name.
    """
    out = asdict(params)
    used = _EVENT_FIELDS.get(params.peak_method, ())
    for name in {n for names in _EVENT_FIELDS.values() for n in names}.difference(used):
        del out[name]
    if params.peak_method != "wmf":
        del out["wmf_peak_th"]
        del out["wmf_dip"]
        del out["wmf_deblend_th"]
    return out


def _saved_params(text: str) -> dict:
    """Return a plan file's saved PlanParams.

    Fields it predates get the values it was made with, not today's defaults; fields that
    were removed since it was written are left out.

    Returns
    -------
    dict
        The saved parameters by field name.
    """
    saved = json.loads(text)
    for name in _PLAN_FIELDS_REMOVED:
        saved.pop(name, None)
    precision_map = saved.get("peak_method") == "precision_map"
    for name, before in _PLAN_FIELDS_ADDED.items():
        if not precision_map and name in _PRECISION_MAP_FIELDS:
            # written without the precision map's settings, which it did not use: today's
            # defaults, as when the plan was made
            continue
        if name == "seed_weak_rate" and saved.get("peak_method") != "local_background":
            continue  # the same: another seeding does not use it
        saved.setdefault(name, before)
    return saved


def removed_seed_acceptance(path: str | Path, group: str = "/") -> str | None:
    """Return the removed null seed acceptance a plan file was seeded with, if any.

    Plans written before the null seed thresholds were removed (2026-12-11) could seed with
    ``seed_acceptance`` 'null' or 'null_sd', whose sources the evidence test judged all;
    :func:`read_plan` leaves the field out.

    Parameters
    ----------
    path : str or Path
        The plan file.
    group : str
        The plan's group in the file.

    Returns
    -------
    str or None
        The saved ``seed_acceptance`` when it is not 'image'; None otherwise.
    """
    with h5py.File(path, "r") as f:
        g = f[group] if group not in ("", "/") else f
        saved = json.loads(g.attrs["params"])
    value = saved.get("seed_acceptance", "image")
    return None if value == "image" else str(value)


def _soma_canvas(
    soma_mask: np.ndarray | None,
    shape: tuple[int, int],
    warp: TrialWarp | None = None,
    trial: int | None = None,
) -> np.ndarray:
    """Return the soma mask on the consensus canvas (top left).

    With trial, the mask is in that trial's registered image and is
    moved into the consensus frame through the trial's map.

    Returns
    -------
    np.ndarray
        The soma mask as a boolean map of the consensus frame; all False without a mask.

    Raises
    ------
    ValueError
        If the mask is not two-dimensional or is larger than the consensus frame.
    """
    out = np.zeros(shape, bool)
    if soma_mask is None:
        return out
    mask = np.asarray(soma_mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] > shape[0] or mask.shape[1] > shape[1]:
        raise ValueError(f"soma_mask is {mask.shape}, the consensus frame {shape}")
    out[: mask.shape[0], : mask.shape[1]] = mask
    if trial is None:
        return out
    if not warp.aligned[trial]:
        warnings.warn(
            f"the soma mask's trial ({trial}) was not aligned across "
            "trials; using the mask without across-trial alignment"
        )
    return mask_to_consensus(out, warp, trial, shape)


def _canvas_halves(trials: Sequence, keep: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Return the kept trials' half images summed over channels, on the canvas.

    The shape is that of MATLAB's Mhalves: (trials, 2, rows, cols); NaN for trials
    without them.

    Returns
    -------
    np.ndarray
        The summed half images, of shape (trials, 2, rows, cols).
    """
    out = np.full((len(trials), 2) + tuple(shape), np.nan)
    for k, trial in enumerate(trials):
        if not keep[k] or trial is None or trial.half_ims is None:
            continue
        h = np.asarray(trial.half_ims, dtype=np.float64)
        if h.ndim == 3:  # one channel without its axis
            h = h[..., None]
        s = h.sum(axis=3)  # NaN where a channel is, as the mean images
        out[k, :, : s.shape[1], : s.shape[2]] = s
    return out


def refine_alignment(
    warp: TrialWarp,
    mean_sum: np.ndarray,
    valid: np.ndarray,
    params: PlanParams,
    halves: np.ndarray | None = None,
    workers: int = 1,
) -> tuple[TrialWarp, np.ndarray, AlignmentInfo]:
    """Refine the rigid alignment of the valid trials.

    This is SILo.m after the
    rigid fit: affine maps or patchwise fields, groupwise. Trials that are
    aligned but not valid keep their shift (as a field: the shift at every
    centre).

    Parameters
    ----------
    warp : TrialWarp
        The rigid alignment.
    mean_sum : ndarray of shape (trials, rows, cols)
        The trials' mean images summed over channels, on the canvas.
    valid : ndarray of int
        The valid trials.
    params : PlanParams
        inter_trial_alignment ('affine' or 'patchwise') and
        align_patch_px.
    halves : ndarray of shape (trials, 2, rows, cols), optional
        The trials' half images summed over channels (patchwise only).
    workers : int
        Worker processes for the patchwise trials' refits (1: none; the
        result does not depend on it; see :func:`align_trials_patchwise`).

    Returns
    -------
    warp : TrialWarp
        The refined alignment.
    shifts : ndarray of shape (trials, 2)
        Each aligned trial's displacement at the canvas centre (MATLAB's
        updated motOutput: the rigid-equivalent offsets of the motion
        records).
    info : AlignmentInfo
        The refinement's diagnostics.
    """
    check_workers(workers)
    n_trials = warp.n_trials
    start = np.full(warp.affine.shape, np.nan)
    start[valid] = warp.affine[valid]
    affine = warp.affine.copy()
    if params.inter_trial_alignment == "patchwise":
        fit, info = align_trials_patchwise(
            mean_sum, start, halves, params.align_patch_px, workers=workers
        )
        nodes = fit.nodes
        disp = np.full((n_trials, nodes.shape[0], 2), np.nan)
        for t in np.flatnonzero(warp.aligned):
            a = warp.affine[t]
            disp[t] = (a[:, :2] @ nodes.T + a[:, 2:3] - nodes.T).T
        disp[valid] = fit.disp[valid]
        affine[valid] = fit.affine[valid]
        out = TrialWarp(affine, nodes, fit.sigma, disp, fit.patch)
    else:
        refined, info = align_trials_affine(mean_sum, start)
        affine[valid] = refined[valid]
        out = TrialWarp(affine)
    h, w = mean_sum.shape[1:]
    x0 = np.array([(h - 1) / 2, (w - 1) / 2])  # MATLAB's (H+1)/2, one-based
    shifts = np.full((n_trials, 2), np.nan)
    for t in np.flatnonzero(out.aligned):
        r_c, c_c = out.coords(t, x0[:1], x0[1:])
        shifts[t] = [r_c[0] - x0[0], c_c[0] - x0[1]]
    return out, shifts, info


def _nanmean0(stack: np.ndarray) -> np.ndarray:
    """Mean over axis 0 with NaN ignored (NaN where nothing is left).

    Returns
    -------
    np.ndarray
        The mean over the first axis of stack.
    """
    ok = ~np.isnan(stack)
    count = ok.sum(axis=0)
    total = np.where(ok, stack, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def _wmf_plan_seeds(
    act_valid: np.ndarray, p: PlanParams, soma: np.ndarray, seed_info: dict | None
) -> np.ndarray | None:
    """Seed the imaged trials with WMF or return None for the fallback.

    Returns
    -------
    np.ndarray or None
        The seeds, of shape (n, 4): [value, row, col, NaN]; None when fewer than four
        trials are imaged (the fallback).
    """
    imaged = np.isfinite(act_valid).any(axis=(1, 2))
    fallback = np.count_nonzero(imaged) < 4
    if seed_info is not None:
        seed_info["wmf_fallback"] = fallback
    if fallback:
        return None
    rc, info = find_sources_wmf(
        act_valid,
        p.wmf_peak_th,
        p.wmf_dip,
        p.wmf_deblend_th,
        p.nan_thresh,
        exclude_mask=soma,
    )
    # SILo checks the rounded fitted positions against somaMask once more.
    rows, cols = (matlab_round(rc + 1).astype(np.intp) - 1).T
    keep = ~soma[rows, cols]
    rc = rc[keep]
    for name in ("value", "n_trials", "added"):
        info[name] = info[name][keep]
    if seed_info is not None:
        seed_info.update(info)
    return np.column_stack((info["value"], rc, np.full(len(rc), np.nan)))


def _censor_aligned(
    censor: dict,
    act_ims: np.ndarray,
    act_aligned: np.ndarray,
    warp: TrialWarp,
    shifts: np.ndarray,
    refined: bool,
    p: PlanParams,
    details: dict | None,
    valid: np.ndarray,
) -> dict:
    """Decide the recording-scope censor on a path and replace the censored trials' images.

    The aligned activity images of the trials it changes are replaced in place. Only the
    trials the plan combines (``valid``) take part: a trial it leaves out for its poor
    alignment would put its events in the wrong places as evidence for the others' (the
    thresholds, pooled from each trial's own frame, keep every trial).

    Returns
    -------
    dict
        The censor's decisions on the path (one row per recorded maximum,
        :func:`~giant_python.extraction.raster.censor_recording.decide_path`'s table).
    """
    from .censor_recording import censored_images, decide_path

    use = {int(t) for t in np.asarray(valid).ravel()}
    records = [r if t in use else None for t, r in enumerate(censor["records"])]
    decision = decide_path(records, warp, shifts, censor["pooled"], censor["params"])
    act_c = censored_images(act_ims, records, decision["codes"])
    shape = act_ims.shape[1:]
    for t in np.flatnonzero(warp.aligned):
        code = decision["codes"][t] if t < len(decision["codes"]) else None
        if code is None or not (code > 0).any():
            continue
        grid = warp.grid_coords(t, shape) if refined else None
        act_aligned[t] = warp_trial_image(act_c[t], warp, t, method=p.warp_interp, coords=grid)
    if details is not None:
        details["censor"] = decision["table"]
    return decision["table"]


def _unique_seeds(seeds: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Deduplicate seeds at rounded pixels, as ``sources_from_seeds``.

    Returns
    -------
    np.ndarray
        The first seed of each rounded pixel, in the order of ``seeds``.
    """
    r = np.clip(matlab_round(seeds[:, 1] + 1).astype(np.int64) - 1, 0, shape[0] - 1)
    c = np.clip(matlab_round(seeds[:, 2] + 1).astype(np.int64) - 1, 0, shape[1] - 1)
    _, first = np.unique(r + c * shape[0], return_index=True)
    first.sort()
    return seeds[first]


def plan_path(  # noqa: C901
    trials: Sequence[TrialImages | None],
    soma_mask: np.ndarray | None = None,
    params: PlanParams | None = None,
    keep_trials: np.ndarray | None = None,
    details: dict | None = None,
    seeds: np.ndarray | None = None,
    soma_mask_trial: int | None = None,
    frame_origins: np.ndarray | None = None,
    workers: int = 1,
    censor: dict | None = None,
) -> ExtractionPlan:
    """Plan the extraction of one imaging path (the path stage of SiLo).

    frame_origins (:func:`read_frame_origins`) places the trials where
    their registered images start on the raster: for the template and the
    rigid alignment each trial is moved by its start relative to the
    earliest of the path, and that offset becomes part of the trial's map
    from the consensus frame (shifts, warp), so that ROI masks,
    per-trial peaks and extraction follow it. Without it, or when every
    trial starts at the same place, trials share their top left corner.

    Parameters
    ----------
    trials : sequence of (TrialImages or None)
        Every trial of the path in order; None for a trial without a
        localization (one that failed file verification).
    soma_mask : ndarray of bool, optional
        Pixels in which no source is seeded (the user's soma ROIs): in the
        consensus frame, or with soma_mask_trial in that trial's
        registered image.
    params : PlanParams, optional
        Parameters (defaults: GIAnT-MATLAB's SLAP2 SiLo).
    keep_trials : ndarray of bool, optional
        Trials to use among those given (default: all).
    details : dict, optional
        If given, it receives the intermediates that the plan does not
        keep: med_im, nan_frac, the sources before pruning
        (rows, cols, values, pixels, keep_sources), the
        seeding diagnostics (seed_info; WMF records wmf_fallback and
        the images and per-seed diagnostics of :func:`find_sources_wmf`
        when used), and, for a
        refined alignment,
        alignment_info
        (:class:`~giant_python.extraction.raster.alignment.AlignmentInfo`).
    seeds : ndarray of shape (n, 4), optional
        [amplitude, row, col, sigma] (zero-based) of seeds to use
        instead of seeding the combined activity image.
    soma_mask_trial : int, optional
        Zero-based trial on whose registered image soma_mask was drawn;
        the mask is moved into the consensus frame through that trial's
        map (MATLAB's roisToConsensusFrame). A trial that was not aligned
        leaves the mask where it is, with a warning.
    workers : int
        Worker processes for the patchwise alignment's per-trial refits
        (:func:`refine_alignment`); 1: none; the plan does not depend on
        it.
    censor : dict, optional
        The localization's censor decided on the recording
        (:mod:`~giant_python.extraction.raster.censor_recording`):
        ``records`` (the path's records by trial), ``pooled`` (the
        recording's thresholds) and ``params`` (the localization's
        parameters). After the alignment, the maxima it censors are left out
        of the trials' activity images before they are combined; the
        alignment and the choice of valid trials do not change.
        ``details["censor"]`` receives the decisions' table.

    Returns
    -------
    ExtractionPlan

    Raises
    ------
    ValueError
        If no trial is kept.
    """
    p = params or PlanParams()
    workers = check_workers(workers)
    keep = np.array([t is not None for t in trials], dtype=bool)
    if keep_trials is not None:
        keep &= np.asarray(keep_trials, dtype=bool).ravel()
    if not keep.any():
        raise ValueError("no trials to plan")
    offset = frame_offsets(frame_origins, len(trials))
    offset[~keep] = 0
    offset[keep] -= offset[keep].min(axis=0)  # relative to the kept trials
    mean_ims, act_ims = _canvas(trials, keep, offset)
    shape = act_ims.shape[1:]

    mean_sum = mean_ims.sum(axis=3)
    ali = align_trials(
        _place_trials(mean_sum, trials, keep, offset),
        act_ims,
        keep,
        p.max_shift,
        p.align_clip,
        p.template_trials,
    )
    # aligned(x) = placed(x + shift) = own(x + shift - offset)
    shifts = ali.shifts - offset
    warp = TrialWarp.from_shifts(shifts)
    aligned = np.flatnonzero(warp.aligned)
    act_aligned = np.full(act_ims.shape, np.nan)
    mean_aligned = np.full(mean_ims.shape, np.nan)
    for t in aligned:
        act_aligned[t] = warp_trial_image(act_ims[t], warp, t, method=p.warp_interp)
    valid, corr_thresh, covered = _valid_trials(ali.corr, act_aligned, p.max_corr_thresh)
    # the valid trials stay those of the rigid alignment, as in MATLAB
    refined = False
    if p.inter_trial_alignment != "rigid" and valid.size > 1:
        halves = (
            _canvas_halves(trials, keep, shape) if p.inter_trial_alignment == "patchwise" else None
        )
        warp, shifts, refine_info = refine_alignment(warp, mean_sum, valid, p, halves, workers)
        if details is not None:
            details["alignment_info"] = refine_info
        refined = True
    for t in aligned:
        # a refined map's positions of the canvas, shared by the trial's two
        # images and released before the next trial (rigid: per image)
        grid = warp.grid_coords(t, shape) if refined else None
        if refined:
            act_aligned[t] = warp_trial_image(
                act_ims[t], warp, t, method=p.warp_interp, coords=grid
            )
        mean_aligned[t] = warp_trial_image(mean_ims[t], warp, t, method=p.warp_interp, coords=grid)
        del grid

    if p.peak_method in EVENT_METHODS and seeds is None and censor is None:
        raise ValueError(
            f"peak_method={p.peak_method!r} seeds from the recorded events of the recording-scope "
            "censor: set localization_censor (not 'none' or 'record') and "
            "localization_censor_scope='recording'"
        )
    table = None
    if censor is not None:
        table = _censor_aligned(
            censor,
            act_ims,
            act_aligned,
            warp,
            shifts,
            refined,
            p,
            details,
            valid,
        )
    act_valid = act_aligned[valid]
    act_im, med_im, nan_frac = combined_activity_image(act_valid, p.nan_thresh)
    soma = _soma_canvas(soma_mask, shape, warp, soma_mask_trial)
    seed_info = {} if details is not None else None
    if seeds is None and p.peak_method == "precision_map":
        from .censor import censor_cut

        seeds = precision_map_seeds(
            table,
            censor_cut(censor["params"]),
            act_aligned,
            valid,
            [None if t is None else t.discard for t in trials],
            censor["params"].align_hz,
            act_im,
            soma,
            p.seed_threshold,
            seed_info,
            trial_exponent=p.seed_trial_exponent,
            merge_px=p.seed_map_merge_px,
            prominence_share=p.seed_prominence_share,
            second_round_gain=p.seed_second_round_gain,
            max_narrow_share=p.seed_max_narrow_share,
        )
    if seeds is None and p.peak_method == "local_background":
        from .censor import censor_cut

        seeds = background_seeds(
            table,
            censor_cut(censor["params"]),
            act_aligned,
            valid,
            [None if t is None else t.discard for t in trials],
            censor["params"].align_hz,
            act_im,
            soma,
            p.seed_min_rate,
            seed_info,
            max_narrow_share=p.seed_max_narrow_share,
            scale=censor["params"].censor_strength,
            weak_rate=p.seed_weak_rate,
        )
    if seeds is None and p.peak_method == "wmf":
        seeds = _wmf_plan_seeds(act_valid, p, soma, seed_info)
    if seeds is None and valid.size == 0:
        # no valid trial: the combined image is empty, so are the seeds
        # (the image threshold's result)
        seeds = np.zeros((0, 4))
    del act_valid
    if seeds is None:
        seeds = seed_sources(
            act_im,
            p.peak_th,
            soma,
            p.min_peak_distance,
            "getactimpeaks",
            p.seed_fit,
            p.seed_merge_px,
            info=seed_info,
            amplitude_rule=p.seed_amplitude_rule,
        )
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 4)
    theta = _unique_seeds(seeds, shape)
    rows, cols, values = sources_from_seeds(seeds, shape)
    with np.errstate(invalid="ignore"):
        px_always_valid = (
            np.isnan(mean_aligned[valid, :, :, 0]).mean(axis=0) < p.nan_thresh
            if valid.size
            else np.zeros(shape, bool)
        )
    selection = select_source_pixels(rows, cols, px_always_valid, p.sel_radius, p.min_source_pixels)
    if details is not None:
        details.update(
            med_im=med_im,
            nan_frac=nan_frac,
            seed_info=seed_info,
            rows=rows,
            cols=cols,
            values=values,
            pixels=selection.pixels,
            keep_sources=selection.keep,
        )
    kept = np.flatnonzero(selection.keep)
    theta = theta[kept]
    rc_sub = np.column_stack([theta[:, 1], theta[:, 2]]).astype(np.float64)
    rows, cols, values = rows[kept], cols[kept], values[kept]
    lists = [selection.pixels[k] for k in kept]
    union = np.unique(np.concatenate(lists)) if lists else np.zeros(0, np.int64)
    sel = np.zeros(shape, bool)
    sel[union % shape[0], union // shape[0]] = True
    return ExtractionPlan(
        params=p,
        keep_trials=keep,
        template=ali.template,
        template_trials=ali.samples,
        shifts=shifts,
        corr=ali.corr,
        corr_thresh=corr_thresh,
        act_valid_pix=covered,
        valid_trials=valid,
        warp=warp,
        mean_ims=mean_ims,
        act_ims=act_ims,
        mean_aligned=mean_aligned,
        act_aligned=act_aligned,
        mean_im=_nanmean0(mean_aligned[valid]),
        act_im=act_im,
        soma_mask=soma,
        px_always_valid=px_always_valid,
        seeds=seeds,
        source_rows=rows,
        source_cols=cols,
        source_values=values,
        sel=sel,
        source_pixels=[np.searchsorted(union, x) for x in lists],
        groups=group_sources(rows, cols, sel, p.zone_radius, p.sel_radius, sources_rc_sub=rc_sub),
        trial_peaks=[None if t is None or t.peaks is None else np.asarray(t.peaks) for t in trials],
        trial_discard=[
            None if t is None or t.discard is None else np.asarray(t.discard) for t in trials
        ],
        frame_offset=offset,
        sources_rc_sub=rc_sub,
    )


def _ragged(lists: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return index lists as one array and the offsets of each list in it.

    Returns
    -------
    flat : np.ndarray
        The lists concatenated, as int32.
    ptr : np.ndarray
        The offset of each list in flat, with the total length last.
    """
    ptr = np.zeros(len(lists) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(x) for x in lists])
    flat = np.concatenate(lists).astype(np.int32) if len(lists) else np.zeros(0, np.int32)
    return flat, ptr


def _unragged(flat: np.ndarray, ptr: np.ndarray) -> list:
    """Return the lists of :func:`_ragged`.

    Returns
    -------
    list
        The index lists that flat and ptr hold.
    """
    flat = np.asarray(flat, dtype=np.int64)
    return [flat[a:b] for a, b in itertools.pairwise(ptr)]


def _write_images(g: h5py.Group, name: str, data: np.ndarray) -> None:
    """Write an image array compressed (most of a multi-ROI frame is NaN)."""
    data = np.asarray(data)
    if data.dtype == bool:
        data = data.astype(np.uint8)
    kwargs = {}
    if data.size:
        kwargs = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    g.create_dataset(name, data=data, **kwargs)


def _write_sources(g: h5py.Group, plan: ExtractionPlan) -> None:
    """Write the ``sources`` group of a plan file."""
    s = g.create_group("sources")
    s["seeds"] = plan.seeds
    s["rows"] = plan.source_rows.astype(np.int32)
    s["cols"] = plan.source_cols.astype(np.int32)
    s["values"] = plan.source_values
    if plan.sources_rc_sub is not None:
        s["rc_sub"] = np.asarray(plan.sources_rc_sub, dtype=np.float64)
    _write_images(s, "sel", plan.sel)
    s["pixel_index"], s["pixel_ptr"] = _ragged(plan.source_pixels)


def write_plan(path: str | Path, plan: ExtractionPlan, group: str = "/") -> None:
    """Write a plan to an HDF5 file (extraction_plan.h5).

    Arrays are stored as numpy holds them (MATLAB's row and column
    orientation, zero-based indices). Layout, under group:

    * attributes format, version, params (JSON), corr_thresh;
    * alignment/: keep_trials, template, template_trials,
      shifts, frame_offset, corr, act_valid_pix,
      valid_trials and
      warp/ (affine, nodes, disp, attribute sigma, and
      for a patchwise field patch);
    * images/: mean_ims, act_ims, mean_aligned,
      act_aligned, mean_im, act_im, soma_mask,
      px_always_valid;
    * sources/: seeds, rows, cols, values, sel and
      each source's pixels as pixel_index with offsets pixel_ptr;
    * groups/: origin (row0, col0) and shape of each crop, and
      the groups' sources and pixels as source_index / source_ptr
      and pixel_index / pixel_ptr;
    * trials/<t>/: peaks and discard of the trials that have
      them.

    Parameters
    ----------
    path : str or Path
        The file; an existing file is replaced unless group names a
        group inside it.
    plan : ExtractionPlan
        The plan.
    group : str
        Group to write into (for several imaging paths in one file).
    """
    mode = "w" if group in ("", "/") else "a"
    with h5py.File(path, mode) as f:
        if mode == "a" and group in f:
            del f[group]
        g = f if mode == "w" else f.create_group(group)
        g.attrs["format"] = PLAN_FORMAT
        g.attrs["version"] = PLAN_VERSION
        g.attrs["params"] = json.dumps(_used_params(plan.params))
        g.attrs["corr_thresh"] = plan.corr_thresh
        a = g.create_group("alignment")
        a["keep_trials"] = plan.keep_trials.astype(np.uint8)
        _write_images(a, "template", plan.template)
        a["template_trials"] = plan.template_trials.astype(np.int32)
        a["shifts"] = plan.shifts
        if plan.frame_offset is not None:
            a["frame_offset"] = np.asarray(plan.frame_offset, np.int32)
        a["corr"] = plan.corr
        a["act_valid_pix"] = plan.act_valid_pix
        a["valid_trials"] = plan.valid_trials.astype(np.int32)
        w = a.create_group("warp")
        w["affine"] = plan.warp.affine
        w["nodes"] = plan.warp.nodes
        w["disp"] = plan.warp.disp
        w.attrs["sigma"] = plan.warp.sigma
        if plan.warp.patch is not None:
            _write_images(w, "patch", plan.warp.patch)
        im = g.create_group("images")
        for name in (
            "mean_ims",
            "act_ims",
            "mean_aligned",
            "act_aligned",
            "mean_im",
            "act_im",
            "soma_mask",
            "px_always_valid",
        ):
            _write_images(im, name, getattr(plan, name))
        _write_sources(g, plan)
        gr = g.create_group("groups")
        gr["origin"] = np.array([[x.row0, x.col0] for x in plan.groups], dtype=np.int32).reshape(
            -1, 2
        )
        gr["shape"] = np.array([x.sel.shape for x in plan.groups], dtype=np.int32).reshape(-1, 2)
        gr["source_index"], gr["source_ptr"] = _ragged([x.sources for x in plan.groups])
        gr["pixel_index"], gr["pixel_ptr"] = _ragged([x.pixels for x in plan.groups])
        tr = g.create_group("trials")
        for t in range(plan.n_trials):
            for name, values in (
                ("peaks", plan.trial_peaks),
                ("discard", plan.trial_discard),
            ):
                if t < len(values) and values[t] is not None:
                    data = np.asarray(values[t])
                    if data.dtype == bool:
                        data = data.astype(np.uint8)
                    tr.create_dataset(f"{t}/{name}", data=data)


def _read_groups(
    gr: h5py.Group,
    rows: np.ndarray,
    cols: np.ndarray,
    src_rows: np.ndarray,
    src_cols: np.ndarray,
    rc_sub: Optional[np.ndarray] = None,
) -> list:
    """Return the subproblem groups of a plan file.

    Returns
    -------
    list
        The :class:`SubproblemGroup` of each group in the file.
    """
    sources = _unragged(gr["source_index"][()], gr["source_ptr"][()])
    pixels = _unragged(gr["pixel_index"][()], gr["pixel_ptr"][()])
    groups = []
    for src, pix, origin, shape in zip(sources, pixels, gr["origin"][()], gr["shape"][()]):
        row0, col0 = int(origin[0]), int(origin[1])
        crop = np.zeros(tuple(int(x) for x in shape), bool)
        crop[rows[pix] - row0, cols[pix] - col0] = True
        sub_rc = None if rc_sub is None else rc_sub[src] - np.array([row0, col0], dtype=np.float64)
        groups.append(
            SubproblemGroup(
                sources=src,
                pixels=pix,
                row0=row0,
                col0=col0,
                sel=crop,
                sources_rc=np.column_stack([src_rows[src] - row0, src_cols[src] - col0]),
                sources_rc_sub=sub_rc,
            )
        )
    return groups


def _recover_rc_sub(
    seeds: np.ndarray,
    shape: tuple[int, int],
    src_rows: np.ndarray,
    src_cols: np.ndarray,
) -> Optional[np.ndarray]:
    """Recover continuous ``rc_sub`` from stored ``seeds`` for legacy plans.

    Returns
    -------
    np.ndarray or None
        The ``(sources, 2)`` continuous positions, or None when they cannot be recovered.
    """
    seeds = np.asarray(seeds, dtype=np.float64)
    if seeds.ndim != 2 or seeds.shape[1] != 4:
        return None
    if src_rows.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    theta = _unique_seeds(seeds, shape)
    rows, cols, _ = sources_from_seeds(seeds, shape)
    if rows.size == 0:
        return None
    stride = shape[1] + 1
    keys_all = rows * stride + cols
    keys_kept = src_rows * stride + src_cols
    order = np.argsort(keys_all)
    idx = np.searchsorted(keys_all[order], keys_kept)
    if idx.max() >= order.size or not np.array_equal(keys_all[order[idx]], keys_kept):
        return None
    picked = theta[order[idx]]
    return np.column_stack([picked[:, 1], picked[:, 2]]).astype(np.float64)


def _opt_array(grp: h5py.Group, name: str, dtype: npt.DTypeLike) -> Optional[np.ndarray]:
    """Read optional dataset ``name`` from ``grp`` cast to ``dtype``.

    Returns
    -------
    np.ndarray or None
        The dataset as ``dtype``, or None when ``grp`` has none.
    """
    return np.asarray(grp[name][()], dtype=dtype) if name in grp else None


class TrialStack:
    """A per-trial image stack of a plan file, read one trial at a time.

    stack[t] is trial t's image as the whole array's [t] would
    be (same values and type), read from the file when asked for; shape
    is the whole stack's. For readers that need single trials of a plan
    (the prepare stage), so that a session's stack (trials x rows x cols x
    channels of float64: gigabytes) is not held in memory.
    """

    def __init__(self, path: str | Path, name: str) -> None:
        """Open the stack name (a dataset's full name) of the file."""
        self.path, self.name = Path(path), name
        with h5py.File(self.path, "r") as f:
            self.shape = tuple(f[name].shape)

    def __len__(self) -> int:
        """Return the number of trials.

        Returns
        -------
        int
            The number of trials (the first dimension of shape).
        """
        return self.shape[0]

    def __getitem__(self, t: int) -> np.ndarray:
        """Return trial t's image (an integer index).

        Returns
        -------
        np.ndarray
            Trial t's image, read from the file.
        """
        with h5py.File(self.path, "r") as f:
            return f[self.name][int(t)]


def read_plan(path: str | Path, group: str = "/", trial_images: bool = True) -> ExtractionPlan:
    """Read a plan written by :func:`write_plan`.

    Parameters
    ----------
    path : str or Path
        The file.
    group : str
        Group the plan was written into.
    trial_images : bool
        False: leave the per-trial image stacks in the file. The plan's
        mean_aligned is then a :class:`TrialStack` ([t] reads one
        trial) and mean_ims, act_ims and act_aligned are None.
        For the prepare stage, which needs one trial's aligned mean image
        at a time: a long session's stacks are gigabytes per path.

    Returns
    -------
    ExtractionPlan

    Raises
    ------
    ValueError
        If the group does not hold a plan of a known version.
    """
    with h5py.File(path, "r") as f:
        g = f[group] if group not in ("", "/") else f
        if g.attrs.get("format") != PLAN_FORMAT:
            raise ValueError(f"{path} does not hold an extraction plan")
        if int(g.attrs["version"]) > PLAN_VERSION:
            raise ValueError(
                f"{path} is plan version {int(g.attrs['version'])}; this "
                f"code reads up to {PLAN_VERSION}"
            )
        a, im, s = g["alignment"], g["images"], g["sources"]
        w = a["warp"]
        warp = TrialWarp(
            w["affine"][()],
            w["nodes"][()],
            float(w.attrs["sigma"]),
            w["disp"][()],
            w["patch"][()] if "patch" in w else None,
        )
        sel = s["sel"][()].astype(bool)
        sel_cols, sel_rows = np.nonzero(sel.T)
        src_rows = s["rows"][()].astype(np.int64)
        src_cols = s["cols"][()].astype(np.int64)
        seeds_arr = s["seeds"][()]
        rc_sub = _opt_array(s, "rc_sub", np.float64)
        if rc_sub is None:
            rc_sub = _recover_rc_sub(seeds_arr, sel.shape, src_rows, src_cols)
        n_trials = a["shifts"].shape[0]
        tr = g["trials"]

        def trial_data(name: str, as_bool: bool = False) -> list:
            """Read one optional array per trial.

            Returns
            -------
            list
                The array of each trial; None for a trial without one.
            """
            out = []
            for t in range(n_trials):
                key = f"{t}/{name}"
                data = tr[key][()] if key in tr else None
                if data is not None and as_bool:
                    data = data.astype(bool)
                out.append(data)
            return out

        return ExtractionPlan(
            params=PlanParams(**_saved_params(g.attrs["params"])),
            keep_trials=a["keep_trials"][()].astype(bool),
            template=a["template"][()],
            template_trials=a["template_trials"][()].astype(np.int64),
            shifts=a["shifts"][()],
            corr=a["corr"][()],
            corr_thresh=float(g.attrs["corr_thresh"]),
            act_valid_pix=a["act_valid_pix"][()],
            valid_trials=a["valid_trials"][()].astype(np.int64),
            warp=warp,
            mean_ims=im["mean_ims"][()] if trial_images else None,
            act_ims=im["act_ims"][()] if trial_images else None,
            mean_aligned=(
                im["mean_aligned"][()]
                if trial_images
                else TrialStack(path, im["mean_aligned"].name)
            ),
            act_aligned=im["act_aligned"][()] if trial_images else None,
            mean_im=im["mean_im"][()],
            act_im=im["act_im"][()],
            soma_mask=im["soma_mask"][()].astype(bool),
            px_always_valid=im["px_always_valid"][()].astype(bool),
            seeds=seeds_arr,
            source_rows=src_rows,
            source_cols=src_cols,
            source_values=s["values"][()],
            sel=sel,
            source_pixels=_unragged(s["pixel_index"][()], s["pixel_ptr"][()]),
            groups=_read_groups(g["groups"], sel_rows, sel_cols, src_rows, src_cols, rc_sub),
            trial_peaks=trial_data("peaks"),
            trial_discard=trial_data("discard", as_bool=True),
            frame_offset=_opt_array(a, "frame_offset", np.int64),
            sources_rc_sub=rc_sub,
        )
