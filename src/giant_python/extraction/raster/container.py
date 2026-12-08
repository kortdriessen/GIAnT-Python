"""The container: one trial-path's inputs of source extraction, in one file.

A container holds everything a subproblem solver needs, so that solving
needs neither the raw data nor the SLAP2 reader nor the trial table:

* the data at the path's selected pixels and its variance multiplier, stored
  once (overlapping subproblems share pixels instead of copying them);
* the frames' lines, discards and motion, and the pixels' positions in the
  consensus frame and in the trial's registered frame;
* the path's sources and each subproblem as index lists (its pixels, its
  sources) with its crop of the consensus map;
* the trial's global and user-ROI traces;
* the parameters, the code version and a hash of the settings;
* the F0 network's baseline at the pixels, at the registration's frames,
  when the run extracts with it (otherwise the datasets stay empty).

File layout (HDF5, row-major, zero-based indices; lines are one-based)::

    /                      attributes: format, format_version, code_version,
                           settings_hash, params (JSON), source (JSON),
                           photon_scale, consensus_shape
    /data/y                (channels, pixels, frames) float32, counts /
                           photon_scale, channel 0 the activity channel
    /data/finv             (pixels, frames) float32 variance multiplier
    /frames/lines          (frames,) one-based line of each frame
    /frames/discard        (frames,) frames discarded for motion
    /frames/motion_r, motion_c
    /pixels/consensus_rc   (pixels, 2) row, col in the consensus frame, in
                           MATLAB's column-major order of the map
    /pixels/trial_rc       (pixels, 2) position in the registered frame
    /sources/rc            (sources, 2) row, col in the consensus frame
    /subproblems/pixel_index, pixel_offset    pixels of subproblem k:
                           pixel_index[pixel_offset[k]:pixel_offset[k + 1]]
    /subproblems/source_index, source_offset  its sources, likewise
    /subproblems/crop      (subproblems, 4) row0, col0, rows, cols
    /traces/global_f       (channels, frames), file channel order
    /traces/roi_f, roi_fsvd  (rois, channels, frames), analysis order
    /baseline/values       (pixels, registered frames) float32, resizable:
                           the F0 network's baseline at the pixels (counts
                           / photon_scale), at the registration's frames;
                           NaN where a pixel has no network value
    /baseline/frame_lines  (registered frames,), resizable: their lines

``/baseline`` has the attributes ``filled`` (0 while empty) and, when
filled, ``identity`` (JSON: the baseline file and the network's record,
:class:`~giant_python.extraction.raster.baseline_map.TrialBaseline`) and,
when prepare computed one, ``noise_slope`` (float: the slope of the
network's noise law in the trial,
:func:`~giant_python.extraction.raster.baseline_map.trial_noise_slope`,
for the calibrated penalty's ``lam_level='law'``; a container without it
has no slope). A subproblem's baseline is interpolated from it to the
extraction's frames
(:func:`~giant_python.extraction.raster.baseline_map.subproblem_baseline`)
when it is read for a solver mode that uses it, and it gets the slope
then (``Subproblem.noise_slope``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import h5py
import numpy as np
from numpy.typing import ArrayLike

from ... import __version__
from .baseline_map import TrialBaseline, subproblem_baseline
from .solver_setup import SolverParams, Subproblem
from .trial_data import TrialData

__all__ = [
    "Container",
    "Subproblem",
    "crop_of",
    "read_container",
    "read_subproblem",
    "settings_hash",
    "write_container",
]

FORMAT = "giant-silo-container"
FORMAT_VERSION = 1

COMPRESSION = "lzf"
"""Default filter of the data: see :func:`write_container`."""

CHUNK_PIXELS = 16
"""Pixels per chunk of the data (a chunk holds all frames)."""


def _jsonable(value: object) -> object:
    """Convert a value to JSON types: NumPy to Python, dataclasses to dicts.

    Returns
    -------
    object
        The value made of JSON types (dicts with string keys, lists, Python scalars and strings).
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def settings_hash(params: object) -> str:
    """SHA-256 of settings, independent of the order of their keys.

    Parameters
    ----------
    params : dict or dataclass
        The settings (JSON types, NumPy values or dataclasses).

    Returns
    -------
    str
        Hexadecimal digest, with the container format's version.
    """
    record = {"format_version": FORMAT_VERSION, "params": _jsonable(params)}
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Container:
    """A container's content.

    Attributes
    ----------
    y, finv : ndarray or None
        The data and its variance multiplier at the selected pixels (None
        when read without data).
    frame_lines : ndarray of int
        One-based line of each frame.
    discard : ndarray of bool
        Frames discarded for motion.
    motion_r, motion_c : ndarray
        Motion applied at each frame.
    pixel_rc : ndarray of int
        (pixels, 2) consensus row and column of each pixel.
    trial_rc : ndarray
        (pixels, 2) position of each pixel in the registered frame.
    sources_rc : ndarray
        (sources, 2) consensus row and column of the path's sources.
    subproblem_pixels, subproblem_sources : list of ndarray
        Each subproblem's pixels and sources, as indices into the lists.
    crops : ndarray of int
        (subproblems, 4) row0, col0, rows, cols of each crop.
    consensus_shape : tuple
        (rows, cols) of the consensus frame.
    global_f, roi_f, roi_fsvd : ndarray
        The trial's global and user-ROI traces (see TrialData).
    photon_scale : float
        Counts per unit of y.
    params, source : dict
        The settings and the caller's record of where the data came from.
    code_version, settings_hash : str
        Version of the package that wrote the file; hash of params.
    baseline_filled : bool
        Whether the network's baseline has been written.
    baseline_values : ndarray or None
        (pixels, registered frames) float32: the network's baseline
        (read with the data, when filled).
    baseline_lines : ndarray or None
        Lines of the registered frames (when filled).
    baseline_identity : dict
        The baseline file and the network's record (when filled).
    noise_slope : float or None
        The slope of the network's noise law in the trial, when prepare
        computed one (``/baseline``'s ``noise_slope``).
    noise_intercept : float or None
        The additive variance floor of the network's noise law in the
        trial, when prepare computed one (``/baseline``'s
        ``noise_intercept``).
    sources_rc_sub : ndarray or None
        ``(sources, 2)`` continuous zero-based consensus coordinates of
        the path's sources, when stored.
    ch2_filled : ndarray of bool or None
        ``(pixels, frames)`` mask of filled samples on channel 2, when
        stored and read with the data.
    pulse_skew : float or None
        Dimensionless pulse-height skewness ``g3 / g2^2`` of the trial.
    dt_lines : float or None
        Extraction frame spacing / kernel time constant in lines.
    lines_per_cycle : int or None
        Raster lines per cycle of the recording.
    """

    y: Optional[np.ndarray]
    finv: Optional[np.ndarray]
    frame_lines: np.ndarray
    discard: np.ndarray
    motion_r: np.ndarray
    motion_c: np.ndarray
    pixel_rc: np.ndarray
    trial_rc: np.ndarray
    sources_rc: np.ndarray
    subproblem_pixels: list
    subproblem_sources: list
    crops: np.ndarray
    consensus_shape: tuple
    global_f: np.ndarray
    roi_f: np.ndarray
    roi_fsvd: np.ndarray
    photon_scale: float
    params: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    code_version: str = ""
    settings_hash: str = ""
    baseline_filled: bool = False
    baseline_values: np.ndarray | None = None
    baseline_lines: np.ndarray | None = None
    baseline_identity: dict = field(default_factory=dict)
    noise_slope: Optional[float] = None
    noise_intercept: Optional[float] = None
    sources_rc_sub: Optional[np.ndarray] = None
    ch2_filled: Optional[np.ndarray] = None
    pulse_skew: Optional[float] = None
    dt_lines: Optional[float] = None
    lines_per_cycle: Optional[int] = None
    _fill_finv: Optional[float] = field(default=None, repr=False)

    @property
    def n_subproblems(self) -> int:
        """Number of subproblems."""
        return len(self.subproblem_pixels)

    def subproblem(self, k: int, solver_params: SolverParams | None = None) -> Subproblem:
        """Subproblem k (zero-based) of a container read with its data.

        Parameters
        ----------
        k : int
        solver_params : SolverParams, optional
            The solver's parameters. When their baseline_mode uses an
            external baseline, the subproblem gets the network's
            (:func:`~.baseline_map.subproblem_baseline`) and the slope of
            its noise law (:attr:`noise_slope`).

        Returns
        -------
        Subproblem
            The subproblem's data, pixels and sources, with the network's baseline when the solver
            parameters need one.

        Returns
        -------
        Subproblem
            The subproblem's data, pixels and sources, with the network's baseline when the solver
            parameters need one.

        Raises
        ------
        ValueError
            If the container was read without its data, or has no network
            baseline for a mode that needs one.
        IndexError
            If ``k`` is not one of the subproblems (negative indices are
            not accepted, as when reading from the file).
        """
        if self.y is None:
            raise ValueError("the container was read without its data")
        _check_index(k, self.n_subproblems)
        pix = self.subproblem_pixels[k]
        baseline = slope = intercept = None
        if _uses_baseline(solver_params):
            if self.baseline_values is None:
                raise ValueError(_NO_BASELINE)
            baseline = subproblem_baseline(
                self.baseline_values[pix],
                self.baseline_lines,
                self.frame_lines,
                self.y[0, pix],
                solver_params,
            )
            slope = self.noise_slope
            intercept = self.noise_intercept
        finv_sub = self.finv[pix]
        finv_ch2 = None
        if self.ch2_filled is not None:
            if self._fill_finv is None:
                self._fill_finv = _infer_fill_finv(self.finv)
            finv_ch2 = _build_finv_ch2(
                finv_sub, self.ch2_filled[pix], self._fill_finv
            )
        return _subproblem(
            self.y[:, pix],
            finv_sub,
            self.pixel_rc[pix],
            self.sources_rc,
            pix,
            self.subproblem_sources[k],
            self.crops[k],
            baseline,
            slope,
            noise_intercept=intercept,
            sources_rc_sub=self.sources_rc_sub,
            finv_ch2=finv_ch2,
            pulse_skew=self.pulse_skew,
            dt_lines=self.dt_lines,
            lines_per_cycle=self.lines_per_cycle,
        )


_NO_BASELINE = (
    "the container has no network baseline; the solver's baseline mode "
    "needs one (prepare it with the network's baselines)"
)


def _uses_baseline(solver_params: SolverParams | None) -> bool:
    """Whether a solver's baseline mode reads Subproblem.baseline.

    Returns
    -------
    bool
        True when solver_params is given and its baseline_mode is not "fit".
    """
    return solver_params is not None and getattr(solver_params, "baseline_mode", "fit") != "fit"


def _check_index(k: int, n: int) -> None:
    """Reject an index that is not one of n subproblems.

    Raises
    ------
    IndexError
        If k is not in 0..n - 1.
    """
    if not 0 <= k < n:
        raise IndexError(f"subproblem {k} is not one of {n}")


def crop_of(pixel_rc: np.ndarray) -> np.ndarray:
    """Bounding box [row0, col0, rows, cols] of pixels.

    Returns
    -------
    np.ndarray
        The four values [row0, col0, rows, cols]; zeros for no pixels.
    """
    if pixel_rc.shape[0] == 0:
        return np.zeros(4, dtype=np.int64)
    lo, hi = pixel_rc.min(0), pixel_rc.max(0)
    return np.array([lo[0], lo[1], hi[0] - lo[0] + 1, hi[1] - lo[1] + 1])


def _infer_fill_finv(finv: Optional[np.ndarray]) -> Optional[float]:
    """Infer ``1000 * mean(unfilled finv)`` from ``finv``."""
    if finv is None:
        return None
    arr = np.asarray(finv, dtype=np.float64)
    fin = arr[np.isfinite(arr) & (arr > 0)]
    if fin.size == 0:
        return None
    high = fin > 50.0 * float(fin.min())
    if high.any():
        return float(fin[high].max())
    return 1000.0 * float(fin.mean())


def _build_finv_ch2(
    finv_sub: np.ndarray,
    ch2_sub: Optional[np.ndarray],
    fill_finv: Optional[float],
) -> Optional[np.ndarray]:
    """Per-sample channel-2 variance multiplier for a subproblem."""
    if ch2_sub is None:
        return None
    mask = np.asarray(ch2_sub, dtype=bool)
    if mask.size == 0 or not mask.any():
        return finv_sub.copy()
    fv = fill_finv if fill_finv is not None else _infer_fill_finv(finv_sub)
    if fv is None:
        return finv_sub.copy()
    return np.where(mask, np.asarray(fv, dtype=finv_sub.dtype), finv_sub)


def _subproblem(
    y: np.ndarray,
    finv: np.ndarray,
    pixel_rc: np.ndarray,
    sources_rc: np.ndarray,
    pixels: np.ndarray,
    sources: np.ndarray,
    crop: np.ndarray,
    baseline: np.ndarray | None = None,
    noise_slope=None,
    *,
    noise_intercept=None,
    sources_rc_sub=None,
    finv_ch2=None,
    pulse_skew=None,
    dt_lines=None,
    lines_per_cycle=None,
) -> Subproblem:
    """Assemble a :class:`Subproblem` from its rows and index lists.

    Returns
    -------
    Subproblem
        The subproblem, with sel the mask of its pixels in the crop and the sources' positions
        relative to the crop's corner.
    """
    row0, col0, rows, cols = (int(v) for v in crop)
    sel = np.zeros((rows, cols), dtype=bool)
    sel[pixel_rc[:, 0] - row0, pixel_rc[:, 1] - col0] = True
    src_idx = np.asarray(sources, dtype=np.int64)
    rc_sub_crop = (
        None
        if sources_rc_sub is None
        else np.asarray(sources_rc_sub, dtype=np.float64)[src_idx]
        - np.array([row0, col0], dtype=np.float64)
    )
    fields = Subproblem.__dataclass_fields__
    extra = {}
    for name, val in (
        ("noise_intercept", noise_intercept),
        ("sources_rc_sub", rc_sub_crop),
        ("finv_ch2", finv_ch2),
        ("pulse_skew", pulse_skew),
        ("dt_lines", dt_lines),
        ("lines_per_cycle", lines_per_cycle),
    ):
        if val is not None and name in fields:
            extra[name] = val
    return Subproblem(
        y=y,
        finv=finv,
        sel=sel,
        sources_rc=sources_rc[src_idx] - np.array([row0, col0]),
        pixels=np.asarray(pixels, dtype=np.int64),
        sources=src_idx,
        row0=row0,
        col0=col0,
        baseline=baseline,
        noise_slope=noise_slope,
        **extra,
    )


def _read_slope(g) -> Optional[float]:
    """The noise law's slope of a filled ``/baseline`` group, or None."""
    if not g.attrs["filled"] or "noise_slope" not in g.attrs:
        return None
    return float(g.attrs["noise_slope"])


def _read_intercept(g) -> Optional[float]:
    """The noise law's intercept of a filled ``/baseline`` group, or None."""
    if not g.attrs["filled"] or "noise_intercept" not in g.attrs:
        return None
    val = float(g.attrs["noise_intercept"])
    return val if math.isfinite(val) and val >= 0.0 else None


def _index_list(values: ArrayLike, k: int, what: str) -> np.ndarray:
    """One subproblem's indices as integers; whole numbers only.

    Returns
    -------
    np.ndarray
        The indices as a flat int64 array.

    Raises
    ------
    ValueError
        If the values are not whole numbers.
    """
    a = np.asarray(values).ravel()
    if a.size == 0:
        return np.zeros(0, dtype=np.int64)
    whole = a.dtype != np.bool_ and np.issubdtype(a.dtype, np.integer)
    if not whole and np.issubdtype(a.dtype, np.floating):
        whole = bool(np.all(np.isfinite(a)) and np.all(a == np.round(a)))
    if not whole:
        raise ValueError(f"subproblem {k}: {what} must be whole numbers")
    return a.astype(np.int64)


def _ragged(lists: Sequence[ArrayLike], n_max: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated index lists and their offsets, checked.

    Returns
    -------
    flat : np.ndarray
        The index lists concatenated (int32).
    offsets : np.ndarray
        Where each list starts in flat, and the total length (int64, one more than lists).

    Raises
    ------
    ValueError
        If a list has an index outside 0..n_max - 1 or does not strictly increase.
    """
    lists = [_index_list(v, k, what) for k, v in enumerate(lists)]
    for k, v in enumerate(lists):
        if v.size and (v.min() < 0 or v.max() >= n_max):
            raise ValueError(f"subproblem {k}: {what} outside 0..{n_max - 1}")
        if np.any(np.diff(v) <= 0):
            raise ValueError(f"subproblem {k}: {what} must increase")
    offsets = np.concatenate([[0], np.cumsum([v.size for v in lists])])
    flat = np.concatenate(lists) if lists else np.zeros(0, np.int64)
    return flat.astype(np.int32), offsets.astype(np.int64)


def _data_kwargs(
    shape: tuple[int, ...],
    chunk_pixels: int,
    compression: str | None,
    compression_opts: int | None,
) -> dict[str, Any]:
    """Chunking and filter of a (..., pixels, frames) dataset.

    Returns
    -------
    dict
        The h5py dataset keywords (chunks and, with a filter, compression,
        compression_opts and shuffle); empty for a dataset without pixels or frames.
    """
    if shape[-2] == 0 or shape[-1] == 0:
        return {}
    chunks = (1,) * (len(shape) - 2) + (min(chunk_pixels, shape[-2]),) + (shape[-1],)
    kwargs = {"chunks": chunks}
    if compression:
        kwargs.update(
            compression=compression,
            compression_opts=compression_opts,
            shuffle=True,
        )
    return kwargs


def _check_sources_rc_sub(
    sources_rc_sub: Optional[np.ndarray], n_sources: int
) -> Optional[np.ndarray]:
    """Validate optional continuous source positions ``(n_sources, 2)``."""
    if sources_rc_sub is None:
        return None
    arr = np.asarray(sources_rc_sub, dtype=np.float64)
    if arr.shape != (n_sources, 2):
        raise ValueError(
            f"sources_rc_sub must have shape ({n_sources}, 2), not {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("sources_rc_sub must be finite")
    return arr


def _write_trial_extras(
    f: h5py.File,
    trial: TrialData,
    chunk_pixels: int,
    compression: Optional[str],
    compression_opts,
) -> None:
    """Write optional trial attributes and ``/data/ch2_filled`` dataset."""
    for attr_name, cast in (
        ("pulse_skew", float),
        ("dt_lines", float),
        ("lines_per_cycle", int),
    ):
        val = getattr(trial, attr_name, None)
        if val is not None:
            f.attrs[attr_name] = cast(val)
    ch2 = getattr(trial, "ch2_filled", None)
    if ch2 is None:
        return
    ch2_arr = np.asarray(ch2, dtype=np.uint8)
    if ch2_arr.shape != trial.finv.shape:
        raise ValueError(
            f"ch2_filled has shape {ch2_arr.shape}, expected "
            f"{trial.finv.shape}"
        )
    ds = f.create_dataset(
        "data/ch2_filled",
        data=ch2_arr,
        **_data_kwargs(
            ch2_arr.shape, chunk_pixels, compression, compression_opts
        ),
    )
    fv = getattr(trial, "_fill_finv", None)
    if fv is None:
        fv = _infer_fill_finv(trial.finv)
    if fv is not None and math.isfinite(float(fv)):
        ds.attrs["fill_finv"] = float(fv)


def write_container(
    path: str | Path,
    trial: TrialData,
    sources_rc: ArrayLike,
    subproblem_pixels: Sequence,
    subproblem_sources: Sequence,
    consensus_shape: Sequence[int],
    params: object | None = None,
    source: dict | None = None,
    compression: str | None = COMPRESSION,
    compression_opts: int | None = None,
    chunk_pixels: int = CHUNK_PIXELS,
    baseline: Optional[TrialBaseline] = None,
    sources_rc_sub: Optional[np.ndarray] = None,
) -> Path:
    """Write one trial-path's container.

    The file is written under a temporary name and moved into place when
    complete; a failed write removes it and leaves an existing container
    untouched.

    Parameters
    ----------
    path : str or Path
        Destination (replaced if it exists).
    trial : TrialData
        The trial's data from :func:`~.trial_data.load_trial`.
    sources_rc : array_like
        (sources, 2) zero-based consensus row and column of the path's
        sources.
    subproblem_pixels, subproblem_sources : sequence of array_like
        Each subproblem's pixels (increasing indices into the trial's
        selected-pixel list) and sources (indices into sources_rc).
    consensus_shape : (int, int)
        Rows and columns of the consensus frame.
    params : dict or dataclass, optional
        The settings that produced the container and that solving it will
        use; saved as JSON, and hashed.
    source : dict, optional
        A record of where the data came from (file, trial, path).
    compression : {"lzf", "gzip", None}
        Filter of the data (with byte shuffling). On a 780125 trial-path
        (13909 pixels, 5633 frames, 897 MB in memory) the default, LZF,
        gives 597 MB in 4 s; "gzip" (level compression_opts 1 to 4)
        544 to 528 MB in 17 to 23 s; None 901 MB in 1 s.
    compression_opts : int, optional
        Level for "gzip".
    chunk_pixels : int
        Pixels per chunk; a chunk holds all frames of its pixels, so a
        subproblem is read as the few chunks around its pixels (small
        chunks read single subproblems faster, at the same file size).
    baseline : TrialBaseline, optional
        The network's baseline at the trial's pixels
        (:func:`~.baseline_map.read_trial_baseline`), written to
        ``/baseline``, with the slope of the noise law when it has one
        (``TrialBaseline.noise_slope``).
    sources_rc_sub : array_like of shape (sources, 2), optional
        Continuous zero-based consensus coordinates of the path's sources.

    Returns
    -------
    Path
        The file written.

    Raises
    ------
    ValueError
        If the subproblem lists do not match, are not whole numbers, are
        not increasing, or point outside the pixel or source lists.
    """
    path = Path(path)
    sources_rc = np.asarray(sources_rc).reshape(-1, 2)
    rc_sub = _check_sources_rc_sub(sources_rc_sub, sources_rc.shape[0])
    n_px = trial.y.shape[1]
    if len(subproblem_pixels) != len(subproblem_sources):
        raise ValueError("one source list is needed per subproblem")
    if baseline is not None and baseline.values.shape[0] != n_px:
        raise ValueError(
            f"the baseline has {baseline.values.shape[0]} pixels; the trial has {n_px}"
        )
    pix_flat, pix_off = _ragged(subproblem_pixels, n_px, "pixels")
    src_flat, src_off = _ragged(subproblem_sources, sources_rc.shape[0], "sources")
    crops = np.array(
        [crop_of(trial.pixel_rc[pix_flat[a:b]]) for a, b in itertools.pairwise(pix_off)],
        dtype=np.int32,
    ).reshape(-1, 4)
    params = _jsonable(params or {})
    tmp = path.with_name(path.name + ".partial")
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["format"] = FORMAT
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["code_version"] = __version__
            f.attrs["settings_hash"] = settings_hash(params)
            f.attrs["params"] = json.dumps(params, sort_keys=True)
            f.attrs["source"] = json.dumps(_jsonable(source or {}), sort_keys=True)
            f.attrs["photon_scale"] = float(trial.photon_scale)
            f.attrs["consensus_shape"] = np.asarray(consensus_shape, np.int64)
            for name, a in (("y", trial.y), ("finv", trial.finv)):
                f.create_dataset(
                    f"data/{name}",
                    data=np.asarray(a, dtype=np.float32),
                    **_data_kwargs(
                        a.shape, chunk_pixels, compression, compression_opts
                    ),
                )
            _write_trial_extras(
                f, trial, chunk_pixels, compression, compression_opts
            )
            f["frames/lines"] = np.asarray(trial.frame_lines, np.int64)
            f["frames/discard"] = np.asarray(trial.discard, np.uint8)
            f["frames/motion_r"] = np.asarray(trial.motion_r, np.float64)
            f["frames/motion_c"] = np.asarray(trial.motion_c, np.float64)
            f["pixels/consensus_rc"] = np.asarray(trial.pixel_rc, np.int32)
            f["pixels/trial_rc"] = np.asarray(trial.trial_rc, np.float64)
            f["sources/rc"] = sources_rc
            if rc_sub is not None:
                f["sources/rc_sub"] = rc_sub
            f["subproblems/pixel_index"] = pix_flat
            f["subproblems/pixel_offset"] = pix_off
            f["subproblems/source_index"] = src_flat
            f["subproblems/source_offset"] = src_off
            f["subproblems/crop"] = crops
            f["traces/global_f"] = trial.global_f
            f["traces/roi_f"] = trial.roi_f
            f["traces/roi_fsvd"] = trial.roi_fsvd
            _reserve_baseline(f, n_px, chunk_pixels, compression, compression_opts)
            if baseline is not None:
                _write_baseline(f["baseline"], baseline)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _reserve_baseline(
    f: h5py.File,
    n_px: int,
    chunk_pixels: int,
    compression: str | None,
    compression_opts: int | None,
) -> None:
    """Create the empty, resizable datasets of the network's baseline."""
    g = f.create_group("baseline")
    kwargs = {}
    if compression:
        kwargs.update(
            compression=compression,
            compression_opts=compression_opts,
            shuffle=True,
        )
    # a trial without selected pixels has no pixel axis to chunk: HDF5
    # needs that axis unlimited then
    g.create_dataset(
        "values",
        shape=(n_px, 0),
        maxshape=(n_px or None, None),
        dtype=np.float32,
        chunks=(max(1, min(chunk_pixels, n_px)), 256),
        fillvalue=np.nan,
        **kwargs,
    )
    g.create_dataset("frame_lines", shape=(0,), maxshape=(None,), dtype=np.float64)
    g.attrs["filled"] = 0
    g.attrs["units"] = "counts / photon_scale"


def _write_baseline(g: h5py.Group, baseline: TrialBaseline) -> None:
    """Fill the reserved datasets with the network's baseline.

    Raises
    ------
    ValueError
        If the baseline's frame count differs from its number of lines.
    """
    values = np.asarray(baseline.values, dtype=np.float32)
    lines = np.asarray(baseline.lines, dtype=np.float64).ravel()
    if values.shape[1] != lines.size:
        raise ValueError(f"the baseline has {values.shape[1]} frames and {lines.size} lines")
    g["values"].resize(values.shape)
    g["values"][...] = values
    g["frame_lines"].resize(lines.shape)
    g["frame_lines"][...] = lines
    g.attrs["filled"] = 1
    g.attrs["identity"] = json.dumps(
        _jsonable(baseline.identity), sort_keys=True
    )
    slope = getattr(baseline, "noise_slope", None)
    if slope is not None:
        g.attrs["noise_slope"] = float(slope)
    intercept = getattr(baseline, "noise_intercept", None)
    if (
        intercept is not None
        and not isinstance(intercept, bool)
        and math.isfinite(float(intercept))
        and float(intercept) >= 0.0
    ):
        g.attrs["noise_intercept"] = float(intercept)


def _check_format(f: h5py.File) -> None:
    """Reject files that are not containers of a version this code reads.

    Raises
    ------
    ValueError
        If the file is not a SILo container or its format version is newer than this code reads.
    """
    if f.attrs.get("format") != FORMAT:
        raise ValueError(f"{f.filename} is not a SILo container")
    version = int(f.attrs["format_version"])
    if version > FORMAT_VERSION:
        raise ValueError(
            f"{f.filename} has container format {version}; this code reads up to {FORMAT_VERSION}"
        )


def _split(flat: np.ndarray, offsets: np.ndarray) -> list:
    """Split concatenated lists into index lists by their offsets.

    Returns
    -------
    list
        One int64 index array per list.
    """
    return [flat[a:b].astype(np.int64) for a, b in itertools.pairwise(offsets)]


def _opt_root_attrs(f: h5py.File) -> dict:
    """Read optional trial attributes stored on the container root."""
    return {
        "pulse_skew": (
            float(f.attrs["pulse_skew"]) if "pulse_skew" in f.attrs else None
        ),
        "dt_lines": (
            float(f.attrs["dt_lines"]) if "dt_lines" in f.attrs else None
        ),
        "lines_per_cycle": (
            int(f.attrs["lines_per_cycle"])
            if "lines_per_cycle" in f.attrs
            else None
        ),
    }


def _read_ch2_meta(
    f: h5py.File, data: bool
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """Read ``ch2_filled`` (when ``data``) and ``fill_finv`` from ``f``."""
    if "data/ch2_filled" not in f:
        return None, None
    ds = f["data/ch2_filled"]
    fv = float(ds.attrs["fill_finv"]) if "fill_finv" in ds.attrs else None
    arr = ds[()].astype(bool) if data else None
    return arr, fv


def _opt_root_attrs(f: h5py.File) -> dict:
    """Read optional trial attributes stored on the container root."""
    return {
        "pulse_skew": (
            float(f.attrs["pulse_skew"]) if "pulse_skew" in f.attrs else None
        ),
        "dt_lines": (
            float(f.attrs["dt_lines"]) if "dt_lines" in f.attrs else None
        ),
        "lines_per_cycle": (
            int(f.attrs["lines_per_cycle"])
            if "lines_per_cycle" in f.attrs
            else None
        ),
    }


def _read_ch2_meta(
    f: h5py.File, data: bool
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """Read ``ch2_filled`` (when ``data``) and ``fill_finv`` from ``f``."""
    if "data/ch2_filled" not in f:
        return None, None
    ds = f["data/ch2_filled"]
    fv = float(ds.attrs["fill_finv"]) if "fill_finv" in ds.attrs else None
    arr = ds[()].astype(bool) if data else None
    return arr, fv


def read_container(path: str | Path, data: bool = True) -> Container:
    """Read a container.

    Parameters
    ----------
    path : str or Path
        The container.
    data : bool
        Read y and finv too (they are most of the file). Without
        them, :func:`read_subproblem` reads single subproblems from the
        file.

    Returns
    -------
    Container
    """
    with h5py.File(path, "r") as f:
        _check_format(f)
        sub = f["subproblems"]
        g = f["baseline"]
        filled = bool(g.attrs["filled"])
        ch2_filled, fill_finv = _read_ch2_meta(f, data)
        rc_sub = (
            np.asarray(f["sources/rc_sub"][()], dtype=np.float64)
            if "sources/rc_sub" in f
            else None
        )
        return Container(
            y=f["data/y"][()] if data else None,
            finv=f["data/finv"][()] if data else None,
            frame_lines=f["frames/lines"][()],
            discard=f["frames/discard"][()].astype(bool),
            motion_r=f["frames/motion_r"][()],
            motion_c=f["frames/motion_c"][()],
            pixel_rc=f["pixels/consensus_rc"][()].astype(np.int64),
            trial_rc=f["pixels/trial_rc"][()],
            sources_rc=f["sources/rc"][()],
            subproblem_pixels=_split(sub["pixel_index"][()], sub["pixel_offset"][()]),
            subproblem_sources=_split(sub["source_index"][()], sub["source_offset"][()]),
            crops=sub["crop"][()].astype(np.int64),
            consensus_shape=tuple(int(v) for v in f.attrs["consensus_shape"]),
            global_f=f["traces/global_f"][()],
            roi_f=f["traces/roi_f"][()],
            roi_fsvd=f["traces/roi_fsvd"][()],
            photon_scale=float(f.attrs["photon_scale"]),
            params=json.loads(f.attrs["params"]),
            source=json.loads(f.attrs["source"]),
            code_version=str(f.attrs["code_version"]),
            settings_hash=str(f.attrs["settings_hash"]),
            baseline_filled=filled,
            baseline_values=g["values"][()] if filled and data else None,
            baseline_lines=g["frame_lines"][()] if filled else None,
            baseline_identity=(
                json.loads(g.attrs["identity"]) if filled and "identity" in g.attrs else {}
            ),
            noise_slope=_read_slope(g),
            noise_intercept=_read_intercept(g),
            sources_rc_sub=rc_sub,
            ch2_filled=ch2_filled,
            _fill_finv=fill_finv,
            **_opt_root_attrs(f),
        )


def _read_rows(ds: h5py.Dataset, rows: np.ndarray) -> np.ndarray:
    """Rows of the pixel axis (second to last) of a dataset.

    The span of the rows is read in one piece and indexed in memory: a
    subproblem's pixels lie close together in the list, and HDF5 reads a
    contiguous span much faster than a list of rows.

    Returns
    -------
    np.ndarray
        The dataset's data at rows of the pixel axis.
    """
    if rows.size == 0:
        return ds[..., :0, :]
    a, b = int(rows[0]), int(rows[-1]) + 1
    return ds[..., a:b, :][..., rows - a, :]


def _read_file_finv_ch2(
    f: h5py.File, finv_sub: np.ndarray, pix: np.ndarray
) -> Optional[np.ndarray]:
    """Read channel-2 ``finv`` slice for ``pix`` from ``f``, when stored."""
    if "data/ch2_filled" not in f:
        return None
    ds = f["data/ch2_filled"]
    ch2_sub = _read_rows(ds, pix).astype(bool)
    fv = (
        float(ds.attrs["fill_finv"])
        if "fill_finv" in ds.attrs
        else _infer_fill_finv(f["data/finv"][()])
    )
    return _build_finv_ch2(finv_sub, ch2_sub, fv)


def read_subproblem(
    container: Container | str | Path | h5py.File,
    k: int,
    solver_params: SolverParams | None = None,
) -> Subproblem:
    """Subproblem k of a container, in the shared convention.

    Parameters
    ----------
    container : Container, str, Path or h5py.File
        A container read with its data, or the file: then only the
        subproblem's part of the data is read.
    k : int
        Zero-based index of the subproblem.
    solver_params : SolverParams, optional
        See :meth:`Container.subproblem`.

    Returns
    -------
    Subproblem

    Raises
    ------
    ValueError
        If the solver's baseline mode needs a network baseline that the container does not have.
    """
    if isinstance(container, Container):
        return container.subproblem(k, solver_params)
    if not isinstance(container, h5py.File):
        with h5py.File(container, "r") as f:
            return read_subproblem(f, k, solver_params)
    f = container
    _check_format(f)
    sub = f["subproblems"]
    _check_index(k, sub["crop"].shape[0])
    p0, p1 = (int(v) for v in sub["pixel_offset"][k : k + 2])
    s0, s1 = (int(v) for v in sub["source_offset"][k : k + 2])
    pix = sub["pixel_index"][p0:p1].astype(np.int64)
    rc = _read_rows(f["pixels/consensus_rc"], pix).astype(np.int64)
    y = _read_rows(f["data/y"], pix)
    finv_sub = _read_rows(f["data/finv"], pix)
    baseline = slope = intercept = None
    if _uses_baseline(solver_params):
        g = f["baseline"]
        if not g.attrs["filled"]:
            raise ValueError(_NO_BASELINE)
        baseline = subproblem_baseline(
            _read_rows(g["values"], pix),
            g["frame_lines"][()],
            f["frames/lines"][()],
            y[0],
            solver_params,
        )
        slope = _read_slope(g)
        intercept = _read_intercept(g)
    rc_sub = (
        np.asarray(f["sources/rc_sub"][()], dtype=np.float64)
        if "sources/rc_sub" in f
        else None
    )
    return _subproblem(
        y,
        finv_sub,
        rc,
        f["sources/rc"][()],
        pix,
        sub["source_index"][s0:s1].astype(np.int64),
        sub["crop"][k],
        baseline,
        slope,
        noise_intercept=intercept,
        sources_rc_sub=rc_sub,
        finv_ch2=_read_file_finv_ch2(f, finv_sub, pix),
        **_opt_root_attrs(f),
    )
