"""Codec for experiment_summary.h5.

The canonical interface is write_summary(summary, path) -> None and
read_summary(path) -> ExperimentSummary.

read_summary reads the files of both extraction pipelines: BandSILo's
(/row_major 1) and raster SILo's (/row_major 0, GIAnT-MATLAB's
layout), whose arrays :func:`~giant_python.io.hdf5.load_struct_h5` returns
in the same dimension order. Parts that a file may lack are None (or empty)
in the model, and raster SILo's own fields are carried as the model's
optional attributes (see :mod:`~giant_python.models.experiment_summary`).

write_summary writes BandSILo's row-major schema. A model read from a
raster SILo file is written in that schema too, with its raster fields
(kinetics, spot annotation, rejected sources, F0_im, across-trial maps,
root attributes) written beside it, so that reading the new file gives the
same model; parts the model lacks (Z_depths, offlineZshifts, ...)
are left out of the file. It refuses to add paths to a column-major file.
There is no motion-sign conversion here. Existing params/row_major are left
untouched; supplied paths are replaced, and unrelated paths are retained.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from ..models.experiment_summary import (
    FRAME_INFO_KEYS,
    ExperimentSummary,
    FrameInfo,
    PathSummary,
    Source,
    UserRoi,
    Visualizations,
)
from .hdf5 import load_struct_h5, write_dict_to_h5group

_TEMPORAL_KEYS = ("dF_ls", "dF_denoised", "events", "F0", "F0_core", "SNR")
_SOURCE_KEYS = ("profiles", "coords", *_TEMPORAL_KEYS)
# raster SILo's per-source scalars: (model field, group, dataset, dtype)
_RASTER_SOURCE_FIELDS = (
    ("kinetic_score", "temporal", "kinetic_score", np.float64),
    ("kinetic_n_events", "temporal", "kinetic_n_events", np.int32),
    ("spot_id", "spatial", "spot_id", np.int32),
)
# the spot annotation's attributes (JSON in the file)
_SPOT_ATTRS = ("labels", "settings")


def _row(assembled: dict, key: str, j: int) -> np.ndarray | None:
    """Return row j of a per-source or per-ROI array, None without it.

    Parameters
    ----------
    assembled : dict
        Decoded arrays by name.
    key : str
        Name of the array in assembled.
    j : int
        Row index.

    Returns
    -------
    np.ndarray or None
        Row j of assembled[key]; None when the key is absent or j is
        out of range.
    """
    arr = assembled.get(key)
    return None if arr is None or j >= arr.shape[0] else arr[j]


def _scalar(assembled: dict, key: str, j: int, cast: type[float] | type[int]) -> float | None:
    """Return source j's value of a (sources, 1) array, None without it.

    Parameters
    ----------
    assembled : dict
        Decoded arrays by name.
    key : str
        Name of the (sources, 1) array in assembled.
    j : int
        Source index.
    cast : type
        Python type (float or int) applied to the value.

    Returns
    -------
    float or int or None
        Source j's value converted with cast; None when the key is absent.
    """
    arr = assembled.get(key)
    if arr is None:
        return None
    return cast(np.asarray(arr[j]).reshape(-1)[0])


def _decode_path(assembled: dict, path_index: int) -> PathSummary:
    """Decode schema arrays into an eager path, sharing populated arrays.

    This schema-only adapter does not concatenate traces or compute baselines.
    Empty-array templates preserve dimensions/dtypes absent from empty lists.
    Parts the file lacks are None: per-source traces, SNR (raster SILo
    writes none when no trial gave one), the raster-only fields.

    Parameters
    ----------
    assembled : dict
        Arrays of one path group, by name.
    path_index : int
        0-based index of the path.

    Returns
    -------
    PathSummary
        The eager summary of the path.
    """
    n_sources = assembled["profiles"].shape[0] if "profiles" in assembled else 0
    sources = [
        Source(
            profile=assembled["profiles"][j],
            coords=_row(assembled, "coords", j),
            df_ls=_row(assembled, "dF_ls", j),
            df_denoised=_row(assembled, "dF_denoised", j),
            events=_row(assembled, "events", j),
            f0=_row(assembled, "F0", j),
            f0_core=_row(assembled, "F0_core", j),
            snr=assembled["SNR"][j, 0] if "SNR" in assembled else None,
            kinetic_score=_scalar(assembled, "kinetic_score", j, float),
            kinetic_n_events=_scalar(assembled, "kinetic_n_events", j, int),
            spot_id=_scalar(assembled, "spot_id", j, int),
        )
        for j in range(n_sources)
    ]
    rois = assembled.get("user_rois")
    user_rois = []
    if rois is not None:
        labels = np.asarray(rois.get("labels", []), dtype=object).reshape(-1)
        user_rois = [
            UserRoi(
                label=str(label),
                mask=_row(rois, "mask", j),
                f=_row(rois, "F", j),
                fsvd=_row(rois, "Fsvd", j),
            )
            for j, label in enumerate(labels)
        ]
    return PathSummary(
        path_index=path_index,
        sources=sources,
        user_rois=user_rois,
        visualizations=Visualizations(
            mean_im=assembled.get("mean_im"),
            act_im=assembled.get("act_im"),
            act_im_peaks=assembled.get("act_im_peaks"),
            f0_im=assembled.get("F0_im"),
        ),
        frame_info=FrameInfo(**{key: assembled.get(key) for key in FRAME_INFO_KEYS}),
        global_f=assembled.get("global_f"),
        z_depths=assembled.get("Z_depths"),
        annotation_enabled=assembled.get("annotation_enabled", rois is not None),
        _empty_source_arrays=(
            {} if sources else {key: assembled[key] for key in _SOURCE_KEYS if key in assembled}
        ),
        _empty_roi_arrays=(
            {key: rois[key] for key in ("mask", "F", "Fsvd") if key in rois}
            if rois is not None and not user_rois
            else {}
        ),
        _snr_absent=bool(sources) and "SNR" not in assembled,
        rejected=dict(assembled.get("rejected") or {}),
        spots=assembled.get("spots"),
    )


def _stack_required_arrays(arrays: Iterable[np.ndarray | None], field: str) -> np.ndarray:
    """Stack arrays; identify missing fields by their 0-based index.

    Parameters
    ----------
    arrays : Iterable[np.ndarray or None]
        Per-entry arrays to stack.
    field : str
        Name of the field, used in the error message.

    Returns
    -------
    np.ndarray
        The arrays stacked along a new first axis.

    Raises
    ------
    ValueError
        If any entry is None.
    """
    required: list[np.ndarray] = []
    for index, array in enumerate(arrays):
        if array is None:
            raise ValueError(f"{field}[{index}] is required; got None")
        required.append(array)
    return np.stack(required)


def _optional_array(array: npt.ArrayLike | None, reference: np.ndarray, field: str) -> np.ndarray:
    """Validate a supplied trace, or mark unavailable samples with NaNs.

    Parameters
    ----------
    array : array_like or None
        The supplied trace, or None when unavailable.
    reference : np.ndarray
        Required trace whose shape (and, for NaN filling, dtype) is matched.
    field : str
        Name of the field, used in the error message.

    Returns
    -------
    np.ndarray
        The trace as an array, or an all-NaN array shaped like reference
        when array is None.

    Raises
    ------
    ValueError
        If array is supplied with a shape different from reference.
    """
    if array is None:
        dtype = reference.dtype if np.issubdtype(reference.dtype, np.inexact) else np.dtype(float)
        return np.full(reference.shape, np.nan, dtype=dtype)
    array = np.asarray(array)
    if array.shape != reference.shape:
        raise ValueError(f"{field} must have shape {reference.shape}; got {array.shape}")
    return array


def _stack_optional_arrays(
    arrays: Iterable[np.ndarray | None], reference: np.ndarray, field: str
) -> np.ndarray:
    """Check each optional entry against its corresponding required trace.

    Parameters
    ----------
    arrays : Iterable[np.ndarray or None]
        Per-entry optional traces.
    reference : np.ndarray
        Stacked required traces; entry i is checked against reference[i].
    field : str
        Name of the field, used in error messages.

    Returns
    -------
    np.ndarray
        The entries stacked along a new first axis, NaN where an entry is None.
    """
    return np.stack([
        _optional_array(array, reference[index], f"{field}[{index}]")
        for index, array in enumerate(arrays)
    ])


def _empty_geometry(path: PathSummary, field: str) -> tuple[tuple[int, ...], np.ndarray]:
    """Infer empty tensor dimensions from the saved images and global trace.

    Without a global trace (as for a raster path without frames) channels come
    from mean_im and frames from trial_num_frames.

    Parameters
    ----------
    path : PathSummary
        Path whose images and traces give the geometry.
    field : str
        Name of the empty field, used in the error message.

    Returns
    -------
    tuple[tuple[int, ...], np.ndarray]
        The spatial shape (fastz, rows, cols) and an empty or global
        (channels, frames) array giving the trace shape and dtype.

    Raises
    ------
    ValueError
        If neither shape templates nor mean_im and global_f geometry are
        available.
    """
    mean = np.asarray(path.visualizations.mean_im)
    counts = path.frame_info.trial_num_frames
    if path.global_f is None and mean.ndim == 4 and counts is not None:
        total = int(np.sum(counts))
        return mean.shape[1:], np.empty((mean.shape[0], total))
    global_f = np.asarray(path.global_f)
    if mean.ndim != 4 or global_f.ndim != 2:
        raise ValueError(f"Empty {field} require shape templates or mean_im and global_f geometry")
    return mean.shape[1:], global_f


def _source_scalars(path: PathSummary) -> dict:
    """Return raster SILo's per-source scalars as (sources, 1) arrays.

    The scalars are those every source has; a field only some sources have is
    an error.

    Parameters
    ----------
    path : PathSummary
        Path whose sources are read.

    Returns
    -------
    dict
        (sources, 1) arrays by dataset name, only for fields set on every
        source.

    Raises
    ------
    ValueError
        If a field is set on only some of the sources.
    """
    out = {}
    for name, _, key, dtype in _RASTER_SOURCE_FIELDS:
        values = [getattr(s, name) for s in path.sources]
        have = [v is not None for v in values]
        if not any(have):
            continue
        if not all(have):
            raise ValueError(f"Source.{name} must be set for every source or none")
        out[key] = np.asarray(values, dtype=dtype).reshape(-1, 1)
    return out


def _source_arrays(path: PathSummary) -> dict:
    """Stack the populated sources' arrays (and raster SILo's fields).

    Parameters
    ----------
    path : PathSummary
        Path with at least one source.

    Returns
    -------
    dict
        Stacked source arrays by dataset name.

    Raises
    ------
    ValueError
        If Source.f0_core is set on only some of the sources.
    """
    out = {
        "profiles": _stack_required_arrays((s.profile for s in path.sources), "Source.profile"),
        "coords": _stack_required_arrays((s.coords for s in path.sources), "Source.coords"),
        "dF_ls": _stack_required_arrays((s.df_ls for s in path.sources), "Source.df_ls"),
        "F0": _stack_required_arrays((s.f0 for s in path.sources), "Source.f0"),
        **_source_scalars(path),
    }
    if not (path._snr_absent and all(s.snr is None for s in path.sources)):
        # a raster file without SNR stays without it; otherwise NaN
        out["SNR"] = np.asarray([np.nan if s.snr is None else s.snr for s in path.sources]).reshape(
            -1, 1
        )
    for key, field in (
        ("dF_denoised", "df_denoised"),
        ("events", "events"),
    ):
        out[key] = _stack_optional_arrays(
            (getattr(s, field) for s in path.sources),
            out["dF_ls"],
            f"Source.{field}",
        )
    # raster SILo's core baseline: for every source or none
    cores = [s.f0_core for s in path.sources]
    if any(c is not None for c in cores):
        if not all(c is not None for c in cores):
            raise ValueError("Source.f0_core must be set for every source or none")
        out["F0_core"] = _stack_optional_arrays(cores, out["F0"], "Source.f0_core")
    return out


def _roi_arrays(rois: list) -> dict:
    """Stack the ROIs' arrays.

    Without any trace (raster SILo's path without frames writes labels and
    masks only) F and Fsvd are left out; a trace missing for only some
    ROIs is an error.

    Parameters
    ----------
    rois : list
        The path's :class:`UserRoi` entries.

    Returns
    -------
    dict
        Stacked mask, labels and, when any trace exists, F and
        Fsvd.
    """
    out = {
        "mask": _stack_required_arrays((roi.mask for roi in rois), "UserRoi.mask"),
        "labels": [roi.label for roi in rois],
    }
    if all(roi.f is None and roi.fsvd is None for roi in rois):
        return out
    out["F"] = _stack_required_arrays((roi.f for roi in rois), "UserRoi.f")
    out["Fsvd"] = _stack_optional_arrays((roi.fsvd for roi in rois), out["F"], "UserRoi.fsvd")
    return out


def _encode_path(path: PathSummary) -> dict:
    """Expose band-schema arrays for persistence, without scientific changes.

    Populated lists are stacked so edits to public Source/UserRoi entries are
    reflected. Empty results retain their original tensor dimensions/dtypes.
    Missing optional traces are NaN, never inferred from other signals.
    Required fields and optional shapes are checked before path replacement.
    Raster SILo's fields are added when the model has them.

    Parameters
    ----------
    path : PathSummary
        Path to encode.

    Returns
    -------
    dict
        Arrays by dataset name, including the nested user_rois dict.

    Raises
    ------
    ValueError
        If user ROIs are present while annotation_enabled is False.
    """
    out = {
        "Z_depths": path.z_depths,
        "global_f": path.global_f,
        "mean_im": path.visualizations.mean_im,
        "act_im": path.visualizations.act_im,
        "act_im_peaks": path.visualizations.act_im_peaks,
        "F0_im": path.visualizations.f0_im,
        **path.frame_info.to_dict(),
    }
    if path.sources:
        out.update(_source_arrays(path))
    elif path._empty_source_arrays:
        out.update(path._empty_source_arrays)
    else:
        spatial_shape, global_f = _empty_geometry(path, "sources")
        out.update({
            "profiles": np.empty((0, *spatial_shape), dtype=np.float32),
            "coords": np.empty((0, 3), dtype=np.int32),
            "dF_ls": np.empty((0, *global_f.shape), dtype=global_f.dtype),
            "F0": np.empty((0, *global_f.shape), dtype=global_f.dtype),
            "SNR": np.empty((0, 1), dtype=np.float32),
        })
    if not path.sources:
        for key in ("dF_denoised", "events"):
            out[key] = _optional_array(out.get(key), out["dF_ls"], key)
    if not path.annotation_enabled and path.user_rois:
        raise ValueError("Set annotation_enabled=True to serialize user ROIs")
    if path.user_rois:
        out["user_rois"] = _roi_arrays(path.user_rois)
    else:
        if path._empty_roi_arrays:
            empty = path._empty_roi_arrays
        else:
            # Both disabled and enabled-but-empty annotations have full schema.
            spatial_shape, global_f = _empty_geometry(path, "ROIs")
            empty = {
                "mask": np.zeros((0, *spatial_shape), dtype=bool),
                "F": np.empty((0, *global_f.shape), dtype=global_f.dtype),
            }
        out["user_rois"] = {
            **empty,
            "labels": [],
            "Fsvd": _optional_array(empty.get("Fsvd"), empty["F"], "UserRoi.Fsvd"),
        }
    if path.z_depths is not None:
        out["Z_depths"] = np.asarray(path.z_depths).reshape(-1, 1)
    return out


def _write_spots(sources: h5py.Group, spots: dict) -> None:
    """Write the spot annotation.

    Its arrays become datasets, and labels and settings become JSON
    attributes.

    Parameters
    ----------
    sources : h5py.Group
        The path's sources group.
    spots : dict
        Spot annotation arrays plus labels and settings.
    """
    group = sources.create_group("spots")
    for key, value in spots.items():
        if key in _SPOT_ATTRS:
            group.attrs[key] = json.dumps(list(value) if key == "labels" else value)
        else:
            group.create_dataset(key, data=np.asarray(value))


def _write_sources(group: h5py.Group, assembled: dict, path: PathSummary) -> None:
    """Write a path's sources group.

    It holds the band schema's datasets, then raster SILo's fields that the
    model has.

    Parameters
    ----------
    group : h5py.Group
        The path's group.
    assembled : dict
        Encoded arrays of the path.
    path : PathSummary
        The path being written.
    """
    sources = group.create_group("sources")
    spatial = sources.create_group("spatial")
    for key in ("profiles", "coords"):
        spatial.create_dataset(key, data=assembled[key])
    temporal = sources.create_group("temporal")
    for key in _TEMPORAL_KEYS:
        if key in assembled:
            temporal.create_dataset(key, data=assembled[key])
    for _, where, key, _ in _RASTER_SOURCE_FIELDS:
        if key in assembled:
            sources[where].create_dataset(key, data=assembled[key])
    if path.rejected:
        rejected = sources.create_group("rejected")
        for key, value in path.rejected.items():
            rejected.create_dataset(key, data=np.asarray(value))
    if path.spots is not None:
        _write_spots(sources, path.spots)


def _write_path_group(f: h5py.File, path: PathSummary) -> None:
    """Replace one Path{index+1} group without array sign conversion."""
    assembled = _encode_path(path)
    name = f"Path{path.path_index + 1}"
    if name in f:
        del f[name]
    group = f.create_group(name)
    if assembled["Z_depths"] is not None:
        group.create_dataset("Z_depths", data=assembled["Z_depths"])
    _write_sources(group, assembled, path)
    frame_group = group.create_group("frame_info")
    for key in FRAME_INFO_KEYS:
        if assembled[key] is not None:
            frame_group.create_dataset(key, data=assembled[key])
    if assembled["global_f"] is not None:
        group.create_group("global").create_dataset("F", data=assembled["global_f"])
    vis = group.create_group("visualizations")
    for key in ("act_im", "mean_im", "act_im_peaks", "F0_im"):
        if assembled[key] is not None:
            vis.create_dataset(key, data=assembled[key])
    rois = assembled["user_rois"]
    roi_group = group.create_group("user_rois")
    roi_group.attrs["annotation_enabled"] = bool(path.annotation_enabled)
    for key in ("mask", "F", "Fsvd"):
        if key in rois:
            roi_group.create_dataset(key, data=rois[key])
    roi_group.create_dataset(
        "labels",
        data=np.asarray(rois["labels"], dtype=object).reshape(-1, 1),
        dtype=h5py.string_dtype(encoding="utf-8"),
    )


def write_summary(summary: ExperimentSummary, path: str | Path) -> None:
    """Persist models, retaining existing params, flags and unrelated paths.

    Path identity comes exclusively from PathSummary.path_index. Required
    source/ROI arrays and supplied optional trace shapes are validated before
    replacing each existing path group. Disabled annotations still emit empty
    ROI datasets; their state is recorded in a group attribute.

    The file is BandSILo's row-major schema (/row_major 1). Raster SILo's
    fields of a model read from a raster file are written beside it (see the
    module docstring), and summary.attrs become root attributes. Parts
    the model lacks (z_depths, frame fields, act_im_peaks,
    global_f, SNR that a raster file did not have) are left out.
    Adding paths to a column-major file (/row_major 0: raster SILo's or
    GIAnT-MATLAB's) or to a nonempty file without the flag (read as
    column-major) is refused, since its arrays have the other layout.

    Parameters
    ----------
    summary : ExperimentSummary
        Model to write.
    path : str or Path
        Path of the experiment_summary.h5 file.

    Raises
    ------
    ValueError
        If summary has duplicate path_index values, or the file is
        column-major or has no /row_major flag while not empty.
    """
    indexes = [item.path_index for item in summary.paths]
    if len(set(indexes)) != len(indexes):
        raise ValueError("Summary contains duplicate path_index values")
    with h5py.File(path, "a") as f:
        if "row_major" in f and not np.asarray(f["row_major"][()]).any():
            raise ValueError(
                f"{path} is column-major (row_major 0, raster SILo or "
                "GIAnT-MATLAB); write_summary writes row-major paths: use "
                "a new file"
            )
        if "row_major" not in f and len(f):
            raise ValueError(
                f"{path} has no /row_major flag, so its arrays read as "
                "column-major; write_summary writes row-major paths: use "
                "a new file"
            )
        if "row_major" not in f:
            f["row_major"] = 1
        if "params" not in f:
            write_dict_to_h5group(
                f.create_group("params"),
                summary.params or {},
            )
        for key, value in summary.attrs.items():
            f.attrs[key] = value
        for item in summary.paths:
            _write_path_group(f, item)


def _decoded(value: object) -> object:
    """Return an HDF5 attribute as a plain value (bytes decoded).

    Parameters
    ----------
    value : object
        Attribute value as h5py returns it.

    Returns
    -------
    object
        value decoded to str when it is bytes; otherwise unchanged.
    """
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "replace")
    return value


def _spots(arrays: dict | None, attrs: dict | None) -> dict | None:
    """Return the spot annotation.

    It holds its arrays, plus labels (list) and settings (dict) from
    its JSON attributes; None without it.

    Parameters
    ----------
    arrays : dict or None
        Datasets of the spots group.
    attrs : dict or None
        Attributes of the spots group.

    Returns
    -------
    dict or None
        The spot annotation, or None when arrays is None.
    """
    if arrays is None:
        return None
    out = dict(arrays)
    for key in _SPOT_ATTRS:
        if attrs and key in attrs:
            out[key] = json.loads(_decoded(attrs[key]))
    return out


def read_summary(path: str | Path) -> ExperimentSummary:
    """Read an experiment summary eagerly, from BandSILo or raster SILo.

    Both layouts are read (/row_major 1 or 0); arrays come back in the
    README's dimension order. Unrecognized root groups are ignored. Paths are
    sorted by their numeric identity, not lexical order, and a path the file
    leaves out is not in paths. Parts a raster SILo file may lack are
    None or empty: z_depths (unknown depth), offlineZshifts (no
    axial motion estimate), user_rois (no annotations), the sources and
    act_im_peaks (no kept source), SNR, global_f (no frames).
    Raster SILo's own fields are read into the model's optional attributes
    (Source.f0_core, kinetic_score, kinetic_n_events,
    spot_id;
    PathSummary.rejected and spots; Visualizations.f0_im; the
    trial_alignment_* maps in FrameInfo; the root attributes in
    ExperimentSummary.attrs).
    Legacy missing optional traces remain None; without annotation metadata,
    ROI group presence retains its historical enabled/disabled meaning.

    Parameters
    ----------
    path : str or Path
        Path of the experiment_summary.h5 file.

    Returns
    -------
    ExperimentSummary
        The eager summary with one entry in paths per path group.
    """
    raw = load_struct_h5(path)
    names = sorted(
        (key for key in raw if key.startswith("Path") and key[4:].isdigit()),
        key=lambda key: int(key[4:]),
    )
    # The shared struct loader intentionally ignores attributes. Legacy files
    # used group presence alone to distinguish disabled/empty annotations.
    with h5py.File(path, "r") as f:
        annotation_enabled = {
            name: (
                bool(f[name]["user_rois"].attrs.get("annotation_enabled", True))
                if "user_rois" in f[name]
                else False
            )
            for name in names
        }
        spot_attrs = {
            name: (dict(f[f"{name}/sources/spots"].attrs) if f"{name}/sources/spots" in f else None)
            for name in names
        }
        attrs = {key: _decoded(value) for key, value in f.attrs.items()}
    paths = []
    for name in names:
        group = raw[name]
        sources = group.get("sources", {})
        rois = group.get("user_rois")
        assembled = {
            "Z_depths": group.get("Z_depths"),
            **sources.get("spatial", {}),
            **sources.get("temporal", {}),
            **group.get("frame_info", {}),
            **group.get("visualizations", {}),
            "global_f": group.get("global", {}).get("F"),
            "user_rois": rois,
            "annotation_enabled": annotation_enabled[name],
            "rejected": sources.get("rejected", {}),
            "spots": _spots(sources.get("spots"), spot_attrs[name]),
        }
        paths.append(_decode_path(assembled, int(name[4:]) - 1))
    return ExperimentSummary(paths=paths, params=raw.get("params"), attrs=attrs)
