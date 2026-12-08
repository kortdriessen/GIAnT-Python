"""Reading and writing the annotator's annotations.h5.

The file is GIAnT-MATLAB's (saveAnnotationsH5.m, schema 2), which
GIAnT-MATLAB's and GIAnT-Python's SILo read: per path Path<n> with
dr, fn (the stem of the registered trial the ROIs are drawn in:
the annotator's anchor trial), n_rois and roi_### groups with
type, label, mask and position. Soma and plain ROIs go
there, as polygons.

What those readers do not know is kept in a group /annotator that they
ignore (both look only at root groups named Path<n> or DMD<n>):

* /annotator/state_json: the whole state (:mod:`.state`) with the
  polygons in each path's anchor-trial coordinates and the anchor's stem,
  so that a later session restores it exactly;
* /annotator/Path<n>/fn: the anchor trial's stem, including for paths
  that have yet to be annotated (Path<n>/fn is empty).

Arrays are stored column-major and strings as UTF-16 code units, as
MATLAB's h5write does. A file that was not written by the annotator
is copied to annotations.h5.before-annotator before it is replaced.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from ..extraction.raster.annotations import (
    _text,
    annotation_trial,
    read_annotations,
)
from .session import AnnotatorSession, PathData
from .state import KINDS, _points, clean_state, empty_state, mask_outline, polygon_mask

SCHEMA_VERSION = 2  # GIAnT-MATLAB's annotationsSchemaVersion
GROUP = "annotator"
FILE_VERSION = 2


def _chars(text: str) -> np.ndarray:
    """Return a string as MATLAB's 1 x n uint16 character codes.

    Parameters
    ----------
    text : str
        The string.

    Returns
    -------
    np.ndarray
        The uint16 character codes, as a column.
    """
    codes = np.frombuffer(str(text).encode("utf-16-le"), dtype="<u2")
    return codes.reshape(-1, 1)


def _matlab(a: np.ndarray) -> np.ndarray:
    """Return an array as MATLAB's h5write stores it (column-major).

    Parameters
    ----------
    a : np.ndarray
        The array.

    Returns
    -------
    np.ndarray
        The array, transposed and contiguous if it has two or more dimensions.
    """
    a = np.asarray(a)
    return np.ascontiguousarray(a.T) if a.ndim >= 2 else a


def _scalar(value: float, dtype: npt.DTypeLike) -> np.ndarray:
    """Return a MATLAB 1 x 1 value.

    Parameters
    ----------
    value : float
        The value.
    dtype : dtype-like
        The array's data type.

    Returns
    -------
    np.ndarray
        The value as a 1 x 1 array.
    """
    return np.array([[value]], dtype=dtype)


def _mask(group: h5py.Group, name: str, mask: np.ndarray) -> None:
    """Write a mask as MATLAB's uint8 array, deflated.

    Masks are mostly zero; MATLAB's and h5py's readers inflate it unasked.

    Parameters
    ----------
    group : h5py.Group
        The group to write to.
    name : str
        The dataset's name.
    mask : np.ndarray
        The mask.
    """
    group.create_dataset(
        name,
        data=_matlab(np.asarray(mask).astype(np.uint8)),
        compression="gzip",
        compression_opts=1,
    )


def anchor_stems(path: str | Path | None, n_paths: int) -> list[str]:
    """Return the trial each path's annotations are drawn in, from an existing file.

    The trial is the annotator's saved anchor, else Path<n>/fn; empty
    strings without a file.

    Parameters
    ----------
    path : str, Path or None
        The file, if any.
    n_paths : int
        The number of paths.

    Returns
    -------
    list of str
        The stem of each path's anchor trial; empty where unknown.
    """
    out = [""] * n_paths
    if path is None or not Path(path).exists():
        return out
    with h5py.File(path, "r") as f:
        entries = (_saved_state(f) or {}).get("paths") or []
        for d in range(n_paths):
            entry = (entries[d] or {}) if d < len(entries) else {}
            group = _path_group(f, d)
            out[d] = (
                entry.get("anchor_fn")
                or _text(f, f"{GROUP}/Path{d + 1}/fn")
                or (_text(group, "fn") if group is not None else "")
            )
    return out


def _saved_state(f: h5py.File) -> dict | None:
    """Return the annotator's state stored in an open file, if any.

    Parameters
    ----------
    f : h5py.File
        The open file.

    Returns
    -------
    dict or None
        The state; None if the file has none or it cannot be read.
    """
    name = f"{GROUP}/state_json"
    if name not in f:
        return None
    raw = f[name][()]
    raw = raw.decode() if isinstance(raw, bytes) else str(raw)
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _path_group(f: h5py.File, d: int) -> h5py.Group | None:
    """Return the public HDF5 group for a zero-based path, including legacy names.

    Parameters
    ----------
    f : h5py.File
        The open file.
    d : int
        The zero-based path.

    Returns
    -------
    h5py.Group or None
        The group Path<d + 1> (or legacy DMD<d + 1>); None if absent.
    """
    return f.get(f"Path{d + 1}", f.get(f"DMD{d + 1}"))


def _anchor_points(points: npt.ArrayLike, data: PathData, stem: str) -> list:
    """Return points of the trial called stem as canvas points.

    A trial that is not in the session goes through the anchor.

    Parameters
    ----------
    points : array-like
        The [x, y] points in the frame of the trial called stem.
    data : PathData
        The path's data.
    stem : str
        The stem of the trial the points are drawn in.

    Returns
    -------
    list
        The points as canvas [x, y] points.
    """
    trial = annotation_trial(stem, data.stems) if stem else None
    if trial is None or not data.present[trial]:
        if stem:
            warnings.warn(
                f"path {data.path}: the annotations' trial {stem!r} is not "
                "in the session; its ROIs are placed as drawn in the "
                f"anchor trial {data.stems[data.anchor]!r}"
            )
        trial = data.anchor
    return data.trial_to_canvas(points, trial).tolist()


def read_state(path: str | Path | None, session: AnnotatorSession) -> dict:
    """Return the state of an existing annotations.h5, in canvas coordinates.

    A file written by the annotator gives back what was saved. Another
    file (GIAnT-MATLAB's) gives its ROIs as polygons (position if
    stored, else the outline of the mask).

    Parameters
    ----------
    path : str, Path or None
        The file; None or a missing file gives an empty state.
    session : AnnotatorSession
        The session, whose paths' canvases place the polygons.

    Returns
    -------
    dict
        A cleaned state (:func:`~giant_python.annotator.state.clean_state`).
    """
    return _read_state_and_labels(path, session)[0]


def _read_state_and_labels(
    path: str | Path | None, session: AnnotatorSession
) -> tuple[dict, list[str]]:
    """Read the editable state and reserve labels of undisplayed ROIs.

    Parameters
    ----------
    path : str, Path or None
        The file; None or a missing file gives an empty state.
    session : AnnotatorSession
        The session, whose paths' canvases place the polygons.

    Returns
    -------
    state : dict
        The editable state.
    labels : list of str
        The labels of the ROIs kept outside the editor.
    """
    if path is None or not Path(path).exists():
        return empty_state(session.n_paths), []
    with h5py.File(path, "r") as f:
        state, _, hidden = _read_existing(f, session, _saved_state(f))
        return state, _reserved_labels(hidden)


def _reserved_labels(hidden: dict) -> list[str]:
    """Return the labels already used by the ROIs kept outside the editor.

    Parameters
    ----------
    hidden : dict
        The HDF5 ROI groups kept outside the editor, by path.

    Returns
    -------
    list of str
        Their labels.
    """
    return [_text(roi, "label") for rois in hidden.values() for roi in rois]


def _read_existing(
    f: h5py.File | None, session: AnnotatorSession, saved: dict | None
) -> tuple[dict, dict, dict]:
    """Read editable polygons and references to their original HDF5 ROIs.

    Parameters
    ----------
    f : h5py.File or None
        The open file; None gives an empty state.
    session : AnnotatorSession
        The session, whose paths' canvases place the polygons.
    saved : dict or None
        The annotator's saved state in the file, if any.

    Returns
    -------
    state : dict
        The editable state.
    sources : dict
        The original HDF5 ROI group for each (path, mask_id).
    hidden : dict
        The HDF5 ROI groups kept outside the editor, by path.
    """
    n_paths = session.n_paths
    state = empty_state(n_paths)
    sources, hidden = {}, {}
    if f is None:
        return state, sources, hidden
    entries = (saved or {}).get("paths") or []
    legacy = saved is not None and f[GROUP].attrs.get("file_version", 1) < 2
    foreign = None
    for d in range(n_paths):
        data = session.path(d)
        group = _path_group(f, d)
        if group is None:
            continue
        n = int(group["n_rois"][()].item()) if "n_rois" in group else 0
        original = [group.get(f"roi_{i:03d}") for i in range(1, n + 1)]
        if data is None:
            hidden[d] = [g for g in original if g is not None]
            continue
        rois = state["paths"][d]["rois"]
        hidden[d] = []
        entry = entries[d] if d < len(entries) else None
        if entry is not None:
            stem = str(entry.get("anchor_fn") or "")
            polygons = [r for r in entry.get("rois") or [] if r.get("kind", "roi") in KINDS]
            for i, roi in enumerate(polygons):
                moved = dict(roi)
                moved["points"] = _anchor_points(roi.get("points") or [], data, stem)
                if legacy and i < n:
                    moved["mask_id"] = i + 1
                mask_id = moved.get("mask_id")
                if mask_id is not None and i < n and original[i] is not None:
                    sources[d, mask_id] = original[i]
                rois.append(moved)
            hidden[d] = [g for g in original[len(polygons) :] if g is not None]
            continue
        if foreign is None:
            foreign = {e.path: e for e in read_annotations(f.filename)}
        entry = foreign.get(d + 1)
        if entry is None:
            continue
        for i, roi in enumerate(entry.rois):
            pts = None
            if roi.position is not None and np.size(roi.position) >= 6:
                # images.roi [x, y], one-based pixel centres
                pts = _points(np.asarray(roi.position) - 0.5)
            if pts is None:
                pts = mask_outline(roi.mask)
            if pts is None:
                if original[i] is not None:
                    hidden[d].append(original[i])
                continue
            rois.append({
                "kind": "soma" if roi.is_soma else "roi",
                "label": roi.label,
                "points": _anchor_points(pts, data, entry.fn),
                "mask_id": i + 1,
            })
            if original[i] is not None:
                sources[d, i + 1] = original[i]
    state = clean_state(state, n_paths, reserved_labels=_reserved_labels(hidden))
    return state, sources, hidden


def _write_roi(
    group: h5py.Group,
    label: str,
    pts: npt.ArrayLike,
    shape: tuple[int, int],
    mask: np.ndarray | None = None,
    zero_indexed: bool = True,
) -> None:
    """Write one polygon in MATLAB's ROI layout.

    Parameters
    ----------
    group : h5py.Group
        The ROI's group.
    label : str
        The ROI's label.
    pts : array-like
        [x, y] image coordinates of the anchor trial.
    shape : tuple of int
        The anchor trial's frame size.
    mask : np.ndarray or None
        The ROI's mask; drawn from the polygon if None.
    zero_indexed : bool
        Whether the coordinates are zero-based.
    """
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    group["type"] = _chars("polygon")
    group["label"] = _chars(label)
    _mask(group, "mask", polygon_mask(pts, shape) if mask is None else mask)
    pos = pts[:, ::-1] - 0.5 if zero_indexed else pts + 0.5
    group["position"] = _matlab(pos)


def write_annotations(path: str | Path, session: AnnotatorSession, state: dict) -> Path:
    """Write the state as annotations.h5 (see the module docstring).

    Parameters
    ----------
    path : str or Path
        The file to write; an existing file is replaced at once (and
        first copied aside if the annotator did not write it).
    session : AnnotatorSession
        The session; every path's data is needed.
    state : dict
        The state in canvas coordinates.

    Returns
    -------
    Path
        The file.
    """
    path = Path(path)
    n_paths = session.n_paths
    anchors = anchor_stems(path, n_paths)
    for d, stem in enumerate(anchors):
        session.path(d, stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        _write_file(tmp, path, session, state, anchors)
        _backup_foreign(path)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _write_file(
    tmp: Path, path: Path, session: AnnotatorSession, state: dict, anchors: list[str]
) -> None:
    """Build the replacement file, preserving masks in their original frame.

    Parameters
    ----------
    tmp : Path
        The file to write.
    path : Path
        The existing file (if any), whose masks are preserved.
    session : AnnotatorSession
        The session; every path's data is needed.
    state : dict
        The state in canvas coordinates.
    anchors : list of str
        The stem of each path's anchor trial.

    Raises
    ------
    ValueError
        If a path's annotation trial is unavailable, or a ROI crosses the
        anchor frame or covers no pixels.
    """
    previous = h5py.File(path, "r") if path.exists() else nullcontext()
    with previous as old, h5py.File(tmp, "w") as f:
        old_saved = _saved_state(old) if old is not None else None
        old_state, sources, hidden = _read_existing(old, session, old_saved)
        state = clean_state(state, session.n_paths, reserved_labels=_reserved_labels(hidden))
        saved = {"version": state["version"], "paths": []}
        legacy = old_saved is not None and old[GROUP].attrs.get("file_version", 1) < 2
        zero = old is None or (
            "coords_zero_indexed" in old and bool(old["coords_zero_indexed"][()].item())
        )
        f["row_major"] = _scalar(0, np.uint8)
        f["coords_zero_indexed"] = _scalar(zero, np.uint8)
        f["schema_version"] = _scalar(SCHEMA_VERSION, np.uint32)
        extra = f.create_group(GROUP)
        extra.attrs["file_version"] = FILE_VERSION
        extra.attrs["written"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        for d in range(session.n_paths):
            data = session.path(d)
            prior = _path_group(old, d) if old is not None else None
            name = f"Path{d + 1}"
            x = extra.create_group(name)
            before = old_state["paths"][d]["rois"]
            current = state["paths"][d]["rois"]
            uneditable = hidden.get(d, [])
            fn = _text(prior, "fn") if prior is not None else ""
            trial = annotation_trial(fn, data.stems) if data and fn else None
            missing_anchor = fn and (trial is None or not data.present[trial])
            if data is None or ((before or uneditable) and missing_anchor):
                if data is not None and current != before:
                    raise ValueError(f"path {d + 1}: annotation trial {fn!r} is unavailable")
                if prior is not None:
                    old.copy(prior, f, name=name)
                    if legacy and not (before or uneditable) and "fn" in f[name]:
                        del f[name]["fn"]
                else:
                    f.create_group(name)["n_rois"] = _scalar(0, np.uint32)
                x["fn"] = _chars(anchors[d])
                saved["paths"].append(None)
                continue
            trial = data.anchor if trial is None or missing_anchor else trial
            stem = data.stems[trial]
            shape = data.frame_shape[trial]
            x["fn"] = _chars(stem)
            g = f.create_group(name)
            g["dr"] = _chars(str(session.moco_dir))
            annotated = bool(current or uneditable or (fn and (before or not legacy)))
            g["fn"] = _chars(stem if annotated else "")
            old_points = {r.get("mask_id"): r["points"] for r in before}
            rois = []
            for i, roi in enumerate(current, 1):
                pts = data.canvas_to_trial(roi["points"], trial)
                mask_id = roi.get("mask_id")
                source = sources.get((d, mask_id))
                key = f"roi_{i:03d}"
                if source is not None and old_points.get(mask_id) == roi["points"]:
                    old.copy(source, g, name=key)
                    if _text(g[key], "label") != roi["label"]:
                        if "label" in g[key]:
                            del g[key]["label"]
                        g[key]["label"] = _chars(roi["label"])
                else:
                    label = f"path {d + 1}: ROI {roi['label']!r}"
                    if (pts < 0).any() or (pts > shape[::-1]).any():
                        raise ValueError(
                            f"{label} crosses the anchor frame. Move it inside the dashed outline."
                        )
                    mask = polygon_mask(pts, shape)
                    if not mask.any():
                        raise ValueError(f"{label} covers no pixels.")
                    _write_roi(
                        g.create_group(key),
                        roi["label"],
                        pts,
                        shape,
                        mask,
                        zero,
                    )
                rois.append(dict(roi, points=np.round(pts, 3).tolist()))
            for i, roi_group in enumerate(uneditable, len(rois) + 1):
                old.copy(roi_group, g, name=f"roi_{i:03d}")
            g["n_rois"] = _scalar(len(rois) + len(uneditable), np.uint32)
            saved["paths"].append({"anchor_fn": stem, "rois": rois})
        extra.create_dataset(
            "state_json",
            data=json.dumps(saved),
            dtype=h5py.string_dtype("utf-8"),
        )


def _backup_foreign(path: Path) -> None:
    """Copy an existing file that the annotator did not write aside, once.

    The copy is <name>.before-annotator (with a time stamp if that exists).

    Parameters
    ----------
    path : Path
        The file about to be replaced.
    """
    if not path.exists():
        return
    try:
        with h5py.File(path, "r") as f:
            if GROUP in f:
                return
    except OSError:
        pass  # not readable as HDF5: keep a copy all the same
    backup = path.with_name(path.name + ".before-annotator")
    if backup.exists():
        backup = path.with_name(f"{path.name}.before-annotator-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, backup)
