"""Reading and writing the annotator's ``annotations.h5``.

The file is GIAnT-MATLAB's (``saveAnnotationsH5.m``, schema 2), which
GIAnT-MATLAB's and GIAnT-Python's SILo read: per path ``Path<n>`` with
``dr``, ``fn`` (the stem of the registered trial the ROIs are drawn in:
the annotator's anchor trial), ``n_rois`` and ``roi_###`` groups with
``type``, ``label``, ``mask`` and ``position``. Soma and plain ROIs go
there, as polygons.

What those readers do not know is kept in a group ``/annotator`` that they
ignore (both look only at root groups named ``Path<n>`` or ``DMD<n>``):

* ``/annotator/state_json``: the whole state (:mod:`.state`) with the
  polygons in each path's anchor-trial coordinates and the anchor's stem,
  so that a later session restores it exactly;
* ``/annotator/Path<n>/zone_###`` (``label``, ``mask``, ``position``) and
  ``/annotator/Path<n>/exclusion_mask`` (their union): the exclusion
  zones, in the anchor trial's frame like the ROIs;
* ``/annotator/excluded_trials``: uint8, MATLAB size paths x trials, 1
  where a trial is marked bad on a path.

Arrays are stored column-major and strings as UTF-16 code units, as
MATLAB's ``h5write`` does. A file that was not written by the annotator
is copied to ``annotations.h5.before-annotator`` before it is replaced.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from ..extraction.raster.annotations import (
    _text,
    annotation_trial,
    read_annotations,
)
from .session import AnnotatorSession, PathData
from .state import (
    clean_state,
    empty_state,
    excluded_trials,
    mask_outline,
    polygon_mask,
)

SCHEMA_VERSION = 2  # GIAnT-MATLAB's annotationsSchemaVersion
GROUP = "annotator"
FILE_VERSION = 1


def _chars(text: str) -> np.ndarray:
    """A string as MATLAB's ``1 x n`` uint16 character codes."""
    codes = np.frombuffer(str(text).encode("utf-16-le"), dtype="<u2")
    return codes.reshape(-1, 1)


def _matlab(a: np.ndarray) -> np.ndarray:
    """An array as MATLAB's ``h5write`` stores it (column-major)."""
    a = np.asarray(a)
    return np.ascontiguousarray(a.T) if a.ndim >= 2 else a


def _scalar(value, dtype) -> np.ndarray:
    """A MATLAB ``1 x 1`` value."""
    return np.array([[value]], dtype=dtype)


def _mask(group: h5py.Group, name: str, mask: np.ndarray) -> None:
    """A mask as MATLAB's uint8 array, deflated (masks are mostly zero;
    MATLAB's and h5py's readers inflate it unasked)."""
    group.create_dataset(
        name,
        data=_matlab(np.asarray(mask).astype(np.uint8)),
        compression="gzip",
        compression_opts=1,
    )


def anchor_stems(path, n_paths: int) -> list:
    """The trial each path's annotations are drawn in, from an existing
    file: the annotator's saved anchors, else ``Path<n>/fn``; empty
    strings without a file."""
    out = [""] * n_paths
    if path is None or not Path(path).exists():
        return out
    with h5py.File(path, "r") as f:
        saved = _saved_state(f)
        for d in range(n_paths):
            if saved is not None:
                entries = saved.get("paths") or []
                if d < len(entries) and entries[d].get("anchor_fn"):
                    out[d] = str(entries[d]["anchor_fn"])
                    continue
            if f"Path{d + 1}/fn" in f:
                out[d] = _text(f, f"Path{d + 1}/fn")
    return out


def _saved_state(f: h5py.File) -> Optional[dict]:
    """The annotator's state stored in an open file, if any."""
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


def _anchor_points(points, data: PathData, stem: str) -> list:
    """Points of the trial called ``stem`` as canvas points (through the
    anchor if that trial is not in the session)."""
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


def read_state(path, session: AnnotatorSession) -> dict:
    """The state of an existing ``annotations.h5``, in canvas coordinates.

    A file written by the annotator gives back what was saved. Another
    file (GIAnT-MATLAB's) gives its ROIs as polygons (``position`` if
    stored, else the outline of the mask) and no zones or marks.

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
    n_paths, n_trials = session.n_paths, session.n_trials
    if path is None or not Path(path).exists():
        return empty_state(n_paths)
    with h5py.File(path, "r") as f:
        saved = _saved_state(f)
    state = empty_state(n_paths)
    if saved is not None:
        entries = saved.get("paths") or []
        for d in range(min(n_paths, len(entries))):
            data = session.path(d)
            stem = str(entries[d].get("anchor_fn") or "")
            for roi in entries[d].get("rois") or []:
                moved = dict(roi)
                moved["points"] = _anchor_points(
                    roi.get("points") or [], data, stem
                )
                state["paths"][d]["rois"].append(moved)
        state["trials"] = saved.get("trials") or {}
        return clean_state(state, n_paths, n_trials)
    for entry in read_annotations(path):
        d = entry.path - 1
        if not 0 <= d < n_paths:
            continue
        data = session.path(d)
        for roi in entry.rois:
            if roi.position is not None and np.size(roi.position) >= 6:
                # images.roi [x, y], one-based pixel centres
                pts = np.asarray(roi.position, np.float64).reshape(-1, 2)
                pts = pts - 0.5
            else:
                pts = mask_outline(roi.mask)
            if pts is None:
                continue
            state["paths"][d]["rois"].append(
                {
                    "kind": "soma" if roi.is_soma else "roi",
                    "label": roi.label,
                    "points": _anchor_points(pts, data, entry.fn),
                }
            )
    return clean_state(state, n_paths, n_trials)


def _write_roi(group: h5py.Group, label: str, pts, shape) -> None:
    """One polygon in MATLAB's ROI layout: ``pts`` are ``[x, y]`` image
    coordinates of the anchor trial, ``shape`` its frame size."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    group["type"] = _chars("polygon")
    group["label"] = _chars(label)
    _mask(group, "mask", polygon_mask(pts, shape))
    # zero-based [row, col] of pixel centres (coords_zero_indexed = 1)
    group["position"] = _matlab(
        np.column_stack([pts[:, 1] - 0.5, pts[:, 0] - 0.5])
    )


def write_annotations(path, session: AnnotatorSession, state: dict) -> Path:
    """Write the state as ``annotations.h5`` (see the module docstring).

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
    n_paths, n_trials = session.n_paths, session.n_trials
    state = clean_state(state, n_paths, n_trials)
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup_foreign(path)
    saved = {"version": state["version"], "paths": [], "trials": {}}
    saved["trials"] = state["trials"]
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with h5py.File(tmp, "w") as f:
        f["row_major"] = _scalar(0, np.uint8)
        f["coords_zero_indexed"] = _scalar(1, np.uint8)
        f["schema_version"] = _scalar(SCHEMA_VERSION, np.uint32)
        extra = f.create_group(GROUP)
        extra.attrs["file_version"] = FILE_VERSION
        extra.attrs["written"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        for d in range(n_paths):
            data = session.path(d)
            stem = data.stems[data.anchor]
            shape = tuple(int(s) for s in data.frame_shape[data.anchor])
            g = f.create_group(f"Path{d + 1}")
            g["dr"] = _chars(str(session.moco_dir))
            g["fn"] = _chars(stem)
            x = extra.create_group(f"Path{d + 1}")
            x["fn"] = _chars(stem)
            union = np.zeros(shape, bool)
            n_roi = n_zone = 0
            rois = []
            for roi in state["paths"][d]["rois"]:
                pts = data.canvas_to_trial(roi["points"], data.anchor)
                rois.append(
                    {
                        "kind": roi["kind"],
                        "label": roi["label"],
                        "points": np.round(pts, 3).tolist(),
                    }
                )
                if roi["kind"] == "exclude":
                    n_zone += 1
                    z = x.create_group(f"zone_{n_zone:03d}")
                    _write_roi(z, roi["label"], pts, shape)
                    union |= polygon_mask(pts, shape)
                else:
                    n_roi += 1
                    _write_roi(
                        g.create_group(f"roi_{n_roi:03d}"),
                        roi["label"],
                        pts,
                        shape,
                    )
            g["n_rois"] = _scalar(n_roi, np.uint32)
            x["n_zones"] = _scalar(n_zone, np.uint32)
            _mask(x, "exclusion_mask", union)
            saved["paths"].append({"anchor_fn": stem, "rois": rois})
        extra["excluded_trials"] = _matlab(
            excluded_trials(state, n_paths, n_trials).astype(np.uint8)
        )
        extra.create_dataset(
            "state_json",
            data=json.dumps(saved),
            dtype=h5py.string_dtype("utf-8"),
        )
    os.replace(tmp, path)
    return path


def _backup_foreign(path: Path) -> None:
    """Copy an existing file that the annotator did not write aside, once
    (``<name>.before-annotator``; with a time stamp if that exists)."""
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
        backup = path.with_name(
            f"{path.name}.before-annotator-{time.strftime('%Y%m%d-%H%M%S')}"
        )
    shutil.copy2(path, backup)


def read_exclusions(path, n_paths: int, n_trials: int) -> tuple:
    """What the annotator adds to a file, for the pipeline.

    Parameters
    ----------
    path : str, Path or None
        ``annotations.h5``.
    n_paths, n_trials : int
        The session's paths and trials.

    Returns
    -------
    excluded : ndarray of bool, (paths, trials)
        Trials marked bad (all False without the annotator's group).
    masks : list of (ndarray of bool or None)
        Each path's exclusion mask in its annotation trial's frame
        (rows x cols); None where the file has none.
    """
    excluded = np.zeros((n_paths, n_trials), bool)
    masks: list = [None] * n_paths
    if path is None or not Path(path).exists():
        return excluded, masks
    with h5py.File(path, "r") as f:
        if GROUP not in f:
            return excluded, masks
        g = f[GROUP]
        if "excluded_trials" in g:
            grid = np.asarray(g["excluded_trials"][()]).T.astype(bool)
            if grid.shape == excluded.shape:
                excluded = grid
        for d in range(n_paths):
            name = f"Path{d + 1}/exclusion_mask"
            if name in g:
                m = np.asarray(g[name][()]).T.astype(bool)
                masks[d] = m if m.any() else None
    return excluded, masks
