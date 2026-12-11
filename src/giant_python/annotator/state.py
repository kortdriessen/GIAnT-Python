"""The annotator's editable state: the ROIs.

The state is a JSON-serializable dict::

    {
        "version": 1,
        "paths": [
            {"rois": [{"kind": "soma", "label": "soma1", "points": [[x, y], ...]}, ...]},
            ...,
        ],
    }

paths has one entry per imaging path, in order. A ROI is a polygon
with points [x, y] (column, row) in image coordinates in which
pixel (r, c) covers [c, c + 1) x [r, r + 1); in memory and on the
page they are canvas coordinates
(:class:`~giant_python.annotator.session.PathData`), in the file the
anchor trial's (:mod:`.files`). kind is

* 'soma': SILo seeds no sources inside and extracts a trace (the label
  contains soma in any case, which is how SILo recognizes a soma);
* 'roi': SILo extracts a trace.

An optional mask_id associates a restored polygon with its original
ROI on the same path, even if the editor renames or reorders it.

Earlier versions also kept exclusion zones (ROIs of kind 'exclude')
and marks of bad trials (trials). They did not improve source finding
and were removed; :func:`clean_state` drops them from an old state.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

STATE_VERSION = 1
KINDS = ("soma", "roi")
_REMOVED_KINDS = ("exclude",)  # exclusion zones of earlier versions
_PREFIX = {"soma": "soma", "roi": "roi"}
_DEFAULT = re.compile(r"(soma|roi)\d+", re.IGNORECASE)
MAX_POINTS = 2000
MAX_TEXT = 500


def empty_state(n_paths: int) -> dict:
    """Return a state without annotations for n_paths paths.

    Parameters
    ----------
    n_paths : int
        The number of imaging paths.

    Returns
    -------
    dict
        The empty state, with one ROI-less entry per path.
    """
    return {
        "version": STATE_VERSION,
        "paths": [{"rois": []} for _ in range(n_paths)],
    }


def _label(kind: str, label: object, taken: set) -> str:
    """Return a ROI's label, unlike every label in taken (lower case).

    The given label is kept if it is free. A soma's label that does not say
    so gets soma in front (SILo knows a soma by its label). Without a
    label, or when a default label such as soma1 is taken, the next
    free default of the kind is used (soma1, roi2);
    another taken label gets a number after it.

    Parameters
    ----------
    kind : str
        The ROI's kind, 'soma' or 'roi'.
    label : object
        The requested label (None or empty for none); converted with str.
    taken : set
        The labels already in use (lower case).

    Returns
    -------
    str
        The unique label.
    """
    text = str(label or "").strip()[:MAX_TEXT]
    if kind == "soma" and text and "SOMA" not in text.upper():
        text = f"soma {text}"
    if text and text.lower() not in taken:
        return text
    if text and not _DEFAULT.fullmatch(text):
        k = 2
        while f"{text} {k}".lower() in taken:
            k += 1
        return f"{text} {k}"
    k = 1
    while f"{_PREFIX[kind]}{k}" in taken:
        k += 1
    return f"{_PREFIX[kind]}{k}"


def _points(raw: object) -> list | None:
    """Return polygon points as a list of [x, y] floats.

    Parameters
    ----------
    raw : object
        The points as received, array-like of [x, y] pairs.

    Returns
    -------
    list or None
        The points rounded to three decimals, or None if they do
        not make a polygon.
    """
    try:
        pts = np.asarray(raw, np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if pts.shape[0] < 3 or pts.shape[0] > MAX_POINTS:
        return None
    if not np.isfinite(pts).all():
        return None
    return [[round(float(x), 3), round(float(y), 3)] for x, y in pts]


def clean_state(obj: object, n_paths: int, *, reserved_labels: Iterable[str] = ()) -> dict:
    """Return a state made valid.

    Unknown fields are dropped (among them the
    exclusion zones and trial marks of earlier versions), labels fitted to
    their kind and made unique over the whole session (so that a soma of
    one path is never taken for a soma of the other).

    Parameters
    ----------
    obj : dict
        A state as the page sends it or as a file holds it.
    n_paths : int
        The session's paths.
    reserved_labels : iterable of str
        Labels of stored ROIs that the editor cannot display.

    Returns
    -------
    dict
        The cleaned state.

    Raises
    ------
    ValueError
        If obj is not a dict or a ROI has an unknown kind.
    """
    if not isinstance(obj, dict):
        raise ValueError("the annotation state must be an object")
    out = empty_state(n_paths)
    paths = obj.get("paths") or []
    taken = {label.lower() for label in reserved_labels}
    for d in range(min(n_paths, len(paths))):
        mask_ids = set()
        for roi in (paths[d] or {}).get("rois") or []:
            kind = str(roi.get("kind", "roi"))
            if kind in _REMOVED_KINDS:
                continue
            if kind not in KINDS:
                raise ValueError(f"unknown ROI kind {kind!r}")
            pts = _points(roi.get("points"))
            if pts is None:
                continue
            label = str(roi.get("label") or "")
            if kind == "roi" and "SOMA" in label.upper():
                kind = "soma"  # SILo would treat it as one
            label = _label(kind, label, taken)
            taken.add(label.lower())
            entry = {"kind": kind, "label": label, "points": pts}
            mask_id = roi.get("mask_id")
            if type(mask_id) is int and mask_id > 0 and mask_id not in mask_ids:
                entry["mask_id"] = mask_id
                mask_ids.add(mask_id)
            out["paths"][d]["rois"].append(entry)
    return out


def polygon_mask(points: npt.ArrayLike, shape: tuple) -> np.ndarray:
    """Return the pixels whose centres lie inside a polygon.

    Parameters
    ----------
    points : array-like, (vertices, 2)
        [x, y] in image coordinates (pixel (r, c) covers
        [c, c + 1) x [r, r + 1), so its centre is at
        (c + 0.5, r + 0.5)).
    shape : (rows, cols)
        The image's size; the polygon is clipped to it.

    Returns
    -------
    ndarray of bool, (rows, cols)
    """
    from skimage.draw import polygon

    pts = np.asarray(points, np.float64).reshape(-1, 2)
    mask = np.zeros(tuple(int(s) for s in shape), bool)
    if pts.shape[0] >= 3 and mask.size:
        rr, cc = polygon(pts[:, 1] - 0.5, pts[:, 0] - 0.5, mask.shape)
        mask[rr, cc] = True
    return mask


def mask_outline(mask: np.ndarray) -> list | None:
    """Return a polygon around the largest connected part of a mask.

    Parameters
    ----------
    mask : np.ndarray
        The mask, (rows, cols); converted to bool.

    Returns
    -------
    list or None
        The polygon as [x, y] image coordinates; None for an empty mask.
    """
    from skimage.measure import find_contours

    m = np.asarray(mask, bool)
    if not m.any():
        return None
    padded = np.pad(m, 1).astype(np.float32)
    contours = find_contours(padded, 0.5)
    if not contours:
        return None
    best = max(contours, key=len)
    # contour points are (row, col) of pixel centres in the padded image
    pts = np.column_stack([best[:, 1] - 1 + 0.5, best[:, 0] - 1 + 0.5])
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    step = max(1, math.ceil(len(pts) / 200))
    pts = pts[::step]
    return None if len(pts) < 3 else pts.tolist()
