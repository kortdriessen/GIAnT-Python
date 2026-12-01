"""The annotator's editable state: ROIs, exclusion zones and trial marks.

The state is a JSON-serializable dict::

    {"version": 1,
     "paths": [{"rois": [{"kind": "soma", "label": "soma1",
                          "points": [[x, y], ...]}, ...]}, ...],
     "trials": {"12": {"paths": [1, 2], "reasons": ["dim"], "note": ""}}}

``paths`` has one entry per imaging path, in order. A ROI is a polygon
with ``points`` ``[x, y]`` (column, row) in image coordinates in which
pixel ``(r, c)`` covers ``[c, c + 1) x [r, r + 1)``; in memory and on the
page they are canvas coordinates
(:class:`~giant_python.annotator.session.PathData`), in the file the
anchor trial's (:mod:`.files`). ``kind`` is

* ``'soma'``: SILo seeds no sources inside and extracts a trace (the label
  contains ``soma`` in any case, which is how SILo recognizes a soma);
* ``'roi'``: SILo extracts a trace;
* ``'exclude'``: an exclusion zone, to be left out of source finding.

``trials`` maps a one-based trial number to the one-based paths on which
the trial is marked bad, with reasons and a note.
"""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np

STATE_VERSION = 1
KINDS = ("soma", "roi", "exclude")
REASONS = ("dim", "blurry / focus", "motion", "artifact", "other")
_PREFIX = {"soma": "soma", "roi": "roi", "exclude": "exclude"}
_DEFAULT = re.compile(r"(soma|roi|exclude)\d+", re.IGNORECASE)
MAX_POINTS = 2000
MAX_TEXT = 500


def empty_state(n_paths: int) -> dict:
    """A state without annotations for ``n_paths`` paths."""
    return {
        "version": STATE_VERSION,
        "paths": [{"rois": []} for _ in range(n_paths)],
        "trials": {},
    }


def _label(kind: str, label, taken: set) -> str:
    """A ROI's label, unlike every label in ``taken`` (lower case).

    The given label is kept if it is free. A soma's label that does not say
    so gets ``soma`` in front (SILo knows a soma by its label). Without a
    label, or when a default label such as ``soma1`` is taken, the next
    free default of the kind is used (``soma1``, ``roi2``, ``exclude1``);
    another taken label gets a number after it.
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


def _points(raw) -> Optional[list]:
    """Polygon points as a list of ``[x, y]`` floats, or None if they do
    not make a polygon."""
    try:
        pts = np.asarray(raw, np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if pts.shape[0] < 3 or pts.shape[0] > MAX_POINTS:
        return None
    if not np.isfinite(pts).all():
        return None
    return [[round(float(x), 3), round(float(y), 3)] for x, y in pts]


def clean_state(obj, n_paths: int, n_trials: int) -> dict:  # noqa: C901
    """A state made valid: unknown fields dropped, labels fitted to their
    kind and made unique over the whole session (so that a soma of one
    path is never taken for a soma of the other), marks limited to
    existing trials and paths.

    Parameters
    ----------
    obj : dict
        A state as the page sends it or as a file holds it.
    n_paths, n_trials : int
        The session's paths and trials.

    Returns
    -------
    dict
        The cleaned state.

    Raises
    ------
    ValueError
        If ``obj`` is not a dict or a ROI has an unknown kind.
    """
    if not isinstance(obj, dict):
        raise ValueError("the annotation state must be an object")
    out = empty_state(n_paths)
    paths = obj.get("paths") or []
    taken: set = set()  # of the whole session: no two ROIs share a label
    for d in range(min(n_paths, len(paths))):
        for roi in (paths[d] or {}).get("rois") or []:
            kind = str(roi.get("kind", "roi"))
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
            out["paths"][d]["rois"].append(
                {"kind": kind, "label": label, "points": pts}
            )
    for key, mark in (obj.get("trials") or {}).items():
        try:
            t = int(key)
        except (TypeError, ValueError):
            continue
        if not 1 <= t <= n_trials or not isinstance(mark, dict):
            continue
        which = sorted(
            {
                int(p)
                for p in mark.get("paths") or []
                if isinstance(p, (int, float))
                and not isinstance(p, bool)
                and math.isfinite(p)
                and 1 <= int(p) <= n_paths
            }
        )
        reasons = [
            str(r)[:MAX_TEXT] for r in mark.get("reasons") or [] if str(r)
        ]
        note = str(mark.get("note") or "")[:MAX_TEXT]
        if which:
            out["trials"][str(t)] = {
                "paths": which,
                "reasons": reasons,
                "note": note,
            }
    return out


def excluded_trials(state: dict, n_paths: int, n_trials: int) -> np.ndarray:
    """The trial marks as a grid: True where a trial is marked bad on a
    path, shape ``(paths, trials)``."""
    grid = np.zeros((n_paths, n_trials), bool)
    for key, mark in state.get("trials", {}).items():
        t = int(key) - 1
        for p in mark.get("paths", []):
            if 0 <= p - 1 < n_paths and 0 <= t < n_trials:
                grid[p - 1, t] = True
    return grid


def polygon_mask(points, shape: tuple) -> np.ndarray:
    """The pixels whose centres lie inside a polygon.

    Parameters
    ----------
    points : array-like, (vertices, 2)
        ``[x, y]`` in image coordinates (pixel ``(r, c)`` covers
        ``[c, c + 1) x [r, r + 1)``, so its centre is at
        ``(c + 0.5, r + 0.5)``).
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


def mask_outline(mask: np.ndarray) -> Optional[list]:
    """A polygon around the largest connected part of a mask, as ``[x, y]``
    image coordinates; None for an empty mask."""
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
    step = max(1, int(math.ceil(len(pts) / 200)))
    pts = pts[::step]
    return None if len(pts) < 3 else pts.tolist()
