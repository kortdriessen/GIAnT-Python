"""What the spine viewer shows, read from spine_summary files.

A :class:`SpineStore` holds one or more products (spine_summary_*.h5)
and the marks file. Products are read lazily and again when they change on
disk, so a rerun of giant spine readout shows up on the page's next
request. The per-trial images are read per image and kept in a small
cache, with what the views derive from them:

* **image** view: each trial divided by its median over the pixels that
  have a value in every trial (bleach-normalized), or their mean;
* **change** view (spineViewer.m): the normalized trials blurred with
  a 0.7 px Gaussian that ignores NaN; a trial's change against the mean of
  all trials or against the trial before it (in the same block of
  consecutive acquisition numbers), and for the mean, the last block
  against the earlier ones (one block: the second half against the first);
  with a brightness that follows the mean image and saturates at the 75th
  percentile of the pixels near sources, so that dim pixels fade;
* **activity**: the run's activity image as a robust z-score (median and
  MAD, as source detection sets its threshold).

Marks (spine_marks.csv: Path, Source, Label, Note, Row0, Col0, Updated)
belong to a position in the consensus frame and attach to the nearest
source within 2.5 px, so marks made on one run show on another run of the
same session.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import h5py
import numpy as np

from ..product import FORMAT, read_roiset
from ..rois import MARK_COLUMNS, RoiSet, nearest, read_marks, write_marks

_T = TypeVar("_T")

MARK_LABELS = ("Growing", "Shrinking", "Unsure", "Not a spine")
MARK_RADIUS = 2.5
CROP_HALF = 9
BLUR_SIGMA = 0.7
NEAR_PX = 4.0
# MAD of a normal variable, in SDs (as source detection's threshold)
_MAD_NORMAL = 0.6741891400433162


def _decode(v: object) -> str:
    """Convert a string attribute to str.

    Returns
    -------
    str
        v decoded if it is bytes, else str(v).
    """
    return v.decode() if isinstance(v, bytes) else str(v)


def _nanmean(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """``nanmean`` without the warning for all-NaN slices (NaN there).

    Returns
    -------
    np.ndarray
        The mean of a along axis, ignoring NaN.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def blur_nan(img: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Gaussian blur that ignores NaN (normalized convolution).

    With MATLAB imgaussfilt's radius ceil(2 sigma); NaN stays NaN.

    Returns
    -------
    np.ndarray
        The blurred image (float32), NaN where img is NaN.
    """
    from scipy.ndimage import gaussian_filter

    m = np.isfinite(img)
    a = np.where(m, img, 0.0).astype(np.float64)
    trunc = math.ceil(2 * sigma) / sigma
    num = gaussian_filter(a, sigma, mode="nearest", truncate=trunc)
    den = gaussian_filter(m.astype(np.float64), sigma, mode="nearest", truncate=trunc)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~m] = np.nan
    return out.astype(np.float32)


def robust_z(img: np.ndarray) -> np.ndarray:
    """(x - median) / (MAD / 0.674) over the finite pixels.

    Returns
    -------
    np.ndarray
        The z-scored image (float32); all NaN when img has no finite pixel.
    """
    v = img[np.isfinite(img)]
    if v.size == 0:
        return np.full(img.shape, np.nan, np.float32)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) / _MAD_NORMAL
    return ((img - med) / (mad if mad > 0 else 1.0)).astype(np.float32)


def late_trials(blocks: np.ndarray) -> np.ndarray:
    """Select the 'late' trials of the mean's change view.

    The last block of consecutive acquisition numbers, or with one block the
    second half.

    Returns
    -------
    np.ndarray
        Boolean mask over the trials, True for the late ones.
    """
    blocks = np.asarray(blocks)
    if blocks.size and blocks.max() > blocks.min():
        return blocks == blocks.max()
    return np.arange(blocks.size) >= blocks.size // 2


def trial_blocks_of(acquisition: np.ndarray) -> np.ndarray:
    """Blocks of consecutive acquisition numbers (as the trend tests).

    Returns
    -------
    np.ndarray
        The block number of each trial.
    """
    from ..trends import trial_blocks

    return trial_blocks(acquisition)


def _nbytes(val: object) -> int:
    """Bytes of the arrays in a cached value (an array or a dict of them).

    Returns
    -------
    int
        The total size in bytes (0 for any other value).
    """
    if isinstance(val, np.ndarray):
        return int(val.nbytes)
    if isinstance(val, dict):
        return sum(_nbytes(v) for v in val.values())
    return 0


class _Lru:
    """A least-recently-used cache bounded by the bytes of its arrays.

    A value being made is made once, and concurrent requests for it wait for
    it. The newest value is always kept, even when it alone exceeds the
    budget.
    """

    def __init__(self, max_bytes: int) -> None:
        """Keep values up to max_bytes in total."""
        self.max_bytes = int(max_bytes)
        self.d: OrderedDict = OrderedDict()
        self.sizes: dict = {}
        self.lock = threading.Lock()
        self.making: dict = {}

    def _hit(self, key: Hashable) -> tuple[bool, Any]:
        """Return (True, value) if key is cached (call with the lock).

        Returns
        -------
        tuple[bool, Any]
            Whether key is cached, and its value (None when it is not).
        """
        if key in self.d:
            self.d.move_to_end(key)
            return True, self.d[key]
        return False, None

    def get(self, key: Hashable, make: Callable[[], _T]) -> _T:
        """Return the value of key, made with make() if absent.

        Returns
        -------
        _T
            The cached or newly made value.
        """
        with self.lock:
            hit, val = self._hit(key)
            if hit:
                return val
            # one lock per key being made, kept (counted) until every
            # request using it is done, so that no second lock can appear
            # for the same key while one is in use
            entry = self.making.get(key)
            if entry is None:
                entry = self.making[key] = [threading.Lock(), 0]
            entry[1] += 1
        try:
            with entry[0]:
                with self.lock:
                    hit, val = self._hit(key)
                if hit:
                    return val
                val = make()
                with self.lock:
                    self.d[key] = val
                    self.sizes[key] = _nbytes(val)
                    self.d.move_to_end(key)
                    while len(self.d) > 1 and (sum(self.sizes.values()) > self.max_bytes):
                        old, _ = self.d.popitem(last=False)
                        self.sizes.pop(old, None)
                return val
        finally:
            with self.lock:
                entry[1] -= 1
                if entry[1] == 0 and self.making.get(key) is entry:
                    del self.making[key]

    def clear(self) -> None:
        """Forget everything."""
        with self.lock:
            self.d.clear()
            self.sizes.clear()


class SpineProduct:
    """One spine_summary file, re-read when it changes on disk.

    The small groups (trials, ROIs, readouts, normalized sizes, trends,
    activity) are read at once; the per-trial images per request.
    """

    def __init__(
        self, path: str | Path, name: str | None = None, cache_bytes: int = 2 * 1024**3
    ) -> None:
        """Open path (checked for the format)."""
        self.file = Path(path)
        self.name = name or self.file.stem
        self._mtime = None
        self._small: dict = {}
        self._lock = threading.Lock()
        # normalized and blurred stacks of every image of a typical session
        # (780125: 6 images x 2 views x 42 MB) fit in the default 2 GB
        self._cache = _Lru(cache_bytes)
        # bumped when the file is read again: cache keys carry it, so a
        # result computed from the old file is never served for the new
        self._gen = 0
        self.small()

    def small(self) -> dict:
        """Return the product without its images, re-read if the file changed.

        Returns
        -------
        dict
            The product's attrs and paths (small groups by path number).
        """
        mt = self.file.stat().st_mtime_ns
        with self._lock:
            if mt != self._mtime:
                self._small = self._read_small()
                self._gen += 1
                self._cache.clear()
                self._mtime = mt
            return self._small

    def _read_small(self) -> dict:
        """Read everything but the per-trial images.

        Returns
        -------
        dict
            attrs (run directory, creation time, code and format versions, settings,
            report) and paths, each path's small groups by path number.

        Raises
        ------
        ValueError
            If the file is not a spine_summary file.
        """
        out: dict = {"paths": {}}
        with h5py.File(self.file, "r") as f:
            if f.attrs.get("format") != FORMAT:
                raise ValueError(f"{self.file} is not a spine_summary file")
            a = {k: f.attrs[k] for k in f.attrs}
            out["attrs"] = {
                "run_dir": _decode(a.get("run_dir", "")),
                "created": _decode(a.get("created", "")),
                "code_version": _decode(a.get("code_version", "")),
                "format_version": int(a.get("format_version", 0)),
                "settings": json.loads(_decode(a.get("settings", "{}"))),
                "report": json.loads(_decode(a.get("report", "{}"))),
            }
            for key in f:
                if key.startswith("Path"):
                    out["paths"][int(key[4:])] = self._read_path(f[key])
        return out

    @staticmethod
    def _read_path(g: h5py.Group) -> dict:
        """One path's small groups.

        Returns
        -------
        dict
            shape, activity_channel, primary_image, trials, images,
            valid, rois, readout, normalized, activity, trends and
            reference.
        """
        shape = (int(g.attrs["rows"]), int(g.attrs["cols"]))
        prim = g.attrs.get("primary_image")
        p: dict = {
            "shape": shape,
            "activity_channel": int(g.attrs.get("activity_channel", 1)),
            "primary_image": None if prim is None else _decode(prim),
            "trials": {k: g["trials"][k][()] for k in g["trials"]},
            "images": {},
            "valid": g["valid"][()].astype(bool),
        }
        for name, d in g.get("images", {}).items():
            at = {}
            for k, v in d.attrs.items():
                if isinstance(v, np.ndarray):
                    at[k] = v.tolist()
                elif isinstance(v, (bytes, str)):
                    at[k] = _decode(v)
                else:
                    at[k] = v.item() if hasattr(v, "item") else v
            p["images"][name] = at
        rois = g.get("rois", {})
        p["rois"] = {k: read_roiset(rois[k], shape) for k in rois}
        for grp in ("readout", "normalized", "activity"):
            p[grp] = {s: {k: g[grp][s][k][()] for k in g[grp][s]} for s in g.get(grp, {})}
        p["trends"] = {
            s: {
                name: dict({k: t[k][()] for k in t}, attrs=dict(t.attrs))
                for name, t in g["trends"][s].items()
            }
            for s in g.get("trends", {})
        }
        p["reference"] = {k: g["reference"][k][()] for k in g.get("reference", {})}
        return p

    def path(self, n: int) -> dict:
        """Path n's small groups.

        Returns
        -------
        dict
            The small groups of Path n (see :meth:`_read_path`).

        Raises
        ------
        LookupError
            If the product has no Path n.
        """
        paths = self.small()["paths"]
        if n not in paths:
            raise LookupError(f"{self.name} has no Path{n}")
        return paths[n]

    # ---- images and what the views derive from them ----
    def _stack(self, n: int, image: str) -> np.ndarray:
        """Read a per-trial image stack (float32).

        Returns
        -------
        np.ndarray
            The stack of Path n's image, one slice per trial.

        Raises
        ------
        LookupError
            If Path n has no such image.
        """
        with h5py.File(self.file, "r") as f:
            key = f"Path{n}/images/{image}"
            if key not in f:
                raise LookupError(f"Path{n} has no image {image}")
            return f[key][()].astype(np.float32)

    def normalized(self, n: int, image: str) -> dict:
        """Path n's image stack, each trial divided by its median, and their mean.

        The median is over the pixels with a value in every trial that has
        values, and the mean is of those trials (stack, mean,
        medians, trials).

        Returns
        -------
        dict
            stack, mean, medians and trials, as described above.
        """

        def make() -> dict[str, np.ndarray]:
            """Read and normalize.

            Returns
            -------
            dict[str, np.ndarray]
                stack (normalized trials), mean, medians and trials (the
                trials with values).
            """
            st = self._stack(n, image)
            has = np.isfinite(st.reshape(st.shape[0], -1)).any(axis=1)
            trials = np.flatnonzero(has)
            common = (
                np.isfinite(st[trials]).all(axis=0) if trials.size else np.zeros(st.shape[1:], bool)
            )
            med = np.full(st.shape[0], np.nan, np.float32)
            for t in trials:
                v = st[t][common]
                if v.size:
                    med[t] = np.median(v)
            with np.errstate(invalid="ignore", divide="ignore"):
                norm = st / med[:, None, None]
            norm[~has] = np.nan
            with np.errstate(invalid="ignore"):
                mean = (
                    _nanmean(norm[trials], axis=0)
                    if trials.size
                    else np.full(st.shape[1:], np.nan, np.float32)
                )
            return {
                "stack": norm.astype(np.float32),
                "mean": mean.astype(np.float32),
                "medians": med,
                "trials": trials,
            }

        self.small()
        return self._cache.get((self._gen, "norm", n, image), make)

    def change_prep(self, n: int, image: str) -> dict:
        """Return the change views' inputs.

        The blurred normalized trials, their mean, the brightness and the
        trials with values (blurred, mean, brightness, trials).

        Returns
        -------
        dict
            blurred, mean, brightness and trials, as described above.
        """

        def make() -> dict[str, np.ndarray]:
            """Blur and set the brightness.

            Returns
            -------
            dict[str, np.ndarray]
                blurred (float32), mean, brightness (0 to 1) and trials.
            """
            nz = self.normalized(n, image)
            st = nz["stack"]
            blurred = np.stack([blur_nan(st[t]) for t in range(st.shape[0])])
            with np.errstate(invalid="ignore"):
                mean = (
                    _nanmean(blurred[nz["trials"]], axis=0)
                    if nz["trials"].size
                    else np.full(st.shape[1:], np.nan, np.float32)
                )
            b = np.sqrt(np.maximum(mean, 0))
            b[~np.isfinite(mean)] = np.nan
            near = self.near_sources(n) & np.isfinite(b)
            ref = b[near] if near.any() else b[np.isfinite(b)]
            top = np.percentile(ref, 75) if ref.size else 1.0
            bright = np.minimum(b / (top if top > 0 else 1.0), 1.0)
            bright[~np.isfinite(bright)] = 0
            return {
                "blurred": blurred.astype(np.float32),
                "mean": mean.astype(np.float32),
                "brightness": bright.astype(np.float32),
                # kept here, so that change() needs no second cache entry
                # (the two could evict each other for large sessions)
                "trials": nz["trials"],
            }

        self.small()
        return self._cache.get((self._gen, "change", n, image), make)

    def near_sources(self, n: int) -> np.ndarray:
        """Pixels within 4 px of a source's centre.

        Returns
        -------
        np.ndarray
            Boolean (rows, cols) mask, True within 4 px of a source.
        """
        p = self.path(n)
        h, w = p["shape"]
        out = np.zeros((h, w), bool)
        rs = p["rois"].get("sources")
        if rs is None:
            return out
        rr, cc = np.mgrid[0:h, 0:w]
        for r0, c0 in zip(rs.rows, rs.cols):
            if not (np.isfinite(r0) and np.isfinite(c0)):
                continue
            r1, r2 = int(max(0, r0 - NEAR_PX)), int(min(h, r0 + NEAR_PX + 1))
            c1, c2 = int(max(0, c0 - NEAR_PX)), int(min(w, c0 + NEAR_PX + 1))
            sub = (rr[r1:r2, c1:c2] - r0) ** 2 + (cc[r1:r2, c1:c2] - c0) ** 2
            out[r1:r2, c1:c2] |= sub <= NEAR_PX**2
        return out

    def blocks(self, n: int) -> np.ndarray:
        """Blocks of consecutive acquisition numbers of all trials.

        Returns
        -------
        np.ndarray
            The block number of each trial.
        """
        return trial_blocks_of(self.path(n)["trials"]["acquisition"])

    def change(self, n: int, image: str, trial: int, vs: str) -> np.ndarray:
        """(2, rows, cols): the relative change and the brightness.

        The change is NaN where there is none. trial -1: the late trials
        against the earlier ones; vs 'average' or 'previous'.

        Returns
        -------
        np.ndarray
            Float32 (2, rows, cols): the relative change, then the brightness.
        """
        cp = self.change_prep(n, image)
        bl = cp["blurred"]
        trials = cp["trials"]
        blocks = self.blocks(n)
        with np.errstate(invalid="ignore", divide="ignore"):
            if trial < 0:
                late = late_trials(blocks[trials])
                a = _nanmean(bl[trials[late]], axis=0)
                b = _nanmean(bl[trials[~late]], axis=0)
                c = a / b - 1
            elif vs == "previous":
                prev = trial - 1
                if prev >= 0 and blocks[prev] == blocks[trial]:
                    c = bl[trial] / bl[prev] - 1
                else:
                    c = np.full(bl.shape[1:], np.nan, np.float32)
            else:
                c = bl[trial] / cp["mean"] - 1
        c = np.where(np.isfinite(cp["mean"]), c, np.nan)
        return np.stack([c, cp["brightness"]]).astype(np.float32)

    def field(self, n: int, image: str, trial: int, view: str, vs: str) -> np.ndarray:
        """Return the field image of a view: (layers, rows, cols) float32.

        view 'image' (one layer: the normalized trial, or their mean
        for trial -1), 'change' (two layers, :meth:`change`) or
        'activity' (one layer: the run's activity image as a robust z;
        image and trial are ignored).

        Returns
        -------
        np.ndarray
            The field image of the view, float32 (layers, rows, cols).

        Raises
        ------
        LookupError
            If view is 'activity' and Path n has no activity image.
        """
        if view == "activity":
            act = self.path(n)["reference"].get("act_im")
            if act is None:
                raise LookupError(f"Path{n} has no activity image")
            return robust_z(np.asarray(act, np.float32))[None]
        if view == "change":
            return self.change(n, image, trial, vs)
        nz = self.normalized(n, image)
        img = nz["mean"] if trial < 0 else nz["stack"][trial]
        return img[None].astype(np.float32)


class SpineStore:
    """The products and marks behind the viewer's API."""

    def __init__(
        self,
        products: Iterable[tuple[str | None, str | Path]],
        marks: str | Path | None = None,
        crop_half: int = CROP_HALF,
    ) -> None:
        """products: (name or None, file) pairs; marks: the marks CSV.

        The marks CSV is created on the first mark; None: no marks.
        """
        self.products = [SpineProduct(f, name) for name, f in products]
        names = [p.name for p in self.products]
        if len(set(names)) != len(names):
            for i, p in enumerate(self.products):
                p.name = f"{i + 1}: {p.name}"
        self.marks_path = Path(marks) if marks else None
        self.crop_half = int(crop_half)
        self._marks_lock = threading.Lock()

    def product(self, i: int) -> SpineProduct:
        """Return the i-th product.

        Returns
        -------
        SpineProduct
            The product at index i.

        Raises
        ------
        LookupError
            If i is not the index of a product.
        """
        if not 0 <= i < len(self.products):
            raise LookupError(f"no product {i}")
        return self.products[i]

    # ---- metadata and per-source data ----
    def meta(self) -> dict:
        """Products, paths, images and trend tests (JSON).

        Returns
        -------
        dict
            products (per product: index, name, file, run directory, creation time,
            settings, notes and per-path metadata), marks_file (or None),
            mark_labels and crop_half.
        """
        out = []
        for i, pr in enumerate(self.products):
            sm = pr.small()
            paths = {}
            for n, p in sorted(sm["paths"].items()):
                tr = p["trials"]
                paths[n] = {
                    "shape": list(p["shape"]),
                    "acquisition": tr["acquisition"].tolist(),
                    "used": tr.get("used", np.ones(len(tr["acquisition"]))).astype(bool).tolist(),
                    "blocks": pr.blocks(n).tolist(),
                    "images": [
                        {
                            "name": k,
                            "covers": a.get("covers", ""),
                            "source": a.get("source", ""),
                        }
                        for k, a in p["images"].items()
                    ],
                    "normalized": sorted(
                        k for k in p["normalized"].get("sources", {}) if k != "ok"
                    ),
                    "trends": sorted(p["trends"].get("sources", {})),
                    "n_sources": len(p["rois"].get("sources", [])),
                    "n_user": len(p["rois"].get("user", [])),
                    "activity_channel": p["activity_channel"],
                    "primary_image": p.get("primary_image"),
                    "has_activity_image": "act_im" in p["reference"],
                }
            out.append({
                "index": i,
                "name": pr.name,
                "file": str(pr.file),
                "run_dir": sm["attrs"]["run_dir"],
                "created": sm["attrs"]["created"],
                "settings": sm["attrs"]["settings"],
                "notes": sm["attrs"]["report"].get("notes", []),
                "paths": paths,
            })
        return {
            "products": out,
            "marks_file": str(self.marks_path) if self.marks_path else None,
            "mark_labels": list(MARK_LABELS),
            "crop_half": self.crop_half,
        }

    def sources(self, i: int, n: int) -> dict:
        """Path n's sources.

        Positions, normalized sizes per image, trend tests, activity and marks
        (JSON, (trials, sources) arrays as lists of rows).

        Returns
        -------
        dict
            n (source count), ids, rows, cols, n_pixels, align_px,
            ok, normalized, trends, activity and marks; all empty when
            the path has no sources.
        """
        p = self.product(i).path(n)
        rs = p["rois"].get("sources")
        if rs is None:
            # no sources: the same fields, empty, so that the page loads
            return {
                "n": 0,
                "ids": [],
                "rows": [],
                "cols": [],
                "n_pixels": [],
                "align_px": [],
                "ok": [],
                "normalized": {},
                "trends": {},
                "activity": {},
                "marks": {"by_source": {}, "unattached": 0},
            }
        norm = p["normalized"].get("sources", {})
        trends = {}
        for name, t in p["trends"].get("sources", {}).items():
            trends[name] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in t.items()
                if k != "attrs"
            }
            trends[name]["attrs"] = {
                k: (v.item() if hasattr(v, "item") else v) for k, v in t["attrs"].items()
            }
        return {
            "n": len(rs),
            "ids": rs.ids.tolist(),
            "rows": rs.rows.tolist(),
            "cols": rs.cols.tolist(),
            "n_pixels": p["readout"].get("sources", {}).get("n_pixels", np.zeros(len(rs))).tolist(),
            # summaries before format 4 have no window-motion column
            "align_px": p["readout"]
            .get("sources", {})
            .get("align_px", np.full(len(rs), np.nan))
            .tolist(),
            "ok": norm.get("ok", np.zeros(len(rs), bool)).tolist(),
            "normalized": {k: v.tolist() for k, v in norm.items() if k != "ok"},
            "trends": trends,
            "activity": {k: v.tolist() for k, v in p["activity"].get("sources", {}).items()},
            "marks": self.marks_for(i, n),
        }

    def roi(self, i: int, n: int, k: int) -> dict:
        """Source k's window around its centre.

        Weights and the pixels the windows are restricted to, on a 2 h + 1
        square grid whose top-left pixel is origin (pixels outside the
        frame: weight 0, not valid).

        Returns
        -------
        dict
            id, row, col, origin (top-left pixel of the window), size
            (2 h + 1), weights and valid (0/1), as lists of rows.

        Raises
        ------
        LookupError
            If the path has no source k.
        """
        p = self.product(i).path(n)
        rs = p["rois"]["sources"]
        if not 0 <= k < len(rs):
            raise LookupError(f"no source {k}")
        hw = self.crop_half
        r0, c0 = _centre(rs.rows[k], rs.cols[k])
        w = rs.image(k)
        out_w = _crop(w, r0, c0, hw, 0.0)
        valid = _crop(p["valid"].astype(np.float64), r0, c0, hw, 0.0)
        return {
            "id": int(rs.ids[k]),
            "row": float(rs.rows[k]),
            "col": float(rs.cols[k]),
            "origin": [r0 - hw, c0 - hw],
            "size": 2 * hw + 1,
            "weights": np.round(out_w, 6).tolist(),
            "valid": (valid > 0).astype(int).tolist(),
        }

    def crops(self, i: int, n: int, k: int, image: str, view: str, vs: str) -> np.ndarray:
        """Source k's crops of an image: (layers, 1 + trials, s, s).

        The mean first (for the change view the late against the early
        trials), then each trial (NaN where it has no value).

        Returns
        -------
        np.ndarray
            Float32 (layers, 1 + trials, s, s) crops (2 layers for the change view, else 1).

        Raises
        ------
        LookupError
            If the path has no source k.
        """
        pr = self.product(i)
        p = pr.path(n)
        rs = p["rois"]["sources"]
        if not 0 <= k < len(rs):
            raise LookupError(f"no source {k}")
        hw = self.crop_half
        r0, c0 = _centre(rs.rows[k], rs.cols[k])
        n_t = len(p["trials"]["acquisition"])
        layers = 2 if view == "change" else 1
        s = 2 * hw + 1
        out = np.full((layers, n_t + 1, s, s), np.nan, np.float32)
        # each frame is cropped as it is made: only the tiles are kept
        for j, t in enumerate([-1] + list(range(n_t))):
            if view == "change":
                frame = pr.change(n, image, t, vs)
            else:
                frame = pr.field(n, image, t, "image", vs)
            for layer in range(layers):
                out[layer, j] = _crop(frame[layer], r0, c0, hw, np.nan)
        return out

    # ---- marks ----
    def _read_marks(self) -> list:
        """All marks in the file (none without one).

        Returns
        -------
        list
            The marks, each a dict of the marks file's columns; empty without a marks file.
        """
        if self.marks_path is None or not self.marks_path.is_file():
            return []
        return read_marks(self.marks_path)

    def marks_for(self, i: int, n: int) -> dict:
        """Path n's marks, attached to the product's sources.

        Per source index the label, note and time (the newest mark wins when
        two land on one source), and the marks with no source here.

        Returns
        -------
        dict
            by_source (source index to label, note and updated) and
            unattached, the number of marks with no source here.
        """
        p = self.product(i).path(n)
        rs = p["rois"].get("sources")
        mine = [m for m in self._read_marks() if m["Path"] == n]
        if not mine or rs is None:
            return {"by_source": {}, "unattached": len(mine)}
        k = nearest(
            rs,
            [m["Row0"] for m in mine],
            [m["Col0"] for m in mine],
            MARK_RADIUS,
        )
        by: dict = {}
        off = 0
        for m, s in zip(mine, k):
            if s < 0:
                off += 1
                continue
            cur = by.get(int(s))
            if cur is None or m.get("Updated", "") >= cur["updated"]:
                by[int(s)] = {
                    "label": m.get("Label", ""),
                    "note": m.get("Note", ""),
                    "updated": m.get("Updated", ""),
                }
        return {"by_source": by, "unattached": off}

    def set_mark(
        self,
        i: int,
        n: int,
        k: int,
        label: str | None,
        note: str,
        row: float | None = None,
        col: float | None = None,
    ) -> dict:
        """Mark source k, keyed by its position; returns the path's marks.

        label '' clears its marks; None keeps the label the source has,
        Unsure if none, and sets the note.

        row and col, when given, are the source's position as the
        caller has it: if source k is no longer there (the summary was
        rewritten with other sources), the mark is refused (ValueError)
        rather than put on another source.

        Returns
        -------
        dict
            The path's marks, as from :meth:`marks_for`.

        Raises
        ------
        ValueError
            If there is no marks file, label is not a known mark label, or the source has
            moved from the given row and col.
        LookupError
            If the path has no source k.
        """
        if self.marks_path is None:
            raise ValueError("no marks file (give --marks)")
        if label and label not in MARK_LABELS:
            raise ValueError(f"unknown mark {label!r}")
        p = self.product(i).path(n)
        rs = p["rois"]["sources"]
        if not 0 <= k < len(rs):
            raise LookupError(f"no source {k}")
        _check_position(rs, k, row, col)
        with self._marks_lock:
            marks = self._read_marks()
            here = [m for m in marks if m["Path"] == n]
            at = nearest(
                rs,
                [m["Row0"] for m in here],
                [m["Col0"] for m in here],
                MARK_RADIUS,
            )
            mine = [m for m, s in zip(here, at) if s == k]
            if label is None:
                label = _kept_label(mine)
            drop = {id(m) for m in mine}
            marks = [m for m in marks if id(m) not in drop]
            if label:
                marks.append({
                    "Path": n,
                    "Source": int(rs.ids[k]) + 1,
                    "Label": label,
                    "Note": note or "",
                    "Row0": float(rs.rows[k]),
                    "Col0": float(rs.cols[k]),
                    "Updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
            # by path, in the order written within it (stable), so that of
            # two marks with the same time the later one still wins
            marks.sort(key=lambda m: m["Path"])
            _write_marks_atomic(self.marks_path, marks)
        return self.marks_for(i, n)


def _check_position(rs: RoiSet, k: int, row: float | None, col: float | None) -> None:
    """Refuse (ValueError) a mark whose caller sees source k at another position.

    That is, at another position than the summary has it (the summary was
    rewritten).

    Raises
    ------
    ValueError
        If source k is not at the given row and col (to within 1e-3 pixel).
    """
    if row is None or col is None:
        return
    moved = np.hypot(float(rs.rows[k]) - float(row), float(rs.cols[k]) - float(col))
    if not moved <= 1e-3:
        raise ValueError(
            "the summary has changed since the page read its sources "
            "(source moved); reload the page and mark again"
        )


def _kept_label(marks: list) -> str:
    """Return the label a note alone keeps.

    The newest of a source's marks (the later row on equal times), Unsure
    without one.

    Returns
    -------
    str
        The label to keep.
    """
    label, best = "Unsure", None
    for m in marks:
        if best is None or m.get("Updated", "") >= best:
            best, label = m.get("Updated", ""), m["Label"]
    return label if label in MARK_LABELS else "Unsure"


def _centre(r: float, c: float) -> tuple:
    """Return the integer pixel nearest a centroid.

    Returns
    -------
    tuple
        The (row, column) pixel, rounded half up.
    """
    return int(np.floor(r + 0.5)), int(np.floor(c + 0.5))


def _crop(img: np.ndarray, r0: int, c0: int, hw: int, fill: float) -> np.ndarray:
    """Crop the 2 hw + 1 square of img centred on (r0, c0).

    fill is used outside the frame.

    Returns
    -------
    np.ndarray
        The float64 (2 hw + 1, 2 hw + 1) crop.
    """
    s = 2 * hw + 1
    out = np.full((s, s), fill, dtype=np.float64)
    h, w = img.shape
    r1, r2 = max(0, r0 - hw), min(h, r0 + hw + 1)
    c1, c2 = max(0, c0 - hw), min(w, c0 + hw + 1)
    if r1 < r2 and c1 < c2:
        out[r1 - (r0 - hw) : r2 - (r0 - hw), c1 - (c0 - hw) : c2 - (c0 - hw)] = img[r1:r2, c1:c2]
    return out


def _write_marks_atomic(path: Path, marks: list) -> None:
    """Write the marks through a temporary file in the same folder."""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        write_marks(tmp, marks)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


__all__ = [
    "MARK_COLUMNS",
    "MARK_LABELS",
    "SpineProduct",
    "SpineStore",
    "blur_nan",
    "late_trials",
    "robust_z",
]
