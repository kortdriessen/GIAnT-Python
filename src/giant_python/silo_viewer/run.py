"""A completed SILo run as ``giant silo-view`` reads it.

A run is a folder with ``experiment_summary.h5`` (directly or in
``source_extraction/``), as ``giant silo`` writes it. Everything the page
shows comes from that file; two more files add to it when they are there:
``per_trial_summary.h5`` (each source's SNR per trial) and the plan files
(``silo/plan/path<d>.h5``: the seeds that never became a source).

Images are returned as rows x columns of the consensus canvas, positions as
zero-based ``(row, col)``. Traces are read one source and channel at a time
(a whole path's traces are several gigabytes), so opening a run is quick.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from ..viewer.run import (
    _mat,
    _plan_file,
    _rc,
    _scalar,
    _vec,
    find_summaries,
    footprint_width,
)

TRACE_KINDS = ("dF_ls", "dF_denoised", "events", "F0", "F0_core")
"""Per-source traces of ``sources/temporal`` the page can ask for."""

ROI_KINDS = ("F", "Fsvd")
"""Per-ROI traces of ``user_rois``."""

SEED_STATUS = ("kept", "kinetics", "evidence", "unused")
"""What became of a seed: a saved source; removed by the kinetics test;
removed by the evidence test (``min_source_snr``,
``min_source_event_rate``); or never extracted (the plan dropped it)."""

_MAD = 1.4826022185056018


def is_run(folder) -> bool:
    """Whether ``folder`` holds a run's ``experiment_summary.h5`` (directly
    or in ``source_extraction/``)."""
    folder = Path(folder)
    return any(
        (d / "experiment_summary.h5").is_file()
        for d in (folder, folder / "source_extraction")
    )


def robust_z(image: np.ndarray):
    """An image in robust SDs above its median (the unit of ``peak_th``).

    Returns
    -------
    z : ndarray of float32
        ``(image - median) / (1.4826 MAD)`` over the finite pixels; only
        ``image - median`` when the MAD is 0 (an image that is 0 in most
        pixels has no robust SD).
    unit : {'sd', 'raw'}
    """
    a = np.asarray(image, np.float64)
    v = a[np.isfinite(a)]
    if not v.size:
        return a.astype(np.float32), "raw"
    med = float(np.median(v))
    sd = _MAD * float(np.median(np.abs(v - med)))
    if not sd > 1e-12:
        return (a - med).astype(np.float32), "raw"
    return ((a - med) / sd).astype(np.float32), "sd"


@dataclass
class PathData:
    """One imaging path of a run.

    Attributes
    ----------
    path : int
        One-based imaging path.
    shape : tuple of int
        ``(rows, cols)`` of the consensus canvas.
    mean, f0 : ndarray (channels, rows, cols) or None
        Mean image and F0 image of each channel (``f0`` is None in
        summaries written before it existed).
    act : ndarray (rows, cols)
        Combined activity image in robust SDs (see :func:`robust_z`).
    act_unit : {'sd', 'raw'}
    n_frames : ndarray of int (trials,)
        SILo's frames per trial (0: not analysed).
    discard : ndarray of bool (total frames,)
    seeds : list of dict
        Every seed (``row``, ``col``, ``status``, ``source`` and, for the
        removed ones, the tests' values); see :meth:`SiloRun.sources`.
    pixel, centroid : ndarray (n, 2)
        The saved sources' seed pixels and footprint centroids.
    snr, kinetic_score, kinetic_n_events : ndarray (n,)
    roi_labels : list of str
    roi_mask : ndarray of uint8 (rows, cols) or None
        0, or the one-based ROI covering the pixel (the last one where
        they overlap).
    """

    path: int
    shape: tuple
    mean: np.ndarray
    f0: Optional[np.ndarray]
    act: np.ndarray
    act_unit: str
    n_frames: np.ndarray
    discard: np.ndarray
    seeds: list
    pixel: np.ndarray
    centroid: np.ndarray
    snr: np.ndarray
    kinetic_score: np.ndarray
    kinetic_n_events: np.ndarray
    roi_labels: list
    roi_mask: Optional[np.ndarray]
    has_plan: bool = False
    _footprints: Optional[tuple] = field(default=None, repr=False)
    _trial_snr: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_sources(self) -> int:
        """Number of saved sources."""
        return int(self.pixel.shape[0])


class SiloRun:
    """A run's summaries, read path by path when first used.

    Parameters
    ----------
    run_dir : str or Path
        The run folder (or the folder holding ``experiment_summary.h5``).

    Attributes
    ----------
    run_dir, summaries : Path
        The folder given and the one holding the summaries.
    experiment, per_trial : Path
        The two summary files (``per_trial`` may not exist).
    paths : list of int
        The imaging paths in the summary (one-based).
    params : dict
        The run's scalar parameters (``params/*``).
    """

    def __init__(self, run_dir):
        """Find the summaries and read the paths and parameters."""
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.summaries = find_summaries(self.run_dir)
        self.experiment = self.summaries / "experiment_summary.h5"
        self.per_trial = self.summaries / "per_trial_summary.h5"
        self._lock = threading.RLock()
        self._paths: dict = {}
        with h5py.File(self.experiment, "r") as f:
            self.paths = sorted(
                int(k[4:])
                for k in f
                if k.startswith("Path")
                and k[4:].isdigit()
                and f"{k}/visualizations/act_im" in f
            )
            self.params = _read_params(f)
            self.attrs = {
                k: _scalar(f.attrs[k])
                for k in ("baseline_source", "baseline_mode")
                if k in f.attrs
            }
        if not self.paths:
            raise ValueError(
                f"{self.experiment}: no path with an activity image "
                "(not a raster SILo summary)"
            )

    # ------------------------------------------------------------ describe
    @property
    def analyze_hz(self) -> float:
        """Frame rate of the traces (``analyzeHz``; 200 without it)."""
        v = self.params.get("analyzeHz")
        return float(v) if isinstance(v, (int, float)) and v > 0 else 200.0

    @property
    def activity_channel(self) -> int:
        """One-based activity channel (``activityChannel``; 1 without)."""
        v = self.params.get("activityChannel")
        return int(v) if isinstance(v, (int, float)) and v >= 1 else 1

    def describe(self) -> dict:
        """What the page needs before any image: folders, parameters and,
        per path, sizes, counts and what the summary holds."""
        out = {
            "folder": str(self.run_dir),
            "summaries": str(self.summaries),
            "name": self.run_dir.name,
            "analyze_hz": self.analyze_hz,
            "activity_channel": self.activity_channel,
            "params": self.params,
            "attrs": self.attrs,
            "has_per_trial": self.per_trial.is_file(),
            "paths": [],
        }
        with h5py.File(self.experiment, "r") as f:
            for d in self.paths:
                g = f"Path{d}"
                act = f[f"{g}/visualizations/act_im"]
                mean = f[f"{g}/visualizations/mean_im"]
                temporal = f"{g}/sources/temporal"
                n_frames = np.asarray(
                    _mat(f, f"{g}/frame_info/trial_num_frames")
                ).ravel()
                n_roi = 0
                if f"{g}/user_rois/F" in f:
                    n_roi = int(f[f"{g}/user_rois/F"].shape[-1])
                out["paths"].append(
                    {
                        "path": d,
                        # h5py shows MATLAB's (rows, cols, ...) reversed
                        "shape": [int(act.shape[-2]), int(act.shape[-3])],
                        "channels": int(mean.shape[-1]),
                        "trials": int(n_frames.size),
                        "frames": int(n_frames.sum()),
                        "has_f0": f"{g}/visualizations/F0_im" in f,
                        "traces": [
                            k for k in TRACE_KINDS if f"{temporal}/{k}" in f
                        ],
                        "rois": n_roi,
                        "roi_traces": [
                            k for k in ROI_KINDS if f"{g}/user_rois/{k}" in f
                        ],
                        "has_plan": _plan_file(self.run_dir, self.summaries, d)
                        is not None,
                    }
                )
        return out

    # ---------------------------------------------------------------- path
    def path(self, d: int) -> PathData:
        """The data of path ``d`` (one-based), read once.

        Raises
        ------
        ValueError
            If the run has no such path.
        """
        d = int(d)
        if d not in self.paths:
            raise ValueError(f"the run has no path {d}")
        with self._lock:
            if d not in self._paths:
                self._paths[d] = self._read_path(d)
            return self._paths[d]

    def _read_path(self, d: int) -> PathData:
        """Read one path's images, frames, seeds and ROIs."""
        g = f"Path{d}"
        with h5py.File(self.experiment, "r") as f:
            act_raw = np.asarray(_mat(f, f"{g}/visualizations/act_im"))[0]
            shape = tuple(int(n) for n in act_raw.shape)
            mean = np.asarray(
                _mat(f, f"{g}/visualizations/mean_im"), np.float32
            )[:, 0]
            f0 = _mat(f, f"{g}/visualizations/F0_im")
            f0 = None if f0 is None else np.asarray(f0, np.float32)[:, 0]
            fi = f"{g}/frame_info"
            n_frames = (
                np.asarray(_mat(f, f"{fi}/trial_num_frames"))
                .ravel()
                .astype(int)
            )
            total = int(n_frames.sum())
            discard = _vec(_mat(f, f"{fi}/discard_frames"), total, 0)
            discard = np.nan_to_num(discard).astype(bool)
            centroid = _rc(_mat(f, f"{g}/sources/spatial/coords"))
            n = centroid.shape[0]
            pixel = _rc(_mat(f, f"{g}/visualizations/act_im_peaks"))
            if pixel.shape[0] != n:
                pixel = np.round(centroid)
            t = f"{g}/sources/temporal"
            snr = _vec(_mat(f, f"{t}/SNR"), n)
            score = _vec(_mat(f, f"{t}/kinetic_score"), n)
            n_ev = _vec(_mat(f, f"{t}/kinetic_n_events"), n)
            rejected = _read_rejected(f, f"{g}/sources/rejected")
            labels, mask = _read_rois(f, f"{g}/user_rois", shape)
        act, unit = robust_z(act_raw)
        plan = _plan_file(self.run_dir, self.summaries, d)
        plan_seeds = None if plan is None else _plan_seeds(plan)
        seeds = _seed_list(pixel, snr, score, n_ev, rejected, plan_seeds, act)
        return PathData(
            path=d,
            shape=shape,
            mean=mean,
            f0=f0,
            act=act,
            act_unit=unit,
            n_frames=n_frames,
            discard=discard,
            seeds=seeds,
            pixel=pixel,
            centroid=centroid,
            snr=snr,
            kinetic_score=score,
            kinetic_n_events=n_ev,
            roi_labels=labels,
            roi_mask=mask,
            has_plan=plan is not None,
        )

    # -------------------------------------------------------------- images
    def image(self, d: int, kind: str) -> np.ndarray:
        """An image of path ``d`` as float32 rows x cols.

        Parameters
        ----------
        d : int
        kind : str
            ``mean<c>`` or ``f0<c>`` (channel ``c``, one-based), ``act``
            (robust SDs) or ``rois`` (0, or the one-based ROI on the
            pixel).

        Raises
        ------
        ValueError
            For a kind or channel the run does not have.
        """
        p = self.path(d)
        if kind == "act":
            return p.act
        if kind == "rois":
            if p.roi_mask is None:
                raise ValueError("the run has no ROIs on this path")
            return p.roi_mask.astype(np.float32)
        for name, stack in (("mean", p.mean), ("f0", p.f0)):
            if kind.startswith(name) and kind[len(name) :].isdigit():
                if stack is None:
                    raise ValueError("the summary has no F0 image")
                c = int(kind[len(name) :]) - 1
                if not 0 <= c < stack.shape[0]:
                    raise ValueError(f"no channel {c + 1}")
                return stack[c]
        raise ValueError(f"unknown image kind {kind!r}")

    # ------------------------------------------------------------- sources
    def sources(self, d: int) -> dict:
        """The seeds and saved sources of path ``d`` for the page.

        Returns
        -------
        dict
            ``seeds``: every seed as ``row``, ``col`` (zero-based; the
            plan's sub-pixel position when the plan file is there),
            ``status`` (one of :data:`SEED_STATUS`), ``source`` (index of
            the saved source, or None), ``height`` (the activity image at
            the seed's pixel) and, for removed seeds, ``kinetic_score``,
            ``kinetic_n_events``, ``snr`` and ``event_rate``.
            ``sources``: per saved source ``row``, ``col`` (footprint
            centroid), ``seed`` (its pixel), ``snr``, ``kinetic_score``
            and ``kinetic_n_events``. ``counts``: seeds per status.
            ``act_unit``: the activity image's unit (``sd`` or ``raw``).
            ``rois``: the ROI labels.
        """
        p = self.path(d)
        src = [
            {
                "row": _num(p.centroid[i, 0]),
                "col": _num(p.centroid[i, 1]),
                "seed": [_num(p.pixel[i, 0]), _num(p.pixel[i, 1])],
                "snr": _num(p.snr[i]),
                "kinetic_score": _num(p.kinetic_score[i]),
                "kinetic_n_events": _num(p.kinetic_n_events[i]),
            }
            for i in range(p.n_sources)
        ]
        counts = {k: 0 for k in SEED_STATUS}
        for s in p.seeds:
            counts[s["status"]] += 1
        return {
            "path": d,
            "seeds": p.seeds,
            "sources": src,
            "counts": counts,
            "has_plan": p.has_plan,
            "act_unit": p.act_unit,
            "rois": p.roi_labels,
        }

    def footprints(self, d: int) -> tuple:
        """The saved sources' footprints of path ``d``, sparse.

        Returns
        -------
        ptr : ndarray of int32 (n + 1,)
            Source ``i``'s pixels are ``pix[ptr[i]:ptr[i + 1]]``.
        pix : ndarray of int32
            ``row * cols + col`` of each footprint pixel, ascending within
            a source.
        w : ndarray of float32
            The pixels' weights (``sources/spatial/profiles``).
        width : ndarray of float64 (n,)
            Each footprint's width in pixels
            (:func:`~giant_python.viewer.run.footprint_width`).
        """
        p = self.path(d)
        with self._lock:
            if p._footprints is None:
                p._footprints = self._read_footprints(d, p)
            return p._footprints

    def _read_footprints(self, d: int, p: PathData) -> tuple:
        """Read ``profiles`` once and keep its nonzero pixels."""
        rows, cols = p.shape
        n = p.n_sources
        ptr = np.zeros(n + 1, np.int32)
        pix, w = [], []
        width = np.full(n, np.nan)
        key = f"Path{d}/sources/spatial/profiles"
        with h5py.File(self.experiment, "r") as f:
            if n and key in f:
                prof = f[key]  # h5py: (cols, rows, 1, sources)
                for i in range(n):
                    img = np.asarray(prof[:, :, 0, i], np.float32).T
                    idx = np.flatnonzero(np.nan_to_num(img) > 0)
                    pix.append(idx.astype(np.int32))
                    w.append(img.ravel()[idx])
                    ptr[i + 1] = ptr[i] + idx.size
                    r0, c0 = p.pixel[i]
                    if np.isfinite(r0) and np.isfinite(c0):
                        ra = slice(max(0, int(r0) - 7), min(rows, int(r0) + 8))
                        ca = slice(max(0, int(c0) - 7), min(cols, int(c0) + 8))
                        width[i] = footprint_width(
                            img[ra, ca], r0 - ra.start, c0 - ca.start
                        )
        cat = np.concatenate
        return (
            ptr,
            cat(pix) if pix else np.zeros(0, np.int32),
            cat(w) if w else np.zeros(0, np.float32),
            width,
        )

    def source(self, d: int, i: int) -> dict:
        """One saved source's numbers: position, SNR, kinetics, footprint
        size and width and, with ``per_trial_summary.h5``, its SNR in each
        trial (None where the trial has none)."""
        p = self.path(d)
        i = self._index(i, p.n_sources, "source")
        ptr, _, _, width = self.footprints(d)
        out = {
            "id": i,
            "row": _num(p.centroid[i, 0]),
            "col": _num(p.centroid[i, 1]),
            "seed": [_num(p.pixel[i, 0]), _num(p.pixel[i, 1])],
            "snr": _num(p.snr[i]),
            "kinetic_score": _num(p.kinetic_score[i]),
            "kinetic_n_events": _num(p.kinetic_n_events[i]),
            "pixels": int(ptr[i + 1] - ptr[i]),
            "width": _num(width[i]),
            "trial_snr": None,
        }
        snr = self._trial_snr(d, p)
        if snr is not None and i < snr.shape[0]:
            out["trial_snr"] = [_num(v) for v in snr[i]]
        return out

    def _trial_snr(self, d: int, p: PathData):
        """``per_trial_SNR`` as (sources, trials), or None."""
        with self._lock:
            if p._trial_snr is None and self.per_trial.is_file():
                key = f"Path{d}/sources/temporal/per_trial_SNR"
                with h5py.File(self.per_trial, "r") as f:
                    if key in f:  # h5py: (sources, trials)
                        a = np.asarray(f[key][()], np.float64)
                        if a.ndim == 2 and a.shape[0] == p.n_sources:
                            p._trial_snr = a
            return p._trial_snr

    # -------------------------------------------------------------- traces
    def trace(self, d: int, kind: str, i: int, channel: int) -> np.ndarray:
        """One source's trace, float32 over the path's frames (the trials
        one after another).

        Parameters
        ----------
        d : int
        kind : str
            One of :data:`TRACE_KINDS`.
        i : int
            Saved source (zero-based).
        channel : int
            One-based channel.

        Raises
        ------
        ValueError
            For a trace, source or channel the run does not have.
        """
        if kind not in TRACE_KINDS:
            raise ValueError(f"unknown trace {kind!r}")
        return self._column(f"Path{d}/sources/temporal/{kind}", i, channel)

    def roi_trace(self, d: int, kind: str, i: int, channel: int) -> np.ndarray:
        """One ROI's trace (``F`` or ``Fsvd``), as :meth:`trace`."""
        if kind not in ROI_KINDS:
            raise ValueError(f"unknown ROI trace {kind!r}")
        return self._column(f"Path{d}/user_rois/{kind}", i, channel)

    @staticmethod
    def _index(i, n: int, what: str) -> int:
        """``i`` as an index below ``n``."""
        i = int(i)
        if not 0 <= i < n:
            raise ValueError(f"no {what} {i} (there are {n})")
        return i

    def trial_activity(
        self, d: int, trial: int, channel=None, kind: str = "dF_denoised"
    ) -> np.ndarray:
        """Every saved source's trace in one trial, float32 (frames,
        sources): what the page's movie multiplies the footprints by.

        Parameters
        ----------
        d : int
        trial : int
            Zero-based trial (one without frames gives an empty array).
        channel : int, optional
            One-based channel (default: the activity channel).
        kind : str
            One of :data:`TRACE_KINDS`.

        Raises
        ------
        ValueError
            For a trial, trace or channel the run does not have.
        """
        if kind not in TRACE_KINDS:
            raise ValueError(f"unknown trace {kind!r}")
        p = self.path(d)
        t = self._index(trial, p.n_frames.size, "trial")
        first = int(p.n_frames[:t].sum())
        frames = slice(first, first + int(p.n_frames[t]))
        if channel is None:
            channel = self.activity_channel
        key = f"Path{d}/sources/temporal/{kind}"
        return self._read(key, frames, channel, slice(None))

    def _column(self, key: str, i: int, channel: int) -> np.ndarray:
        """``dataset[:, channel - 1, i]`` of a (frames, channels, items)
        dataset."""
        return self._read(key, slice(None), channel, i)

    def _read(self, key: str, frames: slice, channel: int, item):
        """``dataset[frames, channel - 1, item]`` of a (frames, channels,
        items) dataset as float32. A contiguous dataset is read through a
        memory map: one column of it is a strided read that h5py does
        element by element."""
        if int(d := key[4 : key.index("/")]) not in self.paths:
            raise ValueError(f"the run has no path {d}")
        with h5py.File(self.experiment, "r") as f:
            if key not in f:
                raise ValueError(f"the summary has no {key}")
            ds = f[key]
            if not isinstance(item, slice):
                item = self._index(item, ds.shape[2], "item")
            c = self._index(int(channel) - 1, ds.shape[1], "channel")
            offset = ds.id.get_offset()
            plain = ds.dtype.kind == "f" and ds.dtype.isnative
            if offset is None or not plain:
                return np.asarray(ds[frames, c, item], np.float32)
            shape, dtype = ds.shape, ds.dtype
        mm = np.memmap(
            self.experiment, dtype=dtype, mode="r", offset=offset, shape=shape
        )
        try:
            return np.asarray(mm[frames, c, item], np.float32)
        finally:
            del mm


# ------------------------------------------------------------------ reading
def _num(v):
    """A float for JSON: None when not finite."""
    v = float(v)
    return v if np.isfinite(v) else None


def _read_params(f) -> dict:
    """The scalar entries of ``params`` (numbers and strings)."""
    out = {}
    if "params" not in f:
        return out
    for name, ds in f["params"].items():
        if not isinstance(ds, h5py.Dataset) or ds.size != 1:
            continue
        try:
            v = _scalar(ds[()])
        except (TypeError, ValueError):
            continue
        if isinstance(v, float) and not np.isfinite(v):
            v = None
        out[name] = v
    return out


def _read_rejected(f, g: str) -> dict:
    """``sources/rejected`` of a path: seed pixels and the tests' values."""
    rc = _rc(_mat(f, f"{g}/seed_coords"))
    m = rc.shape[0]
    return {
        "rc": rc,
        "weak": np.nan_to_num(_vec(_mat(f, f"{g}/weak"), m, 0)).astype(bool),
        "kinetic_score": _vec(_mat(f, f"{g}/kinetic_score"), m),
        "kinetic_n_events": _vec(_mat(f, f"{g}/kinetic_n_events"), m),
        "snr": _vec(_mat(f, f"{g}/SNR"), m),
        "event_rate": _vec(_mat(f, f"{g}/event_rate"), m),
    }


def _read_rois(f, g: str, shape):
    """A path's ROI labels and the image of which ROI covers a pixel."""
    if f"{g}/mask" not in f:
        return [], None
    m = np.asarray(_mat(f, f"{g}/mask"))  # (rois, 1, rows, cols)
    m = m.reshape((-1,) + tuple(m.shape[-2:]))
    if m.shape[1:] != tuple(shape):
        return [], None
    labels = []
    if f"{g}/labels" in f:
        for v in np.asarray(f[f"{g}/labels"][()]).ravel():
            labels.append(v.decode() if isinstance(v, bytes) else str(v))
    labels = (labels + [f"ROI {k + 1}" for k in range(m.shape[0])])[
        : m.shape[0]
    ]
    image = np.zeros(shape, np.uint8)
    for k in range(min(m.shape[0], 255)):
        image[m[k] > 0] = k + 1
    return labels, image


def _plan_seeds(plan_path: Path) -> dict:
    """A plan file's seeds: sub-pixel positions and the pixels that became
    sources."""
    with h5py.File(plan_path, "r") as f:
        g = f["sources"] if "sources" in f else f
        seeds = np.asarray(g["seeds"][()], np.float64).reshape(-1, 4)
        rows = np.asarray(g["rows"][()]).ravel().astype(int)
        cols = np.asarray(g["cols"][()]).ravel().astype(int)
    return {
        "rc": seeds[:, 1:3],
        "pixels": set(zip(rows.tolist(), cols.tolist())),
    }


def _pixel(r, c) -> tuple:
    """The pixel a position rounds to (halves up, as the plan rounds)."""
    return int(np.floor(r + 0.5)), int(np.floor(c + 0.5))


def _seed_list(pixel, snr, score, n_ev, rejected, plan, act) -> list:
    """Every seed of a path with what became of it (see
    :meth:`SiloRun.sources`)."""
    exact = {}
    if plan is not None:
        for r, c in plan["rc"]:
            if np.isfinite(r) and np.isfinite(c):
                exact.setdefault(_pixel(r, c), (float(r), float(c)))
    seeds, used = [], set()

    def add(r, c, status, source=None, **more):
        """Append the seed of pixel ``(r, c)`` (skipped when not finite)."""
        if not (np.isfinite(r) and np.isfinite(c)):
            return
        key = _pixel(r, c)
        used.add(key)
        rr, cc = exact.get(key, (float(r), float(c)))
        inside = 0 <= key[0] < act.shape[0] and 0 <= key[1] < act.shape[1]
        height = _num(act[key]) if inside else None
        out = {
            "row": round(rr, 3),
            "col": round(cc, 3),
            "status": status,
            "source": source,
            "height": None if height is None else round(height, 2),
        }
        out.update({k: _num(v) for k, v in more.items()})
        seeds.append(out)

    for i in range(pixel.shape[0]):
        add(
            *pixel[i],
            "kept",
            i,
            snr=snr[i],
            kinetic_score=score[i],
            kinetic_n_events=n_ev[i],
        )
    for j in range(rejected["rc"].shape[0]):
        add(
            *rejected["rc"][j],
            "evidence" if rejected["weak"][j] else "kinetics",
            kinetic_score=rejected["kinetic_score"][j],
            kinetic_n_events=rejected["kinetic_n_events"][j],
            snr=rejected["snr"][j],
            event_rate=rejected["event_rate"][j],
        )
    if plan is not None:
        never = [k for k in exact if k not in used | plan["pixels"]]
        for key in never:
            add(*exact[key], "unused")
    return seeds
