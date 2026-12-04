"""A completed SILo run as ``giant silo-view`` reads it.

A run is a folder with ``experiment_summary.h5`` (directly or in
``source_extraction/``), as ``giant silo`` writes it. Everything the page
shows of the session comes from that file; more files add to it when they
are there: ``per_trial_summary.h5`` (each source's SNR per trial and each
trial's images in the session's frame), the plan files
(``silo/plan/path<d>.h5``: the seeds that never became a source and the
trial-to-trial alignment's numbers), the localization files
(``silo/localize/path<d>_trial<NNNN>.h5``: each trial's images before
that alignment) and, next to the run folder or one above it, the session's
``trial_table.h5`` (the trials' names, and registration's mean image of
the trials SILo was not given).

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

TRIAL_STAGES = ("aligned", "registered", "half1", "half2")
"""Which image of a trial: ``aligned`` (in the session's frame, as SILo
averaged it), ``registered`` (the registered movie's mean image, before
the trial-to-trial alignment) or the mean of the first or second half of
the movie (``half1``, ``half2``; also before that alignment)."""

_MAD = 1.4826022185056018
_BLOCK = 16  # trials of the per-trial summary read at once
_BLOCKS_KEPT = 8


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
    _trials: Optional[dict] = field(default=None, repr=False)
    _offset: Optional[np.ndarray] = field(default=None, repr=False)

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
    table : Path or None
        The session's ``trial_table.h5``, when it is in the run folder,
        next to it or one folder above.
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
        self.table = _find_table(self.run_dir, self.summaries)
        self._session = None
        self._lock = threading.RLock()
        self._blocks: dict = {}
        self._block_lock = threading.Lock()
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
            "trial_table": None if self.table is None else str(self.table),
            "paths": [],
        }
        stages = {d: self._stages(d) for d in self.paths}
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
                        "trial_stages": stages[d]["stages"],
                        "trial_f0": stages[d]["f0"],
                        "trial_act": stages[d]["act"],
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
        items) dataset as float32 (see :func:`_slab`)."""
        if int(d := key[4 : key.index("/")]) not in self.paths:
            raise ValueError(f"the run has no path {d}")

        def pick(shape):
            """The selection, checked against the dataset's shape."""
            it = item
            if not isinstance(item, slice):
                it = self._index(item, shape[2], "item")
            c = self._index(int(channel) - 1, shape[1], "channel")
            return frames, c, it

        return np.asarray(_slab(self.experiment, key, pick), np.float32)

    # -------------------------------------------------------------- trials
    def _work(self, *parts) -> Optional[Path]:
        """A file or folder of the run's work folder (``silo/`` next to
        the summaries, or ``work/``), if it is there."""
        for base in (self.run_dir / "work", self.summaries / "silo"):
            p = base.joinpath(*parts)
            if p.exists():
                return p
        return None

    def _localize_file(self, d: int, t: int) -> Optional[Path]:
        """The localization file of path ``d``, zero-based trial ``t``."""
        return self._work("localize", f"path{d}_trial{t + 1:04d}.h5")

    def _stages(self, d: int) -> dict:
        """Which per-trial images path ``d`` has: ``stages`` (of
        :data:`TRIAL_STAGES`), ``f0`` and ``act`` (aligned F0 and activity
        images)."""
        g = f"Path{d}/visualizations"
        out = {"stages": [], "f0": False, "act": False}
        if self.per_trial.is_file():
            with h5py.File(self.per_trial, "r") as f:
                if f"{g}/per_trial_mean_im" in f:
                    out["stages"].append("aligned")
                out["f0"] = f"{g}/per_trial_F0_im" in f
                out["act"] = f"{g}/per_trial_act_im" in f
        folder = self._work("localize")
        files = () if folder is None else folder.glob(f"path{d}_trial*.h5")
        localized = next(iter(files), None) is not None
        if localized or self.table is not None:
            out["stages"].append("registered")
        if localized:
            out["stages"] += ["half1", "half2"]
        return out

    def session(self):
        """The session's trial table as ``giant view`` reads it
        (:class:`~giant_python.viewer.trial.Session`), or None when the
        table was not found or cannot be read."""
        with self._lock:
            if self._session is None and self.table is not None:
                from ..viewer.trial import Session

                try:
                    self._session = Session(self.table)
                except (OSError, KeyError, ValueError):
                    self.table = None
            return self._session

    def trials(self, d: int) -> dict:
        """What is known of every trial of path ``d``, for the page's
        trial strip.

        Returns
        -------
        dict
            Lists over the trials. Always: ``n_frames`` (SILo's frames; 0:
            not extracted), ``discarded`` (share of those frames SILo
            discarded) and ``motion`` (px: the range of registration's
            shifts within the trial, the larger of the two axes). With the
            plan file (``has_plan``): ``given`` (SILo was given the
            trial), ``used`` (it passed the alignment check and was
            extracted), ``corr`` (correlation of its mean image with the
            template; ``corr_thresh`` is what a used trial exceeds),
            ``shift`` (``[rows, cols]``, px: where the session's frame
            lies in the trial's registered image, without the raster
            offset), ``offset`` (``[rows, cols]``: where the trial's image
            starts on the raster, relative to the earliest), ``covered``
            (share of the frame its activity image covers) and
            ``template`` (the trials the template was made from). With the
            trial table (``has_table``): ``name`` (the trial's file stem)
            and ``registration_failed``. Numbers that are not known are
            None.
        """
        p = self.path(d)
        with self._lock:
            if p._trials is None:
                p._trials = self._read_trials(d, p)
            return p._trials

    def _read_trials(self, d: int, p: PathData) -> dict:
        """Gather :meth:`trials` from the summary, the plan and the
        trial table."""
        n = int(p.n_frames.size)
        out = {
            "path": d,
            "n_frames": [int(v) for v in p.n_frames],
            "has_plan": False,
            "has_table": False,
        }
        bounds = np.concatenate([[0], np.cumsum(p.n_frames)])
        with h5py.File(self.experiment, "r") as f:
            fi = f"Path{d}/frame_info"
            shifts = [
                _vec(_mat(f, f"{fi}/offline{a}shifts"), int(bounds[-1]))
                for a in "XY"
            ]
        discarded, motion = [], []
        for t in range(n):
            s = slice(int(bounds[t]), int(bounds[t + 1]))
            frac = p.discard[s].mean() if p.n_frames[t] else np.nan
            discarded.append(_num(frac))
            spans = [a[s][np.isfinite(a[s])] for a in shifts]
            spans = [float(v.max() - v.min()) for v in spans if v.size]
            motion.append(max(spans) if spans else None)
        out["discarded"], out["motion"] = discarded, motion
        plan = _plan_file(self.run_dir, self.summaries, d)
        if plan is not None:
            out.update(_plan_trials(plan, n))
        if p._offset is None:
            off = out.get("offset") or [[0, 0]] * n
            p._offset = np.asarray(off, int).reshape(n, 2)
        sess = self.session()
        if sess is not None and d - 1 < sess.fn_adata.shape[0]:
            from ..pipeline.silo_session import _grid, _read

            names = [
                sess._name(v).replace("_ALIGNMENTDATA.h5", "")
                for v in sess.fn_adata[d - 1]
            ]
            out["name"] = (names + [""] * n)[:n]
            key = "motion_correction/registration_failed"
            with h5py.File(sess.table, "r") as f:
                rm = "row_major" in f and bool(np.ravel(f["row_major"][()])[0])
                bad = _read(f, key, rm)
            if bad is not None:
                bad = _grid(bad, sess.fn_adata.shape)[d - 1]
                bad = [bool(v) for v in np.nan_to_num(bad.astype(float))]
                out["registration_failed"] = (bad + [False] * n)[:n]
            out["has_table"] = True
        return out

    def trial_image(
        self, d: int, trial: int, kind: str, stage: str = "aligned"
    ) -> np.ndarray:
        """One trial's image of path ``d`` as float32 rows x cols of the
        canvas (NaN where the trial has none; all NaN for a trial without
        that image).

        Parameters
        ----------
        d : int
        trial : int
            Zero-based trial.
        kind : str
            ``mean<c>`` or ``f0<c>`` (channel ``c``, one-based) or ``act``
            (the trial's activity image in robust SDs above its own
            median, see :func:`robust_z`).
        stage : str
            One of :data:`TRIAL_STAGES`. ``aligned`` images are the
            per-trial summary's (``per_trial_mean_im``,
            ``per_trial_F0_im``, ``per_trial_act_im``). The others are the
            localization file's (``mean_im``, ``act_im``, ``half_ims``),
            put on the canvas where the trial's image starts on the
            raster; for a trial SILo was not given, ``registered`` is
            registration's own ``meanIM``, found through the trial table.
            F0 images exist only ``aligned``, activity images only
            ``aligned`` and ``registered``.

        Raises
        ------
        ValueError
            For a trial, kind, channel or stage the run does not have.
        """
        p = self.path(d)
        t = self._index(trial, p.n_frames.size, "trial")
        if stage not in TRIAL_STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        name, c = kind, None
        if kind != "act":
            name = "mean" if kind.startswith("mean") else "f0"
            if not (kind.startswith(name) and kind[len(name) :].isdigit()):
                raise ValueError(f"unknown image kind {kind!r}")
            n_ch = p.mean.shape[0]
            c = self._index(int(kind[len(name) :]) - 1, n_ch, "channel")
        if stage == "aligned":
            img = self._aligned(d, t, name, c)
        elif name == "f0" or (name == "act" and stage != "registered"):
            raise ValueError(f"a trial has no {kind} image at stage {stage}")
        else:
            img = self._registered(d, p, t, name, c, stage)
        if name == "act":
            img = robust_z(img)[0]
        return np.asarray(img, np.float32)

    def _aligned(self, d: int, t: int, name: str, c) -> np.ndarray:
        """A trial's image in the session's frame, from the per-trial
        summary (h5py shows (cols, rows, 1[, channels], trials)).

        The trials are the dataset's last axis, so one trial's image is
        spread over the whole dataset; a block of :data:`_BLOCK` trials
        costs the same read, and the last blocks are kept."""
        key = {"mean": "mean_im", "f0": "F0_im", "act": "act_im"}[name]
        if not self.per_trial.is_file():
            raise ValueError("the run has no per_trial_summary.h5")
        first = t - t % _BLOCK
        slot = (d, name, c, first)
        with self._block_lock:
            block = self._blocks.pop(slot, None)
            if block is None:
                sel = (slice(None), slice(None), 0)
                sel += () if c is None else (c,)
                block = _slab(
                    self.per_trial,
                    f"Path{d}/visualizations/per_trial_{key}",
                    sel + (slice(first, first + _BLOCK),),
                ).astype(np.float32)
            self._blocks[slot] = block  # the newest last
            while len(self._blocks) > _BLOCKS_KEPT:
                self._blocks.pop(next(iter(self._blocks)))
        return block[:, :, t - first].T

    def _registered(self, d: int, p: PathData, t: int, name: str, c, stage):
        """A trial's image before the trial-to-trial alignment, on the
        canvas at the trial's raster offset."""
        img = None
        local = self._localize_file(d, t)
        if local is not None:
            with h5py.File(local, "r") as f:
                key = "mean_im" if stage == "registered" else "half_ims"
                if name == "act":
                    img = f["act_im"][()] if "act_im" in f else None
                elif key in f and c < f[key].shape[-1]:
                    img = f[key][..., c]
                    if key == "half_ims":
                        img = img[int(stage[-1]) - 1]
        elif name == "mean" and stage == "registered":
            sess = self.session()
            if sess is not None and d - 1 < sess.fn_adata.shape[0]:
                file = sess.alignment_file(d - 1, t)
                if str(sess.fn_adata[d - 1, t]).strip() and file.is_file():
                    with h5py.File(file, "r") as f:
                        # h5py: (cols, rows, channels)
                        if "meanIM" in f and c < f["meanIM"].shape[-1]:
                            img = f["meanIM"][:, :, c].T
        out = np.full(p.shape, np.nan, np.float32)
        if img is None:
            return out
        self.trials(d)  # the raster offsets
        r0, c0 = (max(0, int(v)) for v in p._offset[t])
        h = max(0, min(img.shape[0], p.shape[0] - r0))
        w = max(0, min(img.shape[1], p.shape[1] - c0))
        out[r0 : r0 + h, c0 : c0 + w] = img[:h, :w]
        return out


# ------------------------------------------------------------------ reading
def _slab(path, key: str, sel) -> np.ndarray:
    """``dataset[sel]`` of the HDF5 file ``path``.

    A contiguous dataset of native floats is read through a memory map:
    one item along the last axis is a strided read that h5py does element
    by element.

    Parameters
    ----------
    path : str or Path
    key : str
    sel : tuple or callable
        The selection (integers and slices, one per axis), or a function
        that makes it from the dataset's shape.

    Raises
    ------
    ValueError
        If the file has no such dataset, or the selection does not fit it.
    """
    with h5py.File(path, "r") as f:
        if key not in f:
            raise ValueError(f"the summary has no {key}")
        ds = f[key]
        if callable(sel):
            sel = sel(ds.shape)
        if len(sel) != ds.ndim or any(
            isinstance(i, int) and not 0 <= i < n
            for i, n in zip(sel, ds.shape)
        ):
            raise ValueError(f"{key} has no item {sel} (shape {ds.shape})")
        offset = ds.id.get_offset()
        plain = ds.dtype.kind == "f" and ds.dtype.isnative
        if offset is None or not plain:
            return np.asarray(ds[sel])
        shape, dtype = ds.shape, ds.dtype
    mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)
    try:
        return np.array(mm[sel])
    finally:
        del mm


def _find_table(run_dir: Path, summaries: Path) -> Optional[Path]:
    """The session's ``trial_table.h5``: in the run folder, next to it or
    one folder above (where ``giant silo`` leaves its runs)."""
    for folder in (run_dir, summaries, run_dir.parent, summaries.parent):
        p = folder / "trial_table.h5"
        if p.is_file():
            return p
    return None


def _plan_trials(plan_path: Path, n: int) -> dict:
    """The trial-to-trial alignment's numbers of a plan file, as lists
    over ``n`` trials (see :meth:`SiloRun.trials`); empty for a plan
    without them."""
    with h5py.File(plan_path, "r") as f:
        if "alignment/shifts" not in f:
            return {}
        a = f["alignment"]

        def per_trial(name, width=None, fill=np.nan):
            """An alignment dataset padded or cut to ``n`` trials."""
            shape = (n,) if width is None else (n, width)
            out = np.full(shape, fill, np.float64)
            if name in a:
                v = np.asarray(a[name][()], np.float64)
                v = v.reshape((-1,) + shape[1:])[:n]
                out[: v.shape[0]] = v
            return out

        offset = per_trial("frame_offset", 2, 0)
        shift = per_trial("shifts", 2) + offset
        corr = per_trial("corr")
        covered = per_trial("act_valid_pix")
        given = per_trial("keep_trials", fill=1) > 0
        used = np.zeros(n, bool)
        if "valid_trials" in a:
            v = np.asarray(a["valid_trials"][()], int).ravel()
            used[v[(v >= 0) & (v < n)]] = True
        template = []
        if "template_trials" in a:
            template = [int(v) for v in np.ravel(a["template_trials"][()])]
        thresh = f.attrs.get("corr_thresh")
    return {
        "has_plan": True,
        "given": [bool(v) for v in given],
        "used": [bool(v) for v in used],
        "corr": [_num(v) for v in corr],
        "corr_thresh": None if thresh is None else _num(thresh),
        "shift": [[_num(r), _num(c)] for r, c in shift],
        "offset": [[int(r), int(c)] for r, c in offset],
        "covered": [_num(v) for v in covered],
        "template": template,
    }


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
