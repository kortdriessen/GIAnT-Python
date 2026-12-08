"""The spot annotation of a SILo run.

See :mod:`~giant_python.extraction.raster.spots` for the tests and labels.

Run by :func:`~giant_python.pipeline.silo_collect.collect` after the
summaries are written: the kept sources of each path are grouped into spots
(linked within spot_link_px), each multi-source spot gets its sources'
event-train correlation and, from the registered movies, the event test, and
experiment_summary.h5 gets per path (sizes as MATLAB's size() and
the README give them; this column-major file's h5py shapes are reversed,
1 x kept sources and 1 x spots):

* sources/spatial/spot_id (kept sources x 1): each source's spot
  (one-based);
* sources/spots/ (spots x 1 each): label (int8, an index into the
  group's labels attribute,
  :data:`~giant_python.extraction.raster.spots.LABELS`),
  n_sources, event_corr, n_events, K, power,
  cloud_major_px, cloud_minor_px, bic_gain, center_row,
  center_col
  (zero-based canvas); the group's settings attribute holds the settings
  (JSON).

The sources and their traces are not changed. The event test reads each
trial's registered movie at the spots' pixels only (frames in blocks), the
network baseline there (or, with the moving median, a running median of the
pixels over baseline_window_s), and SILo's motion discards.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from ..extraction.raster import spots as sp
from ..extraction.raster.alignment import TrialWarp
from ..extraction.raster.trial import discard_frames
from ..models.params import SiloParams
from .silo_session import SiloSession

_MARGIN_PX = 2.5  # window beyond the fitted region: the spot trace's surround
_BLOCK = 128  # pages read at a time


def settings_of(params: SiloParams) -> sp.SpotSettings:
    """Return the spot settings of a run.

    Parameters
    ----------
    params : SiloParams
        The run's parameters.

    Returns
    -------
    sp.SpotSettings
        The spot annotation settings taken from params.
    """
    return sp.SpotSettings(
        link_px=params.spot_link_px,
        split_corr=params.spot_split_corr,
        min_snr=params.spot_min_snr,
        min_events=params.spot_min_events,
        min_power=params.spot_min_power,
        compact_px=params.spot_compact_px,
    )


def _read_pixels(
    path: Path,
    pages_per_frame: int,
    page0: int,
    rows: npt.ArrayLike,
    cols: npt.ArrayLike,
    n_frames: int | None = None,
) -> np.ndarray:
    """Return (frames, pixels) float32 of a movie or baseline.

    The movie or baseline is stored as
    (pages, MATLAB cols, MATLAB rows) (HDF5: its baseline dataset or
    the first one; TIFF: its pages, as SILo reads them), at the image
    pixels (rows, cols), NaN at pixels outside the image: page page0 +
    k * pages_per_frame is frame k.

    Parameters
    ----------
    path : Path
        The movie or baseline file (HDF5 or TIFF).
    pages_per_frame : int
        Pages per frame.
    page0 : int
        Page of frame 0.
    rows, cols : array_like
        The image pixels to read.
    n_frames : int, optional
        Number of frames to read; all the file holds when None.

    Returns
    -------
    np.ndarray
        Float32 (frames, pixels) array, NaN at pixels outside the image.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)

    def take(blk: np.ndarray, n_r: int, n_c: int) -> np.ndarray:
        """Return the pixels of frames blk of an image n_r x n_c.

        Parameters
        ----------
        blk : np.ndarray
            The frames' pages (pages, MATLAB cols, MATLAB rows).
        n_r, n_c : int
            Image rows and columns.

        Returns
        -------
        np.ndarray
            Float32 (frames, pixels) array, NaN at pixels outside the image.
        """
        inside = (rows >= 0) & (rows < n_r) & (cols >= 0) & (cols < n_c)
        v = blk[:, np.where(inside, cols, 0), np.where(inside, rows, 0)].astype(np.float32)
        v[:, ~inside] = np.nan
        return v

    if path.suffix != ".h5":
        return _read_tiff_pixels(path, pages_per_frame, page0, n_frames, take)

    if path.suffix == ".h5":
        with h5py.File(path, "r") as f:
            ds = f["baseline"] if "baseline" in f else f[next(iter(f.keys()))]
            n = ds.shape[0] // pages_per_frame if n_frames is None else int(n_frames)
            n_c, n_r = ds.shape[1], ds.shape[2]
            _check_pages(path, ds.shape[0], pages_per_frame, page0, n)
            out = np.empty((n, rows.size), np.float32)
            if pages_per_frame > 1 and _page_chunks(ds):
                # a frame's other pages (the other channels) are not read:
                # each page is its own storage chunk (a registered movie's
                # layout), and decompressing the pages costs most of the
                # event test
                blk = np.empty((_BLOCK,) + tuple(ds.shape[1:]), ds.dtype)
                for k0 in range(0, n, _BLOCK):
                    m = min(_BLOCK, n - k0)
                    for i in range(m):
                        p = page0 + (k0 + i) * pages_per_frame
                        ds.read_direct(blk, np.s_[p : p + 1], np.s_[i : i + 1])
                    out[k0 : k0 + m] = take(blk[:m], n_r, n_c)
                return out
            # contiguous, or chunks of several pages: in blocks of pages
            step = _BLOCK * pages_per_frame
            for a in range(0, n * pages_per_frame, step):
                blk = np.asarray(ds[a : min(a + step, n * pages_per_frame)])[page0::pages_per_frame]
                k0 = a // pages_per_frame
                out[k0 : k0 + blk.shape[0]] = take(blk, n_r, n_c)
            return out


def _page_chunks(ds: h5py.Dataset) -> bool:
    """Return whether each page of a dataset (pages, ...) is stored in chunks of its own.

    That is, a registered movie written deflated: only then can the
    pages of the other channels be skipped, reading one page decompressing
    no other, so only then are the pages read one at a time. That saves
    the other channels' decompression, which on the registered movies
    outweighs the cost of one read per page; it need not on small pages.
    With chunks of several pages, or none (contiguous), the other pages
    would be read anyway, and blocks of pages are read.

    Parameters
    ----------
    ds : h5py.Dataset
        The dataset (pages, ...).

    Returns
    -------
    bool
        True when each page is stored in its own chunk.
    """
    return ds.chunks is not None and ds.chunks[0] == 1


def _check_pages(path: str | Path, n_pages: int, pages_per_frame: int, page0: int, n: int) -> None:
    """Check that a file holds every page of the n frames asked for.

    Parameters
    ----------
    path : str or Path
        The file.
    n_pages : int
        Number of pages in the file.
    pages_per_frame : int
        Pages per frame.
    page0 : int
        Page of frame 0.
    n : int
        Number of frames asked for.

    Raises
    ------
    ValueError
        If the file has too few pages for n frames.
    """
    if n > 0 and page0 + (n - 1) * pages_per_frame >= n_pages:
        raise ValueError(f"{Path(path).name}: {n_pages} pages, too few for {n} frames")


def _read_tiff_pixels(
    path: Path,
    pages_per_frame: int,
    page0: int,
    n_frames: int | None,
    take: Callable[[np.ndarray, int, int], np.ndarray],
) -> np.ndarray:
    """Read :func:`_read_pixels` of a TIFF, one selected page at a time.

    Pages are as :func:`~giant_python.extraction.raster.trial._read_tiff_pages` reads
    them: one series or a series per page.

    Parameters
    ----------
    path : Path
        The TIFF file.
    pages_per_frame : int
        Pages per frame.
    page0 : int
        Page of frame 0.
    n_frames : int or None
        Number of frames to read; all the file holds when None.
    take : callable
        take(blk, n_r, n_c), the pixels of frames blk of an image
        n_r x n_c.

    Returns
    -------
    np.ndarray
        Float32 (frames, pixels) array; (0, 0) when no frame is read.
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        pages = tf.pages
        n_pages = len(pages)
        n = n_pages // pages_per_frame if n_frames is None else int(n_frames)
        _check_pages(path, n_pages, pages_per_frame, page0, n)
        out = None
        for k in range(n):
            page = pages[page0 + k * pages_per_frame].asarray()
            v = take(page[None], page.shape[1], page.shape[0])[0]
            if out is None:
                out = np.empty((n, v.size), np.float32)
            out[k] = v
        return out if out is not None else np.empty((0, 0), np.float32)


def _running_median(x: np.ndarray, window: int) -> np.ndarray:
    """Return each pixel's running median over window frames.

    NaN is filled from the nearest valid frame first.

    Parameters
    ----------
    x : np.ndarray
        The pixels (frames, pixels).
    window : int
        Window length in frames.

    Returns
    -------
    np.ndarray
        Float64 (frames, pixels) array of running medians.
    """
    y = x.astype(np.float64)
    for j in range(y.shape[1]):
        v = y[:, j]
        bad = ~np.isfinite(v)
        if bad.all():
            continue
        if bad.any():
            idx = np.where(~bad, np.arange(v.size), 0)
            np.maximum.accumulate(idx, out=idx)
            first = int(np.flatnonzero(~bad)[0])
            idx[:first] = first
            v[:] = v[idx]
    w = max(3, int(window) | 1)
    return ndimage.median_filter(y, size=(w, 1), mode="nearest")


def _to_canvas(
    warp: SummaryWarp | TrialWarp,
    t: int,
    r_t: npt.ArrayLike,
    c_t: npt.ArrayLike,
    iters: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the canvas position of trial-image positions.

    This is the inverse of warp.coords, by fixed-point iteration.

    Parameters
    ----------
    warp : SummaryWarp or TrialWarp
        The across-trial maps.
    t : int
        Trial (zero-based).
    r_t, c_t : array_like
        Row and column positions in the trial's image.
    iters : int
        Number of fixed-point iterations at most.

    Returns
    -------
    tuple of np.ndarray
        The canvas rows and columns of the positions.
    """
    r = np.asarray(r_t, dtype=np.float64).copy()
    c = np.asarray(c_t, dtype=np.float64).copy()
    pr, pc = r.copy(), c.copy()
    for _ in range(iters):
        fr, fc = warp.coords(t, pr, pc)
        dr, dc = r - fr, c - fc
        pr, pc = pr + dr, pc + dc
        if np.all(np.abs(dr) < 1e-4) and np.all(np.abs(dc) < 1e-4):
            break
    return pr, pc


_MISSING = "missing"  # a trial to test whose movie or baseline is missing


def _trial_inputs(
    session: SiloSession,
    d: int,
    t: int,
    warp: SummaryWarp | TrialWarp,
    baseline_dir: str | Path | None,
) -> tuple[Path, Path | None, float, np.ndarray] | str | None:
    """Return the movie, baseline file (or None), frame rate and recNegErr of trial-path.

    The trial-path is (d, t).

    Parameters
    ----------
    session : SiloSession
        The session.
    d : int
        Path (zero-based).
    t : int
        Trial (zero-based).
    warp : SummaryWarp or TrialWarp
        The path's across-trial maps.
    baseline_dir : str or Path or None
        The network's baselines, or None for the moving median.

    Returns
    -------
    tuple or str or None
        (movie, baseline file or None, frame rate, recNegErr); None for a
        trial left out (excluded or without a map), :data:`_MISSING` without
        its movie or baseline.
    """
    from ..extraction.raster.baseline_map import baseline_file

    if not session.keep[d, t] or t >= warp.n_trials or not warp.aligned[t]:
        return None
    movie = session.movie(d, t)
    if movie is None or not movie.exists():
        return _MISSING
    bfile = None
    if baseline_dir:
        bfile = Path(baseline_file(baseline_dir, movie.name))
        if not bfile.exists():
            return _MISSING
    with h5py.File(session.alignment(d, t), "r") as f:
        align_hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
    return movie, bfile, align_hz, rne


def _windows(
    warp: SummaryWarp | TrialWarp,
    t: int,
    spots: list[dict],
    settings: sp.SpotSettings,
) -> tuple[list[tuple[float, float]], list[slice], np.ndarray, np.ndarray]:
    """Return each spot's centre in trial t's image and its window's pixels.

    Parameters
    ----------
    warp : SummaryWarp or TrialWarp
        The path's across-trial maps.
    t : int
        Trial (zero-based).
    spots : list of dict
        The multi-source spots, each with center and extent.
    settings : sp.SpotSettings
        The spot settings.

    Returns
    -------
    tuple
        (centres, slices, rows, cols) with rows[slices[j]] spot j's.
    """
    centres, slices, rows, cols = [], [], [], []
    i0 = 0
    for s in spots:
        rt, ct = (
            float(v) for v in warp.coords(t, np.array(s["center"][0]), np.array(s["center"][1]))
        )
        rad = s["extent"] + settings.trim_px + _MARGIN_PX
        rr, cc = np.meshgrid(
            np.arange(math.floor(rt - rad), math.ceil(rt + rad) + 1),
            np.arange(math.floor(ct - rad), math.ceil(ct + rad) + 1),
            indexing="ij",
        )
        m = (rr - rt) ** 2 + (cc - ct) ** 2 <= rad**2
        n = int(m.sum())
        centres.append((rt, ct))
        slices.append(slice(i0, i0 + n))
        rows.append(rr[m])
        cols.append(cc[m])
        i0 += n
    return centres, slices, np.concatenate(rows), np.concatenate(cols)


def _delta_f(
    session: SiloSession,
    params: SiloParams,
    inputs: tuple[Path, Path | None, float, np.ndarray],
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """Return the movie minus its baseline at the pixels (frames, pixels).

    NaN at SILo's motion discards and outside the image.

    Parameters
    ----------
    session : SiloSession
        The session.
    params : SiloParams
        The run's parameters.
    inputs : tuple
        (movie, baseline file or None, frame rate, recNegErr), as
        :func:`_trial_inputs` gives them.
    rows, cols : np.ndarray
        The pixels.

    Returns
    -------
    np.ndarray
        The movie minus its baseline, (frames, pixels).
    """
    movie, bfile, align_hz, rne = inputs
    x = _read_pixels(movie, session.num_channels, params.activity_channel - 1, rows, cols)
    n_frames = x.shape[0]
    disc = discard_frames(
        rne[:n_frames],
        align_hz,
        params.motion_thresh,
        params.discard_initial_s,
    )
    x[disc[:n_frames]] = np.nan
    if bfile is not None:
        return x - _read_pixels(bfile, 1, 0, rows, cols, n_frames=n_frames)
    window = int(round(params.baseline_window_s * align_hz))
    return x - _running_median(x, window)


_KEYS = ("r", "c", "se_r", "se_c")


def _trial_events(
    job: tuple[
        SiloSession,
        SiloParams,
        sp.SpotSettings,
        int,
        int,
        SummaryWarp | TrialWarp,
        list[dict],
        str | Path | None,
    ],
) -> list[dict[str, np.ndarray]] | str | None:
    """Return the events (canvas positions and errors) of each spot in one trial.

    Or what :func:`_trial_inputs` gives when it cannot be tested (a pool
    task).

    Parameters
    ----------
    job : tuple
        (session, params, settings, d, t, warp, spots, baseline_dir).

    Returns
    -------
    list of dict or str or None
        Per spot the events r, c, se_r, se_c; None for a trial
        left out, :data:`_MISSING` without its movie or baseline.
    """
    session, params, settings, d, t, warp, spots, baseline_dir = job
    inputs = _trial_inputs(session, d, t, warp, baseline_dir)
    if inputs is None or inputs is _MISSING:
        return inputs
    centres, slices, rows, cols = _windows(warp, t, spots, settings)
    x = _delta_f(session, params, inputs, rows, cols)
    out = []
    for j, s in enumerate(spots):
        sel = slices[j]
        ev = sp.localize_events(
            x[:, sel],
            rows[sel].astype(float),
            cols[sel].astype(float),
            centres[j],
            s["extent"] + settings.trim_px,
            settings,
        )
        r, c = _to_canvas(warp, t, ev["r"], ev["c"]) if ev["r"].size else (ev["r"], ev["c"])
        out.append(dict(zip(_KEYS, (r, c, ev["se_r"], ev["se_c"]))))
    return out


def _spot_events(
    session: SiloSession,
    params: SiloParams,
    settings: sp.SpotSettings,
    d: int,
    warp: SummaryWarp | TrialWarp,
    spots: list[dict],
    baseline_dir: str | Path | None,
    verbose: bool,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict[str, np.ndarray]]:
    """Return the events (canvas positions and errors) of each multi-source spot of path d.

    Path d is zero-based; the events are from every trial that can be tested (the
    trials in pool when given; the result does not depend on it).

    Parameters
    ----------
    session : SiloSession
        The session.
    params : SiloParams
        The run's parameters.
    settings : sp.SpotSettings
        The spot settings.
    d : int
        Path (zero-based).
    warp : SummaryWarp or TrialWarp
        The path's across-trial maps.
    spots : list of dict
        The multi-source spots, each with center and extent.
    baseline_dir : str or Path or None
        The network's baselines, or None for the moving median.
    verbose : bool
        Print progress per trial.
    pool : ProcessPoolExecutor, optional
        Executor to test the trials in.

    Returns
    -------
    list of dict
        Per spot the events r, c, se_r, se_c (all trials), as
        float arrays.
    """
    jobs = [
        (session, params, settings, d, t, warp, spots, baseline_dir)
        for t in range(session.n_trials)
    ]
    trials = (pool.map if pool is not None else map)(_trial_events, jobs)
    out = [{k: [] for k in _KEYS} for _ in spots]
    missing = []
    for t, per_spot in enumerate(trials):
        if isinstance(per_spot, str):
            missing.append(t + 1)
            continue
        if per_spot is None:
            continue
        for j, ev in enumerate(per_spot):
            for k in _KEYS:
                out[j][k].extend(np.asarray(ev[k]).tolist())
        if verbose:
            print(
                f"spots path {d + 1} trial {t + 1}: {len(spots)} spots",
                flush=True,
            )
    if missing:
        warnings.warn(
            f"spot annotation of path {d + 1}: trials {missing} have no "
            "registered movie or baseline; their events are left out",
            UserWarning,
            stacklevel=2,
        )
    return [{k: np.asarray(v, float) for k, v in o.items()} for o in out]


class SummaryWarp:
    """The across-trial maps a summary records (frame_info).

    They come with
    :class:`~giant_python.extraction.raster.alignment.TrialWarp`'s
    coords: zero-based canvas pixel (r, c) lies at A @ [r, c, 1]
    in the trial (trial_alignment_affine), or at (r, c) plus the
    displacement field there (trial_alignment_displacement, bilinear,
    edge values beyond it).
    """

    def __init__(self, affine: np.ndarray, field: npt.ArrayLike | None = None) -> None:
        """Store maps (trials, 2, 3) and fields (trials, 2, rows, cols)."""
        self.affine = np.asarray(affine, np.float64).reshape(-1, 2, 3)
        self.field = None if field is None else np.asarray(field, np.float64)

    @classmethod
    def read(cls, summary: str | Path, name: str) -> SummaryWarp | None:
        """Read a path's maps from experiment_summary.h5 (None without).

        Parameters
        ----------
        summary : str or Path
            The experiment_summary.h5 file.
        name : str
            The path's group, e.g. Path1.

        Returns
        -------
        SummaryWarp or None
            The path's maps, or None when the summary records none.
        """
        with h5py.File(summary, "r") as f:
            fi = f"{name}/frame_info"
            if f"{fi}/trial_alignment_affine" not in f:
                return None
            a = np.asarray(f[f"{fi}/trial_alignment_affine"][()])
            a = a.transpose(tuple(range(a.ndim))[::-1])
            fld = None
            if f"{fi}/trial_alignment_displacement" in f:
                fld = np.asarray(f[f"{fi}/trial_alignment_displacement"][()])
                fld = fld.transpose(tuple(range(fld.ndim))[::-1])
        return cls(a, fld)

    @property
    def n_trials(self) -> int:
        """Number of trials."""
        return self.affine.shape[0]

    @property
    def aligned(self) -> np.ndarray:
        """Which trials have a map."""
        if self.field is not None:
            return np.isfinite(self.field.reshape(self.n_trials, -1)).all(1)
        return np.isfinite(self.affine.reshape(self.n_trials, -1)).all(1)

    def coords(
        self, trial: int, rows: npt.ArrayLike, cols: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the trial-image positions of canvas positions.

        Parameters
        ----------
        trial : int
            Trial (zero-based).
        rows, cols : array_like
            Canvas rows and columns.

        Returns
        -------
        tuple of np.ndarray
            The rows and columns of the positions in the trial's image.
        """
        r = np.asarray(rows, np.float64)
        c = np.asarray(cols, np.float64)
        if self.field is not None:
            f = self.field[trial]
            fr = ndimage.map_coordinates(f[0], [np.ravel(r), np.ravel(c)], order=1, mode="nearest")
            fc = ndimage.map_coordinates(f[1], [np.ravel(r), np.ravel(c)], order=1, mode="nearest")
            return r + fr.reshape(r.shape), c + fc.reshape(c.shape)
        a = self.affine[trial]
        return (
            a[0, 0] * r + a[0, 1] * c + a[0, 2],
            a[1, 0] * r + a[1, 1] * c + a[1, 2],
        )


def _event_test_job(job: tuple[dict, np.ndarray, sp.SpotSettings, int]) -> dict:
    """Run one spot's event test (a pool task).

    Parameters
    ----------
    job : tuple
        (events, source_rc, settings, seed).

    Returns
    -------
    dict
        The event test of :func:`~giant_python.extraction.raster.spots.event_test`.
    """
    events, source_rc, settings, seed = job
    return sp.event_test(events, source_rc, settings, seed=seed)


def _event_tests(jobs: list, pool: ProcessPoolExecutor | None = None) -> list:
    """Return the spots' event tests, in pool when given.

    The results do not depend on it: each spot has its own seed.

    Parameters
    ----------
    jobs : list
        The spots' jobs, as :func:`_event_test_job` takes them.
    pool : ProcessPoolExecutor, optional
        Executor to run the tests in.

    Returns
    -------
    list
        Per job its event test (a dict).
    """
    if pool is None or len(jobs) < 2:
        return [_event_test_job(j) for j in jobs]
    return list(pool.map(_event_test_job, jobs, chunksize=2))


def _pool(workers: int) -> ProcessPoolExecutor | None:
    """Return spawned worker processes, or None for one.

    Parameters
    ----------
    workers : int
        Number of worker processes.

    Returns
    -------
    ProcessPoolExecutor or None
        The pool, or None when workers is 1 or less.
    """
    if int(workers) <= 1:
        return None
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(
        max_workers=int(workers),
        mp_context=multiprocessing.get_context("spawn"),
    )


# settings of the event test's signal that a summary records (``params``)
_RECORDED = (
    ("activity_channel", "activityChannel", int),
    ("motion_thresh", "motionThresh", float),
    ("discard_initial_s", "discardInitial_s", float),
    ("baseline_window_s", "baselineWindow_Glu_s", float),
)


def _recorded_run(summary: str | Path, params: SiloParams) -> tuple[SiloParams, bool]:
    """Return params with the signal settings the summary's run recorded.

    The settings are :data:`_RECORDED`; also returned is whether that run used the network's
    baselines (localizationBaseline, baselineMode); the spot settings stay.

    Parameters
    ----------
    summary : str or Path
        The experiment_summary.h5 file.
    params : SiloParams
        The parameters to start from.

    Returns
    -------
    tuple
        (params, network): the parameters with the recorded signal
        settings, and whether the run used the network's baselines.
    """

    def value(g: h5py.Group | None, key: str) -> str | np.generic | None:
        """Return a recorded scalar, or None.

        Parameters
        ----------
        g : h5py.Group or None
            The params group of the summary.
        key : str
            The setting's name.

        Returns
        -------
        str or np.generic or None
            The recorded scalar (bytes decoded), or None when not recorded.
        """
        if g is None or key not in g:
            return None
        v = np.asarray(g[key][()]).ravel()
        if v.size == 0:
            return None
        v = v[0]
        return v.decode() if isinstance(v, bytes) else v

    with h5py.File(summary, "r") as f:
        g = f.get("params")
        changes = {}
        for field, key, cast in _RECORDED:
            v = value(g, key)
            if v is not None:
                changes[field] = cast(v)
        loc, mode = value(g, "localizationBaseline"), value(g, "baselineMode")
    if loc is None and mode is None:
        network = params.needs_network_baseline
    else:
        network = loc == "network" or (mode is not None and mode != "fit")
    return dataclasses.replace(params, **changes), network


def _path_numbers(summary: str | Path) -> int:
    """Return the largest path number of a summary.

    Its paths need not all be there: a path without results is left out.

    Parameters
    ----------
    summary : str or Path
        The experiment_summary.h5 file.

    Returns
    -------
    int
        The largest path number, 0 without paths.
    """
    with h5py.File(summary, "r") as f:
        ids = [int(k[4:]) for k in f if k.startswith("Path") and k[4:].isdigit()]
    return max(ids, default=0)


def annotate_spots(
    session: SiloSession,
    params: SiloParams,
    results: list | None = None,
    baseline_dir: str | Path | None = None,
    verbose: bool = False,
    workers: int = 1,
) -> dict:
    """Group, test and label each path's spots.

    The spots are written into experiment_summary.h5.

    Parameters
    ----------
    session : SiloSession
    params : SiloParams
    results : list, optional
        The collected paths (PathResult or None), for their plans'
        across-trial maps; None reads the maps the summary records (an
        existing summary annotated again, giant silo-spots), and the
        event test then reads the signal the run recorded (activity
        channel, motion discards, the network's baselines or the median's
        window) whatever params say.
    baseline_dir : str or Path, optional
        The network's baselines (the moving median of the movie otherwise).
    verbose : bool
    workers : int
        Processes for the event tests: trials, then spots.

    Returns
    -------
    dict
        Per path the number of spots with each label, and the seconds.
    """
    from .silo import baseline_folder

    settings = settings_of(params)
    summary = session.out_dir / "experiment_summary.h5"
    report = {}
    t0 = time.perf_counter()
    if results is None:
        params, network = _recorded_run(summary, params)
        # the summary's own paths; those the session has no files of keep
        # the correlation test alone
        results = [None] * _path_numbers(summary)
        from_summary = True
    else:
        network = params.needs_network_baseline
        from_summary = False
    bdir = baseline_folder(session, baseline_dir) if network else None
    pool = _pool(workers) if params.spot_event_test else None
    try:
        for d, res in enumerate(results):
            name = f"Path{d + 1}"
            warp = (
                SummaryWarp.read(summary, name)
                if from_summary
                else (res.plan.warp if res is not None else None)
            )
            counts = _annotate_path(
                session,
                params,
                settings,
                summary,
                d,
                warp,
                bdir,
                verbose,
                pool,
            )
            if counts is not None:
                report[name] = counts
    finally:
        if pool is not None:
            pool.shutdown()
    report["seconds"] = time.perf_counter() - t0
    return report


def _annotate_path(
    session: SiloSession,
    params: SiloParams,
    settings: sp.SpotSettings,
    summary: str | Path,
    d: int,
    warp: SummaryWarp | TrialWarp | None,
    bdir: str | Path | None,
    verbose: bool,
    pool: ProcessPoolExecutor | None,
) -> dict[str, int] | None:
    """Group, test, label and write one path's spots (d zero-based).

    Parameters
    ----------
    session : SiloSession
        The session.
    params : SiloParams
        The run's parameters.
    settings : sp.SpotSettings
        The spot settings.
    summary : str or Path
        The experiment_summary.h5 file.
    d : int
        Path (zero-based).
    warp : SummaryWarp or TrialWarp or None
        The path's across-trial maps; None skips the event test.
    bdir : str or Path or None
        The network's baselines, or None for the moving median.
    verbose : bool
        Print progress per trial.
    pool : ProcessPoolExecutor or None
        Executor for the event tests.

    Returns
    -------
    dict or None
        The number of spots per label, or None for a path without sources.
    """
    name = f"Path{d + 1}"
    with h5py.File(summary, "r") as f:
        if f"{name}/sources/spatial/coords" not in f:
            return None
        rc = np.asarray(f[f"{name}/sources/spatial/coords"][()], np.float64)
        rc = rc[1:3].T
        # the summary keeps physical channels: take the activity channel
        ev = np.asarray(
            f[f"{name}/sources/temporal/events"][()][:, params.activity_channel - 1, :],
            np.float64,
        ).T
    lab = sp.link_groups(rc, settings.link_px)
    n_spots = int(lab.max()) + 1 if lab.size else 0
    members = [np.flatnonzero(lab == g) for g in range(n_spots)]
    spots = []
    for g in range(n_spots):
        if members[g].size >= 2:
            src = rc[members[g]]
            c = src.mean(0)
            extent = float(np.max(np.hypot(*(src - c).T)))
            spots.append({"g": g, "center": c, "extent": extent})
    events = [None] * len(spots)
    if params.spot_event_test and spots and warp is not None and d < session.n_paths:
        try:
            events = _spot_events(session, params, settings, d, warp, spots, bdir, verbose, pool)
        except Exception as e:  # noqa: BLE001
            # an annotation never stops a run: without readable movies or
            # baselines the spots keep the correlation test alone
            warnings.warn(
                f"spot annotation of path {d + 1}: event test skipped ({type(e).__name__}: {e})",
                UserWarning,
                stacklevel=3,
            )
            events = [None] * len(spots)
    out = [
        sp.SpotResult(members[g], "single", center=rc[members[g]].mean(0)) for g in range(n_spots)
    ]
    jobs = [
        (e, rc[members[s["g"]]], settings, s["g"]) for s, e in zip(spots, events) if e is not None
    ]
    done = iter(_event_tests(jobs, pool))
    tests = [next(done) if e is not None else {} for e in events]
    for s, test in zip(spots, tests):
        g = s["g"]
        corr = sp.event_train_corr(ev[members[g]])
        out[g] = sp.SpotResult(
            members[g],
            sp.spot_label(members[g].size, corr, test, settings),
            event_corr=corr,
            n_events=test.get("n_events", 0),
            K=test.get("K", 0),
            power=test.get("power", float("nan")),
            cloud_major=test.get("cloud_major", float("nan")),
            cloud_minor=test.get("cloud_minor", float("nan")),
            bic_gain=test.get("bic_gain", float("nan")),
            center=s["center"],
        )
    _write(summary, name, lab, out, settings)
    return {k: sum(o.label == k for o in out) for k in sp.LABELS}


def _write(
    summary: Path,
    name: str,
    lab: np.ndarray,
    out: list,
    settings: sp.SpotSettings,
) -> None:
    """Write one path's spot annotation (replacing an earlier one)."""
    with h5py.File(summary, "a") as f:
        g = f[f"{name}/sources"]
        if "spots" in g:
            del g["spots"]
        if "spot_id" in g["spatial"]:
            del g["spatial/spot_id"]
        g["spatial"].create_dataset("spot_id", data=(lab + 1).astype(np.int32)[None, :])
        s = g.create_group("spots")
        code = {k: i for i, k in enumerate(sp.LABELS)}

        def row(v: list, dt: type) -> np.ndarray:
            """Return a MATLAB row vector.

            Parameters
            ----------
            v : list
                The values.
            dt : type
                The numpy dtype of the row.

            Returns
            -------
            np.ndarray
                The values as a (1, n) array.
            """
            return np.asarray(v, dtype=dt)[None, :]

        s.create_dataset("label", data=row([code[o.label] for o in out], np.int8))
        s.create_dataset("n_sources", data=row([o.sources.size for o in out], np.int32))
        s.create_dataset("event_corr", data=row([o.event_corr for o in out], np.float64))
        s.create_dataset("n_events", data=row([o.n_events for o in out], np.int32))
        s.create_dataset("K", data=row([o.K for o in out], np.int32))
        s.create_dataset("power", data=row([o.power for o in out], np.float64))
        s.create_dataset(
            "cloud_major_px",
            data=row([o.cloud_major for o in out], np.float64),
        )
        s.create_dataset(
            "cloud_minor_px",
            data=row([o.cloud_minor for o in out], np.float64),
        )
        s.create_dataset("bic_gain", data=row([o.bic_gain for o in out], np.float64))
        s.create_dataset("center_row", data=row([o.center[0] for o in out], np.float64))
        s.create_dataset("center_col", data=row([o.center[1] for o in out], np.float64))
        s.attrs["labels"] = json.dumps(list(sp.LABELS))
        s.attrs["settings"] = json.dumps(settings.to_dict())


def read_spots(summary: str | Path, d: int) -> dict | None:
    """Read a path's spot annotation (d one-based), or None without one.

    The annotation is spot_id (zero-based, per kept source) and per spot the datasets of
    sources/spots with label as strings.

    Parameters
    ----------
    summary : str or Path
        The experiment_summary.h5 file.
    d : int
        Path (one-based).

    Returns
    -------
    dict or None
        The spot annotation, or None when the path has none.
    """
    with h5py.File(summary, "r") as f:
        key = f"Path{d}/sources/spots"
        if key not in f:
            return None
        g = f[key]
        labels = json.loads(g.attrs["labels"])
        out = {k: np.asarray(g[k][()]).ravel() for k in g}
        out["label"] = np.array([labels[i] for i in out["label"]])
        out["spot_id"] = np.asarray(f[f"Path{d}/sources/spatial/spot_id"][()]).ravel() - 1
        out["settings"] = json.loads(g.attrs["settings"])
    return out
