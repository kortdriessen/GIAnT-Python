"""A registered raster session as the annotator sees it.

Every trial's mean image on one canvas, and per-trial statistics.

Only the trial table and the alignment files (``*_ALIGNMENTDATA.h5``) are
read: each trial's per-channel mean image, its motion, recNegErr, the
online offsets and the frame origin. No movie and no raw data are opened,
so a session of hundreds of trials loads in seconds to a minute.

**The canvas.** Each trial's mean image is placed by its frame origin
(slap2/cropRow, slap2/cropCol; they differ between trials when
ROIs were deleted between acquisitions), then moved by a whole-pixel shift
onto a session template (median of up to 20 evenly spaced trials, refined
once), as SILo's rigid across-trial alignment does with its own images.
The canvas is cropped to the pixels imaged in at least one trial, with a
margin. This alignment is for viewing, statistics and the session image;
SILo aligns the trials again itself.

**The anchor trial.** annotations.h5 stores ROIs in the frame of one
registered trial (Path<n>/fn), and SILo moves them into its consensus
frame through that trial's map. The shifts are therefore taken relative to
an anchor trial (the trial an existing file names, else the trial that
matches the template best), so that a canvas pixel and the anchor's pixel
differ by a constant offset (:attr:`PathData.frame_offset`).

**Storage.** Images are kept at the imaged pixels only:
vals[trial, pixel, channel] with idx the pixels' flat canvas
indices, about a tenth of the dense size for sparse raster ROIs.
"""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePath

import h5py
import numpy as np
import numpy.typing as npt
from scipy import fft as sfft
from scipy import ndimage

from ..extraction.raster.trial import discard_frames
from ..pipeline.silo_session import _grid, _read

CACHE_VERSION = 2
#: Statistics of every trial, in the order the page shows them.
STAT_NAMES = (
    "bright_ch1",
    "bright_ch2",
    "match",
    "sharp",
    "motion_sd",
    "discard",
    "z_med",
    "z_range",
    "x_med",
    "y_med",
    "coverage",
    "n_frames",
)
MOTION_SD_FLAG = 1.5  # px; registration's "too much motion" rule
MOTION_THRESH = 2.0  # SILo's default motionThresh (frame discards)
CORE_FRACTION = 0.9  # a core pixel is imaged in this share of the trials
MARGIN = 10  # canvas margin around the imaged pixels, px


@dataclass
class _Raw:
    """What is read from one alignment file."""

    mean: np.ndarray  # (rows, cols, channels) float32
    motion_r: np.ndarray
    motion_c: np.ndarray
    rec_neg_err: np.ndarray
    online: np.ndarray  # (3, frames): x, y, z
    crop: tuple  # (cropRow, cropCol)
    align_hz: float
    failed: bool


def read_alignment(path: str | Path) -> _Raw:
    """Read the annotator's inputs from one ``*_ALIGNMENTDATA.h5``.

    Parameters
    ----------
    path : str or Path
        The alignment file (GIAnT-MATLAB's or GIAnT-Python's).

    Returns
    -------
    _Raw
        The mean image as (rows, cols, channels) and the traces.
    """
    with h5py.File(path, "r") as f:
        mean = np.asarray(f["meanIM"][()], np.float32)
        # MATLAB channels x rows x cols is (cols, rows, channels) in h5py
        if mean.ndim == 2:
            mean = mean[:, :, None]
        mean = mean.transpose(1, 0, 2)

        def vec(name: str) -> np.ndarray:
            """Read a dataset as a float vector (empty if absent).

            Parameters
            ----------
            name : str
                Dataset name in the file.

            Returns
            -------
            np.ndarray
                The dataset as a flat float64 vector; empty if absent.
            """
            if name not in f:
                return np.zeros(0)
            return np.asarray(f[name][()], np.float64).ravel()

        online = [vec(f"slap2/onlineMotion{k}") for k in ("Xshift", "Yshift", "Zshift")]
        n = max(len(o) for o in online)
        online = np.stack([o if len(o) == n else np.full(n, np.nan) for o in online])
        crop = (vec("slap2/cropRow"), vec("slap2/cropCol"))
        hz = vec("alignHz")
        failed = vec("registrationFailed")
        return _Raw(
            mean=np.ascontiguousarray(mean),
            motion_r=vec("motionDSr"),
            motion_c=vec("motionDSc"),
            rec_neg_err=vec("recNegErr"),
            online=online,
            crop=tuple(int(c[0]) if c.size else 0 for c in crop),
            align_hz=float(hz[0]) if hz.size else 80.0,
            failed=bool(failed[0]) if failed.size else False,
        )


def shift_image(img: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Shift an image so that out[r, c] = img[r + dr, c + dc], NaN where that is outside.

    Parameters
    ----------
    img : np.ndarray
        The image, (rows, cols, ...).
    dr : int
        Row shift, px.
    dc : int
        Column shift, px.

    Returns
    -------
    np.ndarray
        The shifted image, NaN where the source is outside img.
    """
    out = np.full_like(img, np.nan)
    h, w = img.shape[:2]
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = img[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    return out


def _centred(img: np.ndarray) -> np.ndarray:
    """Subtract the mean over finite pixels from an image, zero elsewhere.

    Parameters
    ----------
    img : np.ndarray
        The image.

    Returns
    -------
    np.ndarray
        img minus its mean over finite pixels, zero elsewhere (float32).
    """
    ok = np.isfinite(img)
    if not ok.any():
        return np.zeros(img.shape, np.float32)
    return np.where(ok, img - img[ok].mean(), 0).astype(np.float32)


class _Matcher:
    """Whole-pixel shifts onto a template by cross-correlation.

    Parameters
    ----------
    template : ndarray, (rows, cols)
        The template; NaN where not imaged.
    max_shift : int
        Largest shift searched per axis, px.
    """

    def __init__(self, template: np.ndarray, max_shift: int) -> None:
        """Transform the template once."""
        h, w = template.shape
        self.max_shift = int(max_shift)
        # padded so that shifts up to max_shift do not wrap around
        self.size = (
            sfft.next_fast_len(h + self.max_shift, real=True),
            sfft.next_fast_len(w + self.max_shift, real=True),
        )
        self.ft = np.conj(sfft.rfft2(_centred(template), self.size))

    def shift(self, img: np.ndarray) -> tuple:
        """Find the shift maximizing sum template[r, c] img[r+dr, c+dc].

        Parameters
        ----------
        img : np.ndarray
            The image to align to the template.

        Returns
        -------
        tuple
            (dr, dc), the row and column shift maximizing the correlation, px.
        """
        m = self.max_shift
        xc = sfft.irfft2(sfft.rfft2(_centred(img), self.size) * self.ft, self.size)
        rows = np.r_[0 : m + 1, self.size[0] - m : self.size[0]]
        cols = np.r_[0 : m + 1, self.size[1] - m : self.size[1]]
        win = xc[np.ix_(rows, cols)]
        k = np.unravel_index(int(np.argmax(win)), win.shape)
        dr = int(rows[k[0]])
        dc = int(cols[k[1]])
        dr = dr - self.size[0] if dr > m else dr
        dc = dc - self.size[1] if dc > m else dc
        return dr, dc


def _pearson(a: np.ndarray, b: np.ndarray, min_px: int = 100) -> float:
    """Compute the correlation of two vectors over the entries finite in both.

    Parameters
    ----------
    a : np.ndarray
        First vector.
    b : np.ndarray
        Second vector.
    min_px : int
        Fewest entries finite in both for a correlation to be computed.

    Returns
    -------
    float
        The Pearson correlation; NaN if fewer than min_px entries are finite in both
        or a vector is constant.
    """
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_px:
        return float("nan")
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else float("nan")


def sharpness(img: np.ndarray) -> float:
    """High-pass energy of an image relative to its brightness.

    The image minus its Gaussian blur (sigma 3 px, normalized for
    unimaged pixels), as a standard deviation over the mean. A trial that
    is out of focus or blurred by motion scores lower than the others.

    Parameters
    ----------
    img : np.ndarray
        The image, NaN where not imaged.

    Returns
    -------
    float
        The sharpness; NaN if fewer than 100 pixels are imaged or the mean is not positive.
    """
    ok = np.isfinite(img)
    if ok.sum() < 100:
        return float("nan")
    filled = np.where(ok, img, 0).astype(np.float32)
    weight = ndimage.gaussian_filter(ok.astype(np.float32), 3)
    low = ndimage.gaussian_filter(filled, 3) / np.maximum(weight, 1e-6)
    high = np.where(ok & (weight > 0.5), img - low, np.nan)
    mean = float(img[ok].mean())
    return float(np.nanstd(high) / mean) if mean > 0 else float("nan")


def _nan(shape: int | tuple[int, ...], dtype: npt.DTypeLike = np.float64) -> np.ndarray:
    """Return an array of NaN.

    Parameters
    ----------
    shape : int or tuple of int
        Shape of the array.
    dtype : dtype
        Data type of the array.

    Returns
    -------
    np.ndarray
        An array of NaN.
    """
    return np.full(shape, np.nan, dtype)


@dataclass
class PathData:
    """One imaging path's trials on the annotator's canvas.

    Attributes
    ----------
    path : int
        One-based path number.
    shape : tuple of int
        Canvas (rows, cols).
    idx : ndarray of int64, (pixels,)
        Flat canvas indices of the pixels imaged in at least one trial.
    vals : ndarray of float32, (trials, pixels, channels)
        The trials' aligned mean images at idx; NaN where a trial did
        not image a pixel, and for trials without an alignment file.
    present, failed : ndarray of bool, (trials,)
        Whether the trial has an alignment file; whether registration
        flagged it (the trial table's registration_failed, else the
        file's registrationFailed).
    frame_offset : ndarray of int, (trials, 2)
        trial pixel (row, col) = canvas pixel + frame_offset[trial].
    frame_shape : ndarray of int, (trials, 2)
        Each trial's registered frame size.
    anchor : int
        Zero-based anchor trial (see the module docstring).
    stems : list of str
        The trials' registered-movie stems (annotations.h5's fn).
    stats : dict of ndarray, (trials,)
        :data:`STAT_NAMES`.
    match_thresh : float
        min(0.9, median - 2 SD) of match over unflagged trials:
        the rule of SILo's valid-trial test, applied to these images.
    scale : ndarray, (channels,)
        99.5th percentile of the session image per channel, for display.
    align_hz : float
    """

    path: int
    shape: tuple
    idx: np.ndarray
    vals: np.ndarray
    present: np.ndarray
    failed: np.ndarray
    frame_offset: np.ndarray
    frame_shape: np.ndarray
    anchor: int
    stems: list
    stats: dict
    match_thresh: float
    scale: np.ndarray
    align_hz: float = 80.0
    core: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    @property
    def n_trials(self) -> int:
        """Trials of the session (also those without files)."""
        return int(self.vals.shape[0])

    @property
    def n_channels(self) -> int:
        """Channels of the mean images."""
        return int(self.vals.shape[2])

    @property
    def good(self) -> np.ndarray:
        """Trials that are present, unflagged and match the template."""
        match = self.stats["match"]
        ok = self.present & ~self.failed
        return ok & ~(match < self.match_thresh)

    def to_canvas(self, values: np.ndarray) -> np.ndarray:
        """Put per-pixel values (pixels, ...) on canvas images (..., rows, cols).

        Parameters
        ----------
        values : np.ndarray
            Per-pixel values, (pixels, ...).

        Returns
        -------
        np.ndarray
            Canvas images (..., rows, cols), NaN at the other pixels.
        """
        tail = values.shape[1:]
        out = _nan((self.shape[0] * self.shape[1],) + tail, np.float32)
        out[self.idx] = values
        out = out.reshape(self.shape + tail)
        return np.moveaxis(out, (0, 1), (-2, -1)) if tail else out

    def trial_image(self, trial: int) -> np.ndarray:
        """Return one trial's mean image.

        Parameters
        ----------
        trial : int
            Zero-based trial.

        Returns
        -------
        np.ndarray
            The trial's mean image, (channels, rows, cols).
        """
        return self.to_canvas(self.vals[trial])

    def mean_image(self, trials: np.ndarray | None = None) -> np.ndarray:
        """Compute the mean over trials, weighted by their frames.

        Parameters
        ----------
        trials : ndarray of bool, (trials,), optional
            The trials to average (default :attr:`good`; all present
            trials if none is good).

        Returns
        -------
        ndarray of float32, (channels, rows, cols)
            NaN where no chosen trial imaged a pixel.
        """
        return self.to_canvas(self.mean_values(trials))

    def mean_values(self, trials: np.ndarray | None = None) -> np.ndarray:
        """Return :meth:`mean_image` at the imaged pixels, (pixels, channels).

        An explicit selection with no present trials yields only NaNs.

        Parameters
        ----------
        trials : np.ndarray or None
            The trials to average, as in :meth:`mean_image`.

        Returns
        -------
        np.ndarray
            The weighted mean at the imaged pixels, (pixels, channels) float32.
        """
        sel = self.good if trials is None else np.asarray(trials, bool)
        sel = sel & self.present
        if not sel.any():
            if trials is not None:
                return _nan(self.vals.shape[1:], np.float32)
            sel = self.present.copy()
        w = np.nan_to_num(self.stats["n_frames"][sel], nan=1.0)
        w = np.maximum(w, 1.0).astype(np.float32)[:, None, None]
        v = self.vals[sel]
        ok = np.isfinite(v)
        num = np.where(ok, v, 0) * w
        den = (ok * w).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (num.sum(0) / den).astype(np.float32)

    def canvas_to_trial(self, xy: np.ndarray, trial: int) -> np.ndarray:
        """Convert canvas points [x, y] to a trial's frame, same convention.

        Canvas points are [x, y] (column, row; pixel (r, c) covers
        [c, c+1) x [r, r+1)).

        Parameters
        ----------
        xy : np.ndarray
            Canvas points, (n, 2) or (2,).
        trial : int
            Zero-based trial.

        Returns
        -------
        np.ndarray
            The points in the trial's frame, (n, 2).
        """
        off = self.frame_offset[trial]
        return np.asarray(xy, np.float64).reshape(-1, 2) + [off[1], off[0]]

    def trial_to_canvas(self, xy: np.ndarray, trial: int) -> np.ndarray:
        """Return the inverse of :meth:`canvas_to_trial`.

        Parameters
        ----------
        xy : np.ndarray
            Points in the trial's frame, (n, 2) or (2,).
        trial : int
            Zero-based trial.

        Returns
        -------
        np.ndarray
            The points on the canvas, (n, 2).
        """
        off = self.frame_offset[trial]
        return np.asarray(xy, np.float64).reshape(-1, 2) - [off[1], off[0]]

    def mask_values(self, mask: np.ndarray) -> np.ndarray:
        """Each trial's mean over a canvas mask, (trials, channels).

        Parameters
        ----------
        mask : ndarray of bool, (rows, cols)
            Canvas pixels.

        Returns
        -------
        ndarray
            NaN for trials that imaged none of the mask's pixels.
        """
        inside = np.asarray(mask, bool).ravel()[self.idx]
        if not inside.any():
            return _nan((self.n_trials, self.n_channels))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(self.vals[:, inside], axis=1)


def _stem(name: str) -> str:
    """Return a registered movie's file stem.

    Parameters
    ----------
    name : str
        The movie's file name or path.

    Returns
    -------
    str
        The file stem; empty if name is empty.
    """
    return PurePath(str(name).replace("\\", "/")).stem if name else ""


def _signature(files: Sequence[Path | None], extra: object) -> str:
    """Return the identity of a path's inputs: names, sizes, times and settings.

    Parameters
    ----------
    files : sequence of (Path or None)
        The trials' alignment files.
    extra : object
        Further settings, JSON-serializable.

    Returns
    -------
    str
        A JSON string identifying the inputs.
    """
    rec = []
    for p in files:
        if p is None or not p.exists():
            rec.append(None)
        else:
            st = p.stat()
            rec.append([p.name, st.st_size, st.st_mtime_ns])
    return json.dumps([CACHE_VERSION, rec, extra], sort_keys=True)


def _samples(ok: np.ndarray, n: int = 20) -> np.ndarray:
    """Pick up to n evenly spaced trials among those ok.

    Parameters
    ----------
    ok : np.ndarray
        Boolean mask of the eligible trials.
    n : int
        Most trials to pick.

    Returns
    -------
    np.ndarray
        Indices of the picked trials.
    """
    t = np.flatnonzero(ok)
    if t.size == 0:
        return t
    pick = np.round(np.linspace(0, t.size - 1, min(n, t.size))).astype(int)
    return t[np.unique(pick)]


def build_path(
    path: int,
    files: Sequence[Path | None],
    stems: Sequence[str],
    table_failed: np.ndarray | None = None,
    anchor_stem: str = "",
    max_shift: int = 15,
    workers: int = 8,
) -> PathData | None:
    """Read one path's alignment files and put its trials on a canvas.

    Parameters
    ----------
    path : int
        One-based path number.
    files : sequence of (Path or None)
        The trials' alignment files (None or missing: no data).
    stems : sequence of str
        The trials' registered-movie stems.
    table_failed : ndarray of bool, optional
        The trial table's registration_failed for this path; the
        files' own flags if None.
    anchor_stem : str
        Stem of the trial to anchor the canvas to (an existing
        annotation's fn); the best-matching trial if empty or unknown.
    max_shift : int
        Largest across-trial shift searched, px.
    workers : int
        Threads reading files and matching images.

    Returns
    -------
    PathData or None
        None if no trial of the path has a readable alignment file.
    """
    n = len(files)

    def load(p: str | Path | None) -> _Raw | None:
        """Read one file, or return None.

        Parameters
        ----------
        p : str or Path or None
            The alignment file.

        Returns
        -------
        _Raw or None
            The file's contents; None if p is None, missing or not readable.
        """
        if p is None or not Path(p).exists():
            return None
        try:
            return read_alignment(p)
        except (OSError, KeyError, ValueError) as e:
            warnings.warn(f"{Path(p).name}: not readable ({e})")
            return None

    with ThreadPoolExecutor(max(1, workers)) as pool:
        raw = list(pool.map(load, files))
        present = np.array([r is not None for r in raw])
        if not present.any():
            return None
        failed = np.array([bool(r is not None and r.failed) for r in raw])
        if table_failed is not None and len(table_failed) == n:
            failed = np.asarray(table_failed, bool) & present | failed
        n_ch = max(r.mean.shape[2] for r in raw if r is not None)
        crop = np.array([r.crop if r is not None else (0, 0) for r in raw], int)
        place = crop - crop[present].min(0)
        place[~present] = 0
        fshape = np.array([r.mean.shape[:2] if r is not None else (0, 0) for r in raw], int)
        h0, w0 = (place + fshape)[present].max(0)

        def summed(t: int, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
            """Return trial t's channel sum on the uncropped canvas.

            Parameters
            ----------
            t : int
                Zero-based trial.
            shift : tuple of int
                Whole-pixel (dr, dc) shift applied to the image.

            Returns
            -------
            np.ndarray
                The channel sum on the uncropped canvas, (rows, cols).
            """
            img = _nan((h0, w0), np.float32)
            r, c = place[t]
            s = raw[t].mean.sum(2)  # NaN where any channel is, as SILo
            img[r : r + s.shape[0], c : c + s.shape[1]] = s
            return shift_image(img, *shift) if any(shift) else img

        ok = present & ~failed
        ok = ok if ok.any() else present
        moved = bool(place[present].any())
        common = None
        if moved:
            # regions imaged in some trials only (deleted ROIs) would pull
            # the alignment: match on the pixels most trials imaged
            count = np.zeros((h0, w0), np.int32)
            for t in np.flatnonzero(ok):
                count += np.isfinite(summed(t))
            common = count >= CORE_FRACTION * ok.sum()

        def masked(img: np.ndarray) -> np.ndarray:
            """Restrict an image to the common pixels.

            Parameters
            ----------
            img : np.ndarray
                The image.

            Returns
            -------
            np.ndarray
                img on the common pixels (NaN elsewhere); img if there are no
                common pixels to restrict to.
            """
            return img if common is None else np.where(common, img, np.nan)

        samples = _samples(ok)
        shifts = np.zeros((n, 2), int)
        for _ in range(2):  # template, align; rebuild, align again
            stack = np.stack([masked(summed(t, shifts[t])) for t in samples])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                matcher = _Matcher(np.nanmedian(stack, 0), max_shift)
            got = pool.map(
                lambda t: matcher.shift(masked(summed(t))),
                np.flatnonzero(present),
            )
            shifts[present] = np.array(list(got), int).reshape(-1, 2)
        del stack

        def template_vec(sh: np.ndarray) -> np.ndarray:
            """Compute the template and trials' sums at the common pixels.

            For shifts sh (dense, for the samples and one trial at a time).

            Parameters
            ----------
            sh : np.ndarray
                Whole-pixel shifts, (trials, 2).

            Returns
            -------
            np.ndarray
                The median over the samples of the shifted channel sums at the common
                pixels.
            """
            stack = np.stack([masked(summed(t, sh[t])) for t in samples])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmedian(stack, 0)

        tmpl = template_vec(shifts)
        corr = _nan(n)
        got = pool.map(
            lambda t: _pearson(tmpl.ravel(), masked(summed(t, shifts[t])).ravel()),
            np.flatnonzero(present),
        )
        corr[present] = list(got)

        anchor = -1
        if anchor_stem:
            names = [_stem(s) for s in stems]
            for cand in (anchor_stem, _stem(anchor_stem)):
                if cand in names and present[names.index(cand)]:
                    anchor = names.index(cand)
                    break
        if anchor < 0:
            score = np.where(ok, np.nan_to_num(corr, nan=-2.0), -3.0)
            anchor = int(np.argmax(score))
        shifts[present] -= shifts[anchor]

        aligned = place - shifts
        lower = aligned[present].min(0)
        h, w = (aligned + fshape)[present].max(0) - lower
        union = np.zeros((h, w), bool)
        for t in np.flatnonzero(present):
            r, c = aligned[t] - lower
            nh, nw = fshape[t]
            union[r : r + nh, c : c + nw] |= np.isfinite(raw[t].mean).any(2)
        rows, cols = np.flatnonzero(union.any(1)), np.flatnonzero(union.any(0))
        r0, r1 = 0, h
        c0, c1 = 0, w
        if rows.size:
            r0, r1 = max(0, rows[0] - MARGIN), min(h, rows[-1] + 1 + MARGIN)
            c0, c1 = max(0, cols[0] - MARGIN), min(w, cols[-1] + 1 + MARGIN)
        shape = (int(r1 - r0), int(c1 - c0))
        sub = union[r0:r1, c0:c1]
        idx = np.flatnonzero(sub).astype(np.int64)
        pr, pc = np.unravel_index(idx, shape)

        offset = lower + [r0, c0] - aligned
        vals = _nan((n, idx.size, n_ch), np.float32)
        for t in np.flatnonzero(present):
            m = raw[t].mean
            rr, cc = pr + offset[t, 0], pc + offset[t, 1]
            inside = (rr >= 0) & (rr < m.shape[0]) & (cc >= 0) & (cc < m.shape[1])
            vals[t, inside, : m.shape[2]] = m[rr[inside], cc[inside]]

        data = PathData(
            path=path,
            shape=shape,
            idx=idx,
            vals=vals,
            present=present,
            failed=failed,
            frame_offset=offset,
            frame_shape=fshape,
            anchor=anchor,
            stems=[_stem(s) for s in stems],
            stats={},
            match_thresh=0.9,
            scale=np.ones(n_ch),
            align_hz=float(np.median([r.align_hz for r in raw if r is not None])),
        )
        _statistics(data, raw, ok, moved, pool)
    return data


def _statistics(
    data: PathData,
    raw: list[_Raw | None],
    ok: np.ndarray,
    moved: bool,
    pool: ThreadPoolExecutor,
) -> None:
    """Fill data.stats, match_thresh, core and scale."""
    n, present = data.n_trials, data.present
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sums = data.vals.sum(2)  # (trials, pixels); NaN-propagating
        imaged = np.isfinite(sums)
        core = imaged[ok].mean(0) >= CORE_FRACTION
        if not core.any():
            core = imaged.any(0)
        tmpl = np.nanmedian(sums[_samples(ok)], 0)
        use = core if moved else np.ones(core.shape, bool)
        match = np.array([
            _pearson(tmpl[use], sums[t, use]) if present[t] else np.nan for t in range(n)
        ])
        known = match[ok & np.isfinite(match)]
        thresh = 0.9
        if known.size:
            sd = float(np.std(known, ddof=1)) if known.size > 1 else 0.0
            thresh = float(min(0.9, np.median(known) - 2 * sd))
        bright = np.nanmean(data.vals[:, core], axis=1)  # (trials, ch)
        ref = np.nanmedian(bright[ok], axis=0)
        bright = bright / np.where(ref > 0, ref, np.nan)

        def sharp(t: int) -> float:
            """Return the sharpness of trial t's channel sum.

            Parameters
            ----------
            t : int
                Zero-based trial.

            Returns
            -------
            float
                The sharpness of the trial's channel sum on the canvas.
            """
            return sharpness(data.to_canvas(sums[t]))

        sh = _nan(n)
        sh[present] = list(pool.map(sharp, np.flatnonzero(present)))
        sh = sh / np.nanmedian(sh[ok]) if np.isfinite(sh[ok]).any() else sh

        st = {k: _nan(n) for k in STAT_NAMES}
        st["bright_ch1"] = bright[:, 0]
        st["bright_ch2"] = bright[:, 1] if bright.shape[1] > 1 else _nan(n)
        st["match"], st["sharp"] = match, sh
        st["coverage"] = np.where(present, (imaged & core).sum(1) / max(1, core.sum()), np.nan)
        for t in np.flatnonzero(present):
            r = raw[t]
            if r.motion_r.size:
                st["motion_sd"][t] = max(np.nanstd(r.motion_r), np.nanstd(r.motion_c))
                st["n_frames"][t] = r.motion_r.size
            if r.rec_neg_err.size >= 10:
                try:
                    st["discard"][t] = float(
                        discard_frames(r.rec_neg_err, r.align_hz, MOTION_THRESH, 0.0).mean()
                    )
                except (ValueError, IndexError, FloatingPointError):
                    pass
            x, y, z = r.online
            if np.isfinite(z).any():
                st["z_med"][t] = np.nanmedian(z)
                st["z_range"][t] = np.nanmax(z) - np.nanmin(z)
            if np.isfinite(x).any():
                st["x_med"][t] = np.nanmedian(x)
            if np.isfinite(y).any():
                st["y_med"][t] = np.nanmedian(y)
        data.stats, data.match_thresh, data.core = st, thresh, core
        mean = data.mean_values(None)
        scale = []
        for ch in range(data.n_channels):
            v = mean[:, ch]
            v = v[np.isfinite(v) & (v > 0)]
            scale.append(float(np.percentile(v, 99.5)) if v.size else 1.0)
        data.scale = np.array(scale)


def save_cache(data: PathData, path: str | Path, signature: str) -> None:
    """Write data to path (.npz), replacing it at once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez(
            fh,
            signature=np.array(signature),
            meta=np.array(
                json.dumps({
                    "path": data.path,
                    "shape": list(data.shape),
                    "anchor": data.anchor,
                    "stems": data.stems,
                    "match_thresh": data.match_thresh,
                    "align_hz": data.align_hz,
                })
            ),
            idx=data.idx,
            vals=data.vals,
            present=data.present,
            failed=data.failed,
            frame_offset=data.frame_offset,
            frame_shape=data.frame_shape,
            scale=data.scale,
            core=data.core,
            **{f"stat_{k}": v for k, v in data.stats.items()},
        )
    os.replace(tmp, path)


def load_cache(path: str | Path, signature: str) -> PathData | None:
    """Return the cached :class:`PathData` at path if its inputs are the same.

    Parameters
    ----------
    path : str or Path
        The cache file (.npz).
    signature : str
        The inputs' signature; the cache is used only if it matches.

    Returns
    -------
    PathData or None
        The cached data; None if the file is missing, not usable or its signature
        differs (signature).
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["signature"]) != signature:
                return None
            meta = json.loads(str(z["meta"]))
            return PathData(
                path=int(meta["path"]),
                shape=tuple(meta["shape"]),
                idx=z["idx"],
                vals=z["vals"],
                present=z["present"],
                failed=z["failed"],
                frame_offset=z["frame_offset"],
                frame_shape=z["frame_shape"],
                anchor=int(meta["anchor"]),
                stems=list(meta["stems"]),
                stats={k: z[f"stat_{k}"] for k in STAT_NAMES},
                match_thresh=float(meta["match_thresh"]),
                scale=z["scale"],
                align_hz=float(meta["align_hz"]),
                core=z["core"],
            )
    except (OSError, KeyError, ValueError) as e:
        warnings.warn(f"{path.name}: cache not usable ({e}); rebuilding")
        return None


@dataclass
class AnnotatorSession:
    """A registered raster session: its trial table and its paths' data.

    Attributes
    ----------
    table_path : Path
    savedr, moco_dir : Path
        The session's output folder and its registration folder.
    filename, fn_reg_ds, fn_adata : ndarray of object, (paths, trials)
        The trial table's grids (raw file, registered movie, alignment
        file of each trial-path; empty where a path has no such trial).
    registration_failed : ndarray of bool, (paths, trials)
    start_min : ndarray, (trials,)
        Trial start times in minutes after the first trial (NaN if the
        table has none).
    max_shift, workers : int
    cache_dir : Path or None
        Where each path's data is cached (None: no cache).
    """

    table_path: Path
    savedr: Path
    moco_dir: Path
    filename: np.ndarray
    fn_reg_ds: np.ndarray
    fn_adata: np.ndarray
    registration_failed: np.ndarray
    start_min: np.ndarray
    max_shift: int = 15
    workers: int = 8
    cache_dir: Path | None = None
    _paths: dict = field(default_factory=dict, repr=False)

    @classmethod
    def open(
        cls,
        table: str | Path,
        moco_dir: str | Path | None = None,
        max_shift: int = 15,
        workers: int = 8,
        cache: bool = True,
    ) -> AnnotatorSession:
        """Read a registered session's trial table.

        Parameters
        ----------
        table : str or Path
            trial_table.h5 or its folder.
        moco_dir : str or Path, optional
            Registration folder (default <savedr>/motion_correction).
        max_shift : int
            Largest across-trial shift searched, px.
        workers : int
            Threads reading files.
        cache : bool
            Keep each path's data in <savedr>/annotations/cache.

        Returns
        -------
        AnnotatorSession

        Raises
        ------
        ValueError
            If the table has no registration.
        """
        table = Path(table)
        if table.is_dir():
            table = table / "trial_table.h5"
        with h5py.File(table, "r") as f:
            row_major = False
            if "row_major" in f:
                row_major = bool(np.asarray(f["row_major"][()]).ravel()[0])
            filename = np.atleast_2d(_read(f, "filename", row_major))
            shape = filename.shape
            reg = _read(f, "motion_correction/fn_reg_ds", row_major)
            ada = _read(f, "motion_correction/fn_adata", row_major)
            failed = _read(f, "motion_correction/registration_failed", row_major)
            savedr = _read(f, "savedr", row_major)
            start = _read(f, "slap2_info/trial_start_time_inferred", row_major)
        if reg is None or ada is None:
            raise ValueError(f"{table} has no registration (giant register)")
        savedr = Path(str(savedr.ravel()[0]) if savedr is not None else table.parent)
        failed = (
            np.zeros(shape, bool)
            if failed is None or np.size(failed) != shape[0] * shape[1]
            else _grid(failed, shape).astype(bool)
        )
        start_min = _nan(shape[1])
        if start is not None and np.size(start) == shape[1]:
            days = np.asarray(start, np.float64).ravel()
            start_min = (days - np.nanmin(days)) * 1440.0
        return cls(
            table_path=table,
            savedr=savedr,
            moco_dir=Path(moco_dir or savedr / "motion_correction"),
            filename=filename,
            fn_reg_ds=_grid(reg, shape),
            fn_adata=_grid(ada, shape),
            registration_failed=failed,
            start_min=start_min,
            max_shift=int(max_shift),
            workers=int(workers),
            cache_dir=(savedr / "annotations" / "cache") if cache else None,
        )

    @property
    def n_paths(self) -> int:
        """Imaging paths of the session."""
        return int(self.filename.shape[0])

    @property
    def n_trials(self) -> int:
        """Trials of the session."""
        return int(self.filename.shape[1])

    def stem(self, d: int, t: int) -> str:
        """Return the registered-movie stem of zero-based path d, trial t.

        Parameters
        ----------
        d : int
            Zero-based path.
        t : int
            Zero-based trial.

        Returns
        -------
        str
            The movie's file stem; empty if none is named.
        """
        return _stem(str(self.fn_reg_ds[d, t] or ""))

    def alignment(self, d: int, t: int) -> Path | None:
        """Return the alignment file of zero-based path d, trial t, if named.

        Parameters
        ----------
        d : int
            Zero-based path.
        t : int
            Zero-based trial.

        Returns
        -------
        Path or None
            The alignment file in the registration folder; None if none is named.
        """
        name = str(self.fn_adata[d, t] or "")
        return (self.moco_dir / name) if name else None

    def chunks(self, d: int) -> list:
        """Return runs of consecutive trials read from the same raw file.

        These are the acquisitions of a chunked session.

        Parameters
        ----------
        d : int
            Zero-based path.

        Returns
        -------
        list
            (first, last) zero-based trial pairs, inclusive.
        """
        names = [str(x or "") for x in self.filename[d]]
        out, start = [], 0
        for t in range(1, len(names) + 1):
            if t == len(names) or names[t] != names[start]:
                out.append((start, t - 1))
                start = t
        return out

    def path(self, d: int, anchor_stem: str = "") -> PathData | None:
        """Return zero-based path d's data, built (or read from the cache) on first use.

        Parameters
        ----------
        d : int
            Zero-based path.
        anchor_stem : str
            Preferred anchor trial (used when the path is first built).

        Returns
        -------
        PathData or None
            None if this path has no readable alignment file.
        """
        if d in self._paths:
            return self._paths[d]
        files = [self.alignment(d, t) for t in range(self.n_trials)]
        stems = [self.stem(d, t) for t in range(self.n_trials)]
        sig = _signature(
            files,
            {
                "anchor": anchor_stem,
                "max_shift": self.max_shift,
                "failed": self.registration_failed[d].astype(int).tolist(),
            },
        )
        cache = self.cache_dir / f"path{d + 1}.npz" if self.cache_dir else None
        data = load_cache(cache, sig) if cache is not None else None
        if data is None:
            data = build_path(
                d + 1,
                files,
                stems,
                self.registration_failed[d],
                anchor_stem,
                self.max_shift,
                self.workers,
            )
            if data is not None and cache is not None:
                try:
                    save_cache(data, cache, sig)
                except OSError as e:
                    warnings.warn(f"annotator cache not written ({e})")
        self._paths[d] = data
        return data

    def trial_traces(self, d: int, t: int) -> dict:
        """Read one trial's motion and online-offset traces from its alignment file.

        Parameters
        ----------
        d : int
            Zero-based path.
        t : int
            Zero-based trial.

        Returns
        -------
        dict
            motion_r, motion_c, rec_neg_err, online_x, online_y,
            online_z (lists) and align_hz; empty if the trial has no alignment
            file.
        """
        p = self.alignment(d, t)
        if p is None or not p.exists():
            return {}
        r = read_alignment(p)
        return {
            "motion_r": r.motion_r,
            "motion_c": r.motion_c,
            "rec_neg_err": r.rec_neg_err,
            "online_x": r.online[0],
            "online_y": r.online[1],
            "online_z": r.online[2],
            "align_hz": r.align_hz,
        }
