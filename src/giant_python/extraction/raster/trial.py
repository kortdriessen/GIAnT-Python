"""Load and localize one registered SLAP2 trial as SiLo does.

Port of GIAnT-MATLAB's loadAndProcessTrialAsync.m: the registered 80 Hz
movie (``*_REGISTERED_DOWNSAMPLED-80Hz.h5`` or .tif, channels
interleaved by frame) and its ``*_ALIGNMENTDATA.h5`` give the activity
channel, NaN at the frames discarded for motion (from recNegErr) and at
the first discardInitial_s, the variance factor slap2.varFacDS and
the trial's mean image; :func:`localize_trial` then runs
:func:`~giant_python.extraction.raster.localization.localize_sources`, with
the F0 network's <trial>_BASELINE-80Hz.h5 when a baseline folder is
given (GIAnT-MATLAB branch localization-network-baseline).

Arrays are (frames, rows, cols) in MATLAB's row and column orientation
(the TIFF pages are transposed, as MATLAB's reader returns them).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from .localization import (
    RasterLocalization,
    RasterLocalizationParams,
    check_inputs,
    localize_sources,
    matlab_prctile,
)


def _medfilt1_zeropad(x: np.ndarray, n: int) -> np.ndarray:
    """Apply MATLAB medfilt1(x, n): zero padding.

    For even n the median of x(k - n/2 : k + n/2 - 1).

    Parameters
    ----------
    x : np.ndarray
        The signal.
    n : int
        Window length.

    Returns
    -------
    np.ndarray
        The median filtered signal, as long as x.
    """
    lo = n // 2 if n % 2 == 0 else (n - 1) // 2
    hi = n - 1 - lo
    xp = np.concatenate([np.zeros(lo), x, np.zeros(hi)])
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, n), axis=1)


def _dilate(b: np.ndarray, w: int) -> np.ndarray:
    """Dilate a 1-D binary array with a window of w (outside counts as false).

    Parameters
    ----------
    b : np.ndarray
        Boolean array.
    w : int
        Window length.

    Returns
    -------
    np.ndarray
        Boolean array, True where the window around the sample holds a True.
    """
    h = w // 2
    p = np.concatenate([np.zeros(h, bool), b, np.zeros(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).any(1)


def _erode(b: np.ndarray, w: int) -> np.ndarray:
    """Erode a 1-D binary array with a window of w (outside counts as true).

    Parameters
    ----------
    b : np.ndarray
        Boolean array.
    w : int
        Window length.

    Returns
    -------
    np.ndarray
        Boolean array, True where the window around the sample holds only True.
    """
    h = w // 2
    p = np.concatenate([np.ones(h, bool), b, np.ones(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).all(1)


def discard_frames(
    rec_neg_err: np.ndarray,
    align_hz: float,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
) -> np.ndarray:
    """Return SiLo's motion discards from the alignment's recNegErr.

    recNegErr minus its 4 s median, normalized by the larger of its 5th
    percentile's magnitude and 0.005, above motion_thresh (dilated by
    about 50 ms, kept where above half the threshold, then closed); plus the
    first discard_initial_s.

    Parameters
    ----------
    rec_neg_err : np.ndarray
        The alignment's recNegErr.
    align_hz : float
        Frame rate of the registered movie.
    motion_thresh : float
        Threshold on the normalized recNegErr.
    discard_initial_s : float
        Seconds at the start that are discarded.

    Returns
    -------
    np.ndarray
        Boolean array with a value per frame, True at the discarded frames.
    """
    rne = np.asarray(rec_neg_err, dtype=np.float64).ravel()
    tmp = rne - _medfilt1_zeropad(rne, math.floor(4 * align_hz + 0.5))
    tmp = -tmp / min(-0.005, matlab_prctile(tmp, 5))
    window = 2 * math.ceil(0.025 * align_hz) + 1
    over = _dilate(tmp > motion_thresh, window) & (tmp > motion_thresh / 2)
    d = _erode(_dilate(over, window), window)
    d[: math.ceil(discard_initial_s * align_hz)] = True
    return d


@dataclass
class RegisteredTrial:
    """One trial prepared for localization.

    Attributes
    ----------
    movie : ndarray of shape (frames, rows, cols), or SparseMovie
        The activity channel, NaN at discarded frames; a
        :class:`SparseMovie` when loaded with lazy.
    var_factor : ndarray of the same shape, a PixelReader, or None
        slap2.varFacDS (None for raster imaging); a
        :class:`PixelReader` when loaded with lazy.
    mean_im : ndarray of shape (rows, cols, channels)
        Mean over all frames, NaN where more than nan_thresh is missing.
    discard : ndarray of bool
        Discarded frames.
    align_hz : float
        Frame rate of the registered movie.
    half_ims : ndarray of shape (2, rows, cols, channels), or None
        Mean images of two independent halves of the frames (MATLAB's
        halfIMs, for the patchwise across-trial alignment); only when
        asked for.
    """

    movie: np.ndarray
    var_factor: np.ndarray | None
    mean_im: np.ndarray
    discard: np.ndarray
    align_hz: float
    half_ims: np.ndarray | None = None


def trial_halves(n_frames: int, block_len: int) -> np.ndarray:
    """Split a trial's frames into two halves of equal size.

    Port of trialHalves.m: alternating blocks of block_len frames
    (neighbouring frames share noise); the larger half's last frames move to
    the other half until the two are equal to a frame.

    Returns
    -------
    ndarray of int, shape (n_frames,)
        0 or 1 for each frame (MATLAB's 1 and 2).
    """
    half = (np.arange(n_frames) // max(1, int(block_len))) % 2
    n_first = int((half == 0).sum())
    n_move = abs(2 * n_first - n_frames) // 2
    if n_move > 0:
        big = int(2 * n_first < n_frames)
        half[np.flatnonzero(half == big)[-n_move:]] = 1 - big
    return half


def half_mean_images(stack: np.ndarray, half: np.ndarray, nan_thresh: float) -> np.ndarray:
    """Mean images of the two halves of a trial (MATLAB's halfIMs).

    Parameters
    ----------
    stack : ndarray of shape (frames, channels, rows, cols)
        The registered movie, all frames.
    half : ndarray of int, shape (frames,)
        0 or 1 for each frame (:func:`trial_halves`).
    nan_thresh : float
        A pixel missing in more than this fraction of a half's frames
        (averaged over channels) is NaN in that half.

    Returns
    -------
    ndarray of float32, shape (2, rows, cols, channels)
    """
    sums = _HalfSums(stack.shape[1:])
    for a in range(0, stack.shape[0], sums.block):
        sums.add(stack[a : a + sums.block], half[a : a + sums.block])
    return sums.images(half, nan_thresh)


def _channel_means(stack: np.ndarray, nan_thresh: float) -> tuple:
    """Return the mean image of each channel and the pixels missing in many frames.

    The mean image ignores NaN; the pixels are those missing
    in more than nan_thresh of the frames, averaged over channels.

    np.nanmean(stack, axis=0) and np.isnan(stack).mean(axis=(0, 1))
    one channel at a time: the same values (the frames are summed in the
    same order per pixel; the missing samples are counted exactly), with a
    copy of one channel at a time instead of all of them.

    Parameters
    ----------
    stack : ndarray of shape (frames, channels, rows, cols)

    Returns
    -------
    mean_im : ndarray of shape (rows, cols, channels)
    missing : ndarray of bool, shape (rows, cols)
    """
    n_frames, n_ch, rows, cols = stack.shape
    means = np.empty((rows, cols, n_ch), dtype=stack.dtype)
    gaps = np.zeros((rows, cols), dtype=np.int64)
    for ch in range(n_ch):
        plane = stack[:, ch]
        with np.errstate(invalid="ignore"):
            means[:, :, ch] = np.nanmean(plane, axis=0)
        gaps += np.isnan(plane).sum(axis=0)
    total = np.float64(n_frames * n_ch)
    with np.errstate(invalid="ignore", divide="ignore"):
        missing = gaps / total > nan_thresh
    return means, missing


class PixelReader:
    """A (frames, rows, cols) dataset left in its HDF5 file and read at chosen pixels.

    It is stored as MATLAB's rows x cols x frames, so
    (frames, cols, rows) in the file.

    :func:`~giant_python.extraction.raster.localization.localize_sources`
    takes one for the variance factor and for the baseline: it needs them at
    the valid pixels only, a few percent of the frame.
    """

    def __init__(self, path: str | Path, dataset: str, block: int = 256) -> None:
        """Open dataset of the file for its shape.

        block is the
        number of frames :meth:`at_pixels` reads at a time from a dataset
        without spatial tiles; a tiled one is read tile by tile, all frames
        of a tile at once.
        """
        self.path, self.dataset, self.block = Path(path), dataset, block
        with h5py.File(self.path, "r") as f:
            n, cols, rows = f[dataset].shape
        self.shape = (n, rows, cols)

    def at_pixels(self, vidx: np.ndarray) -> np.ndarray:
        """Read float32 (frames, len(vidx)) at the row-major pixels vidx.

        Only the storage chunks that hold a requested pixel are read (the
        baseline is stored in tiles of 64 x 64 pixels); of a dataset stored
        frame by frame, the rectangle around the requested pixels.

        Parameters
        ----------
        vidx : np.ndarray
            Row-major pixel indices.

        Returns
        -------
        np.ndarray
            float32 (frames, len(vidx)), the values at the pixels.
        """
        n, rows, cols = self.shape
        vidx = np.asarray(vidx, np.int64)
        # in memory pixel by pixel, as numpy lays out ``array[:, vidx]``:
        # sums over the frames of arrays made from it then add in the same
        # order as with the whole array, to the last bit
        out = np.empty((len(vidx), n), np.float32).T
        if not len(vidx):
            return out
        r, c = vidx // cols, vidx % cols
        with h5py.File(self.path, "r") as f:
            d = f[self.dataset]  # (frames, cols, rows)
            chunks = d.chunks or d.shape
            if chunks[1] < cols or chunks[2] < rows:
                tile = (c // chunks[1]) * (rows // chunks[2] + 1) + r // chunks[2]
                for t in np.unique(tile):
                    k = np.flatnonzero(tile == t)
                    c0 = int(c[k[0]] // chunks[1]) * chunks[1]
                    r0 = int(r[k[0]] // chunks[2]) * chunks[2]
                    part = d[:, c0 : c0 + chunks[1], r0 : r0 + chunks[2]]
                    out[:, k] = part[:, c[k] - c0, r[k] - r0]
            else:
                c0, c1 = int(c.min()), int(c.max()) + 1
                r0, r1 = int(r.min()), int(r.max()) + 1
                for a in range(0, n, self.block):
                    part = d[a : a + self.block, c0:c1, r0:r1]
                    out[a : a + part.shape[0]] = part[:, c - c0, r - r0]
        return out

    def __array__(self, dtype: npt.DTypeLike | None = None, copy: bool | None = None) -> np.ndarray:
        """Return the whole dataset (for code that wants the array).

        Parameters
        ----------
        dtype : dtype, optional
            Type of the returned array; float32 if None.
        copy : bool, optional
            Accepted for numpy's array protocol; the array is always a new one.

        Returns
        -------
        np.ndarray
            The dataset as (frames, rows, cols).
        """
        with h5py.File(self.path, "r") as f:
            a = np.asarray(f[self.dataset][()], np.float32)
        a = np.ascontiguousarray(a.transpose(0, 2, 1))
        return a if dtype is None else a.astype(dtype, copy=False)


class SparseMovie:
    """A trial's activity channel kept at the pixels imaged in each block of frames.

    The scan images a few percent of the registered frame.

    Stands in for the (frames, rows, cols) array, NaN where a pixel was
    not imaged, at a discarded frame, or in an exclusion zone:
    :func:`~giant_python.extraction.raster.localization.localize_sources`
    asks it for the valid pixels and for the movie at those.

    Parameters
    ----------
    shape : tuple
        (frames, rows, cols).
    blocks : list
        (first frame, last frame + 1, pixels, values) per block of
        frames: the row-major pixels with a sample in the block (sorted) and
        their float32 values (frames of the block, pixels).
    discard : ndarray of bool, shape (frames,)
        Discarded frames.
    seen : ndarray of int, shape (rows * cols,)
        Samples of each pixel in the frames not discarded.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        blocks: list[tuple[int, int, np.ndarray, np.ndarray]],
        discard: np.ndarray,
        seen: np.ndarray,
        exclude: np.ndarray | None = None,
    ) -> None:
        """Keep the blocks.

        exclude (optional) is a boolean array
        (rows, cols), True at the pixels read as NaN; it is used as
        given, :meth:`excluding` converts a mask to boolean.
        """
        self.shape = tuple(int(v) for v in shape)
        self.blocks, self.discard, self.seen = blocks, discard, seen
        self.exclude = exclude

    def excluding(self, mask: np.ndarray) -> SparseMovie:
        """Return the movie with the pixels of mask (rows, cols) set to NaN.

        Parameters
        ----------
        mask : np.ndarray
            Pixels to read as NaN, converted to boolean.

        Returns
        -------
        SparseMovie
            A movie that also excludes the pixels of any mask given before.
        """
        mask = np.asarray(mask, bool)
        if self.exclude is not None:
            mask = mask | self.exclude
        return SparseMovie(self.shape, self.blocks, self.discard, self.seen, mask)

    def valid_pixels(self, nan_thresh: float) -> np.ndarray:
        """Return the pixels with a sample in at least 1 - nan_thresh of the frames.

        This is np.isnan(movie).mean(0) < nan_thresh of the array.

        Parameters
        ----------
        nan_thresh : float
            Largest fraction of missing frames of a valid pixel (exclusive).

        Returns
        -------
        np.ndarray
            Boolean array (rows, cols), True at the valid pixels.
        """
        n = self.shape[0]
        missing = (n - self.seen).astype(np.float64).reshape(self.shape[1:])
        if self.exclude is not None:
            missing[self.exclude] = n
        return missing / n < nan_thresh

    def at_pixels(self, vidx: np.ndarray) -> np.ndarray:
        """Return float32 (frames, len(vidx)) at the row-major pixels vidx.

        The array is laid out in memory as numpy lays out array[:, vidx].

        Parameters
        ----------
        vidx : np.ndarray
            Row-major pixel indices.

        Returns
        -------
        np.ndarray
            float32 (frames, len(vidx)), NaN where a pixel was not imaged, at a
            discarded frame, or excluded.
        """
        n, rows, cols = self.shape
        vidx = np.asarray(vidx, np.int64)
        out = np.empty((len(vidx), n), np.float32).T
        out[:] = np.nan
        where = np.full(rows * cols, -1, np.int64)
        for a, b, pixels, values in self.blocks:
            where[pixels] = np.arange(pixels.size)
            j = where[vidx]
            has = j >= 0
            out[a:b, has] = values[:, j[has]]
            where[pixels] = -1
        out[self.discard] = np.nan
        if self.exclude is not None:
            out[:, self.exclude.ravel()[vidx]] = np.nan
        return out

    def __array__(self, dtype: npt.DTypeLike | None = None, copy: bool | None = None) -> np.ndarray:
        """Return the whole movie as an array.

        Parameters
        ----------
        dtype : dtype, optional
            Type of the returned array; float32 if None.
        copy : bool, optional
            Accepted for numpy's array protocol; the array is always a new one.

        Returns
        -------
        np.ndarray
            The movie as (frames, rows, cols), NaN where a pixel was not imaged.
        """
        _n, rows, cols = self.shape
        out = self.at_pixels(np.arange(rows * cols)).reshape(self.shape)
        out = np.ascontiguousarray(out)
        return out if dtype is None else out.astype(dtype, copy=False)


class _HalfSums:
    """The sums of :func:`half_mean_images`, fed 256 frames at a time."""

    block = 256  # frames at a time: a half's frames are not copied at once

    def __init__(self, shape: tuple) -> None:
        """Empty sums and counts for images of shape."""
        self.total = np.zeros((2,) + tuple(shape))
        self.count = np.zeros((2,) + tuple(shape))

    def add(self, chunk: np.ndarray, half: np.ndarray) -> None:
        """Add the frames chunk whose halves are half.

        Parameters
        ----------
        chunk : np.ndarray
            Frames (frames, channels, rows, cols).
        half : np.ndarray
            0 or 1 for each frame of the chunk.
        """
        for h in (0, 1):
            x = chunk[half == h]
            ok = ~np.isnan(x)
            self.total[h] += np.where(ok, x, 0.0).sum(axis=0, dtype=np.float64)
            self.count[h] += ok.sum(axis=0)

    def images(self, half: np.ndarray, nan_thresh: float) -> np.ndarray:
        """Return the half images as float32 (2, rows, cols, channels).

        Parameters
        ----------
        half : np.ndarray
            0 or 1 for each frame.
        nan_thresh : float
            A pixel missing in more than this fraction of a half's frames is NaN.

        Returns
        -------
        np.ndarray
            float32 (2, rows, cols, channels), the mean image of each half.
        """
        n_ch, rows, cols = self.total.shape[1:]
        out = np.empty((2, rows, cols, n_ch), np.float32)
        for h in (0, 1):
            with np.errstate(invalid="ignore", divide="ignore"):
                m = self.total[h] / self.count[h]
                seen = self.count[h].mean(axis=0) / np.float64((half == h).sum())
                missing = 1 - seen > nan_thresh
            m[:, missing] = np.nan
            out[h] = m.transpose(1, 2, 0)
        return out


_READ_FRAMES = 64  # frames read at a time (a divisor of _HalfSums.block)
_MIN_PIXELS = 64  # sums run over at least this many pixels at a time


def _sum_after(start: np.ndarray, x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Return start plus the frames of x (frames, pixels) one after the other.

    Not ok counts as 0: one addition per frame and pixel in frame
    order, as a sum over the frames of the whole movie adds them.

    Parameters
    ----------
    start : np.ndarray
        The sum so far, per pixel.
    x : np.ndarray
        Frames (frames, pixels).
    ok : np.ndarray
        Boolean array like x, False where a sample is left out.

    Returns
    -------
    np.ndarray
        The sum per pixel.
    """
    seq = np.empty((x.shape[0] + 1, x.shape[1]), start.dtype)
    seq[0] = start
    seq[1:] = x
    seq[1:][~ok] = 0
    return np.add.reduce(seq, axis=0)


def _read_h5_trial(
    path: str | Path,
    num_channels: int,
    activity_channel: int,
    nan_thresh: float,
    half: np.ndarray | None,
    discard: np.ndarray,
) -> tuple:
    """Read the activity channel, mean image and half images of a registered HDF5 movie.

    The movie is read 64 frames at a time and kept at the pixels imaged.

    The values of reading the whole movie (:func:`_channel_means`,
    :func:`half_mean_images`): each pixel's frames are summed in the same
    order, and a pixel without a sample in a block adds nothing there. Memory
    holds a block of frames and the imaged pixels' samples, a few percent of
    the movie.

    Returns
    -------
    movie : SparseMovie
    mean_im : ndarray of shape (rows, cols, channels), NaN where missing
    halves : ndarray of shape (2, rows, cols, channels), or None
    """
    with h5py.File(path, "r") as f:
        d = f[next(iter(f.keys()))]  # (pages, cols, rows)
        n_frames = d.shape[0] // num_channels
        if d.shape[0] != n_frames * num_channels:
            warnings.warn(
                f"{Path(path).name}: {d.shape[0]} pages are not a multiple "
                f"of {num_channels} channels; the last "
                f"{d.shape[0] - n_frames * num_channels} are left out"
            )
        rows, cols = d.shape[2], d.shape[1]
        n_px = rows * cols
        total = np.zeros((num_channels, n_px), np.float32)
        finite = np.zeros((num_channels, n_px), np.int64)
        seen = np.zeros(n_px, np.int64)
        blocks = []
        if half is not None:
            h_total = np.zeros((2, num_channels, n_px))
            h_count = np.zeros((2, num_channels, n_px))
            h_run = np.zeros((2, num_channels, n_px))  # of the 256 frames
        pad = np.arange(min(n_px, _MIN_PIXELS))
        for a in range(0, n_frames, _READ_FRAMES):
            b = min(n_frames, a + _READ_FRAMES)
            raw = np.asarray(d[a * num_channels : b * num_channels], dtype=np.float32)
            got = ~np.isnan(raw).all(axis=0)  # (cols, rows): any sample
            pc, pr = np.nonzero(got)
            pixels = np.unique(pr * cols + pc)  # row-major, sorted
            if pixels.size:
                if pixels.size < _MIN_PIXELS:
                    # a sum over the frames of a single pixel is added in
                    # another order than a sum over an image's
                    pixels = np.union1d(pixels, pad)
                stored = (pixels % cols) * rows + pixels // cols
                at = raw.reshape(raw.shape[0], -1)[:, stored]
                for ch in range(num_channels):
                    x = np.ascontiguousarray(at[ch::num_channels])
                    ok = ~np.isnan(x)
                    total[ch, pixels] = _sum_after(total[ch, pixels], x, ok)
                    finite[ch, pixels] += ok.sum(axis=0)
                    if ch == activity_channel - 1:
                        seen[pixels] += ok[~discard[a:b]].sum(axis=0)
                        blocks.append((a, b, pixels, x))
                    if half is None:
                        continue
                    for h in (0, 1):
                        sel = half[a:b] == h
                        if sel.any():
                            h_run[h, ch, pixels] = _sum_after(h_run[h, ch, pixels], x[sel], ok[sel])
                            h_count[h, ch, pixels] += ok[sel].sum(axis=0)
            del raw
            if half is not None and (b % _HalfSums.block == 0 or b == n_frames):
                h_total += h_run
                h_run[:] = 0
    shape2 = (num_channels, rows, cols)
    gaps = (n_frames - finite).reshape(shape2)
    total = total.reshape(shape2)
    means = np.empty((rows, cols, num_channels), np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for ch in range(num_channels):
            means[:, :, ch] = np.true_divide(
                total[ch], n_frames - gaps[ch], out=total[ch], casting="unsafe"
            )
        missing = gaps.sum(axis=0) / np.float64(n_frames * num_channels) > nan_thresh
    means[missing] = np.nan
    halves = None
    if half is not None:
        sums = _HalfSums(shape2)
        sums.total[:] = h_total.reshape((2,) + shape2)
        sums.count[:] = h_count.reshape((2,) + shape2)
        halves = sums.images(half, nan_thresh)
    movie = SparseMovie((n_frames, rows, cols), blocks, discard, seen)
    return movie, means, halves


def _check_channels(num_channels: int, activity_channel: int) -> None:
    """Reject channel arguments that would deinterleave or select wrongly.

    Raises
    ------
    ValueError
        If a channel argument is not an integer, num_channels is below 1, or
        activity_channel is not one of the channels (1-based).
    """
    for name, v in (
        ("num_channels", num_channels),
        ("activity_channel", activity_channel),
    ):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, not {v!r}")
    if num_channels < 1:
        raise ValueError(f"num_channels must be at least 1, not {num_channels}")
    if not 1 <= activity_channel <= num_channels:
        raise ValueError(
            f"activity_channel {activity_channel} is not one of the "
            f"{num_channels} channels (1-based)"
        )


def _read_tiff_pages(path: str | Path) -> np.ndarray:
    """Read all pages of a registered TIFF as one (pages, rows, cols) array.

    MATLAB's Fast_BigTiff_Write gives one series of all pages, but
    GIAnT-Python's registration writes one page per TiffWriter.write, a
    series each; tifffile.imread would return only the first.

    Parameters
    ----------
    path : str or Path
        The TIFF file.

    Returns
    -------
    np.ndarray
        The pages, (pages, rows, cols).
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        if len(tf.series) == 1 and len(tf.series[0].shape) == 3:
            return tf.series[0].asarray()
        pages = tf.pages
        first = pages[0].asarray()
        out = np.empty((len(pages),) + first.shape, first.dtype)
        out[0] = first
        for k in range(1, len(pages)):
            out[k] = pages[k].asarray()
        return out


def load_registered_trial(
    moco_dir: str | Path,
    fn: str,
    num_channels: int,
    activity_channel: int = 1,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
    nan_thresh: float = 0.33,
    half_ims: bool = False,
    lazy: bool = False,
) -> RegisteredTrial:
    """Read a registered trial as loadAndProcessTrialAsync does.

    Parameters
    ----------
    moco_dir : str or Path
        GIAnT's motion-correction folder.
    fn : str
        The registered movie's file name (..._REGISTERED_DOWNSAMPLED-80Hz
        .tif or .h5).
    num_channels : int
        Channels interleaved in the movie.
    activity_channel : int
        1-based channel of the activity signal (activityChannel).
    motion_thresh, discard_initial_s, nan_thresh : float
        SiLo's motionThresh, discardInitial_s and nanThresh.
    half_ims : bool
        Also return the mean images of two halves of the frames
        (alternating 0.5 s blocks), which the patchwise across-trial
        alignment weights its patches with.
    lazy : bool
        Keep memory low (the same values): an HDF5 movie is read 256 frames
        at a time and its activity channel kept at the imaged pixels (a
        :class:`SparseMovie` instead of an array), and the variance factor
        is returned as a :class:`PixelReader` (read when localization knows
        the valid pixels).

    Returns
    -------
    RegisteredTrial

    Raises
    ------
    ValueError
        If num_channels is not a positive integer or activity_channel
        not one of its 1-based channels (0 would select the last one).

    Warns
    -----
    UserWarning
        If the page count is not a multiple of num_channels (the pages
        after the last full frame are left out).
    """  # noqa: DOC502
    _check_channels(num_channels, activity_channel)
    moco_dir = Path(moco_dir)
    path = moco_dir / fn
    stem = fn[: fn.index("_REGISTERED")]
    if lazy and path.suffix == ".h5":
        with h5py.File(path, "r") as f:
            n_frames = f[next(iter(f.keys()))].shape[0] // num_channels
        half = None
        if half_ims:
            with h5py.File(moco_dir / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
                hz = float(np.asarray(f["alignHz"]).ravel()[0])
            half = trial_halves(n_frames, math.floor(0.5 * hz + 0.5))
        with h5py.File(moco_dir / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
            hz = float(np.asarray(f["alignHz"]).ravel()[0])
            rne = np.asarray(f["recNegErr"]).ravel()
        # the discards come from the alignment alone: known before the movie
        # is read, so the valid pixels can be counted while reading
        discard = discard_frames(rne[:n_frames], hz, motion_thresh, discard_initial_s)
        movie, mean_im, halves = _read_h5_trial(
            path, num_channels, activity_channel, nan_thresh, half, discard
        )
    else:
        if path.suffix == ".h5":
            with h5py.File(path, "r") as f:
                name = next(iter(f.keys()))
                raw = f[name][()]  # (pages, cols, rows): MATLAB's rows x cols x pages
        else:
            raw = _read_tiff_pages(path)  # (pages, MATLAB col, MATLAB row)
        raw = np.asarray(raw, dtype=np.float32).transpose(0, 2, 1)
        n_frames = raw.shape[0] // num_channels
        if raw.shape[0] != n_frames * num_channels:
            warnings.warn(
                f"{fn}: {raw.shape[0]} pages are not a multiple of "
                f"{num_channels} channels; the last "
                f"{raw.shape[0] - n_frames * num_channels} are left out"
            )
        stack = raw[: n_frames * num_channels].reshape(
            n_frames, num_channels, raw.shape[1], raw.shape[2]
        )
        mean_im, missing = _channel_means(stack, nan_thresh)
        mean_im[missing] = np.nan
        stem = fn[: fn.index("_REGISTERED")]
        halves = None
        if half_ims:
            with h5py.File(moco_dir / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
                hz = float(np.asarray(f["alignHz"]).ravel()[0])
            halves = half_mean_images(
                stack,
                trial_halves(n_frames, math.floor(0.5 * hz + 0.5)),
                nan_thresh,
            )
        movie = np.ascontiguousarray(stack[:, activity_channel - 1])
        del stack, raw

    with h5py.File(moco_dir / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
        align_hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
        vf = None
        if "slap2" in f and "varFacDS" in f["slap2"]:
            # HDF5 holds MATLAB's rows x cols x frames as (frames, cols, rows)
            if lazy:
                vf = PixelReader(
                    moco_dir / f"{stem}_ALIGNMENTDATA.h5",
                    "slap2/varFacDS",
                    128,
                )
            else:
                vf = np.asarray(f["slap2/varFacDS"][()], np.float32)
                vf = np.ascontiguousarray(vf.transpose(0, 2, 1))
    discard = discard_frames(rne[:n_frames], align_hz, motion_thresh, discard_initial_s)
    if not isinstance(movie, SparseMovie):
        movie[discard] = np.nan
    return RegisteredTrial(movie, vf, mean_im, discard, align_hz, halves)


def localize_trial(
    moco_dir: str | Path,
    fn: str,
    num_channels: int,
    params: RasterLocalizationParams | None = None,
    baseline_dir: str | Path | None = None,
    activity_channel: int = 1,
    motion_thresh: float = 2.0,
    discard_initial_s: float = 0.0,
    half_ims: bool = False,
    find_peaks: bool = True,
) -> tuple[RasterLocalization, RegisteredTrial]:
    """Load one registered trial and localize it (SiLo's per-trial step).

    With baseline_dir, <trial>_BASELINE-80Hz.h5 (slap2-f0
    predict-registered) replaces the moving median. As in MATLAB, a failed
    localization is retried with the first and last rows and columns set to
    NaN (invalid inputs, such as a wrong baseline size, are not retried).
    With half_ims the trial also carries the mean images of two halves
    of its frames (MATLAB's hIM, for the patchwise alignment). Without
    find_peaks the per-trial Gaussian peak fit is left out
    (localization.peaks is None); :func:`~giant_python.extraction.
    raster.peaks.get_act_im_peaks` on localization.summary gives them
    later.

    Against MATLAB's loadAndProcessTrialAsync: mIM is
    trial.mean_im, aIM is localization.act_im, peaks is
    localization.peaks ([amplitude, row, col, sigma], zero-based),
    discardFrames is trial.discard and hIM is
    trial.half_ims. The alignment data (aData) is not returned;
    extraction reads what it needs from the file.

    Returns
    -------
    tuple[RasterLocalization, RegisteredTrial]
        The localization and the loaded trial.

    Raises
    ------
    ValueError
        If the baseline's /sd is not (frame, col, row).
    """
    p = params or RasterLocalizationParams()
    trial = load_registered_trial(
        moco_dir,
        fn,
        num_channels,
        activity_channel,
        motion_thresh,
        discard_initial_s,
        p.nan_thresh,
        half_ims,
        True,  # one channel and blocks of frames in memory, not the movie
    )
    p = replace(p, align_hz=trial.align_hz)
    baseline = None
    baseline_sd = None
    if baseline_dir:
        stem = fn[: fn.index("_REGISTERED")]
        bpath = Path(baseline_dir) / f"{stem}_BASELINE-80Hz.h5"
        # (frame, MATLAB col, MATLAB row) as written by slap2-f0; read at
        # the valid pixels only, once localization knows them
        baseline = PixelReader(bpath, "baseline")
        if p.use_baseline_sd:
            with h5py.File(bpath, "r") as f:
                has_sd = "sd" in f
                if has_sd and f["sd"].ndim != 3:
                    raise ValueError(f"{bpath}: /sd must be (frame, col, row), not {f['sd'].shape}")
            if has_sd:
                baseline_sd = PixelReader(bpath, "sd")
    check_inputs(trial.movie.shape, p, baseline, trial.var_factor, baseline_sd)
    try:
        loc = localize_sources(
            trial.movie,
            trial.var_factor,
            p,
            baseline,
            baseline_sd,
            find_peaks=find_peaks,
        )
    except Exception:  # MATLAB's catch: retry without the outer pixels
        if isinstance(trial.movie, SparseMovie):
            border = np.ones(trial.movie.shape[1:], bool)
            border[1:-1, 1:-1] = False
            movie = trial.movie.excluding(border)
        else:
            movie = trial.movie.copy()
            movie[:, [0, -1], :] = np.nan
            movie[:, :, [0, -1]] = np.nan
        loc = localize_sources(
            movie,
            trial.var_factor,
            p,
            baseline,
            baseline_sd,
            find_peaks=find_peaks,
        )
    return loc, trial
