"""Pixels that a trial did not image although its images have values there.

SLAP2's online motion correction moves the scan with the tissue. When it
steps (for example by 3 px between two trials), a strip at the end of an
ROI falls outside the scanned pattern for the following trials. The
registered movies hold values near 0 there (many exactly 0) instead of NaN,
so every per-trial image made from them (the mean images, the network's
baseline, SILo's F0) has a dark band that looks imaged. A window that
reaches into the band reads a size that drops in those trials.

:func:`unimaged_pixels` finds the band from the per-trial mean images: in a
trial, pixels below frac of their usual level (the 75th percentile over
trials, so that a band in most trials still stands out) in every mean
channel, connected (8 neighbours) to that trial's pixels without a value or
to the frame's border (the edge of the scan), and then dilate pixels
around them (registration's interpolation smears the band's edge). The
connection to the edge keeps real dimming inside an ROI from being taken
as a band, and requiring every channel keeps activity or a change in one
channel's brightness from being taken as one.

:func:`window_weight_kept` measures how much of a window's weight remains
on the pixels it is read out at.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .rois import RoiSet

_EIGHT = np.ones((3, 3), bool)


def unimaged_pixels(
    channels: Sequence[np.ndarray],
    frac: float = 0.5,
    dilate: int = 1,
    max_share: float = 0.25,
    with_skipped: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Pixels each trial did not image, from its mean images.

    Parameters
    ----------
    channels : sequence of ndarray of shape (trials, rows, cols)
        The per-trial mean images of each channel (NaN where a trial has no
        value; a pixel missing in any channel counts as missing).
    frac : float
        A pixel is dark in a trial when, with each trial divided by its
        brightness scale (the 75th percentile, over the pixels every trial
        with values has, of each pixel's ratio to its usual level, so that
        a change of the whole field's brightness is not dark), it is below
        frac of its usual level, its 75th percentile over trials, in
        every channel (0 finds nothing).
    dilate : int
        Pixels added around each trial's band (within its pixels with
        values).
    max_share : float
        A trial whose band would cover more than this share of its pixels
        with values gets nothing marked: a band is a narrow strip (about 1%
        of the pixels in the session this was found in), and something
        that large, especially together with a change of the field's
        brightness, cannot be told apart from a change of the scene in the
        images alone.
    with_skipped : bool
        Also return the trials skipped for max_share.

    Returns
    -------
    ndarray of bool, shape (trials, rows, cols)
        True where a trial has values but did not image the pixel.
    skipped : ndarray of int
        Only with with_skipped: the trials (zero-based) whose band was
        too large to mark.

    Raises
    ------
    ValueError
        If no channel is given.
    """
    chans = [np.asarray(c, dtype=np.float64) for c in channels]
    if not chans:
        raise ValueError("give at least one channel's mean images")
    shape = chans[0].shape
    out = np.zeros(shape, bool)
    skipped: list = []

    def result() -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return the mask, and the skipped trials if asked for.

        Returns
        -------
        np.ndarray or tuple of np.ndarray
            The mask, or the mask and the skipped trials if with_skipped.
        """
        if with_skipped:
            return out, np.asarray(skipped, np.int64)
        return out

    if frac <= 0:
        return result()
    missing = _missing(chans)
    dark = _dark(chans, missing, frac)
    for t in range(shape[0]):
        if missing[t].all() or not dark[t].any():
            continue
        band = _edge_band(dark[t], missing[t], dilate)
        if band.sum() > max_share * np.count_nonzero(~missing[t]):
            skipped.append(t)
            continue
        out[t] = band
    return result()


def _missing(chans: list) -> np.ndarray:
    """Return the pixels missing in any channel (the channels must share a shape).

    Parameters
    ----------
    chans : list
        The per-trial mean images of each channel.

    Returns
    -------
    np.ndarray
        Boolean stack, True where a pixel is not finite in any channel.

    Raises
    ------
    ValueError
        If the channels' image stacks differ in shape.
    """
    shape = chans[0].shape
    missing = np.zeros(shape, bool)
    for c in chans:
        if c.shape != shape:
            raise ValueError("the channels' image stacks differ in shape")
        missing |= ~np.isfinite(c)
    return missing


def nanpercentile_over_trials(stack: np.ndarray, q: float) -> np.ndarray:
    """``np.nanpercentile(stack, q, axis=0)``, to the bit, for a stack of images.

    numpy takes the percentile along an axis with NaN one pixel at a time
    (seconds per call on a field of 500,000 pixels); here the stack is
    sorted along the trials once (NaN last) and the two neighbours of the
    percentile are picked per pixel, with numpy's 'linear' interpolation.
    Where a neighbour is infinite the result is NaN, as numpy's is: its
    interpolation takes the neighbours' difference first (inf - inf).

    Parameters
    ----------
    stack : ndarray of shape (trials, ...)
    q : float
        Percentile, 0 to 100.

    Returns
    -------
    ndarray of float64, shape stack.shape[1:]
        NaN where no trial has a value.

    Raises
    ------
    ValueError
        If q is not within 0 to 100 (as numpy).
    """
    if not 0 <= q <= 100:  # also NaN
        raise ValueError("Percentiles must be in the range [0, 100]")
    stack = np.asarray(stack, dtype=np.float64)
    if stack.shape[0] == 0:
        return np.full(stack.shape[1:], np.nan)
    flat = np.sort(stack.reshape(stack.shape[0], -1), axis=0)
    n = np.count_nonzero(~np.isnan(flat), axis=0)
    virtual = (n - 1) * np.true_divide(q, 100)
    lo = np.floor(virtual)
    gamma = virtual - lo
    lo = np.clip(lo, 0, None).astype(np.intp)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    below = np.take_along_axis(flat, lo[None], axis=0)[0]
    above = np.take_along_axis(flat, hi[None], axis=0)[0]
    with np.errstate(invalid="ignore"):
        # numpy's _lerp, term for term (so NaN at an infinite neighbour too)
        diff = above - below
        out = np.where(gamma >= 0.5, above - diff * (1 - gamma), below + diff * gamma)
    out[n == 0] = np.nan
    return out.reshape(stack.shape[1:])


def _dark(chans: list, missing: np.ndarray, frac: float) -> np.ndarray:
    """Pixels below frac of their usual level in every channel.

    The usual level is a pixel's 75th percentile over trials, so that a band
    present in up to ~75% of the trials still stands out. Each trial is
    first divided by its brightness scale (so that a change of the whole
    field's brightness is not dark): the 75th percentile, over the pixels
    every trial with values has, of each pixel's ratio to its usual level.
    A band, whose ratios are low, does not set the scale unless it covers
    most of those pixels.

    Parameters
    ----------
    chans : list
        The per-trial mean images of each channel, each of shape
        (trials, rows, cols).
    missing : np.ndarray
        Boolean stack of the pixels missing in any channel.
    frac : float
        A pixel is dark when it is below this share of its usual level.

    Returns
    -------
    np.ndarray
        Boolean stack, True where a pixel is below frac of its usual level
        in every channel.
    """
    shape = missing.shape
    # the pixels every trial with values has (a trial without any value,
    # e.g. one not extracted, does not empty them)
    has = ~missing.reshape(shape[0], -1).all(axis=1)
    common = ~missing[has].any(axis=0) if has.any() else np.zeros(shape[1:], bool)
    dark = np.ones(shape, bool)
    for c in chans:
        ref = nanpercentile_over_trials(c, 75)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = c / ref[None]
        scale = np.full(shape[0], np.nan)
        for t in range(shape[0]):
            v = ratio[t][common & ~missing[t]]
            v = v[np.isfinite(v)]
            if v.size:
                scale[t] = np.percentile(v, 75)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = c / scale[:, None, None]
        usual = nanpercentile_over_trials(rel, 75)
        with np.errstate(invalid="ignore"):
            dark &= rel < frac * usual[None]
    return dark


def _edge_band(dark: np.ndarray, missing: np.ndarray, dilate: int) -> np.ndarray:
    """One trial's dark pixels connected to its missing pixels or the border.

    The dark pixels connected (8 neighbours) to its missing pixels or to the
    frame's border, and dilate pixels around them, without the missing
    pixels.

    Parameters
    ----------
    dark : np.ndarray
        Boolean image of the trial's dark pixels.
    missing : np.ndarray
        Boolean image of the trial's pixels without a value.
    dilate : int
        Pixels added around the band.

    Returns
    -------
    np.ndarray
        Boolean image of the band, without the missing pixels.
    """
    from scipy import ndimage

    # the frame's border counts as the scan's edge too
    edge = np.pad(missing, 1, constant_values=True)
    cand = np.pad(dark & ~missing, 1, constant_values=False)
    lab, _ = ndimage.label(cand | edge, structure=_EIGHT)
    touching = np.unique(lab[edge])
    band = (np.isin(lab, touching[touching > 0]) & cand)[1:-1, 1:-1]
    if dilate > 0 and band.any():
        band = ndimage.binary_dilation(band, structure=_EIGHT, iterations=int(dilate))
    return band & ~missing


def window_weight_kept(rois: RoiSet, valid: np.ndarray) -> np.ndarray:
    """Share of each window's weight on the valid pixels.

    A window without weight gets 0.

    Parameters
    ----------
    rois : RoiSet
        The windows.
    valid : np.ndarray
        Boolean image of the valid pixels.

    Returns
    -------
    np.ndarray
        For each window, the share (0 to 1) of its positive weight that falls on
        valid pixels; 0 for a window without weight.
    """
    vflat = np.asarray(valid, bool).ravel()
    out = np.zeros(len(rois))
    for k in range(len(rois)):
        idx, w = rois.pixels(k)
        tot = float(np.sum(w[w > 0]))
        if tot > 0:
            keep = vflat[idx] & (w > 0)
            out[k] = float(np.sum(w[keep])) / tot
    return out
