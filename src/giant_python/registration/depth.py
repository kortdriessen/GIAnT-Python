"""Depth of registered frames in the reference stack.

Registration matches frames in the image plane only, against templates made
from the trial's own frames. Here the depth of each registered frame is then
estimated from the session's reference stack, in two parts that add up:

* the slow part: the depth of each chunk's mean image (at most 10 s, the
  chunks of recNegErr) in the stack, where the planes correlate best with it;
* the fast part: each frame's depth relative to its chunk. A frame at depth z
  is modelled as ``g * T * S(z) / S(z_chunk)``, with T the chunk's mean image,
  S the stack and g the frame's gain.

The stack thus only says how the image changes with depth, and the trial's own
frames what it looks like: tissue, labeling or brightness that differs from
when the stack was recorded is in T and does not read as a change of depth
between frames. Drift stays on the stack's depth axis, common to the session's
trials, as the slow part. Registration itself is not affected.

Pixels are weighted as photon counts, 1 / (T + 0.5), and each channel by its
own noise. Depths are in micrometers on the axis of the stack's Zs. They are
where in the tissue each frame was imaged, after any online motion correction,
not how far the focus was moved.

With the depths goes what the stack looks like where the trial lies, at its
depth and :data:`PLANE_UM` above and below (:attr:`StackDepth.planes`): how
each pixel changes with depth, for baselines that follow it.

Registration saves the estimate in the alignment file (:data:`DEPTH_GROUP`)
when the trial table has a reference stack. For trials registered before,
``giant stack-depth`` writes it to a sidecar, <stem>_STACKDEPTH-<rate>.h5
(:func:`write_sidecar`). :func:`read_depth` reads either.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import uuid
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter

from ..io.registered_movie import recorded_suffix
from ..parallel import pool_workers
from .focus import (
    TEMPLATE_NAN_FRACTION,
    _blocks,
    _digest,
    _Movie,
    _movie_identity,
    chunk_bounds,
    chunk_sums,
    nan_blur,
    registered_movie,
)

log = logging.getLogger(__name__)

DEPTH_GROUP = "stackDepth"
"""Alignment-file struct of the depth estimate."""

DEPTH_VERSION = 1
"""Version of the estimate's definition; saved ones of another are computed again."""

SMOOTH_PX = 1.0
"""Gaussian SD (pixels) of the lateral smoothing of the stack's planes."""

SEARCH_PX = 40
"""Largest lateral distance of the stack from where the alignment's crop puts it."""

PLANE_UM = 1.0
"""Distance in depth of the three saved images of the stack (um)."""

FAST_RANGE_UM = 4.0
"""Largest depth of a frame relative to its chunk."""

FAST_STEP_UM = 0.25
"""Depth step of the fast part's search (refined by a parabola)."""

MIN_PLANES = 5
"""Fewest planes of a usable stack."""

MIN_SPAN_UM = 2.0
"""Smallest depth range of a usable stack."""

MIN_PIXELS = 256
"""Fewest pixels of a channel that is used."""

LOW_CORRELATION = 0.5
"""Placements that correlate less with the stack are logged as doubtful."""

_BIN = 2  # the search's first pass sums _BIN x _BIN pixels
_RATIO_LIMITS = (0.2, 5.0)
_RATIO_FLOOR = 0.05  # of the median brightness, added to both planes


@dataclass(frozen=True)
class ReferenceStack:
    """A path's reference stack.

    Attributes
    ----------
    images : ndarray
        (channels, planes, rows, cols), in DMD pixels.
    z : ndarray
        Depth of each plane (um), ascending and evenly spaced.
    channels : tuple of int
        One-based channel numbers.
    digest : str
        SHA-256 of the stack.
    """

    images: np.ndarray
    z: np.ndarray
    channels: tuple[int, ...]
    digest: str


@dataclass(frozen=True)
class Placement:
    """Where a trial's registered frames lie in the stack.

    Attributes
    ----------
    row, col : float
        Zero-based DMD row and column of the frames' first pixel.
    corr : float
        Correlation of the trial's mean image with the stack there.
    z : float
        Depth of the trial's mean image.
    """

    row: float
    col: float
    corr: float
    z: float


@dataclass(frozen=True)
class StackDepth:
    """Depth of a trial's frames in the reference stack.

    Attributes
    ----------
    z : ndarray
        Depth of each frame (um); NaN without samples, or farther than
        :data:`FAST_RANGE_UM` from its chunk.
    z_fast : ndarray
        Its part relative to the chunk (z minus the chunk's depth).
    z_sd : ndarray
        Standard error of z_fast from the frame's noise, for independent
        pixels; real frames scatter about twice as much.
    chunk_start : ndarray of int
        Zero-based first frame of each chunk.
    chunk_z, chunk_corr : ndarray
        Depth of each chunk's mean image and its correlation there.
    placement : Placement
        The frames' place in the stack.
    channels : tuple of int
        One-based channels used.
    planes : ndarray or None
        (3, channels, rows, cols) float32: the stack at the frames' pixels,
        smoothed, :data:`PLANE_UM` below the trial's depth (smaller z), at it
        and as far above; NaN outside the stack. None if the trial lies
        nearer than that to an end of the stack, and in estimates saved
        without it.
    """

    z: np.ndarray
    z_fast: np.ndarray
    z_sd: np.ndarray
    chunk_start: np.ndarray
    chunk_z: np.ndarray
    chunk_corr: np.ndarray
    placement: Placement
    channels: tuple[int, ...]
    planes: np.ndarray | None = None


def make_stack(images: np.ndarray, z: Sequence[float], channels: Sequence[int]) -> ReferenceStack:
    """Sort a stack by depth and check that depths can be estimated with it.

    Parameters
    ----------
    images : ndarray
        (channels, planes, rows, cols).
    z : sequence of float
        Depth of each plane (um).
    channels : sequence of int
        One-based channel numbers.

    Returns
    -------
    ReferenceStack
        The stack.

    Raises
    ------
    ValueError
        If the stack has too few planes, they are not evenly spaced, or they
        span too little depth.
    """
    z = np.asarray(z, np.float64).ravel()
    order = np.argsort(z)
    z = z[order]
    if z.size < MIN_PLANES:
        raise ValueError(f"the reference stack has {z.size} planes; {MIN_PLANES} are needed")
    step = np.diff(z)
    if not (step.min() > 0 and np.ptp(step) <= 0.01 * step.mean()):
        raise ValueError("the reference stack's planes are not evenly spaced")
    if np.ptp(z) < MIN_SPAN_UM:
        raise ValueError(
            f"the reference stack spans {np.ptp(z):.2g} um in depth; {MIN_SPAN_UM:g} are needed"
        )
    images = np.ascontiguousarray(np.asarray(images)[:, order])
    digest = hashlib.sha256(np.ascontiguousarray(z).tobytes())
    digest.update(np.asarray(channels, np.int64).tobytes())
    digest.update(f"{images.shape} {images.dtype.str}".encode())
    digest.update(images)
    return ReferenceStack(images, z, tuple(int(c) for c in channels), digest.hexdigest())


@lru_cache(maxsize=1)  # trials are registered path by path
def _load_table_stack(path: str, dmd: int, mtime_ns: int) -> ReferenceStack | None:  # noqa: ARG001
    """Read a table's stack (:func:`load_table_stack`), kept while the table does not change.

    Returns
    -------
    ReferenceStack or None
        The stack.

    Raises
    ------
    ValueError
        If the stack's pages do not match its Zs and channels.
    """
    with h5py.File(path, "r") as f:
        stacks = f.get("slap2_info/ref_stack")
        grp = None
        if stacks is not None:
            grp = stacks.get(f"Path{dmd}", stacks.get(f"DMD{dmd}"))
        if grp is None or "IM" not in grp:
            return None
        pages = np.asarray(grp["IM"][()])
        z = np.asarray(grp["Zs"][()], np.float64).ravel()
        channels = np.asarray(grp["channels"][()], int).ravel()
    n = channels.size
    if pages.ndim != 3 or pages.shape[0] != n * z.size:
        raise ValueError(f"the reference stack's pages do not match its Zs and channels: {path}")
    return make_stack(np.stack([pages[c::n] for c in range(n)]), z, channels.tolist())


def load_table_stack(trial_table: str | Path, dmd: int) -> ReferenceStack | None:
    """Return the reference stack of an imaging path saved in a trial table.

    Parameters
    ----------
    trial_table : str or Path
        A column-major trial_table.h5.
    dmd : int
        One-based imaging path.

    Returns
    -------
    ReferenceStack or None
        The stack; None if the table has none for the path.
    """
    path = Path(trial_table)
    return _load_table_stack(str(path), int(dmd), path.stat().st_mtime_ns)


def _sub_step(y: np.ndarray) -> float:
    """Offset of a parabola's maximum from the middle of three samples.

    Returns
    -------
    float
        In steps, within +-0.5; 0 where they have no maximum.
    """
    d = y[0] - 2 * y[1] + y[2]
    return float(np.clip(0.5 * (y[0] - y[2]) / d, -0.5, 0.5)) if d < 0 else 0.0


def _search(
    image: np.ndarray, planes: np.ndarray, first: tuple[int, int], radius: int
) -> np.ndarray:
    """Correlation of an image (NaN: not sampled) with each plane at each lateral offset.

    Of square roots, over the image's sampled pixels, with FFTs.

    Parameters
    ----------
    image : ndarray
        (rows, cols).
    planes : ndarray
        (planes, stack rows, stack cols).
    first : (int, int)
        Stack row and column of the image's first pixel at offset 0.
    radius : int
        Largest offset in pixels.

    Returns
    -------
    ndarray
        (planes, 2 radius + 1, 2 radius + 1).
    """
    rows, cols = image.shape
    ok = np.isfinite(image)
    n = float(ok.sum())
    v = np.zeros(image.shape, np.float32)
    v[ok] = np.sqrt(np.maximum(image[ok], 0))
    v[ok] -= v[ok].mean()
    v /= math.sqrt(float((v**2).sum())) or 1.0
    side = 2 * radius + 1
    big = (rows + 2 * radius, cols + 2 * radius)
    shape = (next_fast_len(big[0] + rows), next_fast_len(big[1] + cols))
    fv, fw = np.conj(rfft2(v, shape)), np.conj(rfft2(ok.astype(np.float32), shape))
    a, b = first[0] - radius, first[1] - radius
    r = slice(max(a, 0), max(min(a + big[0], planes.shape[1]), 0))
    c = slice(max(b, 0), max(min(b + big[1], planes.shape[2]), 0))
    out = np.zeros((planes.shape[0], side, side))
    for k, plane in enumerate(planes):
        s = np.zeros(big, np.float32)
        s[r.start - a : r.stop - a, c.start - b : c.stop - b] = np.sqrt(np.maximum(plane[r, c], 0))
        fs = rfft2(s, shape)
        num = irfft2(fs * fv, shape)[:side, :side]
        s1 = irfft2(fs * fw, shape)[:side, :side]
        s2 = irfft2(rfft2(s**2, shape) * fw, shape)[:side, :side]
        var = s2 - s1**2 / n
        good = var > 1e-4 * max(float(var.max()), 1e-30)
        out[k][good] = num[good] / np.sqrt(var[good])
    return out


def _cubic(u: float) -> tuple[float, float, float, float]:
    """Catmull-Rom weights of the four samples around a point, u past the second.

    Returns
    -------
    tuple of float
        The weights (their sum is 1).
    """
    return (
        0.5 * (-u + 2 * u**2 - u**3),
        0.5 * (2 - 5 * u**2 + 3 * u**3),
        0.5 * (u + 4 * u**2 - 3 * u**3),
        0.5 * (-(u**2) + u**3),
    )


def _plane_weights(z: np.ndarray, depth: float) -> np.ndarray:
    """Weights of the planes that interpolate the stack at a depth (cubic, clamped to its ends).

    Returns
    -------
    ndarray
        (planes,).
    """
    last = z.size - 1
    x = float(np.interp(depth, z, np.arange(z.size)))
    i = min(int(x), last - 1)
    out = np.zeros(z.size)
    for j, w in enumerate(_cubic(x - i)):
        out[min(max(i - 1 + j, 0), last)] += w
    return out


def _at(planes: np.ndarray, z: np.ndarray, depth: float) -> np.ndarray:
    """Interpolate planes (channels, planes, rows, cols) at a depth.

    Returns
    -------
    ndarray
        (channels, rows, cols).
    """
    w = _plane_weights(z, depth)
    return sum(np.float32(w[k]) * planes[:, k] for k in np.flatnonzero(w))


def _has_planes(z: np.ndarray, depth: float) -> bool:
    """Whether the stack goes on for :data:`PLANE_UM` above and below a depth.

    Returns
    -------
    bool
        True if it does.
    """
    return bool(z[0] + PLANE_UM <= depth <= z[-1] - PLANE_UM)


def _around(planes: np.ndarray, z: np.ndarray, depth: float) -> np.ndarray | None:
    """Return the stack below, at and above a depth (:attr:`StackDepth.planes`).

    Returns
    -------
    ndarray or None
        (3, channels, rows, cols); None near an end of the stack.
    """
    if not _has_planes(z, depth):
        return None
    return np.stack([_at(planes, z, depth + d) for d in (-PLANE_UM, 0.0, PLANE_UM)])


class _Window:
    """The stack around a trial's frames, laterally smoothed, to sample at their pixels."""

    def __init__(
        self, images: np.ndarray, row: float, col: float, shape: tuple[int, int], reach: int = 4
    ) -> None:
        """Smooth the stack within reach pixels of frames placed at (row, col)."""
        margin = reach + 3 + math.ceil(4 * SMOOTH_PX)
        self.first = (math.floor(row) - margin, math.floor(col) - margin)
        self.shape = shape
        size = (shape[0] + 2 * margin, shape[1] + 2 * margin)
        a, b = self.first
        r = slice(max(a, 0), max(min(a + size[0], images.shape[2]), 0))
        c = slice(max(b, 0), max(min(b + size[1], images.shape[3]), 0))
        self.images = np.full((*images.shape[:2], *size), np.nan, np.float32)
        if r.stop > r.start and c.stop > c.start:
            part = images[:, :, r, c].astype(np.float32)
            smooth = gaussian_filter(part, (0, 0, SMOOTH_PX, SMOOTH_PX))
            self.images[:, :, r.start - a : r.stop - a, c.start - b : c.stop - b] = smooth

    def at(self, row: float, col: float) -> np.ndarray:
        """Planes at the pixels of frames placed at (row, col); NaN outside the stack.

        Returns
        -------
        ndarray of float32
            (channels, planes, rows, cols).
        """
        x = self.images
        for axis, (pos, n) in enumerate(
            zip((row - self.first[0], col - self.first[1]), self.shape)
        ):
            i = math.floor(pos)
            total = None
            for k, w in enumerate(_cubic(pos - i)):
                if not w:
                    continue
                cut = slice(i - 1 + k, i - 1 + k + n)
                part = np.float32(w) * (x[:, :, cut] if axis == 0 else x[:, :, :, cut])
                total = part if total is None else np.add(total, part, out=total)
            x = total
        return x


class _Template:
    """A mean image (channels, rows, cols) prepared for matching with planes.

    Smoothed as the stack is, with weights 1 / (image + 0.5), those of photon
    counts.
    """

    def __init__(self, image: np.ndarray, planes: np.ndarray) -> None:
        """Choose the channels with structure and their pixels sampled in every plane."""
        self.parts = []
        for ch in range(image.shape[0]):
            t = nan_blur(image[ch], SMOOTH_PX)
            ok = np.isfinite(t) & np.isfinite(planes[ch]).all(0)
            if ok.sum() < MIN_PIXELS:
                continue
            v = t[ok]
            w = 1.0 / (np.maximum(v, 0) + 0.5)
            w /= w.sum()
            level = float(w @ v)
            v = v - level
            norm = math.sqrt(float(w @ v**2))
            if norm > 1e-6 * abs(level):  # not a channel without structure, as one without light
                self.parts.append((ch, ok, w, v / norm))
        self.image = image

    def profile(self, planes: np.ndarray) -> np.ndarray:
        """Weighted correlation with each plane, averaged over channels.

        Returns
        -------
        ndarray
            (planes,).
        """
        out = np.zeros(planes.shape[1])
        for ch, ok, w, v in self.parts:
            s = planes[ch][:, ok].astype(np.float64)
            s -= (s @ w)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (s * w) @ v / np.sqrt(s**2 @ w)
            out += np.nan_to_num(r) / len(self.parts)
        return out

    def depth(self, planes: np.ndarray, z: np.ndarray) -> tuple[float, float]:
        """Depth of the best correlation and its value.

        Returns
        -------
        depth, corr : float
            The depth (um) and the correlation of the nearest plane.
        """
        p = self.profile(planes)
        k = int(np.argmax(p))
        i = min(max(k, 1), p.size - 2)
        off = _sub_step(p[i - 1 : i + 2]) if k == i else 0.0
        return float(np.interp(k + off, np.arange(z.size), z)), float(p[k])

    def offset(self, plane: np.ndarray) -> tuple[float, float]:
        """How far the image lies from a plane (channels, rows, cols): (rows, cols).

        By weighted least squares on the plane and its gradients.

        Returns
        -------
        row, col : float
            Pixels to add to the plane's position in the stack.
        """
        a, b = np.zeros((2, 2)), np.zeros(2)
        for ch, ok, w, v in self.parts:
            gr, gc = np.gradient(plane[ch].astype(np.float64))
            use = np.isfinite(gr[ok]) & np.isfinite(gc[ok])
            x = np.stack([plane[ch][ok], gr[ok], gc[ok]])[:, use]
            q = w[use] / w[use].sum()
            x = x - (x @ q)[:, None]
            m, y = (x * q) @ x.T, (x * q) @ (v[use] - q @ v[use])
            if not np.linalg.cond(m) < 1e12:
                continue
            g = y[0] / m[0, 0]  # gain of the plane; then the gradients' normal equations
            h = m[1:, 1:] - np.outer(m[1:, 0], m[0, 1:]) / m[0, 0]
            a += g * g * h
            b += g * (y[1:] - m[1:, 0] * g)
        if not np.linalg.cond(a) < 1e12:
            return 0.0, 0.0
        d = np.clip(np.linalg.solve(a, b), -1, 1)
        return float(d[0]), float(d[1])


def _binned(image: np.ndarray) -> np.ndarray:
    """Mean of the sampled pixels in each _BIN x _BIN block (NaN without any).

    Returns
    -------
    ndarray
        (rows // _BIN, cols // _BIN).
    """
    h, w = image.shape[0] // _BIN, image.shape[1] // _BIN
    x = image[: h * _BIN, : w * _BIN].reshape(h, _BIN, w, _BIN)
    ok = np.isfinite(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, x, 0).sum((1, 3)) / ok.sum((1, 3))


def _binned_from(planes: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Planes (planes, rows, cols) as the means of _BIN x _BIN blocks counted from a pixel.

    Returns
    -------
    ndarray of float32
        The blocks from start on, 0 before the stack's first pixel.
    """
    before = [max(-v, 0) for v in start]
    x = planes[:, max(start[0], 0) :, max(start[1], 0) :]
    x = np.pad(x, ((0, 0), (before[0], 0), (before[1], 0)))
    h, w = x.shape[1] // _BIN, x.shape[2] // _BIN
    x = x[:, : h * _BIN, : w * _BIN].reshape(-1, h, _BIN, w, _BIN)
    return x.mean((2, 4), dtype=np.float32)


def place(
    stack: ReferenceStack,
    mean_image: np.ndarray,
    origin: tuple[float, float],
    radius: int = SEARCH_PX,
) -> tuple[Placement, np.ndarray]:
    """Find a trial's registered frames in the stack.

    All planes and lateral offsets within radius of origin are searched, and
    the best refined to a fraction of a pixel, together with the depth.

    Parameters
    ----------
    stack : ReferenceStack
        The stack, with the image's channels.
    mean_image : ndarray
        (channels, rows, cols) mean of the registered frames, NaN where they
        have no samples.
    origin : (float, float)
        Zero-based DMD row and column expected for the image's first pixel.
    radius : int
        Search radius in pixels.

    Returns
    -------
    placement : Placement
        Where the frames lie.
    planes : ndarray of float32
        (channels, planes, rows, cols): the stack at the frames' pixels,
        smoothed.

    Raises
    ------
    ValueError
        If the frames and the stack have too few pixels in common, or the
        frames have no structure.
    """
    shape = mean_image.shape[1:]
    first = (int(round(origin[0])), int(round(origin[1])))
    used = [c for c in range(len(mean_image)) if np.isfinite(mean_image[c]).sum() >= MIN_PIXELS]
    if not used:
        raise ValueError("the registered frames have too few pixels to be found in the stack")
    # all planes on summed pixels, then the best and its neighbors on single ones
    wide = math.ceil(radius / _BIN)
    start = (first[0] - _BIN * wide, first[1] - _BIN * wide)
    corr = sum(
        _search(_binned(mean_image[c]), _binned_from(stack.images[c], start), (wide, wide), wide)
        for c in used
    )
    k, i, j = np.unravel_index(int(np.argmax(corr)), corr.shape)
    first = (start[0] + _BIN * int(i), start[1] + _BIN * int(j))
    near = slice(max(int(k) - 1, 0), int(k) + 2)
    corr = sum(_search(mean_image[c], stack.images[c][near], first, _BIN) for c in used)
    _, i, j = np.unravel_index(int(np.argmax(corr)), corr.shape)
    row, col = float(first[0] - _BIN + i), float(first[1] - _BIN + j)
    window = _Window(stack.images, row, col, shape)
    for step in range(4):
        planes = window.at(row, col)
        template = _Template(mean_image, planes)
        if not template.parts:
            raise ValueError(
                "the registered frames lie outside the reference stack or have no structure"
            )
        depth, r = template.depth(planes, stack.z)
        if step == 3:
            break
        dr, dc = template.offset(_at(planes, stack.z, depth))
        if math.hypot(dr, dc) < 0.05:
            break
        row, col = row + dr, col + dc
    return Placement(row, col, r, depth), planes


class _ChunkModel:
    """Expected frames of one chunk at depths around the chunk's."""

    def __init__(self, mean: np.ndarray, planes: np.ndarray, z: np.ndarray, depth: float) -> None:
        """Scale the mean image (channels, pixels) by the stack's change with depth.

        planes are the stack at the same pixels, (channels, planes, pixels).
        """
        n = round(FAST_RANGE_UM / FAST_STEP_UM)
        dz = np.arange(-n, n + 1) * FAST_STEP_UM
        self.dz = dz[(depth + dz >= z[0]) & (depth + dz <= z[-1])]
        mix = np.stack([_plane_weights(z, depth + d) for d in (0.0, *self.dz)]).astype(np.float32)
        self.parts = []
        for ch in range(mean.shape[0]):
            t = mean[ch]
            idx = np.flatnonzero(np.isfinite(t) & (t > 0) & np.isfinite(planes[ch]).all(0))
            if idx.size < MIN_PIXELS or self.dz.size < 3:
                continue
            t = t[idx].astype(np.float32)
            s = mix @ planes[ch][:, idx]
            s += _RATIO_FLOOR * max(float(np.median(s[0])), 1e-6)
            model = s[1:] / np.maximum(s[0], 1e-6)
            np.clip(model, *_RATIO_LIMITS, out=model)
            model *= t
            w = 1.0 / (t + np.float32(0.5))
            wm = model * w
            self.parts.append((ch, idx, w, wm.T, (model * wm).T))
        self.zero = 0.0
        if self.parts:
            self.zero = float(self._peak(self._explained(np.asarray(mean)[None])[0])[0][0])

    def _explained(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Weighted squares of (frames, channels, pixels) that the model explains at each depth.

        Relative to each channel's noise (its median reduced chi-square).

        Returns
        -------
        total : ndarray
            (frames, depths), summed over channels.
        seen : ndarray of bool
            Frames with samples.
        """
        total = np.zeros((frames.shape[0], self.dz.size))
        seen = np.zeros(frames.shape[0], bool)
        for ch, idx, w, wm, wmm in self.parts:
            f = frames[:, ch][:, idx]
            ok = np.isfinite(f)
            n = ok.sum(1)
            some = n >= MIN_PIXELS
            if not some.any():
                continue
            f0 = np.where(ok, f, 0).astype(np.float32)
            num = (f0 @ wm).astype(np.float64)
            den = (ok.astype(np.float32) @ wmm).astype(np.float64)
            squares = (f0**2 @ w).astype(np.float64)
            e = num[some] ** 2 / den[some]
            noise = float(np.median((squares[some] - e.max(1)) / n[some]))
            # the mean image itself leaves no residual
            total[some] += e / (
                noise if noise > 1e-6 * float(np.median(squares[some] / n[some])) else 1.0
            )
            seen |= some
        return total, seen

    def _peak(self, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Depth of each profile's maximum, relative to the chunk, and its standard error.

        Returns
        -------
        dz, sd : ndarray
            NaN where the maximum is at an end of the range.
        """
        k = np.argmax(e, 1)
        inside = (k > 0) & (k < e.shape[1] - 1)
        k = np.clip(k, 1, e.shape[1] - 2)
        i = np.arange(k.size)
        y0, y1, y2 = e[i, k - 1], e[i, k], e[i, k + 1]
        curv = 2 * y1 - y0 - y2
        inside &= curv > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            dz = self.dz[k] + 0.5 * (y2 - y0) / curv * FAST_STEP_UM
            sd = FAST_STEP_UM * np.sqrt(2.0 / curv)
        return np.where(inside, dz, np.nan), np.where(inside, sd, np.nan)

    def fit(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Depth of (frames, channels, pixels) relative to the chunk's mean image.

        Returns
        -------
        dz, sd : ndarray
            Per frame (um); NaN where undetermined.
        """
        if not self.parts:
            nan = np.full(frames.shape[0], np.nan)
            return nan, nan.copy()
        e, seen = self._explained(frames)
        dz, sd = self._peak(e)
        dz = dz - (self.zero if np.isfinite(self.zero) else 0.0)
        return np.where(seen, dz, np.nan), np.where(seen, sd, np.nan)


class DepthEstimator:
    """Depth of a trial's frames, given to it in blocks (:func:`stack_depth`).

    Blocks of one chunk should come one after the other: only the model of the
    last block's chunk is kept, as each takes about 100 MB.

    Parameters
    ----------
    stack : ReferenceStack
        The imaging path's stack. Channels that it lacks are not used.
    sums : (ndarray, ndarray)
        Per chunk of :func:`.focus.chunk_bounds`, channel and pixel of the
        movie's pages, the sum of the finite samples and their count,
        (chunks, channels, cols, rows) each.
    align_hz : float
        Frame rate.
    n_frames : int
        Frames of the trial.
    origin : (float, float)
        Zero-based DMD row and column expected for the frames' first pixel.

    Raises
    ------
    ValueError
        If the movie and the stack have no channel in common, or too few
        pixels.
    """

    def __init__(
        self,
        stack: ReferenceStack,
        sums: tuple[np.ndarray, np.ndarray],
        align_hz: float,
        n_frames: int,
        origin: tuple[float, float],
    ) -> None:
        """Place the trial in the stack and find each chunk's depth.

        Raises
        ------
        ValueError
            If the movie and the stack have no channel in common.
        """
        total, count = sums
        self.use = [c for c in range(total.shape[1]) if c + 1 in stack.channels]
        if not self.use:
            raise ValueError("the movie has no channel of the reference stack")
        self.channels = tuple(c + 1 for c in self.use)
        images = stack.images
        if self.channels != stack.channels:
            images = images[[stack.channels.index(c) for c in self.channels]]
        part = ReferenceStack(images, stack.z, self.channels, stack.digest)
        self.bounds = chunk_bounds(n_frames, align_hz)
        mean = self._mean(total.sum(0), count.sum(0), n_frames)
        self.placement, planes = place(part, mean.swapaxes(1, 2), origin)
        self.around = _around(planes, stack.z, self.placement.z)
        n = len(self.bounds)
        self.chunk_z, self.chunk_corr = np.full(n, np.nan), np.full(n, np.nan)
        self.z_fast, self.z_sd = np.full(n_frames, np.nan), np.full(n_frames, np.nan)
        self._flat = np.ones((n, len(self.use)), bool)  # channels without structure
        for i in range(n):
            template = _Template(self._chunk_mean(sums, i).swapaxes(1, 2), planes)
            self._flat[i, [part[0] for part in template.parts]] = False
            if template.parts:
                self.chunk_z[i], self.chunk_corr[i] = template.depth(planes, stack.z)
        self._sums, self._z = sums, stack.z
        self._planes = planes.swapaxes(2, 3).reshape(*planes.shape[:2], -1)
        self._model: tuple[int, _ChunkModel | None] = (-1, None)

    def _chunk_mean(self, sums: tuple[np.ndarray, np.ndarray], i: int) -> np.ndarray:
        """Mean images of a chunk's used channels.

        Returns
        -------
        ndarray
            (channels, cols, rows).
        """
        a, b = self.bounds[i]
        return self._mean(sums[0][i], sums[1][i], b - a)

    def _chunk_model(self, i: int) -> _ChunkModel | None:
        """Return the model of a chunk, made when its first block comes.

        Returns
        -------
        _ChunkModel or None
            None if the chunk has no depth.
        """
        if self._model[0] != i:
            self._model = (i, None)  # frees the last chunk's before the next is made
            if np.isfinite(self.chunk_z[i]):
                mean = self._chunk_mean(self._sums, i).reshape(len(self.use), -1)
                mean[self._flat[i]] = np.nan
                self._model = (i, _ChunkModel(mean, self._planes, self._z, self.chunk_z[i]))
        return self._model[1]

    def _mean(self, total: np.ndarray, count: np.ndarray, n_frames: int) -> np.ndarray:
        """Mean images of the used channels, NaN where too many frames have no sample.

        Returns
        -------
        ndarray
            (channels, cols, rows).
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.asarray(total[self.use], np.float64) / count[self.use]
        mean[count[self.use] < (1 - TEMPLATE_NAN_FRACTION) * n_frames] = np.nan
        return mean

    def add(self, first: int, frames: np.ndarray) -> None:
        """Estimate the depth of a block of frames of one chunk.

        Parameters
        ----------
        first : int
            Index of the block's first frame.
        frames : ndarray
            (frames, channels, pixels) of the movie.
        """
        i = next(k for k, (a, b) in enumerate(self.bounds) if a <= first < b)
        model = self._chunk_model(i)
        if model is not None:
            here = slice(first, first + frames.shape[0])
            self.z_fast[here], self.z_sd[here] = model.fit(frames[:, self.use])

    def result(self) -> StackDepth:
        """Return the trial's depths, once every block was added.

        Returns
        -------
        StackDepth
            The estimate.
        """
        if self.placement.corr < LOW_CORRELATION:
            log.warning(
                "the registered frames correlate only %.2f with the reference stack; "
                "their depths are doubtful",
                self.placement.corr,
            )
        slow = np.repeat(self.chunk_z, [b - a for a, b in self.bounds])
        return StackDepth(
            slow + self.z_fast,
            self.z_fast,
            self.z_sd,
            np.array([a for a, _ in self.bounds], int),
            self.chunk_z,
            self.chunk_corr,
            self.placement,
            self.channels,
            self.around,
        )


def stack_depth(
    movie: str | Path | np.ndarray,
    num_channels: int,
    align_hz: float,
    stack: ReferenceStack,
    origin: tuple[float, float],
) -> StackDepth:
    """Estimate the depth of a trial's registered frames in the reference stack.

    Parameters
    ----------
    movie : str, Path or ndarray
        A registered movie (HDF5 or TIFF, channels interleaved), or its
        pages as (frames, channels, cols, rows). Pages are (cols, rows), as
        GIAnT stores them.
    num_channels : int
        Channels interleaved in the movie (channels 1, 2, ...).
    align_hz : float
        Frame rate (sets the 10 s chunks).
    stack : ReferenceStack
        The imaging path's stack.
    origin : (float, float)
        Zero-based DMD row and column of the frames' first pixel (the
        alignment's slap2/cropRow and cropCol minus 1).

    Returns
    -------
    StackDepth
        The estimate.
    """
    mv = _Movie(movie, num_channels)
    try:
        sums = chunk_sums(mv, align_hz)
        estimator = DepthEstimator(stack, sums, align_hz, mv.n_frames, origin)
        for a, b in estimator.bounds:
            for s, e in _blocks(a, b):
                estimator.add(s, mv.read(s, e))
        return estimator.result()
    finally:
        mv.close()


def depth_fields(depth: StackDepth, stack: ReferenceStack) -> dict:
    """Return the estimate as the alignment file's :data:`DEPTH_GROUP` struct (MATLAB indices).

    Returns
    -------
    dict
        z, zFast and zSD per frame; chunkStart (one-based), chunkZ and
        chunkCorr per chunk; trialZ; placement ([row, col], one-based DMD
        position of the frames' first pixel) and placementCorr; channels;
        stackZs; stackDigest; version; with :attr:`StackDepth.planes`, planes
        and planeStep (um).
    """
    p = depth.placement
    planes = {}
    if depth.planes is not None:
        planes = {"planes": depth.planes.astype(np.float32), "planeStep": PLANE_UM}
    return {
        "z": depth.z.astype(np.float32),
        "zFast": depth.z_fast.astype(np.float32),
        "zSD": depth.z_sd.astype(np.float32),
        "chunkStart": depth.chunk_start.astype(np.float64) + 1,
        "chunkZ": depth.chunk_z,
        "chunkCorr": depth.chunk_corr,
        "trialZ": p.z,
        "placement": np.array([[p.row + 1, p.col + 1]]),
        "placementCorr": p.corr,
        "channels": np.array([depth.channels], np.float64),
        "stackZs": stack.z,
        "stackDigest": stack.digest,
        "version": float(DEPTH_VERSION),
        **planes,
    }


def _read_group(f: h5py.File) -> StackDepth | None:
    """Read the estimate of the current version from an open file, or None.

    Returns
    -------
    StackDepth or None
        The estimate.
    """
    grp = f.get(DEPTH_GROUP)
    if grp is None or "version" not in grp:
        return None

    def vec(key: str) -> np.ndarray:
        """Read a field as a float64 vector.

        Returns
        -------
        ndarray
            The values.
        """
        return np.asarray(grp[key][()], np.float64).ravel()

    if int(vec("version")[0]) != DEPTH_VERSION:
        return None
    row, col = vec("placement") - 1
    return StackDepth(
        vec("z"),
        vec("zFast"),
        vec("zSD"),
        vec("chunkStart").astype(int) - 1,
        vec("chunkZ"),
        vec("chunkCorr"),
        Placement(float(row), float(col), float(vec("placementCorr")[0]), float(vec("trialZ")[0])),
        tuple(int(c) for c in vec("channels")),
        np.asarray(grp["planes"][()], np.float32).T if "planes" in grp else None,
    )


def is_complete(depth: StackDepth | None, stack: ReferenceStack) -> bool:
    """Whether a saved estimate has all that one made now would have.

    Returns
    -------
    bool
        False without an estimate, and for one saved without the stack's
        images (:attr:`StackDepth.planes`) that could have them.
    """
    if depth is None:
        return False
    return depth.planes is not None or not _has_planes(stack.z, depth.placement.z)


def _stack_digest(f: h5py.File) -> str | None:
    """Digest of the stack that a file's estimate was made with.

    Returns
    -------
    str or None
        The digest; None without an estimate.
    """
    name = f"{DEPTH_GROUP}/stackDigest"
    if name not in f:
        return None
    value = np.asarray(f[name][()], object).ravel()[0]
    return value.decode() if isinstance(value, bytes) else str(value)


def sidecar_path(movie_path: str | Path) -> Path:
    """Return the sidecar of a registered movie: <stem>_STACKDEPTH-<rate>.h5 beside it.

    Returns
    -------
    Path
        The sidecar's path.
    """
    p = Path(movie_path)
    stem, rest = p.name.split("_REGISTERED_DOWNSAMPLED-", 1)
    return p.with_name(f"{stem}_STACKDEPTH-{rest.rsplit('.', 1)[0]}.h5")


def _alignment_movie(f: h5py.File, moco_dir: str | Path, stem: str) -> Path | None:
    """Return the movie of an open alignment file's registration.

    That of :func:`.focus.registered_movie`, but never an earlier
    registration's movie that is left alone in the other format.

    Returns
    -------
    Path or None
        The movie; None if it is not there.
    """
    movie = registered_movie(moco_dir, stem, float(np.asarray(f["alignHz"]).ravel()[0]))
    if movie is None or recorded_suffix(f) not in (None, movie.suffix):
        return None
    return movie


def _read_sidecar(path: Path, adata: Path, movie: Path, digest: str | None) -> StackDepth | None:
    """Read a sidecar made from this registration and movie (and stack), or None.

    Returns
    -------
    StackDepth or None
        The estimate; None if there is none or it is stale.
    """
    if not path.exists():
        return None
    with h5py.File(adata, "r") as a, h5py.File(path, "r") as f:
        if f.attrs.get("alignment_digest") != _digest(a):
            return None
        if f.attrs.get("movie_identity") != _movie_identity(movie):
            return None
        if digest is not None and _stack_digest(f) != digest:
            return None
        return _read_group(f)


def read_depth(
    moco_dir: str | Path, stem: str, stack_digest: str | None = None
) -> StackDepth | None:
    """Return the saved depth estimate of a trial-path.

    From a sidecar made from this registration (:func:`write_sidecar`, which
    writes one only if the alignment file has no estimate with the table's
    stack), or from its alignment file.

    Parameters
    ----------
    moco_dir : str or Path
        The motion-correction folder.
    stem : str
        The trial-path (E1T1DMD1, for example).
    stack_digest : str, optional
        Accept only an estimate made with this stack.

    Returns
    -------
    StackDepth or None
        The estimate; None if none is saved.
    """
    adata = Path(moco_dir) / f"{stem}_ALIGNMENTDATA.h5"
    if not adata.exists():
        return None
    with h5py.File(adata, "r") as f:
        saved = None
        if stack_digest is None or _stack_digest(f) == stack_digest:
            saved = _read_group(f)
        movie = _alignment_movie(f, moco_dir, stem)
    side = None
    if movie is not None:
        side = _read_sidecar(sidecar_path(movie), adata, movie, stack_digest)
    return saved if side is None else side


def write_sidecar(
    moco_dir: str | Path, stem: str, stack: ReferenceStack, overwrite: bool = False
) -> Path | None:
    """Estimate a registered trial-path's depths from its movie and save them beside it.

    Estimates that were saved without the stack's images are made again.

    Parameters
    ----------
    moco_dir : str or Path
        The motion-correction folder.
    stem : str
        The trial-path.
    stack : ReferenceStack
        The imaging path's stack.
    overwrite : bool
        Compute an up-to-date sidecar again.

    Returns
    -------
    Path or None
        The sidecar; None if the alignment file has the estimate already or
        there is no movie (nothing written).

    Raises
    ------
    OSError
        If the sidecar cannot be put in place and no up-to-date one is there,
        or the movie was replaced while it was read.
    ValueError
        If the movie does not have the alignment's frames (one of another
        frame rate, for example).
    """
    moco_dir = Path(moco_dir)
    adata = moco_dir / f"{stem}_ALIGNMENTDATA.h5"
    with h5py.File(adata, "r") as f:
        hz, nc, row, col = (
            float(np.asarray(f[key]).ravel()[0])
            for key in ("alignHz", "numChannels", "slap2/cropRow", "slap2/cropCol")
        )
        saved = _stack_digest(f) == stack.digest and is_complete(_read_group(f), stack)
        digest, n_frames = _digest(f), f["DSframes"].size
        movie = _alignment_movie(f, moco_dir, stem)
    if movie is None or saved:
        return None
    out = sidecar_path(movie)
    if not overwrite and is_complete(_read_sidecar(out, adata, movie, stack.digest), stack):
        return out
    identity = _movie_identity(movie)
    with closing(_Movie(movie, int(nc))) as mv:
        if mv.n_frames != n_frames:
            raise ValueError(f"{movie.name} has {mv.n_frames} frames, its alignment {n_frames}")
    depth = stack_depth(movie, int(nc), hz, stack, (row - 1, col - 1))
    if _movie_identity(movie) != identity:
        raise OSError(f"{movie.name} was replaced while its depths were estimated")
    from ..io.hdf5 import write_matlab_value

    # a temporary file of this writer's own, as the focus sidecar's
    tmp = out.with_name(f"{out.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.partial")
    try:
        with h5py.File(tmp, "w") as f:
            write_matlab_value(f, DEPTH_GROUP, depth_fields(depth, stack))
            f.attrs["alignment"] = adata.name
            f.attrs["alignment_digest"] = digest
            f.attrs["movie_identity"] = identity
        try:
            os.replace(tmp, out)
        except OSError:
            if not is_complete(_read_sidecar(out, adata, movie, stack.digest), stack):
                raise
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _sidecar_job(job: tuple[str, str, str, bool]) -> tuple[str, str | None, str | None]:
    """Write one trial-path's sidecar (in a worker process).

    Returns
    -------
    (str, str or None, str or None)
        The stem, the sidecar's path (None if none was needed) and the
        error message (None on success).
    """
    moco_dir, stem, trial_table, overwrite = job
    try:
        dmd = path_number(stem)
        stack = load_table_stack(trial_table, dmd)
        if stack is None:
            return stem, None, f"the trial table has no reference stack of path {dmd}"
        out = write_sidecar(moco_dir, stem, stack, overwrite)
    except Exception as exc:  # reported, the other trial-paths go on
        return stem, None, f"{type(exc).__name__}: {exc}"
    return stem, None if out is None else str(out), None


def path_number(stem: str) -> int:
    """Return the one-based imaging path of a trial-path's name (E1T3DMD2: 2).

    Returns
    -------
    int
        The path.

    Raises
    ------
    ValueError
        If the name does not end with DMD and a number.
    """
    tail = stem.rpartition("DMD")[2]
    if not tail.isdigit():
        raise ValueError(f"{stem} does not name an imaging path")
    return int(tail)


def write_sidecars(
    trial_table: str | Path,
    moco_dir: str | Path,
    overwrite: bool = False,
    workers: int = 1,
    stems: list[str] | None = None,
) -> list[tuple[str, str | None, str | None]]:
    """Write the depth sidecars of the trial-paths in a motion-correction folder.

    Trial-paths whose alignment files have the estimate with the table's
    stack are skipped, as are sidecars that are up to date unless overwrite.

    Parameters
    ----------
    trial_table : str or Path
        The session's trial_table.h5, with its reference stacks.
    moco_dir : str or Path
        The motion-correction folder.
    overwrite : bool
        Compute up-to-date sidecars again.
    workers : int
        Parallel trial-paths (spawned processes).
    stems : list of str, optional
        The trial-paths (default: every alignment file's).

    Returns
    -------
    list of (str, str or None, str or None)
        Per trial-path: the stem, the sidecar (None if not needed) and the
        error (None on success).
    """
    moco_dir = Path(moco_dir)
    if stems is None:
        stems = [p.name[: -len("_ALIGNMENTDATA.h5")] for p in moco_dir.glob("*_ALIGNMENTDATA.h5")]
    # path by path: each process then reads a stack once
    stems = sorted(stems, key=lambda s: (s.rpartition("DMD")[2], s))
    jobs = [(str(moco_dir), s, str(trial_table), bool(overwrite)) for s in stems]
    n = pool_workers(min(int(workers), len(jobs)))
    if n <= 1:
        return [_sidecar_job(j) for j in jobs]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_sidecar_job, jobs))
