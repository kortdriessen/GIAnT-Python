"""Seeding where the recorded events exceed their local background.

``peak_method="local_background"`` (the network baseline's default since 2026-12-24) seeds from
the same events as the precision map (:mod:`~giant_python.extraction.raster.precision_map`), but
asks one question everywhere, with one setting (``seed_min_rate``): are the events at this place
better explained by a source than by a background that is up to ``seed_min_rate`` events per
minute denser here than beside it?

**The model.** The events are a Poisson process in space and strength. Its rate is the sum of

* the *sources*: each has a centre and an expected number of events, spread by one fixed profile
  (``CORE_SD_PX``, ``HALO_SD_PX``, ``HALO_SHARE``) that each event's own localization error
  widens;
* a *local background*: the events that no source takes, in events per px² and minute. At each
  pixel it is the larger of their average around it (a Gaussian of ``BACKGROUND_SD_PX``) and
  their density on the densest of ``LINES`` lines through it, ``LINE_PX`` away on both sides, so
  that a place on a glowing dendrite is compared with the dendrite and not with the dark tissue
  beside it (the lines are those of Kort Driessen's own rate, GIAnT-Python#173).

**Strengths.** Events of real sources are stronger than those of noise and glow. The strengths of
both, relative to the censor's cut, are nearly the same in every recording and, in the calibrated
unit (:mod:`~giant_python.extraction.raster.event_strength`), for every indicator, so they are
constants (``event_strength.SCALES``), not fitted: a strong event counts for a source more than a
weak one, within a cap (``MAX_RATIO``). The background has its own local rate of
source-like events beside that of weak ones; where a dendrite is full of strong events, a strong
event is no evidence for a source.

**The test.** The gain of a source is the log-likelihood it adds with everything else held fixed,
less what a denser background would add there: up to ``seed_min_rate`` more events per minute, in
the shape of a source but with the strengths of what surrounds it. A source must gain ``GAIN``,
a likelihood ratio of 20. So this is a test of the excess, but against the weakest source that
counts and not against none: against none, a small excess is significant in every recording that
is long enough, and the seeds become more and weaker with its length. A source weaker than
``seed_min_rate`` counts only if its events are stronger than its surroundings' are.

**The search.** Sources are first added generously and then kept strictly, because each source
that is found cleans the background and the neighbourhood of the next:

1. The precision map less everything the model explains is searched for maxima. Those that gain
   ``GAIN`` over the background as it is, and are ``MERGE_PX`` from every source, join the model;
   all sources and the background are fitted again (:meth:`EventModel.fit`, by EM). This repeats
   until nothing is added.
2. Every source is tested against all the others. The weakest of those that gain less than
   ``GAIN`` over the denser background are dropped, the rest are fitted again, and so on until all
   pass.
3. A source that is larger or longer than the profile looks like two. Neighbours within
   ``PAIR_PX`` stay two only if they explain their events better, by ``PAIR_GAIN``, than one
   source of free shape (:meth:`EventModel.join`).
4. A place whose maxima are mostly narrow (photon noise, which the censor removed) is not a
   source, both counts less what the surroundings have of them (:func:`narrow_excess`).

**Weak sources of their own** (Wisconsin fork, 2026-12-31; :func:`separate_weak`). A second, lower
rate, ``seed_weak_rate``, adds weak sources without splitting strong ones. The sources found above
are all kept. The same search is then tested against a background that is denser by only
``seed_weak_rate``, and of what this finds beyond them, a source is added if it is
``WEAK_APART_PX`` from every seed and has its own spot in the map of the events: on the way to
each seed within ``WEAK_REACH_PX`` the map falls to ``WEAK_DIP`` of the source's height or less.
A shoulder of a stronger source is not added. A ``seed_weak_rate`` that is not below
``seed_min_rate`` adds nothing.

There is no threshold on the map, no scaling with the number of trials (evidence grows with the
recording by itself), no prominence rule and no separate second round. The constants below were
set once on the tuning part of the seeding benchmark (``giant_qc.seedbench`` of the integration
test repository, 2026-12-24).
"""

from __future__ import annotations

import copy

import numpy as np
from scipy import fft, ndimage
from scipy.spatial import cKDTree

from .censor import RULE_NARROW
from .event_strength import SCALES, STRENGTH_EDGES
from .precision_map import (
    GRID,
    MERGE_PX,
    NARROW_SHARE,
    SEED_TEST_RADIUS_PX,
    _cell_centre,
    event_variance,
    merge_seeds,
    place_ok,
    recorded_events,
)
from .residual_seeds import _pixels, profile_density

SEED_MIN_RATE = 2.0
"""Default of ``seed_min_rate``: a source must be better evidence than this many more events of the
background per minute. Lower finds more weak sources and more false ones."""
SEED_WEAK_RATE = 1.0
"""Default of ``seed_weak_rate``: sources above this rate but not above ``seed_min_rate`` are seeds
only where they stand apart from all others (:func:`separate_weak`)."""
WEAK_APART_PX, WEAK_REACH_PX, WEAK_DIP = 2.5, 6.0, 0.85
"""A weak source is this far from every seed, and on the way to each seed within the second
distance the map falls to this share of its height. 0.7-0.95 give the same drawn spine heads."""
WEAK_MAP_SD_PX = 0.8
"""The blur of the map that shows whether a weak source has its own spot."""
GAIN = 3.0
"""The log-likelihood a source must add: a likelihood ratio of 20."""
CORE_SD_PX, HALO_SD_PX, HALO_SHARE = 0.2, 1.25, 0.2
"""A source's profile without localization error: a core and a halo with this share of its
events. Bright isolated sources of ten recordings have cores of 0-0.5 px; the results hardly
depend on the values."""
PROFILE = (CORE_SD_PX**2, HALO_SD_PX**2, HALO_SHARE)
BACKGROUND_SD_PX = 3.0
LINES, LINE_PX, LINE_SD_PX = 8, (1.5, 3.5), 0.6
"""The background's lines: their number, the distances along them that count (on both sides) and
the SD across them, px."""
BACKGROUND_FLOOR = 0.2
"""The smallest local background, as a share of the recording's mean."""
MAX_RATIO = 20.0
"""How much likelier a strong event may be for a source, before :func:`strength_ratios` makes the
capped shares sum to one again."""
SOURCE_LIKE = 0.5
"""A source's events: this share has the strengths of ``StrengthScale.sources``, the others the
background's."""
FIT_RADIUS_PX, GAIN_RADIUS_PX = 4.0, 3.0
"""An event meets the sources of a fit, and a tested place, within these distances."""
MOVE_PX = 0.5
"""How far a source may move from where it was found."""
PAIR_PX, PAIR_GAIN = 2.5, 6.0
"""Two sources this close must explain their events better, by this log-likelihood, than one
elongated source does."""
NARROW_RING_PX = (2.5, 5.0)
"""Where :func:`narrow_excess` counts a seed's surroundings: these distances from it, and no closer
than the first to any seed."""
ROUNDS = 8
"""Most rounds of the search."""
FIT_ITERATIONS, REFIT_ITERATIONS, FIT_TOLERANCE = 20, 8, 1e-5
PAIR_ITERATIONS, PAIR_TOLERANCE = 40, 1e-3
_VARIANCE_QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
_VARIANCE_RATIO = 1.25  # of neighbouring classes of localization variance in render()


def strength_ratios(scale: str = "sd") -> np.ndarray:
    """Return how much likelier each class of strengths is for a source than for the background.

    The ratio is capped, so that no single event decides, and rescaled: the likelihood counts a
    source's expected events as the sum over all strengths, which must be one.

    Parameters
    ----------
    scale : str
        The strengths' unit (a key of ``SCALES``).

    Returns
    -------
    ndarray
        One ratio per class of ``STRENGTH_EDGES``.
    """
    background = np.array(SCALES[scale].background)
    ratio = np.minimum(np.array(SCALES[scale].sources) / background, MAX_RATIO)
    return ratio * background.sum() / (background @ ratio)


def render(shape: tuple[int, int], pos: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Return the sum of the events' Gaussians on the map's grid, events / px².

    The events are drawn on the four cells around them, shared between the two nearest of a few
    classes of variance, and each class is blurred once; within 2% of drawing every event's own
    Gaussian, at a cost that does not grow with their number.

    Parameters
    ----------
    shape : tuple of int
        Rows and columns of the image, px.
    pos : ndarray of shape (n, 2)
        The events, px, all inside the image.
    var : ndarray of shape (n,)
        Their variances, px².

    Returns
    -------
    ndarray of float32, shape (rows * GRID, cols * GRID)
        The map before the division by the imaging time.
    """
    h, w = shape[0] * GRID, shape[1] * GRID
    out = np.zeros((h, w), np.float32)
    if len(var) == 0:
        return out
    lo, hi = float(var.min()), float(var.max()) * 1.0001
    k = max(int(np.ceil(np.log(hi / lo) / np.log(_VARIANCE_RATIO))), 1)
    node = lo * (hi / lo) ** (np.arange(k + 1) / k)
    lower = np.clip(np.searchsorted(node, var, side="right") - 1, 0, k - 1)
    upper_share = (var - node[lower]) / (node[lower + 1] - node[lower])
    cell = np.clip((pos + 0.5) * GRID - 0.5, 0, [h - 1.001, w - 1.001])
    corner = cell.astype(np.int64)
    fy, fx = (cell - corner).T
    flat = corner[:, 0] * w + corner[:, 1]
    at = np.concatenate([flat, flat + 1, flat + w, flat + w + 1])
    share = np.concatenate([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx])
    lower4, upper4 = np.tile(lower, 4), np.tile(upper_share, 4)
    for j in range(k + 1):
        a, b = lower4 == j, lower4 == j - 1
        image = np.bincount(
            np.concatenate([at[a], at[b]]),
            np.concatenate([(share * (1 - upper4))[a], (share * upper4)[b]]),
            h * w,
        ).astype(np.float32)
        # drawing on four cells has blurred by 1/6 cell² per axis already
        sd = GRID * np.sqrt(max(node[j] - 1 / (6 * GRID * GRID), 0.01))
        out += ndimage.gaussian_filter(image.reshape(h, w), sd, mode="constant", truncate=3.5)
    return out * GRID**2


class DensestLine:
    """Rate of events on the densest of the lines through every pixel, on both sides of it.

    Parameters
    ----------
    exposure : ndarray of shape (rows, cols)
        Minutes that each pixel was imaged.
    """

    def __init__(self, exposure: np.ndarray) -> None:
        """Make the lines' kernels and measure their imaging time around every pixel."""
        self.shape = exposure.shape
        r = int(np.ceil(LINE_PX[1] + 0.5))
        self._size = tuple(fft.next_fast_len(n + 2 * r + 6, real=True) for n in self.shape)
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(float)
        within = (np.arange(10) - 4.5) / 10  # points inside a pixel
        oy, ox = (o.ravel()[:, None, None] for o in np.meshgrid(within, within, indexing="ij"))
        kernels = np.zeros((LINES, *self._size), np.float32)
        for k in range(LINES):
            s, c = np.sin(k * np.pi / LINES), np.cos(k * np.pi / LINES)
            along = np.abs((yy + oy) * s + (xx + ox) * c)
            across = (xx + ox) * s - (yy + oy) * c
            weight = np.exp(-0.5 * (across / LINE_SD_PX) ** 2)
            weight = (weight * (along >= LINE_PX[0]) * (along <= LINE_PX[1])).sum(0)
            kernels[k, : 2 * r + 1, : 2 * r + 1] = weight / weight.sum()
        self._kernels = fft.rfft2(np.roll(kernels, (-r, -r), (1, 2)))
        minutes = np.maximum(self._convolve(exposure), 0.05 * exposure.max())
        # a line that mostly leaves the image says nothing
        within_image = self._convolve(exposure > 0) > 0.5
        self._scale = np.where(within_image, 1 / minutes, 0).astype(np.float32)

    def _convolve(self, image: np.ndarray) -> np.ndarray:
        """Return an image convolved with every line.

        Returns
        -------
        ndarray of shape (LINES, rows, cols)
            The lines' weighted means around every pixel.
        """
        f = fft.rfft2(image.astype(np.float32), self._size)[None] * self._kernels
        return fft.irfft2(f, self._size)[:, : self.shape[0], : self.shape[1]]

    def __call__(self, events: np.ndarray) -> np.ndarray:
        """Return the densest line's rate at every pixel, from the events in each.

        Returns
        -------
        ndarray of shape (rows, cols)
            Events / px² / min.
        """
        return (self._convolve(events) * self._scale).max(0)


def fit_nearby(
    pos: np.ndarray,
    var: np.ndarray,
    ratio: np.ndarray,
    rest: np.ndarray,
    centres: np.ndarray,
    counts: np.ndarray,
    spread: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit a few sources to the events around them, by EM, with everything else held fixed.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The events, px.
    var : ndarray of shape (n,)
        Their localization variances, px².
    ratio : ndarray of shape (n,)
        How much likelier their strengths are for a source than for the background.
    rest : ndarray of shape (n,)
        The intensity of everything else at the events.
    centres : ndarray of shape (k, 2)
        Where the sources start, px.
    counts : ndarray of shape (k,)
        Their expected events at the start.
    spread : ndarray of shape (2, 2), optional
        The sources' cores have a free covariance that starts here, not smaller than the usual
        core in any direction (None: the usual round core).

    Returns
    -------
    likelihood : float
        The log-likelihood of the events, up to a constant.
    centres : ndarray of shape (k, 2)
        The fitted centres.
    counts : ndarray of shape (k,)
        The fitted counts.
    """
    core, halo, share = PROFILE
    centres, counts = np.array(centres, float), np.array(counts, float)
    round_core = core * np.eye(2)
    spreads = [round_core if spread is None else np.asarray(spread, float) for _ in counts]
    v2 = halo + var
    last = -np.inf
    for _ in range(PAIR_ITERATIONS):
        parts = []
        for c, cov in zip(centres, spreads):
            y = pos - c
            a, b, o = cov[0, 0] + var, cov[1, 1] + var, cov[0, 1]
            det = a * b - o * o
            inverse = np.empty((len(var), 2, 2))
            inverse[:, 0, 0], inverse[:, 1, 1] = b / det, a / det
            inverse[:, 0, 1] = inverse[:, 1, 0] = -o / det
            z = np.einsum("nij,nj->ni", inverse, y)
            f1 = (1 - share) * np.exp(-0.5 * (z * y).sum(1)) / (2 * np.pi * np.sqrt(det))
            f2 = share * np.exp(-0.5 * (y * y).sum(1) / v2) / (2 * np.pi * v2)
            parts.append((f1 * ratio, f2 * ratio, inverse, z))
        total = rest + sum(n * (f1 + f2) for n, (f1, f2, *_) in zip(counts, parts))
        likelihood = float(np.log(total).sum() - counts.sum())
        if likelihood - last < PAIR_TOLERANCE:
            break
        last = likelihood
        for k, (f1, f2, inverse, z) in enumerate(parts):
            w1, w2 = counts[k] * f1 / total, counts[k] * f2 / total
            counts[k] = max(float((w1 + w2).sum()), 1e-3)
            precision = np.einsum("n,nij->ij", w1, inverse)
            if spread is not None:  # the events' scatter less their own errors
                cov, n = spreads[k], max(float(w1.sum()), 1e-9)
                true = z @ cov  # each event's expected true offset from the centre
                cov = cov - cov @ precision @ cov / n + (true.T * w1) @ true / n
                size, axes = np.linalg.eigh(cov)
                spreads[k] = (axes * np.maximum(size, core)) @ axes.T
            weight = precision + (w2 / v2).sum() * np.eye(2)
            pull = (w1[:, None] * z).sum(0) + ((w2 / v2)[:, None] * (pos - centres[k])).sum(0)
            centres[k] = centres[k] + np.linalg.solve(weight + 1e-12 * np.eye(2), pull)
    return max(last, likelihood), centres, counts


class EventModel:
    """Sources and a local background, fitted to all the events of a path.

    The background counts each pixel's imaging time; a source's profile is taken as evenly imaged.
    Where the trials' coverage steps across a source, this pulls its centre toward the longer-imaged
    side: by less than 0.1 px for 98% of the seedbench's seeds on real recordings, 0.25 px at most.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        The events, px, all inside the image.
    u : ndarray of shape (n,)
        Their strengths.
    cut : float
        The censor's strength cut.
    exposure : ndarray of shape (rows, cols)
        Minutes that each pixel was imaged.
    placeable : ndarray of bool, shape (rows, cols)
        Pixels where a source may lie.
    scale : str
        The strengths' unit (a key of ``SCALES``).

    Attributes
    ----------
    centres : ndarray of shape (k, 2)
        The sources' centres, px.
    counts : ndarray of shape (k,)
        Their expected events.
    joined : int
        Pairs of sources that became one.
    background : ndarray of shape (rows, cols)
        Events / px² / min that no source takes.
    background_strong : ndarray of shape (rows, cols)
        The part of it that has a source's strengths.
    map : ndarray
        The precision map, events / px² / min on the grid.
    """

    def __init__(
        self,
        pos: np.ndarray,
        u: np.ndarray,
        cut: float,
        exposure: np.ndarray,
        placeable: np.ndarray,
        scale: str = "sd",
    ) -> None:
        """Measure the map and the background of the events alone."""
        self.pos, self.var = pos, event_variance(u, SCALES[scale].position)
        self.shape, self.exposure = exposure.shape, exposure
        self.imaged = exposure > 0
        self._minutes = np.maximum(exposure, 0.05 * exposure.max())  # at the edges of the image
        row, col = _pixels(pos, self.shape)
        self._pixel = row * self.shape[1] + col
        self._event_minutes = self._minutes.ravel()[self._pixel]
        self._tree = cKDTree(pos)
        self._variances = np.quantile(self.var, _VARIANCE_QUANTILES)
        # the map's maxima shift by up to a pixel at the edge of the image: places are checked
        # loosely in the search and exactly where the sources end up
        self._placeable = np.asarray(placeable, bool)
        self._near_placeable = ndimage.binary_dilation(placeable, np.ones((3, 3))) & self.imaged
        # how much likelier an event's strength is for the source-like part, and for a source
        edges = np.array(STRENGTH_EDGES) * cut
        bin_of = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, len(edges) - 2)
        self._strong = strength_ratios(scale)[bin_of]
        self._ratio = 1 + SOURCE_LIKE * (self._strong - 1)
        # the imaging time around each cell, weighted as the events are drawn: where few trials
        # imaged a place, the tails of its neighbours' events do not make it dense
        blur = GRID * float(np.sqrt(self._variances[len(_VARIANCE_QUANTILES) // 2]))
        fine = ndimage.gaussian_filter(self._fine(exposure), blur, mode="constant", truncate=3.5)
        self._fine_minutes = np.where(self._fine(self.imaged) > 0, fine, np.inf)
        self.map = render(self.shape, pos, self.var) / self._fine_minutes
        self._lines = DensestLine(exposure)
        self._blurred_minutes = ndimage.gaussian_filter(exposure, BACKGROUND_SD_PX, mode="constant")
        self.centres, self.counts, self.joined = np.zeros((0, 2)), np.zeros(0), 0
        self._found = self.centres  # where each source was found
        self._free = np.ones(len(u))  # each event's share that belongs to no source
        self._free_strong = np.full(len(u), 0.1)  # and to the background's source-like part
        self._update_background()
        self._fit_background()

    # ---------------------------------------------------------------- the background
    @staticmethod
    def _fine(image: np.ndarray) -> np.ndarray:
        """Return an image of the pixels on the map's grid.

        Returns
        -------
        ndarray of float32, shape (rows * GRID, cols * GRID)
            The image, each pixel repeated.
        """
        return np.repeat(np.repeat(image, GRID, 0), GRID, 1).astype(np.float32)

    def _local_rate(self, weight: np.ndarray) -> np.ndarray:
        """Return the local rate of the events with these weights, events / px² / min.

        Returns
        -------
        ndarray of shape (rows, cols)
            The rate at every pixel.
        """
        n = np.bincount(self._pixel, weight, self.imaged.size).reshape(self.shape)
        minutes = self._blurred_minutes
        around = ndimage.gaussian_filter(n, BACKGROUND_SD_PX, mode="constant")
        around = around / np.maximum(minutes, 1e-3 * minutes.max())
        rate = np.where(self.imaged, np.maximum(around, self._lines(n)), 0)
        return np.maximum(rate, BACKGROUND_FLOOR * weight.sum() / max(self.exposure.sum(), 1e-9))

    def _update_background(self) -> None:
        """Measure the background from the events' shares that belong to no source."""
        self.background_strong = self._local_rate(self._free_strong)
        self.background = self._local_rate(self._free - self._free_strong) + self.background_strong

    def _background_at_events(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the background's intensity at each event, and that of its source-like part.

        Returns
        -------
        everything : ndarray of shape (n,)
            Events / px², relative to the background's density at the event's strength.
        strong : ndarray of shape (n,)
            The source-like part of it.
        """
        everything = self.background.ravel()[self._pixel] * self._event_minutes
        strong = self.background_strong.ravel()[self._pixel] * self._event_minutes
        return everything + strong * (self._strong - 1), strong * self._strong

    def _fit_background(self) -> None:
        """Fit the background alone (no sources)."""
        self._free = np.ones(len(self.pos))
        for _ in range(6):
            total, strong = self._background_at_events()
            self._free_strong = strong / total
            self._update_background()
        self._total = self._background_at_events()[0]

    # ---------------------------------------------------------------- the fit
    def _pairs(self, places: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the (place, event) pairs within a distance.

        Returns
        -------
        tuple of ndarray of int
            The pairs' places and events.
        """
        p = cKDTree(places).sparse_distance_matrix(self._tree, radius, output_type="ndarray")
        return p["i"].astype(np.int64), p["j"].astype(np.int64)

    def _expected(self, s: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Return the intensity of sources ``s`` at events ``e``.

        Returns
        -------
        ndarray
            Events / px², relative to the background's density at each event's strength.
        """
        d2 = ((self.pos[e] - self.centres[s]) ** 2).sum(1)
        return self.counts[s] * profile_density(d2, self.var[e], PROFILE) * self._ratio[e]

    def fit(self, iterations: int = FIT_ITERATIONS) -> None:
        """Fit all sources' centres and counts, and the background, by EM.

        Parameters
        ----------
        iterations : int
            The most iterations.
        """
        k, n = len(self.centres), len(self.pos)
        if k == 0:
            self._fit_background()
            return
        last = -np.inf
        core, halo, share = PROFILE
        for it in range(iterations):
            if it % 10 == 0:
                s, e = self._pairs(self.centres, FIT_RADIUS_PX)
                y, x, r = self.pos[e, 0], self.pos[e, 1], self._ratio[e]
                v1, v2 = core + self.var[e], halo + self.var[e]
                c1, c2 = (1 - share) / (2 * np.pi * v1), share / (2 * np.pi * v2)
            d2 = (y - self.centres[s, 0]) ** 2 + (x - self.centres[s, 1]) ** 2
            f1, f2 = c1 * np.exp(-0.5 * d2 / v1), c2 * np.exp(-0.5 * d2 / v2)
            taken = self.counts[s] * (f1 + f2) * r
            background, strong = self._background_at_events()
            total = np.bincount(e, taken, n) + background
            taken /= total[e]
            self.counts = np.maximum(np.bincount(s, taken, k), 1e-4)
            self._free, self._free_strong = background / total, strong / total
            # the centre: events weighted by the precision of the part they belong to
            w = taken * (f1 / v1 + f2 / v2) / np.maximum(f1 + f2, 1e-300)
            weight = np.bincount(s, w, k)
            ok = weight > 1e-200
            new = self.centres.copy()
            new[ok] = np.stack([np.bincount(s, w * y, k), np.bincount(s, w * x, k)], 1)[ok]
            new[ok] /= weight[ok, None]
            step = new - self._found
            far = np.maximum(np.hypot(*step.T) / MOVE_PX, 1.0)
            self.centres = self._found + step / far[:, None]
            if it % 4 == 0 or it == iterations - 1:
                self._update_background()
            likelihood = float(np.log(total).sum() - self.counts.sum() - self._free.sum())
            if it > 4 and abs(likelihood - last) < FIT_TOLERANCE * n:
                break
            last = likelihood
        s, e = self._pairs(self.centres, FIT_RADIUS_PX)  # the centres have moved
        self._total = self._background_at_events()[0] + np.bincount(e, self._expected(s, e), n)

    # ---------------------------------------------------------------- the test
    def gains(
        self, places: np.ndarray, own: bool = False, min_rate: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return what a source at each place would add, all else held fixed.

        Parameters
        ----------
        places : ndarray of shape (m, 2)
            The places, px.
        own : bool
            The places are the model's own sources: each is tested without itself.
        min_rate : float
            The background may be denser at the place by up to this many events per minute.

        Returns
        -------
        gain : ndarray of shape (m,)
            The log-likelihood that a source adds, less what the denser background adds.
        count : ndarray of shape (m,)
            The source's expected events.
        """
        m = len(places)
        if m == 0:
            return np.zeros(0), np.zeros(0)
        s, e = self._pairs(places, GAIN_RADIUS_PX)
        density = profile_density(((self.pos[e] - places[s]) ** 2).sum(1), self.var[e], PROFILE)
        others = self._total[e]
        if own:
            others = np.maximum(others - self._expected(s, e), 0.02 * others)
        density = density / others
        core, halo, share = PROFILE
        v = self._variances
        inside = 1 - np.mean(
            (1 - share) * np.exp(-0.5 * GAIN_RADIUS_PX**2 / (core + v))
            + share * np.exp(-0.5 * GAIN_RADIUS_PX**2 / (halo + v))
        )

        def added(count: np.ndarray, a: np.ndarray) -> np.ndarray:
            """Return the log-likelihood that these expected events add at each place.

            Returns
            -------
            ndarray of shape (m,)
                The log-likelihoods.
            """
            return np.bincount(s, np.log1p(count[s] * a), m) - inside * count

        def best(a: np.ndarray, count: np.ndarray) -> np.ndarray:
            """Return the expected events that add most: concave, so Newton steps, kept positive.

            Returns
            -------
            ndarray of shape (m,)
                The expected events.
            """
            for _ in range(14):
                t = a / (1 + count[s] * a)
                slope, bend = np.bincount(s, t, m) - inside, np.bincount(s, t * t, m)
                new = count + slope / np.maximum(bend, 1e-12)
                count = np.where(new > 0, new, count / 3)
            return count

        a, start = density * self._ratio[e], np.full(m, 4.0)
        count = best(a, np.maximum(self.counts, 0.05) if own else start)
        gain = added(count, a)
        if min_rate > 0:
            b = density * (1 + self._strong_share(places, own)[s] * (self._strong[e] - 1))
            gain = gain - added(np.minimum(best(b, start), min_rate * self._minutes_at(places)), b)
        return np.maximum(gain, 0), count

    def _at(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the pixels of some places.

        Returns
        -------
        tuple of ndarray of int
            Their rows and columns.
        """
        row, col = np.clip(np.floor(places + 0.5).astype(int), 0, np.array(self.shape) - 1).T
        return row, col

    def _minutes_at(self, places: np.ndarray) -> np.ndarray:
        """Return the minutes that each place was imaged.

        Returns
        -------
        ndarray of shape (m,)
            The minutes, at least 5% of the best imaged pixel's.
        """
        return self._minutes[self._at(places)]

    def _merge(self, places: np.ndarray, gains: np.ndarray) -> np.ndarray:
        """Return the places that stay when each closer than ``MERGE_PX`` to a better one goes.

        A place where a source may lie is better than any where none may (a maximum just inside
        the soma does not displace a source beside it).

        Returns
        -------
        ndarray of int
            The places' indices, the best first.
        """
        first = self._placeable[self._at(places)]
        return merge_seeds(places, gains + first * (gains.max(initial=0) + 1), MERGE_PX)

    def _strong_share(self, places: np.ndarray, own: bool) -> np.ndarray:
        """Return how much of what is explained at each place has a source's strengths.

        Returns
        -------
        ndarray of shape (m,)
            The share of the background and the other sources there, 0-1.
        """
        minutes = self._minutes_at(places)
        here = self.background[self._at(places)] * minutes
        strong = self.background_strong[self._at(places)] * minutes
        if len(self.centres):
            p = cKDTree(places).sparse_distance_matrix(
                cKDTree(self.centres), FIT_RADIUS_PX, output_type="ndarray"
            )
            if own:
                p = p[p["i"] != p["j"]]
            d2 = p["v"][:, None] ** 2
            skirt = profile_density(d2, self._variances[None], PROFILE).mean(1)
            skirt = np.bincount(p["i"], skirt * self.counts[p["j"]], len(places))
            here, strong = here + skirt, strong + SOURCE_LIKE * skirt
        return strong / np.maximum(here, 1e-12)

    # ---------------------------------------------------------------- the search
    def unexplained(self) -> np.ndarray:
        """Return the map less the background and the sources, events / px² / min.

        Returns
        -------
        ndarray of the map's shape
            What the model does not explain; -inf where nothing was imaged.
        """
        drawn = np.zeros(self.map.shape, np.float32)
        reach = int(FIT_RADIUS_PX * GRID) + 2
        core, halo, share = PROFILE
        near = self._tree.query_ball_point(self.centres, 1.0) if len(self.centres) else []
        for (y, x), count, events in zip(self.centres, self.counts, near):
            i, j = int(np.floor((y + 0.5) * GRID)), int(np.floor((x + 0.5) * GRID))
            rows = np.arange(max(i - reach, 0), min(i + reach + 1, drawn.shape[0]))
            cols = np.arange(max(j - reach, 0), min(j + reach + 1, drawn.shape[1]))
            dy, dx = (_cell_centre(rows) - y) ** 2, (_cell_centre(cols) - x) ** 2
            v = self._variances
            if len(events) >= 5:
                v = np.quantile(self.var[events], _VARIANCE_QUANTILES)
            for base, part in ((core, 1 - share), (halo, share)):
                # twice the localization error: the events' scatter and their drawing
                c = (base + 2 * v)[:, None]
                scale = part * count / len(v) / (2 * np.pi * c)
                drawn[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] += (
                    (scale * np.exp(-0.5 * dy / c)).T @ np.exp(-0.5 * dx / c)
                ).astype(np.float32)
        explained = drawn / self._fine_minutes + self._fine(self.background)
        return np.where(np.isfinite(self._fine_minutes), self.map - explained, -np.inf)

    def search(self) -> list[int]:
        """Add sources that gain ``GAIN`` over the background as it is, until none is found.

        Returns
        -------
        list of int
            The sources that each round added.
        """
        added = []
        for _ in range(ROUNDS):
            left = self.unexplained()
            cells = np.argwhere((left > 0) & (left >= ndimage.maximum_filter(left, size=5)))
            places = _cell_centre(cells).reshape(-1, 2)
            pixel = np.floor(places + 0.5).astype(int)
            ok = self._near_placeable[pixel[:, 0], pixel[:, 1]]
            if len(self.centres):
                ok &= cKDTree(self.centres).query(places)[0] >= MERGE_PX
            places = places[ok]
            gains, count = self.gains(places)
            ok = gains >= GAIN
            places, gains, count = places[ok], gains[ok], count[ok]
            if len(places) == 0:
                break
            new = self._merge(places, gains)
            self.centres = np.vstack([self.centres, places[new]])
            self._found = np.vstack([self._found, places[new]])
            self.counts = np.r_[self.counts, np.maximum(count[new], 0.05)]
            added.append(len(new))
            self.fit()
        return added

    def _without(self, both: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the events around some sources and the intensity of all else at them.

        Returns
        -------
        e : ndarray of int
            The events within ``FIT_RADIUS_PX`` of any of the sources.
        rest : ndarray of shape (len(e),)
            Their intensity without these sources, at least 2% of what it is with them.
        """
        s, near = self._pairs(self.centres[both], FIT_RADIUS_PX)  # those that the fit counted
        e, at = np.unique(near, return_inverse=True)
        taken = np.bincount(at, self._expected(both[s], near), len(e))
        return e, np.maximum(self._total[e] - taken, 0.02 * self._total[e])

    def join(self) -> bool:
        """Replace two close sources by one where the second adds less than ``PAIR_GAIN``.

        A source that is larger or longer than the profile looks like two. All pairs within
        ``PAIR_PX``, the closest first, are compared with one source of free covariance; both
        have six free numbers. Everything else is held fixed. A source joins one other at most
        before all are fitted again.

        Returns
        -------
        bool
            Whether any pair became one source.
        """
        if len(self.centres) < 2:
            return False
        pairs = cKDTree(self.centres).query_pairs(PAIR_PX, output_type="ndarray")
        apart = np.hypot(*(self.centres[pairs[:, 0]] - self.centres[pairs[:, 1]]).T)
        stay, changed = np.ones(len(self.centres), bool), np.zeros(len(self.centres), bool)
        for both in pairs[np.argsort(apart, kind="stable")]:
            if changed[both].any():
                continue
            e, rest = self._without(both)
            events = (self.pos[e], self.var[e], self._ratio[e], rest)
            counts, places = self.counts[both], self.centres[both]
            two = fit_nearby(*events, places, counts)[0]
            middle = counts @ places / counts.sum()
            off = places - middle
            spread = (off.T * counts) @ off / counts.sum() + CORE_SD_PX**2 * np.eye(2)
            one, centre, count = fit_nearby(*events, middle[None], counts.sum()[None], spread)
            if two - one < PAIR_GAIN:
                keep, gone = both[np.argsort(-counts, kind="stable")]
                stay[gone], changed[both] = False, True
                self.centres[keep] = self._found[keep] = centre[0]
                self.counts[keep] = count[0]
        if stay.all():
            return False
        self.joined += int((~stay).sum())
        self._only(stay)
        return True

    def _only(self, stay: np.ndarray) -> None:
        """Drop the other sources and fit these again."""
        self.centres, self.counts = self.centres[stay], self.counts[stay]
        self._found = self._found[stay]
        self.fit(REFIT_ITERATIONS)

    def keep(self, min_rate: float) -> np.ndarray:
        """Drop the sources that gain less than ``GAIN``, weakest first, and return the gains.

        Then close pairs that are as well explained by one source are joined (:meth:`join`).

        Parameters
        ----------
        min_rate : float
            The gains are over a background that is denser by up to this many events per minute.

        Returns
        -------
        ndarray of shape (k,)
            The gains of the sources that stay.
        """
        while True:
            g = self.gains(self.centres, own=True, min_rate=min_rate)[0]
            stay = np.zeros(len(g), bool)
            stay[self._merge(self.centres, g)] = True
            weak = np.flatnonzero(g < GAIN)
            # a neighbour of a dropped source may pass in the next fit: dropping one per
            # neighbourhood changes 2 in 1000 of the seedbench's seeds, at three times the cost
            if len(weak) > 5:
                weak = weak[np.argsort(g[weak])][: max(5, 2 * len(weak) // 3)]
            stay[weak] = False
            if not stay.all():
                self._only(stay)
            elif not self.join():
                return g


def in_image(pos: np.ndarray, shape: tuple) -> np.ndarray:
    """Return which positions lie in the image.

    The consensus frame reaches beyond the image where trials are shifted: maxima there have no
    imaging time to compare them with.

    Parameters
    ----------
    pos : ndarray of shape (n, 2)
        Positions (row, col); not finite: unknown.
    shape : tuple of int
        The image's rows and columns.

    Returns
    -------
    ndarray of bool, shape (n,)
        The positions within the image's pixels.
    """
    return np.all((pos >= -0.5) & (pos < np.array(shape) - 0.5), axis=1)


def narrow_excess(
    rc: np.ndarray, table: dict, valid: np.ndarray, cut: float, exposure: np.ndarray
) -> np.ndarray:
    """Return how much of what is recorded at each seed, beyond its surroundings, is narrow.

    The censor removes maxima that are sharper and decay faster than a point event: photon noise.
    A seed where most maxima are narrow is noise too, but not one that merely lies in noisy
    tissue: the narrow and the kept maxima within ``SEED_TEST_RADIUS_PX`` are counted less what
    their densities around the seed (``NARROW_RING_PX``) give there.

    Parameters
    ----------
    rc : ndarray of shape (n, 2)
        The seeds (row, col).
    table : dict
        The recording-scope censor's decisions on the path.
    valid : ndarray of int
        The trials the plan combines.
    cut : float
        The censor's strength cut.
    exposure : ndarray of shape (rows, cols)
        Minutes that each pixel was imaged.

    Returns
    -------
    ndarray of shape (n,)
        The narrow maxima's share of the two excesses (0 where there is none).
    """
    n = len(rc)
    if n == 0:
        return np.zeros(0)
    seeds = cKDTree(rc)
    # the imaging time of each seed's own part of the disk, and of its surroundings
    g = np.arange(-NARROW_RING_PX[1], NARROW_RING_PX[1] + 0.01, 0.5)
    g = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    far = np.hypot(*g.T)
    at = rc[:, None] + g[None]
    nearest, whose = seeds.query(at)
    pixel = np.floor(at + 0.5).astype(int)
    imaged = ((pixel >= 0) & (pixel < np.array(exposure.shape))).all(2)
    pixel = np.where(imaged[..., None], pixel, 0)
    minutes = exposure[pixel[..., 0], pixel[..., 1]] * imaged
    here = (minutes * ((far <= SEED_TEST_RADIUS_PX) & (whose == np.arange(n)[:, None]))).sum(1)
    around = (minutes * ((far <= NARROW_RING_PX[1]) & (nearest > NARROW_RING_PX[0]))).sum(1)
    pos = np.column_stack([table["cons_row"], table["cons_col"]]).astype(np.float64)
    use = np.isin(np.asarray(table["trial"]), np.asarray(valid, dtype=np.int64).ravel())
    use &= in_image(pos, exposure.shape) & (np.asarray(table["u"], dtype=np.float64) >= cut)
    excess = []
    for rule in (RULE_NARROW, 0):
        p = pos[use & (np.asarray(table["censored"]) == rule)]
        d, j = seeds.query(p)
        count = np.bincount(j[d <= SEED_TEST_RADIUS_PX], minlength=n)
        ring = cKDTree(p[d > NARROW_RING_PX[0]]).query_ball_point(rc, NARROW_RING_PX[1])
        beside = np.array([len(q) for q in ring]) / np.maximum(around, 1e-9)
        excess.append(np.maximum(count - beside * here, 0))
    return excess[0] / np.maximum(excess[0] + excess[1], 1e-9)


def separate_weak(
    seeds: np.ndarray, weak: np.ndarray, pos: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Return the weak sources that stand apart from the seeds and from each other.

    They are taken in the order of their height in a map of the events, the highest first, and
    each one that is taken counts as a seed for the next.

    Parameters
    ----------
    seeds : ndarray of shape (n, 2)
        The seeds (row, col), px.
    weak : ndarray of shape (m, 2)
        What the lower rate found; the seeds may be among them.
    pos : ndarray of shape (k, 2)
        The recorded events, px, all inside the image.
    shape : tuple of int
        Rows and columns of the image, px.

    Returns
    -------
    ndarray of shape (j, 2)
        The weak sources to add.
    """
    if len(weak) == 0:
        return np.zeros((0, 2))
    cell = np.floor((pos + 0.5) * GRID).astype(int)
    image = np.zeros((shape[0] * GRID, shape[1] * GRID))
    np.add.at(image, tuple(np.clip(cell, 0, np.array(image.shape) - 1).T), 1.0)
    image = ndimage.gaussian_filter(image, WEAK_MAP_SD_PX * GRID, truncate=5)

    def height(places: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(image, ((places + 0.5) * GRID - 0.5).T, order=1)

    steps = np.linspace(0, 1, 25)[:, None]
    taken = np.asarray(seeds, float).reshape(-1, 2)
    own = height(weak)
    for i in np.argsort(-own, kind="stable"):
        away = taken - weak[i]
        far = np.hypot(*away.T)
        if (far < WEAK_APART_PX).any():
            continue
        near = away[far < WEAK_REACH_PX]
        if all(height(weak[i] + steps * d).min() <= WEAK_DIP * own[i] for d in near):
            taken = np.vstack([taken, weak[i]])
    return taken[len(seeds) :]


def background_seeds(
    table: dict,
    cut: float,
    act_aligned: np.ndarray,
    valid: np.ndarray,
    discard: list,
    frame_hz: float,
    act_im: np.ndarray,
    soma: np.ndarray | None,
    min_rate: float = SEED_MIN_RATE,
    info: dict | None = None,
    *,
    max_narrow_share: float = NARROW_SHARE,
    scale: str = "sd",
    weak_rate: float = SEED_WEAK_RATE,
) -> np.ndarray:
    """Return the seeds of a path: places where the events exceed their local background.

    Parameters
    ----------
    table : dict
        The recording-scope censor's decisions on the path.
    cut : float
        The censor's strength cut.
    act_aligned : ndarray of shape (trials, rows, cols)
        Each trial's activity image in the consensus frame (NaN where it did not image).
    valid : ndarray of int
        The trials the plan combines.
    discard : list of (ndarray of bool or None)
        Each trial's discarded frames.
    frame_hz : float
        Frame rate of the registered movies.
    act_im : ndarray
        The combined activity image (NaN where not imaged).
    soma : ndarray of bool, optional
        Pixels where no source is seeded.
    min_rate : float
        The weakest rate that counts, events per minute (``seed_min_rate``).
    info : dict, optional
        Receives the seeding's numbers: ``events``, ``min_rate`` (the setting), ``found``
        (sources that each round of the search added), ``joined`` (pairs that became one source),
        ``kept`` (the sources that pass), ``narrow_removed``, ``weak_rate`` (the setting),
        ``weak_added`` (the weak sources among the seeds) and ``seeds``.
    max_narrow_share : float
        A seed is removed when more than this share of the maxima recorded there, beyond its
        surroundings, were censored as narrow (:func:`narrow_excess`; 1: off).
    scale : str
        The unit of the table's strengths (the localization's ``censor_strength``).
    weak_rate : float
        Sources above this rate, events per minute, are added where they stand apart from all
        seeds (``seed_weak_rate``, :func:`separate_weak`; not below min_rate: none is added).

    Returns
    -------
    ndarray of shape (n, 4)
        [height, row, col, NaN] (zero-based), highest first; the height is the precision map's
        value, events / px² / min.

    Raises
    ------
    ValueError
        If a combined trial's discarded frames are unknown.
    """
    valid = np.asarray(valid, dtype=np.int64).ravel()
    exposure = np.zeros(act_im.shape)
    for t in valid:
        if discard[t] is None:
            raise ValueError(
                f"trial {t + 1}: the local background needs each combined trial's discarded frames"
            )
        minutes = np.count_nonzero(~np.asarray(discard[t], bool)) / float(frame_hz) / 60.0
        exposure += np.isfinite(act_aligned[t]) * minutes
    ev = recorded_events(table, valid, cut)
    inside = in_image(ev["pos"], act_im.shape)
    pos, u = ev["pos"][inside], ev["u"][inside]
    seeds, found, joined, kept, narrow, added = np.zeros((0, 4)), [], 0, 0, 0, 0
    if u.size and exposure.any():
        placeable = np.isfinite(act_im)
        if soma is not None:
            placeable = placeable & ~np.asarray(soma, bool)
        model = EventModel(pos, u, cut, exposure, placeable, scale)
        found = model.search()

        def tested(model: EventModel, rate: float) -> tuple[np.ndarray, int]:
            """Return the sources that pass at a rate and how many were removed as narrow."""
            model.keep(float(rate))
            rc = model.centres[place_ok(model.centres, act_im, soma)]
            if max_narrow_share < 1 and len(rc):
                sharp = narrow_excess(rc, table, valid, cut, exposure) > max_narrow_share
                return rc[~sharp], int(sharp.sum())
            return rc, 0

        generous = copy.deepcopy(model) if weak_rate < min_rate else None
        rc, narrow = tested(model, min_rate)
        joined, kept = model.joined, len(rc) + narrow
        if generous is not None:
            weak = separate_weak(rc, tested(generous, weak_rate)[0], pos, act_im.shape)
            rc, added = np.vstack([rc, weak]), len(weak)
        cell = np.clip(np.floor((rc + 0.5) * GRID).astype(int), 0, np.array(model.map.shape) - 1)
        height = model.map[cell[:, 0], cell[:, 1]].astype(np.float64)
        order = np.argsort(-height, kind="stable")
        seeds = np.column_stack([height, rc, np.full(len(rc), np.nan)])[order]
    if info is not None:
        info.update(
            events=int(u.size),
            min_rate=float(min_rate),
            found=[int(n) for n in found],
            joined=joined,
            kept=int(kept),
            narrow_removed=narrow,
            weak_rate=float(weak_rate),
            weak_added=int(added),
            seeds=int(len(seeds)),
        )
    return seeds
