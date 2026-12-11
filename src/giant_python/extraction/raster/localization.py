"""Multi-ROI (raster) SiLo localization of one trial.

Port of GIAnT-MATLAB's localizeSources_vIM.m (main at 9695d27), with an
optional external baseline (GIAnT-MATLAB branch
localization-network-baseline: the F0 network's ``*_BASELINE-80Hz.h5``).
One trial's movie, NaN where a pixel was not imaged or a frame was discarded,
becomes an activity image:

1. a baseline (the moving median of the 8-frame-smoothed movie, or the external
   one), and a Z-score against a variance model Vk b v + Vb fitted to the
   first 500 frames;
2. the anticausal exponential filter of the sensor's decay in time;
3. a Gaussian of sigma_px minus a Gaussian 5x as wide (the DoG) in space;
4. the sum, over the frames in which a pixel is a local maximum in space (3x3)
   and time, of the squared filtered value, divided by the number of
   observations plus 300.

The summary image (the activity image scaled, minus its 5x5 NaN-median) is what
:func:`~giant_python.extraction.raster.peaks.get_act_im_peaks` seeds sources
in.

Options, all off by default (:class:`RasterLocalizationParams`):

* surround=False keeps the Gaussian alone (no DoG surround), meant for an
  unbiased baseline such as the F0 network's.
* null="bootstrap" calibrates the activity image per pixel brightness with
  noise movies of the trial's baseline, gain, noise correlations and skew put
  through the same filters (:mod:`giant_python.extraction.raster.null`), so
  that one threshold means one false-positive rate on dim and bright pixels.
* variance_floor=False drops Vb from the Z-score's variance (meant with
  the bootstrap null, which handles the dim pixels). It needs an external
  baseline: the moving median is biased low at low counts.
* score="soft_threshold" sums max(0, u - soft_th)^2 at the local maxima
  instead of their squares, with u the filtered value in robust SD units,
  so noise maxima add nothing.

Arrays are (frames, rows, cols): MATLAB's rows x cols x frames with the
frame axis first. Rows and columns are those of the registered TIFF.
"""

from __future__ import annotations

import math
import operator
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage

from .peaks import get_act_im_peaks

if TYPE_CHECKING:
    from .trial import PixelReader

_NULLS = ("none", "bootstrap")
_SCORES = ("squared_maxima", "soft_threshold")


@dataclass(frozen=True)
class RasterLocalizationParams:
    """Parameters of SiLo's multi-ROI localization (GIAnT-MATLAB names).

    Attributes
    ----------
    align_hz : float
        Frame rate of the registered movie (alignHz).
    tau_s : float
        Decay time constant of the sensor (tau_s).
    sigma_px : float
        Gaussian sigma of the PSF in pixels (sigma_px).
    baseline_window_s : float
        Moving-median window of the baseline (baselineWindow_Glu_s).
    denoise_window_s : float
        Twice the moving-mean window of the variance model
        (denoiseWindow_s).
    vif : float
        Variance inflation factor of the floor Vb (VIF).
    peak_th : float
        Seed threshold in robust SDs of the summary image (peakth).
    min_peak_distance : int
        Minimum Chebyshev distance of residual seeds (minPeakDistance).
    nan_thresh : float
        Largest fraction of NaN frames of an included pixel (nanThresh).
    surround : bool
        Subtract the 5-sigma surround (DoG); False keeps the Gaussian alone.
    null : str
        "none" or "bootstrap" (per-brightness null calibration).
    null_draws : int
        Noise movies per trial for the bootstrap null.
    null_seed : int
        Seed of the first noise movie (draw k uses null_seed + k).
    null_scale : str
        Calibration per brightness: "tail" (median and 99.5th percentile)
        or "sd" (mean and SD).
    variance_floor : bool
        Add Vb to the Z-score's variance model.
    score : str
        "squared_maxima" or "soft_threshold".
    soft_th : float
        Threshold of the soft-threshold score, in robust SD units.
    use_baseline_sd : bool
        Use baseline_sd when provided to :func:`localize_sources` or
        present as /sd in ``*_BASELINE-80Hz.h5`` (:func:`localize_trial`).
    """

    align_hz: float = 80.0
    tau_s: float = 0.024
    sigma_px: float = 1.33
    baseline_window_s: float = 4.0
    denoise_window_s: float = 0.2
    vif: float = 1.67
    peak_th: float = 8.0
    min_peak_distance: int = 1
    nan_thresh: float = 0.33
    surround: bool = True
    null: str = "none"
    null_draws: int = 1
    null_seed: int = 0
    null_scale: str = "tail"
    variance_floor: bool = True
    score: str = "squared_maxima"
    soft_th: float = 2.0
    use_baseline_sd: bool = True

    def __post_init__(self) -> None:
        """Validate the option values.

        Raises
        ------
        ValueError
            If an option is outside its allowed values.
        """
        for name in (
            "align_hz",
            "tau_s",
            "sigma_px",
            "baseline_window_s",
            "denoise_window_s",
            "vif",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.null not in _NULLS:
            raise ValueError(f"null must be one of {_NULLS}, not {self.null!r}")
        if self.null_scale not in ("tail", "sd"):
            raise ValueError("null_scale must be 'tail' or 'sd'")
        if self.score not in _SCORES:
            raise ValueError(f"score must be one of {_SCORES}, not {self.score!r}")
        if (
            isinstance(self.null_draws, bool)
            or not isinstance(self.null_draws, (int, np.integer))
            or self.null_draws < 1
        ):  # a float such as 2.0 would fail later in range()
            raise ValueError("null_draws must be a positive integer")
        if not (np.isfinite(self.soft_th) and self.soft_th >= 0):
            raise ValueError("soft_th must be a finite number >= 0")
        if not isinstance(self.use_baseline_sd, bool):
            raise ValueError("use_baseline_sd must be a bool")

    @property
    def tau_frames(self) -> float:
        """Decay time constant in frames."""
        return self.tau_s * self.align_hz


@dataclass
class RasterLocalization:
    """Result of :func:`localize_sources` for one trial.

    Attributes
    ----------
    act_im : ndarray of shape (rows, cols)
        The activity image (MATLAB's skIm), NaN outside the valid pixels;
        calibrated (null mean 0, SD 1 per brightness) with the bootstrap null.
    summary : ndarray of shape (rows, cols)
        The scaled activity image minus its 5x5 NaN-median (what is seeded).
    peaks : ndarray of shape (N, 4)
        [amplitude, row, col, sigma] of the seeds at peak_th
        (0-based), or None when peaks were not requested.
    valid : ndarray of bool
        Pixels imaged in at least 1 - nan_thresh of the frames.
    info : dict
        Vk, Vb, the soft-threshold scale sd_u, and with the
        bootstrap null the noise model and calibration.
    """

    act_im: np.ndarray
    summary: np.ndarray
    peaks: np.ndarray | None
    valid: np.ndarray
    info: dict = field(default_factory=dict)


# pixels missing more than this share of frames do not enter the variance
# model (Vb, Vk), as in MATLAB
_VAR_NAN_FRAC = 0.4


def movmean_nan(x: np.ndarray, window: int) -> np.ndarray:
    """MATLAB smoothdata(x, 1, 'movmean', window, 'omitnan') (axis 0).

    Even windows reach window/2 frames back and window/2 - 1 ahead, as
    MATLAB's; the window shrinks at the ends; NaN where it holds no value.

    Parameters
    ----------
    x : np.ndarray
        Movie or array, frames along axis 0.
    window : int
        Window length in frames.

    Returns
    -------
    np.ndarray
        The moving mean, of the shape and dtype of x.
    """
    back = window // 2 if window % 2 == 0 else (window - 1) // 2
    ahead = window - 1 - back
    ok = ~np.isnan(x)
    zero = np.zeros((1,) + x.shape[1:])
    # float64 prefix sums: float32 ones drift over a long recording
    s = np.concatenate([zero, np.cumsum(np.where(ok, x, 0.0), axis=0, dtype=np.float64)])
    c = np.concatenate([zero, np.cumsum(ok, axis=0, dtype=np.float64)])
    n = x.shape[0]
    hi = np.minimum(np.arange(n) + ahead + 1, n)
    lo = np.maximum(np.arange(n) - back, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (s[hi] - s[lo]) / (c[hi] - c[lo])
    return out.astype(x.dtype, copy=False)


def movmedian_nan(x: np.ndarray, window: int) -> np.ndarray:
    """MATLAB smoothdata(x, 1, 'movmedian', window, 'omitnan') (axis 0).

    The median of the non-NaN values in each window (the mean of the two middle
    ones for an even count), window placement as in :func:`movmean_nan`; NaN
    where the window holds no value.

    Parameters
    ----------
    x : np.ndarray
        Movie or array, frames along axis 0.
    window : int
        Window length in frames.

    Returns
    -------
    np.ndarray
        The moving median, of the shape and dtype of x.
    """
    import bottleneck as bn

    back = window // 2 if window % 2 == 0 else (window - 1) // 2
    ahead = window - 1 - back
    pad_shape = lambda k: (k,) + x.shape[1:]  # noqa: E731
    padded = np.concatenate([
        np.full(pad_shape(back), np.nan, x.dtype),
        x,
        np.full(pad_shape(ahead), np.nan, x.dtype),
    ])
    # a trailing window ending at padded frame t + window - 1 is centred on t
    med = bn.move_median(padded, window, min_count=1, axis=0)
    return med[window - 1 : window - 1 + x.shape[0]].astype(x.dtype)


def matlab_prctile(x: np.ndarray, p: float) -> float:
    """MATLAB prctile(x, p, 'all'): NaN ignored, midpoint interpolation.

    Returns
    -------
    float
        The p-th percentile of the non-NaN values of x, NaN when there
        are none.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, p, method="hazen"))


def _nanvar1(x: np.ndarray) -> np.ndarray:
    """MATLAB var(x, 0, 1, 'omitmissing') (N-1, or N for one value).

    Returns
    -------
    np.ndarray
        Variance along axis 0 of the non-NaN values, NaN where there are none.
    """
    ok = ~np.isnan(x)
    n = ok.sum(0)
    x64 = np.where(ok, x, 0.0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = x64.sum(0) / n
        ss = (np.where(ok, x64 - m, 0.0) ** 2).sum(0)
        v = ss / np.maximum(n - 1, 1)
    v[n == 0] = np.nan
    return v


def gaussian_kernel(sigma: float) -> np.ndarray:
    """MATLAB imgaussfilt's 1-D kernel: radius ceil(2 sigma), sum 1.

    Returns
    -------
    np.ndarray
        The normalised Gaussian kernel, of length 2 * ceil(2 * sigma) + 1.
    """
    r = math.ceil(2 * sigma)
    x = np.arange(-r, r + 1, dtype=np.float64)
    h = np.exp(-(x**2) / (2 * sigma**2))
    return h / h.sum()


def gauss_filter(stack: np.ndarray, sigma: float) -> np.ndarray:
    """MATLAB imgaussfilt(stack, [sigma sigma]) of each frame.

    Separable, replicate padding; frames are axis 0.

    Returns
    -------
    np.ndarray
        The filtered stack, of the shape of stack.
    """
    h = gaussian_kernel(sigma)
    out = ndimage.correlate1d(stack, h, axis=1, mode="nearest")
    return ndimage.correlate1d(out, h, axis=2, mode="nearest")


def nanmedfilt2(a: np.ndarray, size: int = 5) -> np.ndarray:
    """GIAnT's nanmedfilt2: the median of each window's non-NaN values.

    NaN padding at the border; NaN where the window has no value.

    Only the windows that hold a value are sorted: a SLAP2 frame is imaged
    at a few percent of its pixels, and the windows away from them (most of
    the frame) are NaN whatever is done with them. Such a window gives the
    plain np.nan. Taking np.nanmedian along the last axis of all
    windows at once, as this function did before, gives the same bits for
    windows of fewer than 600 elements (sides up to 23); for larger ones
    that call can hand on the bits of a NaN of the window.

    Parameters
    ----------
    a : ndarray of shape (rows, cols)
    size : int
        Side of the window, odd.

    Returns
    -------
    np.ndarray
        The median filter of a, of its shape, NaN where the window has no
        value.

    Raises
    ------
    ValueError
        If size is not a positive odd whole number, or a is not a
        two-dimensional image.
    TypeError
        If size is a boolean (raised inside, and handled as an invalid
        size).
    """
    try:
        if isinstance(size, (bool, np.bool_)):
            raise TypeError("a boolean")
        # any integer (a Python int, a numpy integer of any width, a 0-d
        # integer array) as a Python int: no overflow in size * size
        side = operator.index(size)
    except TypeError:
        side = 0
    if side < 1 or side % 2 == 0:
        raise ValueError(f"size must be a positive odd integer, not {size!r}")
    size = side
    m = (size - 1) // 2
    a = np.asarray(a, np.float64)
    if a.ndim != 2:
        raise ValueError(f"a must be an image (2-D), not {a.ndim}-D")
    padded = np.pad(a, m, constant_values=np.nan)
    # the pixels within the window's reach of a value, by rows then columns
    has = ~np.isnan(padded)
    has = sliding_window_view(has, size, axis=0).any(axis=-1)
    has = sliding_window_view(has, size, axis=1).any(axis=-1)
    out = np.full(a.shape, np.nan)
    if has.any():
        win = sliding_window_view(padded, (size, size))[has]
        with warnings.catch_warnings():
            # a window whose two middle values are +inf and -inf
            warnings.simplefilter("ignore", RuntimeWarning)
            out[has] = np.nanmedian(win.reshape(-1, size * size), axis=-1)
    return out


def temporal_filter(imf: np.ndarray, tau: float) -> np.ndarray:
    """SiLo's anticausal exponential filter, in place (frames are axis 0).

    A NaN frame value carries the filter's memory forward, as in MATLAB.

    Returns
    -------
    np.ndarray
        imf, filtered in place.
    """
    gamma = np.float32(np.exp(-1.0 / tau))
    one_minus = np.float32(1.0 - np.exp(-1.0 / tau))
    mem = np.fmax(np.float32(0), gamma * imf[-1])
    for t in range(imf.shape[0] - 1, -1, -1):
        frame = imf[t]
        nan_t = np.isnan(frame)
        frame[nan_t] = mem[nan_t]
        imf[t] = gamma * mem + one_minus * frame
        mem = imf[t]
    return imf


def _robust_scale(imf: np.ndarray, last: int) -> float:
    """1.4826 x MAD of the scored frames' filtered values (subsampled).

    Returns
    -------
    float
        The robust scale, 1.0 when there are no values or the MAD is 0.
    """
    x = imf[1:last].reshape(-1)
    if x.size > 60_000_000:  # sample before copying (most voxels are NaN)
        x = x[:: int(np.ceil(x.size / 60_000_000))]
    x = x[~np.isnan(x)].astype(np.float64)
    if x.size > 20_000_000:
        x = x[:: int(np.ceil(x.size / 20_000_000))]
    if x.size == 0:
        return 1.0
    s = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    return s if s > 0 else 1.0


def activity_score(
    imf: np.ndarray,
    nans: np.ndarray,
    params: RasterLocalizationParams,
    sd_u: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """Activity image of a Z-scored, high-passed movie (filters and score).

    imf (frames, rows, cols; NaN at nans) is overwritten. Passing
    sd_u reuses a trial's scale, so that its null movies go through the
    same function.

    Returns
    -------
    activity_image : np.ndarray
        The activity image (MATLAB's skIm before masking).
    sd_u : float or None
        The scale of the soft-threshold score (None for squared maxima).
    """
    tau = params.tau_frames
    temporal_filter(imf, tau)
    imf[nans] = np.nan
    imf[nans] = 0
    g = gauss_filter(imf, params.sigma_px)
    if params.surround:
        imf = g - gauss_filter(g, 5 * params.sigma_px)
    else:
        imf = g
    del g
    imf[nans] = np.nan

    n = imf.shape[0]
    last = n - math.ceil(1.5 * tau)  # frames 1 .. last-1 are scored (0-based)
    soft = params.score == "soft_threshold"
    if soft and sd_u is None:
        sd_u = _robust_scale(imf, last)
    elif not soft:
        sd_u = None
    sk = _score_maxima(imf, last, params, sd_u)
    n_obs = (~nans[1:last]).sum(0)
    return sk / (300.0 + n_obs), sd_u


def _score_maxima(
    imf: np.ndarray,
    last: int,
    params: RasterLocalizationParams,
    sd_u: float | None,
) -> np.ndarray:
    """Sum the squared values at the local maxima of a filtered movie.

    The sum runs over frames 1 .. last-1 of the squared values at the local
    maxima in space (3x3) and time of a filtered movie (NaN where not
    observed); with the soft-threshold score, of max(0, u - soft_th)^2.

    Returns
    -------
    np.ndarray
        The summed score image, of shape (rows, cols).
    """
    soft = params.score == "soft_threshold"
    sk = np.zeros(imf.shape[1:], dtype=np.float64)
    block = 128
    with np.errstate(invalid="ignore"):
        for a in range(1, last, block):
            b = min(last, a + block)  # frames a .. b-1, with neighbours
            cur = imf[a:b]
            is_max = (
                (cur == _max3x3(cur)) & (cur > imf[a - 1 : b - 1]) & (cur >= imf[a + 1 : b + 1])
            )
            v = np.where(is_max, cur, 0).astype(np.float64)
            if soft:
                v = np.where(is_max, np.maximum(0.0, v / sd_u - params.soft_th), 0.0)
            sk += (v**2).sum(0)
    return sk


def filter_reach(params: RasterLocalizationParams) -> int:
    """Return the pixels over which the spatial filters carry a value.

    That is, the pixels over which the spatial filters and the 3x3 maximum
    carry a value: the Gaussian's radius, the surround's, and one.

    Returns
    -------
    int
        The reach in pixels.
    """
    reach = math.ceil(2 * params.sigma_px)
    if params.surround:
        reach += math.ceil(2 * 5 * params.sigma_px)
    return reach + 1


def _block_tiles(valid: np.ndarray, block: int) -> list[tuple]:
    """Return the rectangles of the occupied blocks of a block px grid.

    The blocks are joined along rows, rows of equal column extent joined, each
    shrunk to its valid pixels.

    Returns
    -------
    list[tuple]
        Rectangles (r0, r1, c0, c1) covering the valid pixels.
    """
    rows, cols = valid.shape
    rr, cc = np.nonzero(valid)
    occ = np.zeros((-(-rows // block), -(-cols // block)), bool)
    occ[rr // block, cc // block] = True
    open_, tiles = {}, []  # column extent -> first block row of a rectangle
    for br in range(occ.shape[0] + 1):
        runs = set()
        if br < occ.shape[0]:
            edge = np.diff(np.r_[0, occ[br].astype(np.int8), 0])
            runs = set(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))
        for run in [k for k in open_ if k not in runs]:
            tiles.append((open_.pop(run), br, run[0], run[1]))
        for run in runs:
            open_.setdefault(run, br)
    out = []
    for b0, b1, c0, c1 in tiles:
        r0, c0 = b0 * block, c0 * block
        sub = valid[r0 : b1 * block, c0 : c1 * block]
        r = np.flatnonzero(sub.any(1))
        c = np.flatnonzero(sub.any(0))
        out.append((r0 + r[0], r0 + r[-1] + 1, c0 + c[0], c0 + c[-1] + 1))
    return out


def score_tiles(
    valid: np.ndarray, margin: int, tile_cost: int = 2000
) -> list[tuple[int, int, int, int]]:
    """Return rectangles that together hold every valid pixel once.

    The rectangles (r0, r1, c0, c1) are chosen so that the rectangles grown
    by margin cover little area.

    The scan images a few percent of the frame (the ROIs); the filters of
    :func:`activity_score_tiled` run on each rectangle grown by margin
    instead of on the whole frame. Of the single bounding box and the
    tilings of a few block sizes (:func:`_block_tiles`), the one of the
    least grown area (plus tile_cost pixels per rectangle, for its
    overhead) is returned. The result of the score does not depend on the
    tiling.

    Returns
    -------
    list[tuple[int, int, int, int]]
        The rectangles (r0, r1, c0, c1); empty when there is no valid
        pixel.
    """
    rows, cols = valid.shape
    if not valid.any():
        return []

    def cost(tiles: list[tuple[int, int, int, int]]) -> int:
        """Return the summed area of the tiles with their margins.

        Each tile's area with its margin is cut to the frame (pixels in two
        tiles count twice), plus the fixed cost of each tile.

        Returns
        -------
        int
            The summed area plus the fixed cost of each tile.
        """
        area = 0
        for r0, r1, c0, c1 in tiles:
            h = min(rows, r1 + margin) - max(0, r0 - margin)
            w = min(cols, c1 + margin) - max(0, c0 - margin)
            area += h * w + tile_cost
        return area

    r = np.flatnonzero(valid.any(1))
    c = np.flatnonzero(valid.any(0))
    options = [[(r[0], r[-1] + 1, c[0], c[-1] + 1)]]
    options += [_block_tiles(valid, block) for block in (16, 32, 64, 128)]
    best = min(options, key=cost)
    return [tuple(int(v) for v in t) for t in best]


def activity_score_tiled(
    y: np.ndarray,
    nan_v: np.ndarray,
    valid: np.ndarray,
    params: RasterLocalizationParams,
) -> np.ndarray:
    """:func:`activity_score` from the valid pixels alone, the same values.

    y (frames, valid pixels; in the row-major order of valid) is the
    Z-scored, high-passed movie at the valid pixels, NaN at nan_v; it may
    be overwritten. The filter in time runs per pixel, so on the valid pixels
    only. The filters in space see zeros outside the observed samples and
    reach filter_reach pixels, so they run on rectangles around the
    valid pixels (:func:`score_tiles`) grown by that reach: every value that
    enters the score is the sum of the same terms in the same order as on
    the whole frame. For the squared-maxima score (the soft threshold takes
    its scale from the whole filtered movie).

    Returns
    -------
    ndarray of shape (rows, cols)
        The activity image, 0 outside the valid pixels as
        :func:`activity_score`'s.

    Raises
    ------
    ValueError
        If the score is not the squared-maxima score.
    """
    if params.score != "squared_maxima":
        raise ValueError("activity_score_tiled is for the squared-maxima score")
    tau = params.tau_frames
    n_t = y.shape[0]
    rows, cols = valid.shape
    y = np.ascontiguousarray(y)  # frame by frame in memory, for the filter
    temporal_filter(y, tau)
    y[nan_v] = 0
    last = n_t - math.ceil(1.5 * tau)
    margin = filter_reach(params)
    index = np.full(valid.shape, -1, np.int64)  # of a pixel among the valid
    index[valid] = np.arange(int(valid.sum()))
    sk = np.zeros(valid.shape, dtype=np.float64)
    for r0, r1, c0, c1 in score_tiles(valid, margin):
        a0, a1 = max(0, r0 - margin), min(rows, r1 + margin)
        b0, b1 = max(0, c0 - margin), min(cols, c1 + margin)
        sub = index[a0:a1, b0:b1]
        pr, pc = np.nonzero(sub >= 0)
        col = sub[pr, pc]
        crop = np.zeros((n_t, a1 - a0, b1 - b0), np.float32)
        crop[:, pr, pc] = y[:, col]
        nans = np.ones(crop.shape, bool)
        nans[:, pr, pc] = nan_v[:, col]
        g = gauss_filter(crop, params.sigma_px)
        del crop
        if params.surround:
            imf = g - gauss_filter(g, 5 * params.sigma_px)
        else:
            imf = g
        del g
        imf[nans] = np.nan
        del nans
        # the rectangle and one pixel around it: the 3x3 neighbourhoods of
        # its pixels (the frame's own border keeps its zero padding)
        s0, s1 = max(a0, r0 - 1), min(a1, r1 + 1)
        t0, t1 = max(b0, c0 - 1), min(b1, c1 + 1)
        part = _score_maxima(imf[:, s0 - a0 : s1 - a0, t0 - b0 : t1 - b0], last, params, None)
        own = valid[r0:r1, c0:c1]
        sk[r0:r1, c0:c1][own] = part[r0 - s0 : r1 - s0, c0 - t0 : c1 - t0][own]
        del imf
    n_obs = np.zeros(valid.shape, np.int64)
    n_obs[valid] = (~nan_v[1:last]).sum(0)
    return sk / (300.0 + n_obs)


def _max3x3(stack: np.ndarray) -> np.ndarray:
    """``ordfilt2(frame, 9, ones(3))`` of each frame (axis 0).

    The 3x3 maximum with zero padding, NaN where the neighbourhood holds a NaN.

    Returns
    -------
    np.ndarray
        The 3x3 maximum of each frame, of the shape of stack.
    """
    nan = np.isnan(stack)
    out = ndimage.maximum_filter(
        np.where(nan, -np.inf, stack), size=(1, 3, 3), mode="constant", cval=0
    )
    nan_win = ndimage.maximum_filter(nan, size=(1, 3, 3), mode="constant", cval=False)
    out[nan_win] = np.nan
    return out


def check_inputs(
    shape: tuple[int, ...],
    params: RasterLocalizationParams,
    baseline: np.ndarray | PixelReader | None = None,
    var_factor: np.ndarray | PixelReader | None = None,
    baseline_sd: np.ndarray | PixelReader | None = None,
) -> None:
    """Reject inputs :func:`localize_sources` cannot use (before any retry).

    Raises
    ------
    ValueError
        If variance_floor=False has no external baseline, if
        baseline_sd is given without baseline, or if the baseline,
        its SD, or the variance factor does not have the movie's shape.
    """
    if var_factor is not None and np.shape(var_factor) != tuple(shape):
        raise ValueError(f"var_factor is {np.shape(var_factor)}, the movie {shape}")
    if not params.variance_floor and baseline is None:
        # the moving median is biased low at low counts (often 0), so without
        # the floor dim pixels' Z-scores blow up (4x lower AP on simulations)
        raise ValueError("variance_floor=False needs an external baseline")
    if baseline is not None and np.shape(baseline) != tuple(shape):
        raise ValueError(f"external baseline is {np.shape(baseline)}, the movie {shape}")
    if baseline_sd is not None:
        if baseline is None:
            raise ValueError("baseline_sd needs an external baseline")
        if np.shape(baseline_sd) != tuple(shape):
            raise ValueError(f"baseline_sd is {np.shape(baseline_sd)}, the movie {shape}")


def _network_std(
    bsd: np.ndarray,
    vf_raw: np.ndarray,
    y_raw: np.ndarray,
    first: np.ndarray,
    nan_v: np.ndarray,
    fallback_var: np.ndarray,
    params: RasterLocalizationParams,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Frame-scaled network noise SD, variance, and single-frame floor.

    Scales bsd by sqrt(vf_raw_t / mean_t(vf_raw)) using the
    unsmoothed per-frame variance factor so brief motion/sampling spikes
    modulate the single-frame noise prediction, and optionally adds the
    single-frame 10th-percentile variance floor vif * prctile(var_1, 10)
    in quadrature.

    Returns
    -------
    std : np.ndarray
        The frame-scaled network noise SD.
    net_var : np.ndarray
        The frame-scaled network noise variance.
    vb_sd : float
        The single-frame variance floor (0 without the floor).
    """
    ok_vf = np.isfinite(vf_raw)
    cnt_vf = ok_vf.sum(axis=0)
    vf_sum = np.where(ok_vf, vf_raw, np.float32(0)).sum(axis=0, dtype=np.float64)
    del ok_vf
    with np.errstate(invalid="ignore", divide="ignore"):
        vf_mean = np.where(cnt_vf > 0, vf_sum / cnt_vf, np.nan)
        del cnt_vf, vf_sum
        ratio = np.where(
            vf_mean > 0,
            vf_raw / vf_mean.astype(np.float32),
            np.float32(1.0),
        )
        del vf_mean
        net_var = (bsd**2) * np.fmax(np.float32(0), ratio)
        del ratio
        bad = (~nan_v) & (~np.isfinite(net_var) | ~(net_var > 0))
        if bad.any():
            good = (~nan_v) & ~bad & (fallback_var > 0)
            scale = float(np.nanmedian(net_var[good] / fallback_var[good])) if good.any() else 1.0
            net_var = np.where(bad, np.float32(scale) * fallback_var, net_var)
    net_var = np.fmax(np.float32(0), net_var)
    net_var[nan_v] = np.nan
    vb_sd = 0.0
    if params.variance_floor:
        var1 = _nanvar1(y_raw[first])
        var1[nan_v.mean(0) > _VAR_NAN_FRAC] = np.nan
        cand = float(params.vif * matlab_prctile(var1, 10))
        if np.isfinite(cand) and cand > 0:
            vb_sd = cand
    with np.errstate(invalid="ignore"):
        std = np.sqrt(net_var + np.float32(vb_sd))
    std[nan_v] = np.nan
    return std, net_var, vb_sd


def _at_pixels(a: np.ndarray | PixelReader, n_frames: int, vidx: np.ndarray) -> np.ndarray:
    """Return a (frames, rows, cols) at the pixels vidx (row-major).

    The result is a new float32 array (frames, pixels). a is an array, or
    an object that reads the pixels from a file (at_pixels:
    :class:`~giant_python.extraction.raster.trial.PixelReader`), so that the
    whole frames are never in memory.

    Returns
    -------
    np.ndarray
        The values at vidx, of shape (frames, pixels).
    """
    if hasattr(a, "at_pixels"):
        return a.at_pixels(vidx)
    a = np.asarray(a)
    return np.array(a.reshape(n_frames, -1)[:, vidx], dtype=np.float32)


def summary_image(act_im: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return the image SiLo seeds in: scaled, minus its 5x5 NaN-median.

    Returns
    -------
    np.ndarray
        The summary image, NaN outside valid.
    """
    s = np.array(act_im, dtype=np.float64)
    top = np.nanmax(s) if np.isfinite(s).any() else np.nan
    if top > 0:
        s = s / 10.0 ** (math.floor(math.log10(top)) - 1)
    s[~valid] = np.nan
    s = s - nanmedfilt2(s, 5)
    s[~valid] = np.nan
    return s


def _left_out(shape2d: tuple[int, ...], find_peaks: bool, reason: object) -> RasterLocalization:
    """Return the localization of a trial left out of seeding.

    It has no valid pixels and a NaN activity image (as a trial without valid
    pixels; SILo's valid trials then leave it out). Used when the bootstrap
    null cannot be measured, e.g. for a trial of a single frame.

    Returns
    -------
    RasterLocalization
        The localization with a NaN activity image and no valid pixels.
    """
    warnings.warn(f"Trial left out of localization: {reason}")
    empty = np.full(shape2d, np.nan)
    peaks = np.zeros((0, 4)) if find_peaks else None
    return RasterLocalization(empty, empty.copy(), peaks, np.zeros(shape2d, bool))


def localize_sources(
    movie: np.ndarray,
    var_factor: np.ndarray | None = None,
    params: RasterLocalizationParams | None = None,
    baseline: np.ndarray | None = None,
    baseline_sd: np.ndarray | None = None,
    *,
    find_peaks: bool = True,
) -> RasterLocalization:
    """Localize sources in one trial (port of localizeSources_vIM).

    Parameters
    ----------
    movie : ndarray of shape (frames, rows, cols)
        The trial's activity channel, NaN where not imaged or discarded; or
        an object that holds it at its imaged pixels (shape,
        valid_pixels, at_pixels:
        :class:`~giant_python.extraction.raster.trial.SparseMovie`).
    var_factor : ndarray of the same shape, optional
        SLAP2's variance factor (varFacDS); ones for raster imaging. It,
        baseline and baseline_sd may be objects with shape and
        at_pixels (read from a file at the valid pixels only).
    params : RasterLocalizationParams, optional
        Parameters and options (defaults: GIAnT-MATLAB's SLAP2 SiLo).
    baseline : ndarray of the same shape, optional
        External baseline in the movie's units (e.g. the F0 network's); it
        replaces the moving median in the high-pass and the variance model.
    baseline_sd : ndarray of the same shape, optional
        External single-frame noise SD in the movie's units (the F0 network's
        /sd); when params.use_baseline_sd is True, scales by
        sqrt(var_factor_t / mean_t(var_factor)) to form the Z-score SD.
    find_peaks : bool
        Seed sources at params.peak_th (MATLAB's P).

    Returns
    -------
    RasterLocalization
        The localization of the trial.

    Raises
    ------
    ValueError
        If the inputs cannot be used (see :func:`check_inputs`), or no
        positive noise variance remains without the variance floor.
    """
    p = params or RasterLocalizationParams()
    sparse = hasattr(movie, "valid_pixels")  # the movie at its imaged pixels
    if not sparse:
        movie = np.asarray(movie)
    shape = tuple(movie.shape)
    check_inputs(shape, p, baseline, var_factor, baseline_sd)
    n_t = shape[0]
    baseline_window = math.ceil(p.baseline_window_s * p.align_hz)
    denoise_window = math.ceil(p.denoise_window_s * p.align_hz)
    if sparse:
        valid = movie.valid_pixels(p.nan_thresh)
    else:
        valid = np.isnan(movie).mean(0) < p.nan_thresh
    if not valid.any():
        warnings.warn("Recording had no valid pixels; likely too much motion")
        empty = np.full(shape[1:], np.nan)
        peaks = np.zeros((0, 4)) if find_peaks else None
        return RasterLocalization(empty, empty.copy(), peaks, valid)

    # every step up to the filters in space is per pixel: it runs on
    # frames x valid pixels (the other pixels are NaN throughout)
    vidx = np.flatnonzero(valid.ravel())
    if sparse:
        y = movie.at_pixels(vidx)
    else:
        y = np.array(movie.reshape(n_t, -1)[:, vidx], dtype=np.float32)
    # the score on rectangles around the valid pixels has the same values
    # as the one on whole frames; the soft threshold takes its scale from
    # the whole filtered movie
    tiled = p.score == "squared_maxima"
    vf = np.ones(y.shape, np.float32) if var_factor is None else _at_pixels(var_factor, n_t, vidx)
    nan_v = np.isnan(y)
    vf[nan_v] = np.nan

    # the movie smoothed at a timescale where fluctuations look Gaussian, for
    # the variance model
    w = math.ceil(denoise_window / 2)
    ims = movmean_nan(y / vf, w)
    # bootstrap null and single-frame network SD use unsmoothed per-frame vf;
    # the fitted Vk model uses the smoothed one, as MATLAB
    use_sd = baseline_sd is not None and p.use_baseline_sd
    vf_raw = vf if (p.null == "bootstrap" or use_sd) else None
    vf = (1.0 / movmean_nan(1.0 / vf, w)).astype(np.float32)
    ims *= vf

    if baseline is not None:
        imb = _at_pixels(baseline, n_t, vidx)
        imb[nan_v] = np.nan
    else:
        imb = movmedian_nan(ims, baseline_window)

    # Vb (floor) and Vk (slope) of the variance-brightness model; MATLAB's
    # percentiles over all pixels see NaN outside the valid ones
    seen = np.flatnonzero((~nan_v).any(axis=1))  # frames with a sample
    first = seen[:500]
    var_im = _nanvar1(ims[first])
    var_im[nan_v.mean(0) > _VAR_NAN_FRAC] = np.nan  # MATLAB: nanFrac > 0.4
    vb = p.vif * matlab_prctile(var_im, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var_pred = np.nanmean(imb[first].astype(np.float64), 0) * np.nanmean(
            vf[first].astype(np.float64), 0
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        top = matlab_prctile(var_pred, 90)
        sel_bright = var_pred > top
        if not sel_bright.any():  # uniform brightness: MATLAB's Vk is NaN
            sel_bright = var_pred >= top
        vk = matlab_prctile((var_im[sel_bright] - vb / p.vif) / var_pred[sel_bright], 10)
        if not p.variance_floor and not vk > 0:
            # without the floor nothing else keeps the variance positive
            vk = float(np.nanmedian(var_im / var_pred))
    del ims
    vb_used = vb if p.variance_floor else 0.0
    info: dict = {"Vk": vk, "Vb": vb_used, "sd_source": "model"}
    net_var = None
    if use_sd:
        bsd_v = _at_pixels(baseline_sd, n_t, vidx)
        bsd_v[nan_v] = np.nan
        with np.errstate(invalid="ignore"):
            fb_var = np.fmax(np.float32(0), np.float32(vk) * imb * vf)
        std, net_var, vb_sd = _network_std(bsd_v, vf_raw, y, first, nan_v, fb_var, p)
        info["sd_source"] = "network"
        info["Vb_sd"] = vb_sd
        del bsd_v, fb_var
        if p.null != "bootstrap":
            del net_var, vf_raw

    # high-pass in time (before the spatial filter, to avoid edge artifacts)
    y -= imb
    if p.null == "bootstrap":
        from .null import NullUnavailable, noise_model

        noise_frames = seen[:1000]
        try:
            noise = noise_model(y, imb, vf_raw, vidx, shape[1:], noise_frames)
        except NullUnavailable as exc:
            return _left_out(shape[1:], find_peaks, exc)

    if not use_sd:
        with np.errstate(invalid="ignore"):
            std = np.sqrt(np.fmax(np.float32(0), np.float32(vk) * imb * vf) + np.float32(vb_used))
    if not p.variance_floor:
        guard = 0.01 * np.nanmedian(std[~nan_v])
        if not guard > 0:
            raise ValueError("no positive noise variance without the floor")
        std = np.maximum(std, np.float32(guard))
    y /= std
    if p.null != "bootstrap":
        del imb, vf, std
    if tiled:
        sk, sd_u = activity_score_tiled(y, nan_v, valid, p), None
        del y
        nans = None
    else:
        imf = np.full(shape, np.nan, np.float32)
        imf.reshape(n_t, -1)[:, vidx] = y
        del y
        nans = np.ones(shape, bool)
        nans.reshape(n_t, -1)[:, vidx] = nan_v
        sk, sd_u = activity_score(imf, nans, p)
        del imf
    info["sd_u"] = sd_u
    if p.null == "bootstrap":
        from .null import NullUnavailable, null_calibration

        nv_arg = net_var if use_sd else None
        try:
            sk, info["null"] = null_calibration(
                sk,
                imb,
                vf_raw,
                std,
                nans,
                valid,
                vidx,
                noise,
                p,
                sd_u,
                noise_var=nv_arg,
                nan_v=nan_v if tiled else None,
            )
        except NullUnavailable as exc:
            return _left_out(shape[1:], find_peaks, exc)
        del imb, vf, vf_raw, net_var, nv_arg, std

    summary = summary_image(sk, valid)
    sk[~valid] = np.nan
    peaks = get_act_im_peaks(summary, p.peak_th, None, p.min_peak_distance) if find_peaks else None
    return RasterLocalization(sk, summary, peaks, valid, info)
