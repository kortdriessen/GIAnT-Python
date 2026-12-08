"""Parameters, filters and inputs of SiLo's subproblem solver.

Port of GIAnT-MATLAB's setParamsExtractTrial.m (the footprint filter,
the three surround filters, the temporal kernels and the windows) and of
the inputs that extractTrial.m hands to its subproblem solver.

A subproblem is one connected group of sources in one trial of one imaging
path. Its pixels are listed in MATLAB's column-major order of the 2-D
selected-pixel map (find(selPix)), so pixel k here is row k of
MATLAB's arrays. MATLAB v7.3 files read with h5py have their dimensions
reversed.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
from scipy import sparse

from .localization import gauss_filter


def gaussian_kernel_1d(sigma: float, size: int) -> np.ndarray:
    """MATLAB imgaussfilt's 1-D kernel of an odd size, sum 1.

    Values below eps times the largest are set to 0 before the
    normalization, as images.internal.createGaussianKernel does.

    Returns
    -------
    np.ndarray
        The kernel, shape (size,), summing to 1.
    """
    r = (size - 1) / 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    h = np.exp(-(x * x) / (sigma * sigma) / 2)
    h[h < np.finfo(np.float64).eps * h.max()] = 0
    return h / h.sum()


def _impulse_response(sigma: float, size: int) -> np.ndarray:
    """``imgaussfilt`` of a centred impulse with FilterSize = its size.

    Returns
    -------
    np.ndarray
        The 2-D impulse response, shape (size, size).
    """
    g = gaussian_kernel_1d(sigma, size)
    return g[:, None] * g[None, :]


def temporal_kernel(tau: float) -> np.ndarray:
    """Return the causal exponential kernel of setParamsExtractTrial, sum 1.

    ceil(6 tau) zeros, then exp(-(0:ceil(6 tau)) / tau): convolving
    events with it ('same') gives the activity, and an event at frame t
    peaks at frame t.

    Returns
    -------
    np.ndarray
        The kernel, summing to 1.
    """
    n = math.ceil(6 * tau)
    k = np.concatenate([np.zeros(n), np.exp(-np.arange(n + 1) / tau)])
    return k / k.sum()


# the solver's ways of finding the baseline (SolverParams.baseline_mode)
BASELINE_MODES = ("fit", "fixed", "gain", "gain_shared", "fit_from")

_POSITIVE = (
    "analyze_hz",
    "tau_s",
    "tau2_s",
    "sigma_px",
    "sel_radius",
    "baseline_window_s",
    "denoise_window_s",
    "min_baseline",
    "baseline_knot_factor",
    "law_correlation",
)
_POSITIVE_IF_GIVEN = ("tau_full", "photon_scale")
_NOT_NEGATIVE = ("lam", "lam_z", "phi", "baseline_penalty", "gain_prior_sd")
_PARAM_CHOICES = {
    "debias_variance": ("fixed", "model"),
    "footprint_variance": ("fixed", "model"),
    "activity_variance": ("fixed", "model"),
    "lam_shape": ("gamma", "normal"),
    "snr_mode": ("diagonal", "projected"),
    "variance_model": ("legacy", "law"),
    "lam_center": ("median", "quiet"),
    "lam_skew": ("empirical", "campbell"),
    "lam_corr_mode": ("constant", "footprint"),
    "gain_fit_mode": ("qp", "wls"),
    "ls_mode": ("ols", "wls"),
    "debias_support": ("floor", "positive"),
}
_BOOL_PARAMS = ("lam_per_frame", "skip_activity_floor", "consistent_init")
_CROSS_OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))

LAM_Z_MAX = 37.0
"""Largest ``SolverParams.lam_z``: the tail probability of more normal SDs
(5.7e-300 at 37) is not representable, and a threshold that cannot be
computed would fall back to ``lam``."""

LAM_LEVELS = ("measured", "law")
"""Where the calibrated penalty takes the SD of the fit statistic from
(``SolverParams.lam_level``)."""

LAW_CORRELATION = 2.15
"""Default ``SolverParams.law_correlation``: the measured variance of the
fit statistic over the variance that the network's noise law predicts for
independent samples, where the only activity is injected (GFP and sensor
recordings of two rigs); the correlation between neighbouring pixels and
frames that the independent-sample prediction leaves out."""


def _check_choices_and_flags(params) -> None:
    """Validate choice strings and boolean flags of :class:`SolverParams`."""
    for name, choices in _PARAM_CHOICES.items():
        val = getattr(params, name)
        if val not in choices:
            a, b = choices
            raise ValueError(f"{name} must be {a!r} or {b!r}, not {val!r}")
    for name in _BOOL_PARAMS:
        val = getattr(params, name)
        if not isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{name} must be a bool, not {val!r}")


def _check_lam_level(params) -> None:
    """Reject an unknown level of the calibrated penalty, and the noise
    law without the fixed variance term it is computed from."""
    if params.lam_level not in LAM_LEVELS:
        raise ValueError(
            f"lam_level must be one of {LAM_LEVELS}, not "
            f"{params.lam_level!r}"
        )
    if (
        params.lam_z > 0
        and params.lam_level == "law"
        and params.activity_variance != "fixed"
    ):
        raise ValueError(
            "lam_level='law' predicts the fit statistic's noise from the "
            "activity fit's fixed variance term: it needs "
            "activity_variance='fixed' (or lam_level='measured', or lam_z=0)"
        )


def usable_noise_slope(value) -> float | None:
    """A slope of the network's noise law as the solver uses it.

    Parameters
    ----------
    value : float or None
        ``Subproblem.noise_slope`` or a stored slope.

    Returns
    -------
    float or None
        The slope when it is a finite positive number; None otherwise
        (the subproblem's penalty then uses the measured SD).
    """
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        a = float(value)
    except (TypeError, ValueError):
        return None
    return a if math.isfinite(a) and a > 0 else None


def usable_noise_intercept(value) -> float | None:
    """An intercept of the network's noise law as the solver uses it.

    Parameters
    ----------
    value : float or None
        ``Subproblem.noise_intercept`` or a stored intercept.

    Returns
    -------
    float or None
        The intercept when it is a finite non-negative number; None
        otherwise.
    """
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(c) and c >= 0.0):
        return None
    return 0.0 if c == 0.0 else c


def _temporal_correlation_raw(
    dt: float, tau_f: float, p: int | None
) -> float:
    """Raw temporal kernel overlap factor ``c_temp / k_scale``."""
    dtk = max(1, int(math.ceil(dt)))
    reach = max(3 * dtk, int(p or 0)) - 1
    u = np.arange(-reach, reach + 1, dtype=np.float64)
    w = np.exp(-np.abs(u) / float(dtk))
    w2_sum = float((w * w).sum())
    k_scale = float(w.sum() / w2_sum)
    nk = max(1, int(math.ceil(6.0 * tau_f)))
    k = np.exp(-np.arange(nk + 1, dtype=np.float64) / float(tau_f))
    k /= k.sum()
    k2_sum = float((k * k).sum())
    c_temp = 0.0
    n_k = len(k)
    for d in range(n_k):
        shift = int(round(d * dt))
        if shift <= 2 * reach:
            rho = (
                1.0
                if shift == 0
                else float((w[:-shift] * w[shift:]).sum() / w2_sum)
            )
            kk = float((k[: n_k - d] * k[d:]).sum())
            c_temp += (1.0 if d == 0 else 2.0) * kk * rho / k2_sum
    return c_temp / k_scale


_DT_REF = 1.0 / (93.57e-6 * 200.0)
_TEMPORAL_CORR_REF = _temporal_correlation_raw(_DT_REF, 4.8, 122)


def temporal_correlation_ratio(
    dt_lines: float | None,
    tau_frames: float,
    lines_per_cycle: int | None = None,
) -> float:
    """Normalized temporal kernel overlap ratio relative to SLAP2 200 Hz.

    Returns ``1.0`` when ``dt_lines`` is ``None`` or not a positive finite
    number.
    """
    if dt_lines is None or isinstance(dt_lines, (bool, np.bool_)):
        return 1.0
    try:
        dt = float(dt_lines)
        tau_f = float(tau_frames)
    except (TypeError, ValueError):
        return 1.0
    if not (
        dt > 0 and math.isfinite(dt) and tau_f > 0 and math.isfinite(tau_f)
    ):
        return 1.0
    raw = _temporal_correlation_raw(dt, tau_f, lines_per_cycle)
    return raw / _TEMPORAL_CORR_REF


def _neighbour_pairs(
    rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Undirected 4-connected and diagonal neighbour index pairs."""
    n = rows.size
    if n < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    r = rows - rows.min()
    c = cols - cols.min()
    stride = int(c.max()) + 3
    keys = (r + 1) * stride + (c + 1)
    order = np.argsort(keys)
    skeys = keys[order]
    src = np.arange(n, dtype=np.int64)

    def pairs_for(offsets):
        """Find all ``(p, q)`` pairs displaced by ``offsets``."""
        ps, qs = [], []
        for dr, dc in offsets:
            target = keys + (dr * stride + dc)
            idx = np.searchsorted(skeys, target)
            ok = idx < n
            ok[ok] &= skeys[idx[ok]] == target[ok]
            ps.append(src[ok])
            qs.append(order[idx[ok]])
        return np.concatenate(ps), np.concatenate(qs)

    p_adj, q_adj = pairs_for(((1, 0), (0, 1)))
    p_diag, q_diag = pairs_for(((1, 1), (1, -1)))
    return p_adj, q_adj, p_diag, q_diag


def _footprint_quad_ratio(
    h: np.ndarray, rows: np.ndarray, cols: np.ndarray, rho_adj: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(h_i^T C h_i, sum(h_i^2))`` per source without O(P^2) work."""
    h2 = (h * h).sum(axis=0)
    quad = h2.copy()
    p_adj, q_adj, p_diag, q_diag = _neighbour_pairs(rows, cols)
    if p_adj.size:
        quad += 2.0 * float(rho_adj) * (h[p_adj] * h[q_adj]).sum(axis=0)
    if p_diag.size:
        quad += 2.0 * 0.04 * (h[p_diag] * h[q_diag]).sum(axis=0)
    return quad, h2


def spatial_correlation_ratio(
    h: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    sigma_px: float = 1.33,
    rho_adj: float = 0.14,
) -> np.ndarray:
    """Per-source spatial correlation inflation normalized by a 5x5 Gaussian.

    Computes ``(h_i^T C h_i) / sum(h_i^2)`` divided by the same ratio on a
    canonical 5x5 Gaussian of ``sigma_px``, clamped to ``[1.0, 2.0]`` and
    returning ``1.0`` for all-zero footprint columns.
    """
    h = np.asarray(h, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64).ravel()
    cols = np.asarray(cols, dtype=np.int64).ravel()
    if h.ndim != 2 or h.shape[0] != rows.size or rows.size != cols.size:
        raise ValueError(
            f"{h.shape} footprints and {rows.size} rows, {cols.size} columns"
        )
    out = np.ones(h.shape[1], dtype=np.float64)
    if h.shape[0] == 0 or h.shape[1] == 0:
        return out
    quad, h2 = _footprint_quad_ratio(h, rows, cols, rho_adj)
    live = h2 > 0
    if not live.any():
        return out
    g5 = _impulse_response(float(sigma_px), 5).ravel()[:, None]
    rr5, cc5 = np.mgrid[0:5, 0:5]
    ref_q, ref_h2 = _footprint_quad_ratio(
        g5, rr5.ravel(), cc5.ravel(), rho_adj
    )
    ref = float(ref_q[0] / ref_h2[0])
    if ref > 0 and math.isfinite(ref):
        out[live] = np.clip((quad[live] / h2[live]) / ref, 1.0, 2.0)
    return out


def _check_numbers(params: SolverParams) -> None:
    """Reject numbers that are not finite or have the wrong sign.

    Raises
    ------
    ValueError
        If a parameter is not positive and finite, or is negative.
    """
    given = [n for n in _POSITIVE_IF_GIVEN if getattr(params, n) is not None]
    for name in list(_POSITIVE) + given:
        v = getattr(params, name)
        if isinstance(v, (bool, np.bool_)) or not (
            v > 0 and math.isfinite(v)
        ):
            raise ValueError(f"{name} must be positive and finite")
    for name in _NOT_NEGATIVE:
        v = getattr(params, name)
        if isinstance(v, (bool, np.bool_)) or not (
            v >= 0 and math.isfinite(v)
        ):
            raise ValueError(f"{name} must not be negative")
    if params.lam_z > LAM_Z_MAX:
        raise ValueError(
            f"lam_z must be at most {LAM_Z_MAX:g} (the tail probability "
            f"of more normal SDs is not representable), not {params.lam_z!r}"
        )


def f0_image_frames(discard: npt.ArrayLike, trim_s: float, analyze_hz: float) -> np.ndarray:
    """Return the frames a trial's F0 image averages.

    These are those kept (not discarded
    for motion), less trim_s seconds at each end, where the baseline
    fit is biased (round(trim_s * analyze_hz) frames, halves rounded
    up as MATLAB does); all kept frames when the trim would leave none
    (GIAnT-MATLAB's F0imTrim_s, processAllTrials_Async.m).

    Parameters
    ----------
    discard : array_like of bool, shape (frames,)
    trim_s : float
    analyze_hz : float
        Frame rate of the trial's frames.

    Returns
    -------
    ndarray of bool, shape (frames,)
    """
    keep = ~np.asarray(discard, dtype=bool).ravel()
    # MATLAB's round (half away from zero), as the spine readout's trim
    n_trim = math.floor(float(trim_s) * float(analyze_hz) + 0.5)
    trimmed = keep.copy()
    if n_trim > 0:
        trimmed[:n_trim] = False
        trimmed[max(trimmed.size - n_trim, 0) :] = False
    return trimmed if trimmed.any() else keep


@dataclass(frozen=True)
class SolverParams:
    """Parameters of the subproblem solver.

    The defaults are SILo's for SLAP2, and footprint_variance, which
    MATLAB does not have, is 'fixed'.

    Attributes
    ----------
    analyze_hz : float
        Frame rate of the extraction (params.analyzeHz).
    tau_s, tau2_s : float
        Decay time constants of the activity channel and of channel 2.
    sigma_px : float
        Gaussian sigma of the point-spread function, pixels.
    sel_radius : int
        Radius of the selected region around a source, pixels.
    baseline_window_s : float
        Timescale of the baseline (baselineWindow_Glu_s).
    denoise_window_s : float
        Timescale over which signals may be smoothed.
    min_baseline : float
        Lower bound of the baseline, in normalized units.
    lam : float
        L1 penalty on the events (params.lambda).
    lam_z : float
        Calibrated event penalty: above 0, each source's penalty in each
        subproblem is the median of its fit statistic plus ``lam_z``
        normal-equivalent SDs of the statistic's noise
        (``solver._noise_penalty``); ``lam`` is then used only for
        channel 2. 0 (the default) keeps ``lam`` for every source. Meant
        for ``activity_variance='fixed'``. At most ``LAM_Z_MAX`` (37).
    lam_shape : {'gamma', 'normal'}
        With ``lam_z``: the threshold at the tail probability of ``lam_z``
        normal SDs of a gamma distribution fitted below the median
        (``'gamma'``, the default; allows for the skew of photon counts),
        or the median plus ``lam_z`` SDs (``'normal'``).
    lam_level : {'measured', 'law'}
        With ``lam_z``: where the statistic's SD comes from. 'measured'
        (the default) reads it below the statistic's median, per source;
        it takes in the source's own activity, which makes the penalty too
        strict at active sources. 'law' predicts it from the F0 network's
        noise law (``Subproblem.noise_slope``, the slope of the network's
        variance against the baseline in the trial) and the fit's fixed
        variance term, for every subproblem that has a finite positive
        slope; the others use the measured SD. Needs
        ``activity_variance='fixed'``.
    law_correlation : float
        With ``lam_level='law'``: the variance of the statistic over the
        law's prediction for independent samples (the correlation between
        neighbouring pixels and frames that the prediction leaves out;
        ``LAW_CORRELATION``, 2.15, measured on injected events in GFP and
        sensor recordings of two rigs). Positive.
    activity_variance : {'model', 'fixed'}
        Variance term of the activity fits: the model's, ``T + 1``
        (``'model'``, the default, MATLAB's), or held at the baseline + 1
        in the first fit and at the previous fit's model + 1 afterwards
        (``'fixed'``).
    phi : float
        Share of the event penalty kept in the debias refit: of ``lam``,
        or with ``lam_z`` of each source's calibrated penalty.
    nmf_iter : int
        Outer iterations (activity, baseline, footprints).
    photon_scale : float or None
        Counts per photon that the data were divided by. None for a
        recording whose scale extractTrial estimates.
    debias_variance : {'fixed', 'model'}
        Variance term of the debias refit: held at its value at the
        refit's start (a weighted least-squares refit) or following the
        model.
    footprint_variance : {'fixed', 'model'}
        Variance term of the footprint fit. 'fixed' (the default) holds it
        at its value at the fit's start: a weighted least-squares fit, as
        the debias refit's. 'model' lets it follow the model, which is
        MATLAB's loss; a wider footprint then lowers every sample's loss,
        and the converged footprints come out too spread. On the
        ground-truth simulations 'fixed' gives footprints closer to the
        true ones and denoised traces that correlate better with the
        truth than MATLAB's. Its footprints are more compact than
        MATLAB's, so F0 and the amplitudes come out lower (by about 16%
        and 4% there). Not a MATLAB option.
    baseline_knot_factor : float
        Knot spacing of the baseline spline, in baseline windows.
    baseline_penalty : float
        Curvature penalty of the baseline spline, in knot intervals' worth
        of data weight.
    tau_full : float or None
        tau_s in frames; None for tau_s * analyze_hz.
    baseline_mode : str
        How the activity channel's baseline is found (the variants of the
        baseline test; see :mod:`~giant_python.extraction.raster.solver`):
        'fit' (MATLAB's: splitFreq start, then fitB; R0), 'fixed'
        (an external baseline, held; N0), 'gain' (the external baseline
        times one gain per pixel; N1), 'gain_shared' (N1 times a time
        course shared by the subproblem's pixels; N2) or 'fit_from'
        (fitB of the correction to the external baseline; N3). All but
        'fit' need Subproblem.baseline. Not a MATLAB option.
    outside_footprint : float
        'gain_shared': the shared time course is estimated from the pixels
        where every source's footprint is below this share of its largest
        value.
    valid_kernel : int
        Side of the square around each source where the footprint fit may
        put intensity (odd; 5 by default; MATLAB's validKernel is
        3 x 3, the setting to compare with MATLAB). The footprint
        is hfilter blurring that support, so its width (RMS per axis)
        lies between hfilter's sigma (0.9 sigma_px) and
        sqrt(sigma**2 + r**2), r = (valid_kernel - 1) / 2 (all weight
        on the corners): 1.20 to 1.56 px for 3 and sigma_px 1.33, up
        to 2.33 px for 5. A Gaussian footprint of sigma 1.8 px is matched
        best at 1.56 px with 3 and at 1.74 px with 5.
        PlanParams.valid_kernel is the same quantity for the plan's
        zones.
    snr_mode : {'diagonal', 'projected'}
        Trace noise SD mode in activity_noise: MATLAB's pixel-independent
        normal matrix ('diagonal'), or WLS-projected residuals capturing
        spatial bilinear and short-lag temporal correlations ('projected').
    variance_model : {'legacy', 'law'}
        Variance model of the held-variance fits: legacy ``finv * (T + 1)``
        or physical noise law ``finv * (a * T + c)``.
    lam_per_frame : bool
        Whether the calibrated event penalty varies per frame ``(batch,
        sources, frames)`` rather than scalar per source.
    lam_center : {'median', 'quiet'}
        Center estimator for the null fit statistic in ``_noise_penalty``.
    lam_skew : {'empirical', 'campbell'}
        Skewness source for the gamma threshold in ``_noise_penalty``.
    lam_corr_mode : {'constant', 'footprint'}
        Correlation factor mode for ``lam_level='law'``.
    gain_prior_sd : float
        Prior SD around 1.0 on per-pixel baseline gain (0.0: unregularized).
    gain_fit_mode : {'qp', 'wls'}
        Gain solver in ``fit_gain``: joint box QP or closed-form WLS.
    skip_activity_floor : bool
        Skip subtracting ``compute_floor`` before footprint/baseline steps.
    consistent_init : bool
        Initialize footprints with subpixel cross and discrete ``g @ hs``.
    ls_mode : {'ols', 'wls'}
        Least-squares trace readout: unweighted OLS or gap-masked WLS.
    debias_support : {'floor', 'positive'}
        Active event support in debias refit: ``>= 0.1`` or scale-invariant
        ``>= 0.02`` noise-equivalent photons.
    """

    analyze_hz: float = 200.0
    tau_s: float = 0.024
    tau2_s: float = 0.15
    sigma_px: float = 1.33
    sel_radius: int = 6
    baseline_window_s: float = 4.0
    denoise_window_s: float = 0.2
    min_baseline: float = 0.01
    lam: float = 0.9
    lam_z: float = 0.0
    lam_shape: str = "gamma"
    lam_level: str = "measured"
    law_correlation: float = LAW_CORRELATION
    activity_variance: str = "model"
    phi: float = 0.0
    nmf_iter: int = 2
    photon_scale: float | None = 25.0
    debias_variance: str = "fixed"
    footprint_variance: str = "fixed"
    baseline_knot_factor: float = 0.5
    baseline_penalty: float = 30.0
    tau_full: float | None = None
    baseline_mode: str = "fit"
    outside_footprint: float = 0.1
    valid_kernel: int = 5
    snr_mode: str = "diagonal"
    variance_model: str = "legacy"
    lam_per_frame: bool = False
    lam_center: str = "median"
    lam_skew: str = "empirical"
    lam_corr_mode: str = "constant"
    gain_prior_sd: float = 0.0
    gain_fit_mode: str = "qp"
    skip_activity_floor: bool = False
    consistent_init: bool = False
    ls_mode: str = "ols"
    debias_support: str = "floor"

    def __post_init__(self) -> None:
        """Reject values the solver cannot run with.

        Raises
        ------
        ValueError
            If a value is not allowed (see the parameter descriptions).
        """
        _check_choices_and_flags(self)
        if self.baseline_mode not in BASELINE_MODES:
            raise ValueError(
                f"baseline_mode must be one of {BASELINE_MODES}, not {self.baseline_mode!r}"
            )
        if not 0 < self.outside_footprint < 1:
            raise ValueError("outside_footprint must lie in (0, 1)")
        vk = self.valid_kernel
        if isinstance(vk, bool) or not isinstance(vk, (int, np.integer)):
            raise ValueError(f"valid_kernel must be an integer, not {vk!r}")
        if vk < 1 or vk % 2 == 0:
            raise ValueError(f"valid_kernel must be odd and positive, not {vk}")
        if self.nmf_iter < 1:
            raise ValueError(f"nmf_iter must be >= 1, not {self.nmf_iter}")
        _check_numbers(self)
        _check_lam_level(self)
        if self.lp_factor < 2:
            # splitFreq takes a low order statistic over this many pages
            raise ValueError(
                "baseline_window_s must be longer than denoise_window_s "
                "(in whole frames): the baseline is tracked over "
                f"{self.lp_factor} denoise window(s), and needs at least 2"
            )

    @property
    def tau_frames(self) -> float:
        """Decay time constant of the activity channel, frames."""
        if self.tau_full is not None:
            return float(self.tau_full)
        return self.tau_s * self.analyze_hz

    @property
    def tau2_frames(self) -> float:
        """Decay time constant of channel 2, frames."""
        return self.tau2_s * self.analyze_hz

    @property
    def baseline_window(self) -> float:
        """``baselineWindow_samps`` (not rounded, as in MATLAB)."""
        return self.baseline_window_s * self.analyze_hz

    @property
    def denoise_window(self) -> int:
        """``ceil(denoiseWindow_samps)``, as the solver uses it."""
        return math.ceil(self.denoise_window_s * self.analyze_hz)

    @property
    def lp_factor(self) -> int:
        """Pages per baseline window in :func:`split_freq`."""
        return math.ceil(self.baseline_window / self.denoise_window)

    @cached_property
    def k(self) -> np.ndarray:
        """Temporal kernel of the activity channel."""
        return temporal_kernel(self.tau_frames)

    @cached_property
    def k2(self) -> np.ndarray:
        """Temporal kernel of channel 2."""
        return temporal_kernel(self.tau2_frames)

    @cached_property
    def hfilter(self) -> np.ndarray:
        """Filter that turns super-resolved footprints Hs into H."""
        size = 4 * math.ceil(self.sigma_px) + 1
        return _impulse_response(max(0.5, 0.9 * self.sigma_px), size)

    @cached_property
    def bfilter(self) -> np.ndarray:
        """The three surround filters, (3, size, size).

        A ring (wide minus narrow Gaussian, negative values cut), and the
        ring times a left-right and an up-down gradient.
        """
        r = int(self.sel_radius)
        size = 4 * r + 1
        ring = np.maximum(0, _impulse_response(r, size) - _impulse_response(r / 2, size))
        mask = np.zeros((size, size))
        c = math.ceil(size / 2) - 1
        mask[:, c + 1 :] = 1
        mask[:, c] = 0.5
        mask = mask - mask.mean()
        return np.stack([ring, ring * mask, ring * mask.T])


@dataclass
class Subproblem:
    """Inputs of one subproblem, in the convention shared by the port.

    Attributes
    ----------
    y : ndarray of shape (channels, pixels, frames)
        Data in counts / photonScale; channel 0 is the activity channel.
        float32 in containers; MATLAB's files load as float64.
    finv : ndarray of shape (pixels, frames)
        The variance multiplier (1 / freshness).
    sel : ndarray of bool, shape (rows, cols)
        Crop of the consensus map of selected pixels; its true entries, in
        column-major order, are the pixels.
    sources_rc : ndarray of int, shape (n, 2)
        Zero-based source positions (row, col) within the crop.
    pixels : ndarray of int or None
        Indices of the pixels in the trial's selected-pixel list.
    sources : ndarray of int or None
        Indices of the sources in the path's source list.
    row0, col0 : int
        Origin of the crop in the consensus frame (zero-based).
    baseline : ndarray of shape (pixels, frames) or None
        An external baseline of the activity channel in the data's units
        (the F0 network's, mapped by
        :func:`~giant_python.extraction.raster.baseline_map.map_baseline`),
        for SolverParams.baseline_mode other than 'fit'.
    f0_frames : ndarray of bool, shape (frames,) or None
        Frames over which the solver averages each pixel's final baseline
        (SubproblemResult.f0_image; :func:`f0_image_frames`); None: no
        F0 image.
    noise_slope : float or None
        The slope of the F0 network's noise law in the subproblem's trial
        (:func:`~giant_python.extraction.raster.baseline_map.
        trial_noise_slope`): the network's variance per unit of baseline,
        in the data's units. The calibrated penalty uses it with
        ``SolverParams.lam_level='law'`` when it is a finite positive
        number (:func:`usable_noise_slope`); None: the measured SD.
    noise_intercept : float or None
        Intercept of the physical noise law in normalized units.
    sources_rc_sub : ndarray of float, shape (n, 2) or None
        Continuous subpixel source positions ``(row, col)`` within the crop.
    finv_ch2 : ndarray of shape (pixels, frames) or None
        Channel-2 variance multiplier when distinct from ``finv``.
    pulse_skew : float or None
        PMT single-photon pulse-height Campbell skew factor ``mu3 / mu2``.
    dt_lines : float or None
        Line-period spacing per analysis frame, for temporal correlation.
    lines_per_cycle : int or None
        Scan lines per cycle of the recording layout.
    """

    y: np.ndarray
    finv: np.ndarray
    sel: np.ndarray
    sources_rc: np.ndarray
    pixels: np.ndarray | None = None
    sources: np.ndarray | None = None
    row0: int = 0
    col0: int = 0
    baseline: np.ndarray | None = None
    f0_frames: np.ndarray | None = None
    noise_slope: float | None = None
    noise_intercept: float | None = None
    sources_rc_sub: np.ndarray | None = None
    finv_ch2: np.ndarray | None = None
    pulse_skew: float | None = None
    dt_lines: float | None = None
    lines_per_cycle: int | None = None
    _coords: tuple | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Check that the arrays fit together.

        Raises
        ------
        ValueError
            If the arrays do not fit together, an index is negative, or two
            sources share a position or lie outside the crop.
        """
        self.sel = np.asarray(self.sel, dtype=bool)
        self.sources_rc = np.asarray(self.sources_rc, dtype=np.int64)
        self.sources_rc = self.sources_rc.reshape(-1, 2)
        if self.y.ndim != 3:
            raise ValueError("y must be (channels, pixels, frames)")
        n_px = int(self.sel.sum())
        if self.y.shape[1] != n_px or self.finv.shape != self.y.shape[1:]:
            raise ValueError(
                f"sel has {n_px} pixels; y is {self.y.shape} and finv {self.finv.shape}"
            )
        for name in ("pixels", "sources"):
            index = getattr(self, name)
            if index is not None and np.asarray(index).min(initial=0) < 0:
                raise ValueError(f"{name} holds a negative index")
        r, c = self.sources_rc[:, 0], self.sources_rc[:, 1]
        inside = (r >= 0) & (r < self.sel.shape[0]) & (c >= 0) & (c < self.sel.shape[1])
        if not inside.all():
            raise ValueError("sources_rc lies outside the crop")
        if np.unique(self.sources_rc, axis=0).shape[0] != len(r):
            # two footprints would be the same: no unique activity
            raise ValueError("two sources share a position")
        if self.baseline is not None:
            if np.shape(self.baseline) != self.y.shape[1:]:
                raise ValueError(
                    f"the baseline is {np.shape(self.baseline)}; the data "
                    f"have {self.y.shape[1:]} pixels and frames"
                )
            if not np.isfinite(self.baseline).all():
                raise ValueError("the baseline holds NaN or infinite values")
        self._check_optional_arrays()

    def _check_optional_arrays(self) -> None:
        """Validate optional ``sources_rc_sub`` and ``finv_ch2`` arrays."""
        if self.sources_rc_sub is not None:
            sub_rc = np.asarray(self.sources_rc_sub, dtype=np.float64)
            if sub_rc.size != self.sources_rc.size or (
                sub_rc.ndim == 2 and sub_rc.shape[1] != 2
            ):
                raise ValueError(
                    "sources_rc_sub must have shape "
                    f"{self.sources_rc.shape}, got "
                    f"{np.shape(self.sources_rc_sub)}"
                )
            self.sources_rc_sub = sub_rc.reshape(-1, 2)
            if not np.isfinite(self.sources_rc_sub).all():
                raise ValueError(
                    "sources_rc_sub holds NaN or infinite values"
                )
        if self.finv_ch2 is not None:
            self.finv_ch2 = np.asarray(self.finv_ch2)
            if self.finv_ch2.shape != self.finv.shape:
                raise ValueError(
                    f"finv_ch2 is {self.finv_ch2.shape}; finv is "
                    f"{self.finv.shape}"
                )
            if not (
                np.isfinite(self.finv_ch2).all() and (self.finv_ch2 > 0).all()
            ):
                raise ValueError("finv_ch2 must be positive and finite")

    @property
    def n_pixels(self) -> int:
        """Number of selected pixels."""
        return self.y.shape[1]

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return self.y.shape[2]

    @property
    def n_sources(self) -> int:
        """Number of sources."""
        return self.sources_rc.shape[0]

    @property
    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns of the pixels within the crop."""
        if self._coords is None:
            self._coords = sel_coords(self.sel)
        return self._coords


def sel_coords(sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the rows and columns of find(sel): column-major order.

    Returns
    -------
    rows : np.ndarray
        Row of each selected pixel.
    cols : np.ndarray
        Column of each selected pixel.
    """
    cols, rows = np.nonzero(np.asarray(sel, dtype=bool).T)
    return rows, cols


def conv_operator(sel: np.ndarray, filt: np.ndarray) -> sparse.csr_matrix:
    """``convn(map, filt, 'same')`` on the selected pixels, as a matrix.

    The map is zero outside sel; the result is read at the selected
    pixels. Row p of the (pixels x pixels) matrix holds the filter values
    that pixel p receives from each selected pixel (MATLAB's
    getSurround).

    Returns
    -------
    sparse.csr_matrix
        The (pixels x pixels) operator.
    """
    sel = np.asarray(sel, dtype=bool)
    rows, cols = sel_coords(sel)
    n = rows.size
    order = np.full(sel.shape, -1, dtype=np.int64)
    order[rows, cols] = np.arange(n)
    fr, fc = np.nonzero(filt)
    fv = filt[fr, fc]
    src_r = rows[:, None] + (filt.shape[0] // 2 - fr)[None, :]
    src_c = cols[:, None] + (filt.shape[1] // 2 - fc)[None, :]
    inside = (src_r >= 0) & (src_r < sel.shape[0]) & (src_c >= 0) & (src_c < sel.shape[1])
    src = np.full(src_r.shape, -1, dtype=np.int64)
    src[inside] = order[src_r[inside], src_c[inside]]
    use = src >= 0
    dst = np.broadcast_to(np.arange(n)[:, None], src.shape)
    wts = np.broadcast_to(fv[None, :], src.shape)
    return sparse.csr_matrix((wts[use], (dst[use], src[use])), shape=(n, n), dtype=np.float64)


def _subpixel_cross(rc_f: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Bilinearly shifted 5-tap cross clamped to the crop and ``ok``."""
    nr, nc = ok.shape
    tmp = np.zeros(ok.shape, dtype=np.float64)
    if nr == 0 or nc == 0 or not np.isfinite(rc_f).all():
        return tmp
    rf = min(max(float(rc_f[0]), 0.0), float(nr - 1))
    cf = min(max(float(rc_f[1]), 0.0), float(nc - 1))
    for dr, dc in _CROSS_OFFSETS:
        ry, cx = rf + dr, cf + dc
        r0, c0 = int(math.floor(ry)), int(math.floor(cx))
        fr, fc = ry - r0, cx - c0
        for ir, wr in ((r0, 1.0 - fr), (r0 + 1, fr)):
            if wr <= 0.0 or not (0 <= ir < nr):
                continue
            for ic, wc in ((c0, 1.0 - fc), (c0 + 1, fc)):
                if wc > 0.0 and 0 <= ic < nc and ok[ir, ic]:
                    tmp[ir, ic] += wr * wc
    return tmp


def _integer_cross(r: int, c: int, ok: np.ndarray) -> np.ndarray:
    """Integer 5-tap cross around ``(r, c)`` inside ``ok``."""
    nr, nc = ok.shape
    tmp = np.zeros(ok.shape, dtype=np.float64)
    for dr, dc in _CROSS_OFFSETS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < nr and 0 <= cc < nc and ok[rr, cc]:
            tmp[rr, cc] = 1.0
    return tmp


def _initial_footprints_consistent(
    sel: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    sources_rc: np.ndarray,
    sigma_px: float,
    r_v: int,
    sources_rc_sub: np.ndarray | None,
    g,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subpixel-shifted and/or ``g``-consistent starting footprints."""
    rc_int = np.asarray(sources_rc, dtype=np.int64).reshape(-1, 2)
    n_src = rc_int.shape[0]
    sub_rc = None
    if sources_rc_sub is not None:
        sub_rc = np.asarray(sources_rc_sub, dtype=np.float64).reshape(-1, 2)
        if sub_rc.shape[0] != n_src:
            raise ValueError(
                f"sources_rc_sub has {sub_rc.shape[0]} sources; "
                f"sources_rc has {n_src}"
            )
    shape = (rows.size, n_src)
    hs, h = np.zeros(shape), np.zeros(shape)
    valid = np.zeros(shape, dtype=bool)
    for i, (r, c) in enumerate(rc_int):
        ok = np.zeros(sel.shape, dtype=bool)
        ok[max(r - r_v, 0) : r + r_v + 1, max(c - r_v, 0) : c + r_v + 1] = True
        tmp = _subpixel_cross(sub_rc[i], ok) if sub_rc is not None else None
        if tmp is None or tmp.sum() <= 0:
            tmp = _integer_cross(r, c, ok)
        tmp /= tmp.sum()
        hs[:, i] = tmp[rows, cols]
        if g is None:
            h[:, i] = gauss_filter(tmp[None], sigma_px)[0][rows, cols]
        valid[:, i] = ok[rows, cols]
    if g is not None:
        h = np.asarray(g @ hs, dtype=np.float64)
        h_sum = h.sum(0)
        pos = h_sum > 0
        h[:, pos] /= h_sum[pos]
        hs[:, pos] /= h_sum[pos]
    return hs, h, valid


def _subpixel_cross(rc_f: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Bilinearly shifted 5-tap cross clamped to the crop and ``ok``."""
    nr, nc = ok.shape
    tmp = np.zeros(ok.shape, dtype=np.float64)
    if nr == 0 or nc == 0 or not np.isfinite(rc_f).all():
        return tmp
    rf = min(max(float(rc_f[0]), 0.0), float(nr - 1))
    cf = min(max(float(rc_f[1]), 0.0), float(nc - 1))
    for dr, dc in _CROSS_OFFSETS:
        ry, cx = rf + dr, cf + dc
        r0, c0 = int(math.floor(ry)), int(math.floor(cx))
        fr, fc = ry - r0, cx - c0
        for ir, wr in ((r0, 1.0 - fr), (r0 + 1, fr)):
            if wr <= 0.0 or not (0 <= ir < nr):
                continue
            for ic, wc in ((c0, 1.0 - fc), (c0 + 1, fc)):
                if wc > 0.0 and 0 <= ic < nc and ok[ir, ic]:
                    tmp[ir, ic] += wr * wc
    return tmp


def _integer_cross(r: int, c: int, ok: np.ndarray) -> np.ndarray:
    """Integer 5-tap cross around ``(r, c)`` inside ``ok``."""
    nr, nc = ok.shape
    tmp = np.zeros(ok.shape, dtype=np.float64)
    for dr, dc in _CROSS_OFFSETS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < nr and 0 <= cc < nc and ok[rr, cc]:
            tmp[rr, cc] = 1.0
    return tmp


def _initial_footprints_consistent(
    sel: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    sources_rc: np.ndarray,
    sigma_px: float,
    r_v: int,
    sources_rc_sub: np.ndarray | None,
    g,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subpixel-shifted and/or ``g``-consistent starting footprints."""
    rc_int = np.asarray(sources_rc, dtype=np.int64).reshape(-1, 2)
    n_src = rc_int.shape[0]
    sub_rc = None
    if sources_rc_sub is not None:
        sub_rc = np.asarray(sources_rc_sub, dtype=np.float64).reshape(-1, 2)
        if sub_rc.shape[0] != n_src:
            raise ValueError(
                f"sources_rc_sub has {sub_rc.shape[0]} sources; "
                f"sources_rc has {n_src}"
            )
    shape = (rows.size, n_src)
    hs, h = np.zeros(shape), np.zeros(shape)
    valid = np.zeros(shape, dtype=bool)
    for i, (r, c) in enumerate(rc_int):
        ok = np.zeros(sel.shape, dtype=bool)
        ok[max(r - r_v, 0) : r + r_v + 1, max(c - r_v, 0) : c + r_v + 1] = True
        tmp = _subpixel_cross(sub_rc[i], ok) if sub_rc is not None else None
        if tmp is None or tmp.sum() <= 0:
            tmp = _integer_cross(r, c, ok)
        tmp /= tmp.sum()
        hs[:, i] = tmp[rows, cols]
        if g is None:
            h[:, i] = gauss_filter(tmp[None], sigma_px)[0][rows, cols]
        valid[:, i] = ok[rows, cols]
    if g is not None:
        h = np.asarray(g @ hs, dtype=np.float64)
        h_sum = h.sum(0)
        pos = h_sum > 0
        h[:, pos] /= h_sum[pos]
        hs[:, pos] /= h_sum[pos]
    return hs, h, valid


def initial_footprints(
    sel: np.ndarray,
    sources_rc: np.ndarray,
    sigma_px: float,
    valid_kernel: int = 3,
    *,
    sources_rc_sub: np.ndarray | None = None,
    g=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starting footprints of ``extractSources``.

    When ``sources_rc_sub`` is given, places a bilinearly shifted 5-tap
    cross inside ``valid``; when ``g`` is given, forms ``h = g @ hs`` and
    normalizes both ``h`` and ``hs`` so ``h == g @ hs`` has unit column sum.

    Returns
    -------
    hs : ndarray of shape (pixels, sources)
        Super-resolved footprints: a plus-shaped 5 pixels at each source,
        sum 1 (over the crop, or such that ``g @ hs`` sums to 1).
    h : ndarray of shape (pixels, sources)
        hs blurred with a Gaussian of sigma_px (replicate padding)
        or ``g @ hs``.
    valid : ndarray of bool, shape (pixels, sources)
        The valid_kernel x valid_kernel pixels around each source
        (MATLAB: 3 x 3), where the footprint fit may put intensity.
    """
    r_v = (int(valid_kernel) - 1) // 2
    sel = np.asarray(sel, dtype=bool)
    rows, cols = sel_coords(sel)
    if sources_rc_sub is not None or g is not None:
        return _initial_footprints_consistent(
            sel, rows, cols, sources_rc, sigma_px, r_v, sources_rc_sub, g
        )
    n_src = len(sources_rc)
    shape = (rows.size, n_src)
    hs, h = np.zeros(shape), np.zeros(shape)
    valid = np.zeros(shape, dtype=bool)
    nr, nc = sel.shape
    for i, (r, c) in enumerate(np.asarray(sources_rc, dtype=np.int64)):
        tmp = np.zeros(sel.shape)
        for dr, dc in _CROSS_OFFSETS:
            if 0 <= r + dr < nr and 0 <= c + dc < nc:
                tmp[r + dr, c + dc] = 1
        tmp /= tmp.sum()
        ok = np.zeros(sel.shape, dtype=bool)
        ok[max(r - r_v, 0) : r + r_v + 1, max(c - r_v, 0) : c + r_v + 1] = True
        hs[:, i] = tmp[rows, cols]
        h[:, i] = gauss_filter(tmp[None], sigma_px)[0][rows, cols]
        valid[:, i] = ok[rows, cols]
    return hs, h, valid


def _is_empty(ds: h5py.Dataset) -> bool:
    """Whether a v7.3 dataset holds an empty MATLAB array.

    Returns
    -------
    bool
        True if the dataset is marked MATLAB_empty.
    """
    return "MATLAB_empty" in ds.attrs and bool(ds.attrs["MATLAB_empty"])


def _mat_scalar(g: h5py.Group, name: str, default: float | None = None) -> float | None:
    """Return a numeric scalar field of a MATLAB struct, or default.

    Returns
    -------
    float or None
        The field's first value; default if the field is missing or empty.
    """
    if name not in g or _is_empty(g[name]):
        return default
    return float(np.asarray(g[name]).ravel()[0])


def _mat_str(g: h5py.Group, name: str, default: str) -> str:
    """Return a char field of a MATLAB struct, or default.

    Returns
    -------
    str
        The field's text; default if the field is missing or empty.
    """
    if name not in g or _is_empty(g[name]):
        return default
    codes = np.asarray(g[name]).ravel()
    return "".join(chr(int(c)) for c in codes)


def _mat_valid_kernel(g: h5py.Group, default: int) -> int:
    """Return the side of a saved validKernel: a square of trues, odd side.

    Returns
    -------
    int
        The side of the square; default if the field is missing or empty.

    Raises
    ------
    ValueError
        If validKernel is not a square of ones.
    """
    if "validKernel" not in g or _is_empty(g["validKernel"]):
        return default
    k = np.asarray(g["validKernel"])
    ones = k == 1  # not astype(bool): 2, -1 or NaN are not ones
    if k.ndim != 2 or k.shape[0] != k.shape[1] or not ones.all():
        raise ValueError(
            f"validKernel must be a square of ones; it is {k.shape} with {int(ones.sum())} ones"
        )
    return int(k.shape[0])


def params_from_matlab(g: h5py.Group) -> SolverParams:
    """Return the solver's parameters from a saved MATLAB params struct.

    The filters and kernels are derived again from the scalar parameters;
    a warning is given if they differ from the saved ones.
    footprint_variance is not a MATLAB parameter: it is read from a
    footprintVariance field if the struct has one, and is
    :class:`SolverParams`'s default ('fixed') otherwise. For MATLAB's loss
    use dataclasses.replace(params, footprint_variance='model').

    Returns
    -------
    SolverParams
        The parameters.
    """
    d = SolverParams()

    def num(name: str, default: float | None) -> float | None:
        """Return a scalar field, or the default.

        Returns
        -------
        float or None
            The field's value, or default.
        """
        return _mat_scalar(g, name, default)

    ps_saved = num("photonScale", None)
    if ps_saved is not None and not (math.isfinite(ps_saved) and ps_saved > 0):
        ps_saved = None
    p = SolverParams(
        analyze_hz=num("analyzeHz", d.analyze_hz),
        tau_s=num("tau_s", d.tau_s),
        tau2_s=num("tau2_s", d.tau2_s),
        sigma_px=num("sigma_px", d.sigma_px),
        sel_radius=int(num("selRadius", d.sel_radius)),
        baseline_window_s=num("baselineWindow_Glu_s", d.baseline_window_s),
        denoise_window_s=num("denoiseWindow_s", d.denoise_window_s),
        min_baseline=num("minBaseline", d.min_baseline),
        lam=num("lambda", d.lam),
        phi=num("phi", d.phi),
        nmf_iter=int(num("nmfIter", d.nmf_iter)),
        photon_scale=ps_saved,
        debias_variance=_mat_str(g, "debiasVariance", "fixed").lower(),
        footprint_variance=_mat_str(g, "footprintVariance", d.footprint_variance).lower(),
        baseline_knot_factor=num("baselineKnotFactor", 0.5),
        baseline_penalty=num("baselinePenalty", 30.0),
        tau_full=num("tau_full", None),
        # a struct without one is MATLAB's (3 x 3), not today's default
        valid_kernel=_mat_valid_kernel(g, 3),
    )
    for name, ours in (
        ("k", p.k),
        ("k2", p.k2),
        ("Hfilter", p.hfilter),
        ("Bfilter", p.bfilter),
    ):
        if name not in g or _is_empty(g[name]):
            continue
        saved = np.asarray(g[name], dtype=np.float64)
        saved = saved.transpose(*range(saved.ndim)[::-1])
        if name == "Bfilter":
            saved = saved.transpose(2, 0, 1)
        saved = saved.reshape(ours.shape) if saved.size == ours.size else saved
        if saved.shape != ours.shape or not np.allclose(saved, ours, rtol=1e-9, atol=1e-12):
            warnings.warn(
                f"saved params.{name} differs from the one derived from "
                "the scalar parameters; the derived one is used",
                stacklevel=2,
            )
    return p


def _trial_pixel_index(trial_file: Path, row0: int, col0: int, sel: np.ndarray) -> np.ndarray:
    """Return the indices of a crop's pixels in the trial's selected-pixel list.

    Returns
    -------
    np.ndarray
        For each pixel of sel, its index in the trial's selected-pixel
        list.

    Raises
    ------
    ValueError
        If the trial file does not select every pixel of the subproblem.
    """
    with h5py.File(trial_file, "r") as f:
        full = np.asarray(f["selPix"], dtype=bool).T
    index = np.full(full.shape, -1, dtype=np.int64)
    rows, cols = sel_coords(full)
    index[rows, cols] = np.arange(rows.size)
    r, c = sel_coords(sel)
    inside = (r + row0 < full.shape[0]) & (c + col0 < full.shape[1])
    if not inside.all() or (index[r + row0, c + col0] < 0).any():
        raise ValueError(
            f"{trial_file} does not select every pixel of the subproblem: "
            "the two files are not from the same trial"
        )
    return index[r + row0, c + col0]


def load_matlab_subproblem(
    path: str | Path, dtype: npt.DTypeLike = np.float64
) -> tuple[Subproblem, SolverParams]:
    """One of MATLAB's saved subproblems (sub_###.mat) and its params.

    extractTrial saves them with params.saveSubproblemsDir set:
    Y_p (already divided by photonScale), F_inv_p,
    sources_p, selPix_p, params, and the crop's place in the
    trial's map. The pixels' indices in the trial's selected-pixel list
    come from trial.mat beside the file, when it is there.

    Returns
    -------
    sub : Subproblem
        The subproblem.
    params : SolverParams
        The parameters saved with it.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        y = np.asarray(f["Y_p"], dtype=dtype)
        if y.ndim == 2:
            y = y[None]
        y = np.ascontiguousarray(y.transpose(0, 2, 1))
        finv = np.ascontiguousarray(np.asarray(f["F_inv_p"], dtype=dtype).T)
        sel = np.asarray(f["selPix_p"], dtype=bool).T
        rc = np.stack(
            [
                np.asarray(f["sources_p"]["R"]).ravel(),
                np.asarray(f["sources_p"]["C"]).ravel(),
            ],
            axis=1,
        )
        rc = np.round(rc).astype(np.int64) - 1
        params = params_from_matlab(f["params"])
        row0 = col0 = 0
        sources = None
        if "rowSupport" in f:
            row0 = int(np.asarray(f["rowSupport"]).ravel()[0]) - 1
            col0 = int(np.asarray(f["colSupport"]).ravel()[0]) - 1
        if "srcIdx" in f:
            sources = np.asarray(f["srcIdx"]).ravel().astype(np.int64) - 1
    pixels = None
    trial_file = path.with_name("trial.mat")
    if trial_file.exists():
        pixels = _trial_pixel_index(trial_file, row0, col0, sel)
    sub = Subproblem(
        y=y,
        finv=finv,
        sel=sel,
        sources_rc=rc,
        pixels=pixels,
        sources=sources,
        row0=row0,
        col0=col0,
    )
    return sub, params
