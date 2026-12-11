"""SiLo's subproblem solver: sources' footprints, activity and baseline.

Port of extractSources in GIAnT-MATLAB's extractTrial.m (main
5a0673b): starting footprints and baseline, then nmf_iter rounds of
the activity fit, the baseline fit and the footprint fit, the debias
refit of the events found, least squares, channel 2 on the same
footprints, and each source's baseline F0.

It differs from MATLAB in two ways:

- How far the iterative fits go. MATLAB's fmincon runs stop at iteration
  caps; here the activity and footprint fits, which are convex, are
  solved to convergence
  (:mod:`~giant_python.extraction.raster.solver_fits`).
  SolverOptions.max_iter and fit_max_iter cap them, for
  diagnosing differences.
- The footprint fit's variance term is held at its value at the fit's
  start (SolverParams.footprint_variance='fixed', the default). With
  MATLAB's loss, whose variance follows the model, the converged
  footprints are too spread out; MATLAB's early stop hides that.
  footprint_variance='model' gives MATLAB's loss.

**The event penalty.** The activity fit keeps an event of a source at a
frame only where the residual, projected through footprint and kernel
with the loss's weights, exceeds the L1 penalty. By default the penalty
is ``SolverParams.lam`` for every source. With ``SolverParams.lam_z``
above 0 it is set per source and subproblem from the noise of that
source's own statistic (:func:`_noise_penalty`): its median plus
``lam_z`` normal-equivalent SDs, the SD read below the median, where
activity never reaches (``lam_level='measured'``), or predicted from the
F0 network's noise law (``lam_level='law'``, for subproblems with
``Subproblem.noise_slope``). Use it with ``activity_variance='fixed'``,
which holds the variance of the activity fits as the debias refit and the
footprint fit do; with the variance following the model the statistic
carries the squared residual, and its noise cannot be read from below the
median. The debias refit keeps the share ``phi`` of the same penalty.
Channel 2 keeps ``lam`` in legacy mode, and uses its own measured
``_noise_penalty`` with ``finv_ch2`` under ``variance_model='law'`` or
``ls_mode='wls'``.

**The baseline** of the activity channel (``SolverParams.baseline_mode``;
the variants of the SILo port's baseline test, WP6). ``b_ext`` is
``Subproblem.baseline``, an external baseline (the F0 network's, mapped
to the data by :mod:`~giant_python.extraction.raster.baseline_map`),
bounded below by min_baseline. The baseline enters every fit: the
starting activity (least squares of the data minus the baseline), the
first activity fit, the noise estimate that thresholds the activity for
the baseline step and the footprint fit, then (after the baseline step)
the footprint fit, the second activity fit, the debias refit, least
squares and F0. With nmf_iter 2 the baseline step runs once, after
the first activity fit.

=================  ====  =========================  =======================
mode               test  baseline of the first fit  baseline step
=================  ====  =========================  =======================
'fit' (default)    R0    splitFreq of the data  fitB: surround and
                                                    spline per pixel
'fixed'            N0    b_ext                  none: b_ext held
'gain'             N1    b_ext                  g_p b_ext: one gain
                                                    per pixel
'gain_shared'      N2    b_ext                  g_p b_ext c_t: c
                                                    from the pixels outside
                                                    the footprints
'fit_from'         N3    b_ext                  b_ext plus fitB
                                                    of the correction
=================  ====  =========================  =======================

In 'gain' and 'gain_shared' each pixel's gain is fitted as fitB fits
its predictors, jointly with the pixel's sources' contributions (see
:func:`~giant_python.extraction.raster.solver_baseline.fit_network_gain`).
'fit_from' runs fitB on the data minus b_ext (surround predictors
from its high-pass, the spline, the sources' contributions) and adds
b_ext back; its weights come from the baseline of the first fit,
b_ext. Channel 2 keeps MATLAB's treatment in every mode (its
splitFreq baseline, held).

Subproblems with the same number of frames are fitted together, padded to
a common size, on the CPU or a GPU.
"""

from __future__ import annotations

import functools
import math
import re
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .localization import matlab_prctile
from .solver_baseline import (
    _filled_wls_traces,
    _observed_finv_mask,
    _per_frame_wls_traces,
    activity_noise,
    compute_floor,
    fit_baseline,
    fit_network_gain,
    initial_baseline,
    source_core_f0,
    source_f0,
    surround_operators,
)
from .solver_fits import (
    ActivityProblem,
    TimeKernel,
    fit_activity,
    fit_footprints,
)
from .solver_setup import (
    LAM_Z_MAX,
    SolverParams,
    Subproblem,
    conv_operator,
    initial_footprints,
    spatial_correlation_ratio,
    temporal_correlation_ratio,
    usable_noise_intercept,
    usable_noise_slope,
)

# events below this are dropped before the debias refit (MATLAB: 1e-1)
_EVENT_FLOOR = 0.1
# scale-invariant active-set floor in noise-equivalent photons (~2.5 counts)
_PHOTON_EVENT_FLOOR = 0.02
# the fits that SolverOptions.fit_max_iter can name
_FIT_NAME = re.compile(r"(activity|footprints)[1-9]\d*|(activity|debias)_ch2|debias")


@dataclass(frozen=True)
class SolverOptions:
    """How the iterative fits are run.

    Attributes
    ----------
    device : str
        Torch device of the fits ('cpu', 'cuda', ...).
    dtype : {'float64', 'float32'}
        Precision of the fits. float64 for parity tests; float32 is
        faster on a GPU, with the loss rounded at about 1e-7.
    max_iter : int
        Cap on the Newton iterations of each fit. The fits converge in
        about ten; a small cap imitates MATLAB's unconverged fits.
    fit_max_iter : dict
        Caps for single fits, by name: 'activity1', 'footprints1',
        'activity2', ... (one per outer iteration), 'debias',
        'activity_ch2', 'debias_ch2'. A cap of 0 leaves a fit at its
        start. These are Newton iterations, each far stronger than one of
        MATLAB's fmincon iterations, so MATLAB's caps (10 per outer
        iteration, 15 for channel 2) do not carry over.
    ftol : float or None
        Convergence tolerance of the fits (see
        :func:`~giant_python.extraction.raster.solver_fits.projected_newton`).
    cg_iter : int
        Cap on the conjugate-gradient iterations of a Newton step.
    batch_bytes : float or None
        Subproblems are fitted together while their padded data (one
        pixels x frames array and the four dense pixels x pixels arrays
        of the footprint filter, per member) stay below this size; the
        fits hold about 15 times as much. None: one at a time on the
        CPU, where batches
        are slower (every member is evaluated until the last one
        converges), and 2e8 on a GPU.
    keep_baseline : bool
        Return each subproblem's baseline (pixels x frames per channel).
    """

    device: str = "cpu"
    dtype: str = "float64"
    max_iter: int = 100
    fit_max_iter: dict = field(default_factory=dict)
    ftol: float | None = None
    cg_iter: int = 100
    batch_bytes: float | None = None
    keep_baseline: bool = False

    def __post_init__(self) -> None:
        """Reject options the fits cannot run with.

        Raises
        ------
        ValueError
            If an option is out of range or fit_max_iter names no fit of the solver.
        """
        if self.dtype not in ("float64", "float32"):
            raise ValueError(f"dtype must be 'float64' or 'float32', not {self.dtype!r}")
        if self.max_iter < 0 or self.cg_iter < 1:
            raise ValueError("max_iter must be >= 0 and cg_iter >= 1")
        if self.ftol is not None and not self.ftol >= 0:
            raise ValueError("ftol must not be negative")
        if self.batch_bytes is not None and not self.batch_bytes >= 0:
            raise ValueError("batch_bytes must not be negative")
        for name, cap in self.fit_max_iter.items():
            if not _FIT_NAME.fullmatch(name):
                raise ValueError(f"fit_max_iter names no fit of the solver: {name!r}")
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
                raise ValueError(f"the cap of {name} must be a whole number >= 0")

    def fit_options(self, name: str) -> dict:
        """Return the keyword arguments of the fit called name.

        Returns
        -------
        dict
            max_iter, ftol and cg_iter of the fit.
        """
        return {
            "max_iter": self.fit_max_iter.get(name, self.max_iter),
            "ftol": self.ftol,
            "cg_iter": self.cg_iter,
        }


@dataclass
class SubproblemResult:
    """Outputs of one subproblem, in the solver's normalized units.

    Attributes
    ----------
    footprints : ndarray of shape (pixels, sources)
        H; each footprint sums to 1.
    events : ndarray of shape (channels, sources, frames)
        S; the denoised activity is its convolution with the kernel.
    ls : ndarray of shape (channels, sources, frames)
        Least-squares activity.
    f0 : ndarray of shape (channels, sources, frames)
        Footprint-weighted baseline of each source.
    snr : ndarray of shape (sources,)
    baseline : ndarray of shape (channels, pixels, frames) or None
    info : dict
        Per fit: iterations, loss, convergence and seconds.
    f0_image : ndarray of shape (channels, pixels) or None
        Each pixel's final baseline averaged over the subproblem's
        f0_frames (None without them).
    f0_core : ndarray of shape (channels, sources, frames) or None
        Baseline of each source's core (the 3 x 3 pixels around its
        footprint's peak pixel) in footprint units
        (:func:`~giant_python.extraction.raster.solver_baseline.source_core_f0`):
        dF over it is the core's dF/F, which does not depend on the
        footprint's support. None in results written before it existed.
    """

    footprints: np.ndarray
    events: np.ndarray
    ls: np.ndarray
    f0: np.ndarray
    snr: np.ndarray
    baseline: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    f0_image: np.ndarray | None = None
    f0_core: np.ndarray | None = None


def estimate_photon_scale(
    y: np.ndarray,
    finv: np.ndarray,
    q_spatial: np.ndarray | None = None,
    *,
    kernel_scale: float = 1.0,
    deattenuate: bool = False,
) -> float:
    """Estimate extractTrial's photon scale for recordings without one.

    From the freshness-weighted variance and mean of each pixel of the
    activity channel (pixels x frames): the 10th percentile, over pixels
    of middling brightness, of the variance above that of dim pixels per
    unit of mean. When deattenuate is True (or q_spatial is given),
    divides each observed pixel's squared fluctuations by
    (finv / kernel_scale) * q_spatial so both subpixel bilinear
    attenuation Q_r Q_c and exponential temporal-kernel calibration
    kappa_dt = sum(w) / sum(w^2) are removed.

    Returns
    -------
    float
        The photon scale: the 10th percentile of the variance above that of dim pixels
        per unit of mean.
    """
    y = np.asarray(y, dtype=np.float64)
    finv_a = np.asarray(finv, dtype=np.float64)
    fin_ok = np.isfinite(y) & np.isfinite(finv_a) & (finv_a > 0)
    w = np.where(fin_ok, 1.0 / np.where(fin_ok, finv_a, 1.0), 0.0)
    y0 = np.where(fin_ok, y, 0.0)
    wsum = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(wsum > 0, (w * y0).sum(1) / wsum, np.nan)
    sq = np.where(fin_ok, (y0 - mean[:, None]) ** 2, 0.0)
    if deattenuate or q_spatial is not None:
        q = (
            np.ones(y.shape[0], dtype=np.float64)
            if q_spatial is None
            else np.maximum(np.asarray(q_spatial, dtype=np.float64), 1e-6)
        )
        obs = fin_ok & _observed_finv_mask(finv_a)
        w_obs = np.where(obs, w, 0.0)
        eff_mult = np.where(obs, (finv_a / float(kernel_scale)) * q[:, None], 1.0)
        den_sum = w_obs.sum(1)
        var = np.where(
            den_sum > 0,
            np.where(obs, w_obs * sq / eff_mult, 0.0).sum(1) / np.maximum(den_sum, 1e-12),
            np.nan,
        )
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            var = (w * sq).sum(1) / wsum
    vb = matlab_prctile(var, 5)
    bright = (mean > matlab_prctile(mean, 40)) & (mean < matlab_prctile(mean, 90))
    return matlab_prctile((var[bright] - vb) / mean[bright], 10)


def _check_data(sub: Subproblem, mode: str = "fit") -> None:
    """Reject data the fits cannot weigh.

    The trial loader fills missing samples and gives them a large variance
    multiplier, as MATLAB's does; a NaN that reaches the solver would
    spread through the loss even at zero weight.

    Raises
    ------
    ValueError
        If the subproblem has no source, its data or variance multiplier are not
        finite (or the multiplier not positive), or mode needs a baseline it lacks.
    """
    if sub.n_sources == 0:
        raise ValueError("a subproblem has no source")
    if not np.isfinite(sub.y).all():
        raise ValueError(
            "a subproblem's data hold NaN or infinite samples; fill missing "
            "samples and give them a large variance multiplier"
        )
    if not (np.isfinite(sub.finv).all() and (sub.finv > 0).all()):
        raise ValueError("a subproblem's variance multiplier must be positive and finite")
    if mode != "fit" and sub.baseline is None:
        raise ValueError(
            f"baseline_mode {mode!r} needs each subproblem's baseline (Subproblem.baseline)"
        )


def _lstsq(h: np.ndarray, r: np.ndarray) -> np.ndarray:
    r"""Solve MATLAB ``h \ r`` for a tall full-rank h.

    Returns
    -------
    np.ndarray
        The least-squares solution.
    """
    return np.linalg.lstsq(h, r, rcond=None)[0]


def _sub_law_params(sb: Subproblem, params: SolverParams) -> tuple:
    """``(slope_a, intercept_c)`` for ``sb`` under ``variance_model``."""
    if params.variance_model != "law":
        return 1.0, 1.0
    a = usable_noise_slope(getattr(sb, "noise_slope", None))
    if a is None:
        est = estimate_photon_scale(
            np.asarray(sb.y[0], np.float64),
            np.asarray(sb.finv, np.float64),
            deattenuate=True,
        )
        if not (math.isfinite(est) and est > 0):
            return 1.0, 1.0
        a = float(est)
    a2 = a * a
    c = usable_noise_intercept(getattr(sb, "noise_intercept", None))
    c_eff = max(c if c is not None else 1e-4 * a2, 1e-6 * a2)
    return a, c_eff


class _Batch:
    """Subproblems padded to a common size, as torch tensors."""

    def __init__(self, subs: list[Subproblem], params: SolverParams, opt: SolverOptions) -> None:
        """Sizes, the sources' mask and the weights 1 / F."""
        self.subs, self.params, self.opt = subs, params, opt
        self.n = len(subs)
        self.dev = torch.device(opt.device)
        self.dt = getattr(torch, opt.dtype)
        self.n_px = [s.n_pixels for s in subs]
        self.n_src = [s.n_sources for s in subs]
        self.p_max, self.s_max = max(self.n_px), max(self.n_src)
        self.n_t = subs[0].n_frames
        self.src_ok = torch.zeros((self.n, self.s_max, 1), dtype=torch.bool, device=self.dev)
        for i, n in enumerate(self.n_src):
            self.src_ok[i, :n] = True
        self.w = self.pixels_frames([1.0 / np.asarray(s.finv, np.float64) for s in subs], 0.0)
        self.w2 = None
        if subs[0].y.shape[0] > 1:
            self.w2 = self.pixels_frames(
                [
                    1.0
                    / np.asarray(
                        s.finv if s.finv_ch2 is None else s.finv_ch2,
                        np.float64,
                    )
                    for s in subs
                ],
                0.0,
            )
        laws = [_sub_law_params(s, params) for s in subs]
        self.var_a_np = [x[0] for x in laws]
        self.var_c_np = [x[1] for x in laws]
        self.var_a = torch.tensor(
            [[[a]] for a in self.var_a_np], dtype=self.dt, device=self.dev
        )
        self.var_c = torch.tensor(
            [[[c]] for c in self.var_c_np], dtype=self.dt, device=self.dev
        )

    def model_s0(self, t_pred: torch.Tensor) -> torch.Tensor:
        """Fixed variance denominator for prediction ``t_pred``."""
        if self.params.variance_model == "legacy":
            return t_pred + 1
        floor = 1e-8 * (self.var_a * self.var_a)
        return torch.maximum(
            self.var_a * t_pred.clamp_min(0.0) + self.var_c, floor
        )

    def tensor(self, a: np.ndarray) -> torch.Tensor:
        """Put an array on the fits' device, in their precision.

        Returns
        -------
        torch.Tensor
            The array as a tensor.
        """
        return torch.as_tensor(a, dtype=self.dt, device=self.dev)

    def pixels_frames(self, arrays: list[np.ndarray], fill: float) -> torch.Tensor:
        """Pad per-member pixels x frames into (batch, pixels, frames).

        Returns
        -------
        torch.Tensor
            The padded tensor, fill where a member has no pixel.
        """
        out = torch.full(
            (self.n, self.p_max, self.n_t),
            fill,
            dtype=self.dt,
            device=self.dev,
        )
        for i, a in enumerate(arrays):
            out[i, : a.shape[0]] = self.tensor(a)
        return out

    def pixels_sources(
        self, arrays: list[np.ndarray], dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Pad per-member pixels x sources into (batch, pixels, sources).

        Returns
        -------
        torch.Tensor
            The padded tensor, zero where a member has no pixel or source.
        """
        out = torch.zeros(
            (self.n, self.p_max, self.s_max),
            dtype=dtype or self.dt,
            device=self.dev,
        )
        for i, a in enumerate(arrays):
            out[i, : a.shape[0], : a.shape[1]] = torch.as_tensor(
                a, dtype=out.dtype, device=self.dev
            )
        return out

    def sources_frames(self, arrays: list[np.ndarray]) -> torch.Tensor:
        """Pad per-member sources x frames into (batch, sources, frames).

        Returns
        -------
        torch.Tensor
            The padded tensor, zero where a member has no source.
        """
        out = torch.zeros((self.n, self.s_max, self.n_t), dtype=self.dt, device=self.dev)
        for i, a in enumerate(arrays):
            out[i, : a.shape[0]] = self.tensor(a)
        return out

    def member(self, t: torch.Tensor, i: int, rows: int, cols: int | None = None) -> np.ndarray:
        """Unpad member i of a padded tensor, as float64 numpy.

        Returns
        -------
        np.ndarray
            The member's first rows rows (and cols columns, if given).
        """
        a = t[i, :rows] if cols is None else t[i, :rows, :cols]
        return a.detach().to("cpu", torch.float64).numpy()


def _note(info: list[dict], name: str, fit: FitInfo, seconds: float) -> None:
    """Record how a fit ended, per member."""
    for i, d in enumerate(info):
        d[name] = {
            "iterations": int(fit.iterations[i]),
            "loss": float(fit.loss[i]),
            "optimality": float(fit.optimality[i]),
            "converged": bool(fit.converged[i]),
            "seconds": seconds / len(info),
        }


def _debias(
    bt: _Batch,
    z: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    k: torch.Tensor,
    s: torch.Tensor,
    info: list[dict],
    name: str,
    lam=None,
    w=None,
    s0_override=None,
    var_a=None,
):
    """The debias refit: the events found, refitted without their L1.

    With ``SolverParams.phi`` above 0 the refit keeps that share of the
    penalty of the fit that found the events: ``lam``, a float, one
    value per source, or one per source and frame (``SolverParams.lam``
    when not given).
    """
    p = bt.params
    kept = (p.lam if lam is None else lam) * p.phi if p.phi > 0 else 0.0
    if p.debias_support == "positive":
        a_ref = bt.var_a if var_a is None else var_a
        floor_s = _PHOTON_EVENT_FLOOR * a_ref
        free = s >= floor_s
    else:
        free = s >= _EVENT_FLOOR
    s = torch.where(free, s, torch.zeros_like(s))
    if not bool(free.any()):
        return s
    s0 = None
    if p.debias_variance == "fixed":
        t_pred = h @ TimeKernel(k).conv(s) + b
        s0 = (
            s0_override(t_pred)
            if s0_override is not None
            else bt.model_s0(t_pred)
        )
    t0 = time.perf_counter()
    s, fit = fit_activity(
        z,
        h,
        b,
        k,
        bt.w if w is None else w,
        kept,
        s,
        s0=s0,
        free=free,
        **bt.opt.fit_options(name),
    )
    _note(info, name, fit, time.perf_counter() - t0)
    return s


def _baseline_step(
    b: np.ndarray,
    b_ext: np.ndarray | None,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sel: np.ndarray,
    p: SolverParams,
    operators: list | None,
    info: dict,
    s0_var=None,
    min_baseline=None,
) -> np.ndarray:
    """Find the baseline after an activity fit, by p.baseline_mode.

    data is (y, x_thr, h, finv) of one subproblem; b the
    current baseline, b_ext the external one (None in 'fit').

    Returns
    -------
    np.ndarray
        The new baseline (pixels x frames).
    """
    y, xt, h, finv = data
    mode = p.baseline_mode
    if mode == "fixed":
        return b
    if mode in ("fit", "fit_from"):
        offset = b_ext if mode == "fit_from" else None
        return fit_baseline(
            b, y, xt, h, finv, sel, p, operators, False, offset, min_baseline=min_baseline,
        )
    shared = mode == "gain_shared"
    b, step = fit_network_gain(
        b,
        b_ext,
        y,
        xt,
        h,
        finv,
        p,
        shared,
        sel,
        s0_var=s0_var,
        min_baseline=min_baseline,
    )
    info["baseline_step"] = step
    return b


def _trial_min_baseline(p: SolverParams, a_val: float) -> float:
    """Baseline floor in trial units, invariant to ``photon_scale``."""
    if p.variance_model == "law":
        return float(p.min_baseline * a_val)
    return float(p.min_baseline)


_GAMMA_FACTORS: dict = {}
"""Tables of :func:`_gamma_factor`, one per ``lam_z``."""

_NORMAL_M3 = 2.0 * np.sqrt(2.0 / np.pi)
"""Third absolute moment of a standard normal variable: the lower third
moment, over the lower SD cubed, of a statistic without skew."""


def _gamma_factor(m3: np.ndarray, lam_z: float) -> np.ndarray:
    """Threshold above the median, in lower SDs, from the lower skew.

    For a shifted gamma distribution with the given third moment below
    its median (over its SD below the median, cubed): the quantile at
    the upper tail probability of ``lam_z`` normal SDs, minus the median,
    over the SD below the median. A statistic without skew (``m3`` at or
    above the normal value, 1.596) gives ``lam_z``; one skewed to the
    right (smaller ``m3``) gives more.

    Parameters
    ----------
    m3 : ndarray
    lam_z : float

    Returns
    -------
    ndarray of the shape of ``m3``

    Raises
    ------
    ValueError
        If the tail probability of ``lam_z`` normal SDs is not
        representable (``lam_z`` above ``solver_setup.LAM_Z_MAX``).
    """
    if lam_z not in _GAMMA_FACTORS:
        from scipy import stats

        p_lo = (np.arange(4000) + 0.5) / 8000.0
        # the upper tail itself: one minus it rounds to 1 from 8.3 SDs
        # on, where the quantile is infinite
        tail = stats.norm.sf(lam_z)
        rows = []
        for shape in np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200)):
            g = stats.gamma(shape)
            m = g.ppf(0.5)
            lo = m - g.ppf(p_lo)
            sd = np.sqrt(np.mean(lo**2))
            rows.append((np.mean(lo**3) / sd**3, (g.isf(tail) - m) / sd))
        # the family ends at the normal distribution
        rows.append((_NORMAL_M3, float(lam_z)))
        tab = np.array(rows)
        if not (tail > 0 and np.isfinite(tab).all()):
            raise ValueError(
                f"lam_z = {lam_z!r} has no gamma threshold: the tail "
                "probability of that many normal SDs is not representable "
                f"(lam_z may be at most {LAM_Z_MAX:g})"
            )
        _GAMMA_FACTORS[lam_z] = tab
    tab = _GAMMA_FACTORS[lam_z]
    return np.interp(np.asarray(m3, np.float64), tab[:, 0], tab[:, 1])


@functools.lru_cache(maxsize=1)
def _gamma_skew_table() -> np.ndarray:
    """The table of :func:`_gamma_skew`: per gamma shape, the lower third
    moment over the lower SD cubed, and the whole variance over the
    variance below the median; it ends at the normal distribution."""
    from scipy import stats

    p_lo = (np.arange(4000) + 0.5) / 8000.0
    rows = []
    for shape in np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200)):
        g = stats.gamma(shape)
        lo = g.ppf(0.5) - g.ppf(p_lo)
        v_lo = np.mean(lo**2)
        # the variance of a gamma variable of unit scale is its shape
        rows.append((np.mean(lo**3) / v_lo**1.5, shape / v_lo))
    rows.append((_NORMAL_M3, 1.0))
    return np.array(rows)


def _gamma_skew(m3: np.ndarray) -> np.ndarray:
    """Whole variance over the variance below the median, from the skew.

    For the gamma distribution with the given third moment below its
    median (over its SD below the median, cubed), as :func:`_gamma_factor`
    reads it: its variance over the mean square of its values below the
    median, about the median. 1 for a statistic without skew (``m3`` at
    or above the normal value); more for one skewed to the right.

    Parameters
    ----------
    m3 : ndarray

    Returns
    -------
    ndarray of the shape of ``m3``
    """
    tab = _gamma_skew_table()
    return np.interp(np.asarray(m3, np.float64), tab[:, 0], tab[:, 1])


@functools.lru_cache(maxsize=1)
def _campbell_m3_table() -> np.ndarray:
    """Table mapping standardized Gamma skewness ``2 / sqrt(shape)`` to
    its shifted lower-tail third moment ``m3``."""
    from scipy import stats

    p_lo = (np.arange(4000) + 0.5) / 8000.0
    shapes = np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200))
    rows = [(0.0, _NORMAL_M3)]
    for sh in shapes[::-1]:
        g = stats.gamma(sh)
        lo = g.ppf(0.5) - g.ppf(p_lo)
        sd = np.sqrt(np.mean(lo**2))
        rows.append((2.0 / math.sqrt(float(sh)), np.mean(lo**3) / sd**3))
    return np.array(rows)


def _campbell_m3(skew_std: np.ndarray) -> np.ndarray:
    """Lower-tail ``m3`` from standardized skewness ``kappa3 / var^1.5``."""
    tab = _campbell_m3_table()
    return np.interp(np.asarray(skew_std, np.float64), tab[:, 0], tab[:, 1])


def _law_corr_tensor(
    bt: _Batch, h_np: list | None, tau_frames: float
) -> torch.Tensor:
    """Correlation inflation ``(batch, s_max, 1)`` for ``_law_penalty``."""
    p = bt.params
    out = np.full((bt.n, bt.s_max, 1), float(p.law_correlation))
    if p.lam_corr_mode == "footprint":
        for i, sb in enumerate(bt.subs):
            nsrc = bt.n_src[i]
            tc = temporal_correlation_ratio(
                getattr(sb, "dt_lines", None),
                tau_frames,
                getattr(sb, "lines_per_cycle", None),
            )
            hi = (
                bt.member(h_np, i, bt.n_px[i], nsrc)
                if torch.is_tensor(h_np)
                else h_np[i]
            )
            sc = spatial_correlation_ratio(hi, *sb.coords, p.sigma_px)
            out[i, :nsrc, 0] = float(p.law_correlation) * tc * sc
    return torch.as_tensor(out, dtype=bt.dt, device=bt.dev)


def _campbell_skew_factors(
    bt: _Batch,
    h: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor,
    slopes: list,
    corr: torch.Tensor,
    var_indep: torch.Tensor,
    keep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical ``(factor, skew)`` from Campbell's 3rd cumulant."""
    p = bt.params
    psk = [float(getattr(sb, "pulse_skew", None) or 1.35) for sb in bt.subs]
    if p.variance_model == "law":
        a_shot = torch.tensor(
            [[[psk[i] * (slopes[i] or 1.0)]] for i in range(bt.n)],
            dtype=bt.dt,
            device=bt.dev,
        )
        num3 = (s0 - bt.var_c).clamp_min(0.0)
    else:
        a_shot = torch.tensor(
            [[[psk[i] * ((slopes[i] or 1.0) ** 2)]] for i in range(bt.n)],
            dtype=bt.dt,
            device=bt.dev,
        )
        num3 = (s0 - 1.0).clamp_min(0.0)
    k3 = TimeKernel(k * k * k)
    c3_floor = (
        0.025 * (bt.var_a * bt.var_a)
        if p.variance_model == "law"
        else torch.full_like(bt.var_a, 1.0)
    )
    s0_c3 = torch.maximum(s0, c3_floor)
    c3_indep = 8.0 * a_shot * k3.conv_adj(
        (h * h * h).transpose(1, 2) @ (w * num3 / (s0_c3 * s0_c3 * s0_c3))
    ).clamp_min(0.0)
    n_keep = keep.sum(-1, keepdim=True).clamp_min(1)
    c3_m = (
        torch.where(keep, (corr**1.85) * c3_indep, 0.0).sum(-1, keepdim=True)
        / n_keep
    )
    v2_m = (
        torch.where(keep, corr * var_indep, 0.0).sum(-1, keepdim=True) / n_keep
    ).clamp_min(1e-30)
    m3_np = _campbell_m3((c3_m / (v2_m**1.5)).cpu().numpy())
    fac = torch.as_tensor(
        _gamma_factor(m3_np, p.lam_z), dtype=bt.dt, device=bt.dev
    )
    skw = torch.as_tensor(_gamma_skew(m3_np), dtype=bt.dt, device=bt.dev)
    return fac, skw


def _law_penalty(
    bt,
    problem,
    h,
    k,
    w,
    s0,
    keep,
    below,
    med,
    factor,
    m3,
    measured,
    h_np=None,
    tau_frames=None,
):
    """The penalty with the statistic's SD from the network's noise law.

    Predicts the fit statistic's variance from ``Subproblem.noise_slope``
    (and ``noise_intercept`` when ``variance_model='law'``), scaled by
    spatial and temporal correlation, either per source or per frame
    (``lam_per_frame``), with empirical or analytical Campbell skewness.
    """
    p = bt.params
    if s0 is None:
        raise ValueError(
            "lam_level='law' needs the fit's fixed variance term "
            "(activity_variance='fixed')"
        )
    slopes = [
        usable_noise_slope(getattr(sb, "noise_slope", None)) for sb in bt.subs
    ]
    if all(a is None for a in slopes):
        return (
            measured.expand(-1, -1, bt.n_t) if p.lam_per_frame else measured
        )
    has_slope = torch.tensor(
        [[[a is not None]] for a in slopes], dtype=torch.bool, device=bt.dev
    )
    corr = _law_corr_tensor(
        bt, h if h_np is None else h_np, tau_frames or p.tau_frames
    )
    if p.variance_model == "law":
        var_w = w / s0
    else:
        a_t = torch.tensor(
            [[[1.0 if a is None else a]] for a in slopes],
            dtype=bt.dt,
            device=bt.dev,
        )
        var_w = a_t * w * (s0 - 1) / (s0 * s0)
    x1 = 4.0 * problem.kernel_sq.conv_adj(
        (h * h).transpose(1, 2) @ var_w
    ).clamp_min(0)
    skew = torch.ones_like(med)
    if p.lam_shape == "gamma":
        if p.lam_skew == "campbell":
            fac_c, skw_c = _campbell_skew_factors(
                bt, h, k, w, s0, slopes, corr, x1, keep
            )
            factor = torch.where(has_slope, fac_c, factor)
            skew = torch.where(has_slope, skw_c, skew)
        elif m3 is not None:
            skew = torch.as_tensor(
                _gamma_skew(m3.cpu().numpy()),
                dtype=med.dtype,
                device=med.device,
            )
    if p.lam_per_frame:
        n_keep = keep.sum(-1, keepdim=True).clamp_min(1)
        x1_ref = (
            torch.where(keep, x1, torch.zeros_like(x1)).sum(-1, keepdim=True)
            / n_keep
        )
        x1_use = torch.maximum(x1, 0.25 * x1_ref)
        law = med + factor * torch.sqrt(corr * x1_use / skew)
        return torch.where(has_slope, law, measured.expand_as(law))
    n_below = below.sum(-1, keepdim=True).clamp_min(1)
    x1_below = torch.where(below, x1, torch.zeros_like(x1))
    x1_mean = x1_below.sum(-1, keepdim=True) / n_below
    law = med + factor * torch.sqrt(corr * x1_mean / skew)
    return torch.where(has_slope, law, measured)


def _null_score_and_center(
    bt: _Batch,
    problem: ActivityProblem,
    z: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor | None,
    keep: torch.Tensor,
    x_prev: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Null fit statistic ``u`` (LOO when ``x_prev`` given) and center."""
    p = bt.params
    if p.lam_center == "quiet" and x_prev is not None and s0 is not None:
        inv_s0 = 2.0 * w / s0
        proj = (
            h.transpose(1, 2) @ (inv_s0 * (z - (h @ x_prev + b)))
            + ((h * h).transpose(1, 2) @ inv_s0) * x_prev
        )
        u = problem.kernel.conv_adj(proj)
    else:
        zero = torch.zeros(
            (bt.n, bt.s_max, bt.n_t), dtype=bt.dt, device=bt.dev
        )
        _, grad = problem.value_grad(zero)
        u = -grad
    un = torch.where(keep, u, torch.full_like(u, float("nan")))
    med_all = un.nanmedian(dim=-1, keepdim=True).values
    if p.lam_center != "quiet":
        return u, med_all
    below0 = (u < med_all) & keep
    dev0 = torch.where(below0, u - med_all, torch.zeros_like(u))
    sd0 = torch.sqrt(
        (dev0 * dev0).sum(-1, keepdim=True)
        / below0.sum(-1, keepdim=True).clamp_min(1)
    ).clamp_min(1e-12)
    q25 = torch.nanquantile(un, 0.25, dim=-1, keepdim=True)
    center0 = torch.minimum(med_all, q25 + 0.6745 * sd0)
    bursts = (
        problem.kernel.conv((((u - center0) > 3.5 * sd0) & keep).to(bt.dt))
        > 0.135 * problem.kernel.gain
    )
    quiet = keep & (~bursts)
    enough = quiet.sum(-1, keepdim=True) >= 24
    mask_q = torch.where(enough, quiet, keep)
    med_q = torch.where(
        mask_q, u, torch.full_like(u, float("nan"))
    ).nanmedian(dim=-1, keepdim=True).values
    if x_prev is not None and p.baseline_mode != "fit":
        med_q = torch.minimum(med_q, 0.15 * sd0)
    return u, med_q


def _noise_penalty(
    bt,
    z,
    h,
    b,
    k,
    s0=None,
    *,
    x_prev=None,
    w=None,
    s0_cov=None,
    h_np=None,
    tau_frames=None,
    force_measured: bool = False,
) -> torch.Tensor:
    """The event penalty of each source, from the noise of its statistic.

    Returns ``(batch, sources, 1)``, or ``(batch, sources, frames)`` when
    ``lam_per_frame`` is True and ``lam_level='law'`` is active.
    """
    p = bt.params
    w_use = bt.w if w is None else w
    problem = ActivityProblem(z, h, b, k, w_use, 0.0, s0)
    cov_den = s0 if s0_cov is None else s0_cov
    info_w = (
        w_use / cov_den
        if p.variance_model == "law" and cov_den is not None
        else w_use
    )
    cover = problem.kernel_sq.conv_adj((h * h).transpose(1, 2) @ info_w)
    full = cover.kthvalue(max(1, round(0.9 * bt.n_t)), dim=-1, keepdim=True)
    keep = cover > 0.5 * full.values
    u, med = _null_score_and_center(
        bt, problem, z, h, b, w_use, s0, keep, x_prev
    )
    below = (u < med) & keep
    dev = torch.where(below, u - med, torch.zeros_like(u))
    n_below = below.sum(-1, keepdim=True).clamp_min(1)
    sd = torch.sqrt((dev * dev).sum(-1, keepdim=True) / n_below)
    factor = torch.full_like(med, p.lam_z)
    m3 = None
    if p.lam_shape == "gamma":
        m3 = -(dev * dev * dev).sum(-1, keepdim=True) / n_below
        m3 = m3 / sd.clamp_min(1e-300) ** 3
        factor = torch.as_tensor(
            _gamma_factor(m3.cpu().numpy(), p.lam_z),
            dtype=med.dtype,
            device=med.device,
        )
    lam = med + factor * sd
    if p.lam_level == "law" and not force_measured:
        lam = _law_penalty(
            bt,
            problem,
            h,
            k,
            w_use,
            s0,
            keep,
            below,
            med,
            factor,
            m3,
            lam,
            h_np=h_np,
            tau_frames=tau_frames,
        )
    ok = bt.src_ok & torch.isfinite(lam) & (lam > 0)
    return torch.where(ok, lam, torch.full_like(lam, p.lam))


def _pixel_prior_var(
    finv: np.ndarray, b: np.ndarray, a_val: float, c_val: float
) -> np.ndarray:
    """Typical per-pixel variance ``ref_finv * (a * mean_b + c)``."""
    obs = _observed_finv_mask(finv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        obs_med = np.nanmedian(np.where(obs, finv, np.nan), axis=1)
    ref = np.where(obs.any(1), obs_med, np.median(finv, axis=1))
    ref = np.where(np.isfinite(ref) & (ref > 0), ref, 1.0)
    b_mean = np.maximum(np.mean(b, axis=1), 0.0)
    return np.maximum(ref * (a_val * b_mean + c_val), 1e-8 * a_val * a_val)


def _deconvolved_wls_init(
    h0: np.ndarray,
    y: np.ndarray,
    b0: np.ndarray,
    finv: np.ndarray,
    a_val: float,
    c_val: float,
    tau_frames: float,
    k_peak: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Gap-masked WLS trace and AR(1)-deconvolved non-negative event start."""
    pvar = _pixel_prior_var(finv, b0, a_val, c_val)
    yb = y - b0
    wls = _per_frame_wls_traces(yb, finv, h0, pvar)
    ls, obs_src = _filled_wls_traces(yb, h0, wls)
    decay = math.exp(-1.0 / float(tau_frames))
    prev = np.concatenate([np.zeros((ls.shape[0], 1)), ls[:, :-1]], axis=1)
    ev0 = np.fmax(0.0, ls - decay * prev) / float(k_peak)
    return ls, np.where(obs_src, ev0, 0.0)


def _observable_frames(
    kern_sq: TimeKernel,
    h: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Source frames with ``> 2%`` of normal Fisher coverage."""
    info_w = w if s0 is None else w / s0
    cover = kern_sq.conv_adj((h * h).transpose(1, 2) @ info_w)
    n_t = cover.shape[-1]
    full = cover.kthvalue(max(1, round(0.9 * n_t)), dim=-1, keepdim=True)
    return cover > 0.02 * full.values


def _fit_channel2(bt, subs, h, h_np, y2, info):
    """Channel-2 least-squares trace and event fit."""
    p, opt = bt.params, bt.opt
    k2 = bt.tensor(p.k2)
    z2 = bt.pixels_frames(y2, 0.0)
    legacy = p.ls_mode == "ols" and p.variance_model == "legacy"
    if legacy:
        b2_np = [initial_baseline(y, p) for y in y2]
        b2 = bt.pixels_frames(b2_np, 1.0)
        ls2 = [_lstsq(hh, y - bb) for hh, y, bb in zip(h_np, y2, b2_np)]
        start = bt.sources_frames(ls2)
        free2 = bt.src_ok.expand_as(start)
        t0 = time.perf_counter()
        s2, fit = fit_activity(
            z2, h, b2, k2, bt.w, p.lam, start, free=free2,
            **opt.fit_options("activity_ch2"),
        )
        _note(info, "activity_ch2", fit, time.perf_counter() - t0)
        s2 = _debias(bt, z2, h, b2, k2, s2, info, "debias_ch2")
        return b2_np, ls2, s2
    k2_peak = p.k2[p.k2.size // 2]
    b2_np, ls2, s2_init, a2_list = [], [], [], []
    for sb, hh, y in zip(subs, h_np, y2):
        f2 = np.asarray(
            sb.finv if sb.finv_ch2 is None else sb.finv_ch2, np.float64
        )
        a2 = 1.0
        if p.variance_model == "law":
            est = estimate_photon_scale(y, f2, deattenuate=True)
            if math.isfinite(est) and est > 0:
                a2 = float(est)
        a2_list.append(a2)
        bb = initial_baseline(y, p, min_baseline=_trial_min_baseline(p, a2))
        b2_np.append(bb)
        c2 = 1e-3 * (a2 * a2) if p.variance_model == "law" else 1.0
        if p.ls_mode == "wls":
            ls_i, st_i = _deconvolved_wls_init(
                hh, y, bb, f2, a2, c2, p.tau2_frames, k2_peak
            )
        else:
            ls_i = _lstsq(hh, y - bb)
            st_i = ls_i
        ls2.append(ls_i)
        s2_init.append(st_i)
    b2 = bt.pixels_frames(b2_np, 1.0)
    start = bt.sources_frames(s2_init)
    w2 = bt.w if bt.w2 is None else bt.w2
    a2_t = torch.tensor(
        [[[a]] for a in a2_list], dtype=bt.dt, device=bt.dev
    )
    a2_sq = a2_t * a2_t

    def s0_ch2_fn(tp):
        """Variance denominator for channel 2."""
        if p.variance_model == "legacy":
            return tp + 1
        return torch.maximum(
            a2_t * tp.clamp_min(0.0) + 1e-3 * a2_sq, 1e-8 * a2_sq
        )

    s0_2 = s0_ch2_fn(b2) if p.activity_variance == "fixed" else None
    kern2_sq = TimeKernel(k2 * k2)
    obs2 = _observable_frames(
        kern2_sq, h, w2, s0_2 if p.variance_model == "law" else None
    )
    free2 = bt.src_ok.expand_as(start) & obs2
    start = torch.where(free2, start, torch.zeros_like(start))
    lam2 = (
        _noise_penalty(
            bt, z2, h, b2, k2, s0_2, w=w2, force_measured=True
        )
        if p.lam_z > 0
        else p.lam
    )
    t0 = time.perf_counter()
    s2, fit = fit_activity(
        z2, h, b2, k2, w2, lam2, start, s0=s0_2, free=free2,
        **opt.fit_options("activity_ch2"),
    )
    _note(info, "activity_ch2", fit, time.perf_counter() - t0)
    s2 = _debias(
        bt,
        z2,
        h,
        b2,
        k2,
        s2,
        info,
        "debias_ch2",
        lam=lam2,
        w=w2,
        s0_override=s0_ch2_fn,
        var_a=a2_t,
    )
    return b2_np, ls2, s2


def _trial_min_baseline(p: SolverParams, a_val: float) -> float:
    """Baseline floor in trial units, invariant to ``photon_scale``."""
    if p.variance_model == "law":
        return float(p.min_baseline * a_val)
    return float(p.min_baseline)


_GAMMA_FACTORS: dict = {}
"""Tables of :func:`_gamma_factor`, one per ``lam_z``."""

_NORMAL_M3 = 2.0 * np.sqrt(2.0 / np.pi)
"""Third absolute moment of a standard normal variable: the lower third
moment, over the lower SD cubed, of a statistic without skew."""


def _gamma_factor(m3: np.ndarray, lam_z: float) -> np.ndarray:
    """Threshold above the median, in lower SDs, from the lower skew.

    For a shifted gamma distribution with the given third moment below
    its median (over its SD below the median, cubed): the quantile at
    the upper tail probability of ``lam_z`` normal SDs, minus the median,
    over the SD below the median. A statistic without skew (``m3`` at or
    above the normal value, 1.596) gives ``lam_z``; one skewed to the
    right (smaller ``m3``) gives more.

    Parameters
    ----------
    m3 : ndarray
    lam_z : float

    Returns
    -------
    ndarray of the shape of ``m3``

    Raises
    ------
    ValueError
        If the tail probability of ``lam_z`` normal SDs is not
        representable (``lam_z`` above ``solver_setup.LAM_Z_MAX``).
    """
    if lam_z not in _GAMMA_FACTORS:
        from scipy import stats

        p_lo = (np.arange(4000) + 0.5) / 8000.0
        # the upper tail itself: one minus it rounds to 1 from 8.3 SDs
        # on, where the quantile is infinite
        tail = stats.norm.sf(lam_z)
        rows = []
        for shape in np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200)):
            g = stats.gamma(shape)
            m = g.ppf(0.5)
            lo = m - g.ppf(p_lo)
            sd = np.sqrt(np.mean(lo**2))
            rows.append((np.mean(lo**3) / sd**3, (g.isf(tail) - m) / sd))
        # the family ends at the normal distribution
        rows.append((_NORMAL_M3, float(lam_z)))
        tab = np.array(rows)
        if not (tail > 0 and np.isfinite(tab).all()):
            raise ValueError(
                f"lam_z = {lam_z!r} has no gamma threshold: the tail "
                "probability of that many normal SDs is not representable "
                f"(lam_z may be at most {LAM_Z_MAX:g})"
            )
        _GAMMA_FACTORS[lam_z] = tab
    tab = _GAMMA_FACTORS[lam_z]
    return np.interp(np.asarray(m3, np.float64), tab[:, 0], tab[:, 1])


@functools.lru_cache(maxsize=1)
def _gamma_skew_table() -> np.ndarray:
    """The table of :func:`_gamma_skew`: per gamma shape, the lower third
    moment over the lower SD cubed, and the whole variance over the
    variance below the median; it ends at the normal distribution."""
    from scipy import stats

    p_lo = (np.arange(4000) + 0.5) / 8000.0
    rows = []
    for shape in np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200)):
        g = stats.gamma(shape)
        lo = g.ppf(0.5) - g.ppf(p_lo)
        v_lo = np.mean(lo**2)
        # the variance of a gamma variable of unit scale is its shape
        rows.append((np.mean(lo**3) / v_lo**1.5, shape / v_lo))
    rows.append((_NORMAL_M3, 1.0))
    return np.array(rows)


def _gamma_skew(m3: np.ndarray) -> np.ndarray:
    """Whole variance over the variance below the median, from the skew.

    For the gamma distribution with the given third moment below its
    median (over its SD below the median, cubed), as :func:`_gamma_factor`
    reads it: its variance over the mean square of its values below the
    median, about the median. 1 for a statistic without skew (``m3`` at
    or above the normal value); more for one skewed to the right.

    Parameters
    ----------
    m3 : ndarray

    Returns
    -------
    ndarray of the shape of ``m3``
    """
    tab = _gamma_skew_table()
    return np.interp(np.asarray(m3, np.float64), tab[:, 0], tab[:, 1])


@functools.lru_cache(maxsize=1)
def _campbell_m3_table() -> np.ndarray:
    """Table mapping standardized Gamma skewness ``2 / sqrt(shape)`` to
    its shifted lower-tail third moment ``m3``."""
    from scipy import stats

    p_lo = (np.arange(4000) + 0.5) / 8000.0
    shapes = np.exp(np.linspace(np.log(0.5), np.log(3000.0), 200))
    rows = [(0.0, _NORMAL_M3)]
    for sh in shapes[::-1]:
        g = stats.gamma(sh)
        lo = g.ppf(0.5) - g.ppf(p_lo)
        sd = np.sqrt(np.mean(lo**2))
        rows.append((2.0 / math.sqrt(float(sh)), np.mean(lo**3) / sd**3))
    return np.array(rows)


def _campbell_m3(skew_std: np.ndarray) -> np.ndarray:
    """Lower-tail ``m3`` from standardized skewness ``kappa3 / var^1.5``."""
    tab = _campbell_m3_table()
    return np.interp(np.asarray(skew_std, np.float64), tab[:, 0], tab[:, 1])


def _law_corr_tensor(
    bt: _Batch, h_np: list | None, tau_frames: float
) -> torch.Tensor:
    """Correlation inflation ``(batch, s_max, 1)`` for ``_law_penalty``."""
    p = bt.params
    out = np.full((bt.n, bt.s_max, 1), float(p.law_correlation))
    if p.lam_corr_mode == "footprint":
        for i, sb in enumerate(bt.subs):
            nsrc = bt.n_src[i]
            tc = temporal_correlation_ratio(
                getattr(sb, "dt_lines", None),
                tau_frames,
                getattr(sb, "lines_per_cycle", None),
            )
            hi = (
                bt.member(h_np, i, bt.n_px[i], nsrc)
                if torch.is_tensor(h_np)
                else h_np[i]
            )
            sc = spatial_correlation_ratio(hi, *sb.coords, p.sigma_px)
            out[i, :nsrc, 0] = float(p.law_correlation) * tc * sc
    return torch.as_tensor(out, dtype=bt.dt, device=bt.dev)


def _campbell_skew_factors(
    bt: _Batch,
    h: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor,
    slopes: list,
    corr: torch.Tensor,
    var_indep: torch.Tensor,
    keep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical ``(factor, skew)`` from Campbell's 3rd cumulant."""
    p = bt.params
    psk = [float(getattr(sb, "pulse_skew", None) or 1.35) for sb in bt.subs]
    if p.variance_model == "law":
        a_shot = torch.tensor(
            [[[psk[i] * (slopes[i] or 1.0)]] for i in range(bt.n)],
            dtype=bt.dt,
            device=bt.dev,
        )
        num3 = (s0 - bt.var_c).clamp_min(0.0)
    else:
        a_shot = torch.tensor(
            [[[psk[i] * ((slopes[i] or 1.0) ** 2)]] for i in range(bt.n)],
            dtype=bt.dt,
            device=bt.dev,
        )
        num3 = (s0 - 1.0).clamp_min(0.0)
    k3 = TimeKernel(k * k * k)
    c3_floor = (
        0.025 * (bt.var_a * bt.var_a)
        if p.variance_model == "law"
        else torch.full_like(bt.var_a, 1.0)
    )
    s0_c3 = torch.maximum(s0, c3_floor)
    c3_indep = 8.0 * a_shot * k3.conv_adj(
        (h * h * h).transpose(1, 2) @ (w * num3 / (s0_c3 * s0_c3 * s0_c3))
    ).clamp_min(0.0)
    n_keep = keep.sum(-1, keepdim=True).clamp_min(1)
    c3_m = (
        torch.where(keep, (corr**1.85) * c3_indep, 0.0).sum(-1, keepdim=True)
        / n_keep
    )
    v2_m = (
        torch.where(keep, corr * var_indep, 0.0).sum(-1, keepdim=True) / n_keep
    ).clamp_min(1e-30)
    m3_np = _campbell_m3((c3_m / (v2_m**1.5)).cpu().numpy())
    fac = torch.as_tensor(
        _gamma_factor(m3_np, p.lam_z), dtype=bt.dt, device=bt.dev
    )
    skw = torch.as_tensor(_gamma_skew(m3_np), dtype=bt.dt, device=bt.dev)
    return fac, skw


def _law_penalty(
    bt,
    problem,
    h,
    k,
    w,
    s0,
    keep,
    below,
    med,
    factor,
    m3,
    measured,
    h_np=None,
    tau_frames=None,
):
    """The penalty with the statistic's SD from the network's noise law.

    Predicts the fit statistic's variance from ``Subproblem.noise_slope``
    (and ``noise_intercept`` when ``variance_model='law'``), scaled by
    spatial and temporal correlation, either per source or per frame
    (``lam_per_frame``), with empirical or analytical Campbell skewness.
    """
    p = bt.params
    if s0 is None:
        raise ValueError(
            "lam_level='law' needs the fit's fixed variance term "
            "(activity_variance='fixed')"
        )
    slopes = [
        usable_noise_slope(getattr(sb, "noise_slope", None)) for sb in bt.subs
    ]
    if all(a is None for a in slopes):
        return (
            measured.expand(-1, -1, bt.n_t) if p.lam_per_frame else measured
        )
    has_slope = torch.tensor(
        [[[a is not None]] for a in slopes], dtype=torch.bool, device=bt.dev
    )
    corr = _law_corr_tensor(
        bt, h if h_np is None else h_np, tau_frames or p.tau_frames
    )
    if p.variance_model == "law":
        var_w = w / s0
    else:
        a_t = torch.tensor(
            [[[1.0 if a is None else a]] for a in slopes],
            dtype=bt.dt,
            device=bt.dev,
        )
        var_w = a_t * w * (s0 - 1) / (s0 * s0)
    x1 = 4.0 * problem.kernel_sq.conv_adj(
        (h * h).transpose(1, 2) @ var_w
    ).clamp_min(0)
    skew = torch.ones_like(med)
    if p.lam_shape == "gamma":
        if p.lam_skew == "campbell":
            fac_c, skw_c = _campbell_skew_factors(
                bt, h, k, w, s0, slopes, corr, x1, keep
            )
            factor = torch.where(has_slope, fac_c, factor)
            skew = torch.where(has_slope, skw_c, skew)
        elif m3 is not None:
            skew = torch.as_tensor(
                _gamma_skew(m3.cpu().numpy()),
                dtype=med.dtype,
                device=med.device,
            )
    if p.lam_per_frame:
        n_keep = keep.sum(-1, keepdim=True).clamp_min(1)
        x1_ref = (
            torch.where(keep, x1, torch.zeros_like(x1)).sum(-1, keepdim=True)
            / n_keep
        )
        x1_use = torch.maximum(x1, 0.25 * x1_ref)
        law = med + factor * torch.sqrt(corr * x1_use / skew)
        return torch.where(has_slope, law, measured.expand_as(law))
    n_below = below.sum(-1, keepdim=True).clamp_min(1)
    x1_below = torch.where(below, x1, torch.zeros_like(x1))
    x1_mean = x1_below.sum(-1, keepdim=True) / n_below
    law = med + factor * torch.sqrt(corr * x1_mean / skew)
    return torch.where(has_slope, law, measured)


def _null_score_and_center(
    bt: _Batch,
    problem: ActivityProblem,
    z: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor | None,
    keep: torch.Tensor,
    x_prev: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Null fit statistic ``u`` (LOO when ``x_prev`` given) and center."""
    p = bt.params
    if p.lam_center == "quiet" and x_prev is not None and s0 is not None:
        inv_s0 = 2.0 * w / s0
        proj = (
            h.transpose(1, 2) @ (inv_s0 * (z - (h @ x_prev + b)))
            + ((h * h).transpose(1, 2) @ inv_s0) * x_prev
        )
        u = problem.kernel.conv_adj(proj)
    else:
        zero = torch.zeros(
            (bt.n, bt.s_max, bt.n_t), dtype=bt.dt, device=bt.dev
        )
        _, grad = problem.value_grad(zero)
        u = -grad
    un = torch.where(keep, u, torch.full_like(u, float("nan")))
    med_all = un.nanmedian(dim=-1, keepdim=True).values
    if p.lam_center != "quiet":
        return u, med_all
    below0 = (u < med_all) & keep
    dev0 = torch.where(below0, u - med_all, torch.zeros_like(u))
    sd0 = torch.sqrt(
        (dev0 * dev0).sum(-1, keepdim=True)
        / below0.sum(-1, keepdim=True).clamp_min(1)
    ).clamp_min(1e-12)
    q25 = torch.nanquantile(un, 0.25, dim=-1, keepdim=True)
    center0 = torch.minimum(med_all, q25 + 0.6745 * sd0)
    bursts = (
        problem.kernel.conv((((u - center0) > 3.5 * sd0) & keep).to(bt.dt))
        > 0.135 * problem.kernel.gain
    )
    quiet = keep & (~bursts)
    enough = quiet.sum(-1, keepdim=True) >= 24
    mask_q = torch.where(enough, quiet, keep)
    med_q = torch.where(
        mask_q, u, torch.full_like(u, float("nan"))
    ).nanmedian(dim=-1, keepdim=True).values
    if x_prev is not None and p.baseline_mode != "fit":
        med_q = torch.minimum(med_q, 0.15 * sd0)
    return u, med_q


def _noise_penalty(
    bt,
    z,
    h,
    b,
    k,
    s0=None,
    *,
    x_prev=None,
    w=None,
    s0_cov=None,
    h_np=None,
    tau_frames=None,
    force_measured: bool = False,
) -> torch.Tensor:
    """The event penalty of each source, from the noise of its statistic.

    Returns ``(batch, sources, 1)``, or ``(batch, sources, frames)`` when
    ``lam_per_frame`` is True and ``lam_level='law'`` is active.
    """
    p = bt.params
    w_use = bt.w if w is None else w
    problem = ActivityProblem(z, h, b, k, w_use, 0.0, s0)
    cov_den = s0 if s0_cov is None else s0_cov
    info_w = (
        w_use / cov_den
        if p.variance_model == "law" and cov_den is not None
        else w_use
    )
    cover = problem.kernel_sq.conv_adj((h * h).transpose(1, 2) @ info_w)
    full = cover.kthvalue(max(1, round(0.9 * bt.n_t)), dim=-1, keepdim=True)
    keep = cover > 0.5 * full.values
    u, med = _null_score_and_center(
        bt, problem, z, h, b, w_use, s0, keep, x_prev
    )
    below = (u < med) & keep
    dev = torch.where(below, u - med, torch.zeros_like(u))
    n_below = below.sum(-1, keepdim=True).clamp_min(1)
    sd = torch.sqrt((dev * dev).sum(-1, keepdim=True) / n_below)
    factor = torch.full_like(med, p.lam_z)
    m3 = None
    if p.lam_shape == "gamma":
        m3 = -(dev * dev * dev).sum(-1, keepdim=True) / n_below
        m3 = m3 / sd.clamp_min(1e-300) ** 3
        factor = torch.as_tensor(
            _gamma_factor(m3.cpu().numpy(), p.lam_z),
            dtype=med.dtype,
            device=med.device,
        )
    lam = med + factor * sd
    if p.lam_level == "law" and not force_measured:
        lam = _law_penalty(
            bt,
            problem,
            h,
            k,
            w_use,
            s0,
            keep,
            below,
            med,
            factor,
            m3,
            lam,
            h_np=h_np,
            tau_frames=tau_frames,
        )
    ok = bt.src_ok & torch.isfinite(lam) & (lam > 0)
    return torch.where(ok, lam, torch.full_like(lam, p.lam))


def _pixel_prior_var(
    finv: np.ndarray, b: np.ndarray, a_val: float, c_val: float
) -> np.ndarray:
    """Typical per-pixel variance ``ref_finv * (a * mean_b + c)``."""
    obs = _observed_finv_mask(finv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        obs_med = np.nanmedian(np.where(obs, finv, np.nan), axis=1)
    ref = np.where(obs.any(1), obs_med, np.median(finv, axis=1))
    ref = np.where(np.isfinite(ref) & (ref > 0), ref, 1.0)
    b_mean = np.maximum(np.mean(b, axis=1), 0.0)
    return np.maximum(ref * (a_val * b_mean + c_val), 1e-8 * a_val * a_val)


def _deconvolved_wls_init(
    h0: np.ndarray,
    y: np.ndarray,
    b0: np.ndarray,
    finv: np.ndarray,
    a_val: float,
    c_val: float,
    tau_frames: float,
    k_peak: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Gap-masked WLS trace and AR(1)-deconvolved non-negative event start."""
    pvar = _pixel_prior_var(finv, b0, a_val, c_val)
    yb = y - b0
    wls = _per_frame_wls_traces(yb, finv, h0, pvar)
    ls, obs_src = _filled_wls_traces(yb, h0, wls)
    decay = math.exp(-1.0 / float(tau_frames))
    prev = np.concatenate([np.zeros((ls.shape[0], 1)), ls[:, :-1]], axis=1)
    ev0 = np.fmax(0.0, ls - decay * prev) / float(k_peak)
    return ls, np.where(obs_src, ev0, 0.0)


def _observable_frames(
    kern_sq: TimeKernel,
    h: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Source frames with ``> 2%`` of normal Fisher coverage."""
    info_w = w if s0 is None else w / s0
    cover = kern_sq.conv_adj((h * h).transpose(1, 2) @ info_w)
    n_t = cover.shape[-1]
    full = cover.kthvalue(max(1, round(0.9 * n_t)), dim=-1, keepdim=True)
    return cover > 0.02 * full.values


def _fit_channel2(bt, subs, h, h_np, y2, info):
    """Channel-2 least-squares trace and event fit."""
    p, opt = bt.params, bt.opt
    k2 = bt.tensor(p.k2)
    z2 = bt.pixels_frames(y2, 0.0)
    legacy = p.ls_mode == "ols" and p.variance_model == "legacy"
    if legacy:
        b2_np = [initial_baseline(y, p) for y in y2]
        b2 = bt.pixels_frames(b2_np, 1.0)
        ls2 = [_lstsq(hh, y - bb) for hh, y, bb in zip(h_np, y2, b2_np)]
        start = bt.sources_frames(ls2)
        free2 = bt.src_ok.expand_as(start)
        t0 = time.perf_counter()
        s2, fit = fit_activity(
            z2, h, b2, k2, bt.w, p.lam, start, free=free2,
            **opt.fit_options("activity_ch2"),
        )
        _note(info, "activity_ch2", fit, time.perf_counter() - t0)
        s2 = _debias(bt, z2, h, b2, k2, s2, info, "debias_ch2")
        return b2_np, ls2, s2
    k2_peak = p.k2[p.k2.size // 2]
    b2_np, ls2, s2_init, a2_list = [], [], [], []
    for sb, hh, y in zip(subs, h_np, y2):
        f2 = np.asarray(
            sb.finv if sb.finv_ch2 is None else sb.finv_ch2, np.float64
        )
        a2 = 1.0
        if p.variance_model == "law":
            est = estimate_photon_scale(y, f2, deattenuate=True)
            if math.isfinite(est) and est > 0:
                a2 = float(est)
        a2_list.append(a2)
        bb = initial_baseline(y, p, min_baseline=_trial_min_baseline(p, a2))
        b2_np.append(bb)
        c2 = 1e-3 * (a2 * a2) if p.variance_model == "law" else 1.0
        if p.ls_mode == "wls":
            ls_i, st_i = _deconvolved_wls_init(
                hh, y, bb, f2, a2, c2, p.tau2_frames, k2_peak
            )
        else:
            ls_i = _lstsq(hh, y - bb)
            st_i = ls_i
        ls2.append(ls_i)
        s2_init.append(st_i)
    b2 = bt.pixels_frames(b2_np, 1.0)
    start = bt.sources_frames(s2_init)
    w2 = bt.w if bt.w2 is None else bt.w2
    a2_t = torch.tensor(
        [[[a]] for a in a2_list], dtype=bt.dt, device=bt.dev
    )
    a2_sq = a2_t * a2_t

    def s0_ch2_fn(tp):
        """Variance denominator for channel 2."""
        if p.variance_model == "legacy":
            return tp + 1
        return torch.maximum(
            a2_t * tp.clamp_min(0.0) + 1e-3 * a2_sq, 1e-8 * a2_sq
        )

    s0_2 = s0_ch2_fn(b2) if p.activity_variance == "fixed" else None
    kern2_sq = TimeKernel(k2 * k2)
    obs2 = _observable_frames(
        kern2_sq, h, w2, s0_2 if p.variance_model == "law" else None
    )
    free2 = bt.src_ok.expand_as(start) & obs2
    start = torch.where(free2, start, torch.zeros_like(start))
    lam2 = (
        _noise_penalty(
            bt, z2, h, b2, k2, s0_2, w=w2, force_measured=True
        )
        if p.lam_z > 0
        else p.lam
    )
    t0 = time.perf_counter()
    s2, fit = fit_activity(
        z2, h, b2, k2, w2, lam2, start, s0=s0_2, free=free2,
        **opt.fit_options("activity_ch2"),
    )
    _note(info, "activity_ch2", fit, time.perf_counter() - t0)
    s2 = _debias(
        bt,
        z2,
        h,
        b2,
        k2,
        s2,
        info,
        "debias_ch2",
        lam=lam2,
        w=w2,
        s0_override=s0_ch2_fn,
        var_a=a2_t,
    )
    return b2_np, ls2, s2


def _solve_batch(
    subs: list[Subproblem], params: SolverParams, opt: SolverOptions
) -> list[SubproblemResult]:
    """Run extractSources for subproblems with equal frames and channels.

    Returns
    -------
    list of SubproblemResult
        One result per subproblem, in order.

    Raises
    ------
    ValueError
        If a subproblem has other than one or two channels or data the fits cannot weigh.
    """
    n_ch = subs[0].y.shape[0]
    if n_ch not in (1, 2):
        raise ValueError(
            "the solver fits the activity channel and at most one more; "
            f"a subproblem has {n_ch} channels"
        )
    p = params
    mode = p.baseline_mode
    for sb in subs:
        _check_data(sb, mode)
    bt = _Batch(subs, params, opt)
    info = [{} for _ in subs]
    y1 = [np.asarray(s.y[0], np.float64) for s in subs]
    finv = [np.asarray(s.finv, np.float64) for s in subs]
    k = bt.tensor(p.k)
    kern = TimeKernel(k)
    kern_sq = TimeKernel(k * k)

    # starting values
    t0 = time.perf_counter()
    g_np = [conv_operator(sb.sel, p.hfilter) for sb in subs]
    if p.consistent_init:
        init = [
            initial_footprints(
                sb.sel,
                sb.sources_rc,
                p.sigma_px,
                p.valid_kernel,
                sources_rc_sub=sb.sources_rc_sub,
                g=gi,
            )
            for sb, gi in zip(subs, g_np)
        ]
    else:
        init = [
            initial_footprints(
                sb.sel, sb.sources_rc, p.sigma_px, p.valid_kernel
            )
            for sb in subs
        ]
    min_b_list = [_trial_min_baseline(p, a) for a in bt.var_a_np]
    b_ext = None
    if mode == "fit":
        b_np = [
            initial_baseline(y, p, min_baseline=mb)
            for y, mb in zip(y1, min_b_list)
        ]
    else:
        b_ext = [
            np.fmax(mb, np.asarray(s.baseline, np.float64))
            for s, mb in zip(subs, min_b_list)
        ]
        b_np = [b.copy() for b in b_ext]
    k_peak = p.k[p.k.size // 2]
    s_np = []
    for idx_i, ((_, h0, _), y, b0) in enumerate(zip(init, y1, b_np)):
        if p.ls_mode == "wls" or p.consistent_init:
            _, ev0 = _deconvolved_wls_init(
                h0,
                y,
                b0,
                finv[idx_i],
                bt.var_a_np[idx_i],
                bt.var_c_np[idx_i],
                p.tau_frames,
                k_peak,
            )
            s_np.append(ev0)
        else:
            ls = _lstsq(h0, y - b0)
            prev = np.concatenate([np.zeros((ls.shape[0], 1)), ls[:, :-1]], 1)
            s_np.append(np.fmax(0, ls - prev) / k_peak)
    z = bt.pixels_frames(y1, 0.0)
    b = bt.pixels_frames(b_np, 1.0)
    hs = bt.pixels_sources([i[0] for i in init])
    h = bt.pixels_sources([i[1] for i in init])
    valid = bt.pixels_sources([i[2] for i in init], dtype=torch.bool)
    s = bt.sources_frames(s_np)
    g = torch.zeros((bt.n, bt.p_max, bt.p_max), dtype=bt.dt, device=bt.dev)
    for i, gi in enumerate(g_np):
        g[i, : gi.shape[0], : gi.shape[0]] = bt.tensor(gi.toarray())
    operators = [
        surround_operators(sb.sel, p) if mode in ("fit", "fit_from") else None for sb in subs
    ]
    for d in info:
        d["init_seconds"] = (time.perf_counter() - t0) / bt.n

    snr = [None] * bt.n
    h_cur_np = [i[1] for i in init]
    use_obs_mask = p.lam_per_frame or p.ls_mode == "wls"
    for outer in range(1, p.nmf_iter + 1):
        t0 = time.perf_counter()
        x_prev = None if outer == 1 else kern.conv(s)
        s0_b = bt.model_s0(b) if p.activity_variance == "fixed" else None
        s0a = None
        if p.activity_variance == "fixed":
            s0a = s0_b if outer == 1 else bt.model_s0(h @ x_prev + b)
        free = bt.src_ok.expand_as(s)
        if use_obs_mask:
            obs_ok = _observable_frames(
                kern_sq,
                h,
                bt.w,
                s0_b if p.variance_model == "law" else None,
            )
            free = free & obs_ok
            s = torch.where(free, s, torch.zeros_like(s))
        name = f"activity{outer}"
        opts = opt.fit_options(name)
        lam = p.lam
        if p.lam_z > 0:
            lam = _noise_penalty(
                bt,
                z,
                h,
                b,
                k,
                s0a,
                x_prev=x_prev,
                s0_cov=s0_b,
                h_np=h_cur_np,
                tau_frames=p.tau_frames,
            )
        s, fit = fit_activity(
            z, h, b, k, bt.w, lam, s, s0=s0a, free=free, **opts
        )
        _note(info, name, fit, time.perf_counter() - t0)
        x = kern.conv(s)
        if outer == p.nmf_iter:
            break
        t0 = time.perf_counter()
        x_thr = []
        for i in range(bt.n):
            nsrc = bt.n_src[i]
            xi = bt.member(x, i, nsrc)
            hi = h_cur_np[i]
            pvar_i = (
                _pixel_prior_var(
                    finv[i], b_np[i], bt.var_a_np[i], bt.var_c_np[i]
                )
                if p.variance_model == "law"
                else None
            )
            _, noise, _ = activity_noise(
                y1[i],
                finv[i],
                b_np[i],
                hi,
                xi,
                p.tau_frames,
                p.snr_mode,
                pixel_var=pvar_i,
            )
            if p.skip_activity_floor:
                xt = np.fmax(0, xi - noise[:, None])
            else:
                floor = compute_floor(xi, p.denoise_window, p.baseline_window)
                xt = np.fmax(0, xi - floor - noise[:, None])
            s0_var_i = (
                finv[i]
                * np.maximum(
                    bt.var_a_np[i] * np.maximum(b_np[i] + hi @ xt, 0.0)
                    + bt.var_c_np[i],
                    1e-8 * bt.var_a_np[i] * bt.var_a_np[i],
                )
                if p.variance_model == "law"
                else None
            )
            b_np[i] = _baseline_step(
                b_np[i],
                None if b_ext is None else b_ext[i],
                (y1[i], xt, hi, finv[i]),
                subs[i].sel,
                p,
                operators[i],
                info[i],
                s0_var=s0_var_i,
                min_baseline=min_b_list[i],
            )
            x_thr.append(xt)
        b = bt.pixels_frames(b_np, 1.0)
        for d in info:
            d[f"baseline{outer}_seconds"] = (time.perf_counter() - t0) / bt.n
        t0 = time.perf_counter()
        name = f"footprints{outer}"
        opts = opt.fit_options(name)
        x_t = bt.sources_frames(x_thr)
        s0 = None
        if p.footprint_variance == "fixed":
            s0 = bt.model_s0((g @ hs) @ x_t + b)
        hs, fit = fit_footprints(z, x_t, b, g, bt.w, hs, valid, s0=s0, **opts)
        _note(info, name, fit, time.perf_counter() - t0)
        h = g @ hs
        norm = h.sum(1, keepdim=True)
        norm = torch.where(norm > 0, norm, torch.ones_like(norm))
        h, hs = h / norm, hs / norm
        s = s * norm.transpose(1, 2)
        h_cur_np = [
            bt.member(h, i, bt.n_px[i], bt.n_src[i]) for i in range(bt.n)
        ]

    if torch.is_tensor(lam):
        lam_mean = lam.mean(dim=-1)
        for i in range(bt.n):
            info[i]["lam"] = bt.member(lam_mean, i, bt.n_src[i]).tolist()

    # the share phi of the last activity fit's penalty (per source with
    # lam_z)
    s = _debias(bt, z, h, b, k, s, info, "debias", lam)
    x = kern.conv(s)

    results = []
    y2 = b2_np = ls2 = None
    if n_ch > 1:
        y2 = [np.asarray(sb.y[1], np.float64) for sb in subs]
    h_np = [bt.member(h, i, bt.n_px[i], bt.n_src[i]) for i in range(bt.n)]
    ls1 = []
    use_wls_ls = p.ls_mode == "wls"
    for i in range(bt.n):
        xi = bt.member(x, i, bt.n_src[i])
        pvar_i = (
            _pixel_prior_var(
                finv[i], b_np[i], bt.var_a_np[i], bt.var_c_np[i]
            )
            if p.variance_model == "law"
            else None
        )
        if use_wls_ls:
            _, _, snr[i], (wls_z, _) = activity_noise(
                y1[i],
                finv[i],
                b_np[i],
                h_np[i],
                xi,
                p.tau_frames,
                p.snr_mode,
                pixel_var=pvar_i,
                return_wls=True,
            )
            ls1.append(wls_z)
        else:
            _, _, snr[i] = activity_noise(
                y1[i],
                finv[i],
                b_np[i],
                h_np[i],
                xi,
                p.tau_frames,
                p.snr_mode,
                pixel_var=pvar_i,
            )
            ls1.append(_lstsq(h_np[i], y1[i] - b_np[i]))
        snr[i] = np.real(snr[i])

    s2 = None
    if n_ch > 1:
        b2_np, ls2, s2 = _fit_channel2(bt, subs, h, h_np, y2, info)

    for i in range(bt.n):
        nsrc = bt.n_src[i]
        ev = [bt.member(s, i, nsrc)]
        ls = [ls1[i]]
        base = [b_np[i]]
        if n_ch > 1:
            ev.append(bt.member(s2, i, nsrc))
            ls.append(ls2[i])
            base.append(b2_np[i])
        results.append(
            SubproblemResult(
                footprints=h_np[i],
                events=np.stack(ev),
                ls=np.stack(ls),
                f0=np.stack([source_f0(h_np[i], bb) for bb in base]),
                snr=snr[i],
                baseline=np.stack(base) if opt.keep_baseline else None,
                info=info[i],
                f0_image=_f0_image(base, subs[i].f0_frames),
                f0_core=np.stack([source_core_f0(h_np[i], bb, *subs[i].coords) for bb in base]),
            )
        )
    return results


def _f0_image(base: list, frames: np.ndarray | None) -> np.ndarray | None:
    """Average each channel's final baseline over frames.

    Averages each channel's final baseline (pixels x frames) over
    frames (channels x pixels); None without frames.

    Returns
    -------
    np.ndarray or None
        The channels x pixels image, NaN where no frame is kept; None if frames is None.

    Raises
    ------
    ValueError
        If frames does not have one entry per frame of the baseline.
    """
    if frames is None:
        return None
    frames = np.asarray(frames, dtype=bool).ravel()
    n_t = np.asarray(base[0]).shape[1]
    if frames.size != n_t:
        raise ValueError(f"f0_frames has {frames.size} frames; the subproblem has {n_t}")
    if not frames.any():
        return np.full((len(base), np.asarray(base[0]).shape[0]), np.nan)
    return np.stack([np.asarray(b, dtype=np.float64)[:, frames].mean(axis=1) for b in base])


def solve_subproblems(
    subs: list[Subproblem],
    params: SolverParams,
    options: SolverOptions | None = None,
) -> list[SubproblemResult]:
    """Solve subproblems, batching those of equal length.

    Subproblems with the same number of frames and channels are padded to
    a common number of pixels and sources and fitted together, in batches
    of at most options.batch_bytes of padded data, formed in order of
    size so that little is padded. Results agree with those of single
    solves within the fits' tolerance, not bit for bit.

    Returns
    -------
    list of SubproblemResult
        One result per subproblem, in the order of subs.
    """
    opt = options or SolverOptions()
    itemsize = 8 if opt.dtype == "float64" else 4
    limit = opt.batch_bytes
    if limit is None:
        limit = 0.0 if torch.device(opt.device).type == "cpu" else 2e8
    results: list = [None] * len(subs)
    groups: dict = {}
    for i, sb in enumerate(subs):
        groups.setdefault((sb.n_frames, sb.y.shape[0]), []).append(i)
    for idx in groups.values():
        idx = sorted(idx, key=lambda i: (subs[i].n_pixels, subs[i].n_sources))
        start = 0
        while start < len(idx):
            stop = start + 1
            while stop < len(idx):
                # sorted by size: the candidate is the batch's largest
                n_px = subs[idx[stop]].n_pixels
                per_member = n_px * subs[idx[stop]].n_frames + 4 * n_px**2
                if (stop - start + 1) * per_member * itemsize > limit:
                    break
                stop += 1
            chunk = idx[start:stop]
            out = _solve_batch([subs[i] for i in chunk], params, opt)
            for i, r in zip(chunk, out):
                results[i] = r
            start = stop
    return results


def solve_subproblem(
    sub: Subproblem,
    params: SolverParams,
    options: SolverOptions | None = None,
) -> SubproblemResult:
    """Solve one subproblem (MATLAB's extractSubproblem).

    Returns
    -------
    SubproblemResult
        The subproblem's result.
    """
    return solve_subproblems([sub], params, options)[0]


@dataclass
class TrialResult:
    """A trial's sources, assembled from its subproblems.

    In movie units (the solver's outputs times the photon scale), as
    MATLAB's assembleResults returns them. NaN where no subproblem
    covers a pixel or source.

    Attributes
    ----------
    footprints : ndarray of float32, shape (pixels, sources)
        Over the trial's selected pixels, in column-major order.
    events, ls, f0 : ndarray of shape (channels, sources, frames)
    snr : ndarray of shape (sources,)
    f0_image : ndarray of shape (channels, pixels) or None
        Each selected pixel's final baseline averaged over the trial's
        kept frames: the mean over the subproblems that hold the pixel
        (NaN where none does); None when the subproblems have no F0
        images.
    f0_core : ndarray of shape (channels, sources, frames) or None
        Each source's core baseline in footprint units
        (:attr:`SubproblemResult.f0_core`); None when a subproblem has
        none (results written before it existed).
    """

    footprints: np.ndarray
    events: np.ndarray
    ls: np.ndarray
    f0: np.ndarray
    snr: np.ndarray
    f0_image: np.ndarray | None = None
    f0_core: np.ndarray | None = None


def _check_placement(index: np.ndarray, count: int, size: int, what: str) -> None:
    """Reject indices that would put results in the wrong place.

    Raises
    ------
    ValueError
        If index does not hold count unique values in 0..size - 1.
    """
    index = np.asarray(index)
    if index.shape != (count,):
        raise ValueError(f"a subproblem has {count} {what} and {index.size} indices for them")
    if index.size and (index.min() < 0 or index.max() >= size):
        raise ValueError(
            f"a subproblem's {what} indices must lie in 0..{size - 1}; "
            f"they span {index.min()}..{index.max()}"
        )
    if np.unique(index).size != index.size:
        raise ValueError(f"a subproblem's {what} indices repeat")


def check_result(
    pixels: np.ndarray | None,
    sources: np.ndarray | None,
    shapes: dict,
    n_pixels: int,
    n_sources: int,
    want_ct: tuple,
) -> None:
    """Reject a subproblem's result that :func:`assemble_results` cannot put in place.

    Parameters
    ----------
    pixels, sources : ndarray or None
        The subproblem's placement.
    shapes : dict
        The shapes of the result's footprints, events, ls,
        f0 and snr (the shapes only, so that a results file can be
        checked without reading its traces), and optionally f0_core
        (missing or None: the result has none).
    n_pixels, n_sources : int
        The trial's pixels and sources.
    want_ct : tuple
        The trial's (channels, frames).

    Raises
    ------
    ValueError
        As :func:`assemble_results` does.
    """
    if pixels is None or sources is None:
        raise ValueError("a subproblem needs its pixels and sources to be assembled")
    _check_placement(pixels, shapes["footprints"][0], n_pixels, "pixels")
    n_src = shapes["footprints"][1]
    _check_placement(sources, n_src, n_sources, "sources")
    want = (want_ct[0], n_src, want_ct[1])
    for name in ("events", "ls", "f0", "f0_core"):
        if shapes.get(name) is None and name == "f0_core":
            continue
        if shapes[name] != want:
            raise ValueError(
                f"a result's {name} are {shapes[name]}; the "
                f"trial's channels and frames and its sources give {want}"
            )
    if shapes["snr"] != want[1:2]:
        raise ValueError("a result needs one SNR per source")


def check_f0_image(shape: tuple, n_ch: int, n_px: int) -> None:
    """Reject a subproblem's F0 image of shape that is not its channels by its pixels.

    As :func:`assemble_results` does.

    Raises
    ------
    ValueError
        If shape is not (n_ch, n_px).
    """
    if shape != (n_ch, n_px):
        raise ValueError(
            f"a result's f0_image is {shape}; its channels and pixels give {(n_ch, n_px)}"
        )


def check_discard(n_discard: int, n_frames: int) -> None:
    """Reject a discard mask of n_discard frames for a trial of n_frames.

    As :func:`process_result` does.

    Raises
    ------
    ValueError
        If n_discard is not n_frames.
    """
    if n_discard != n_frames:
        raise ValueError(f"discard has {n_discard} frames; the trial has {n_frames}")


def assemble_results(
    subs: list[Subproblem],
    results: list[SubproblemResult],
    n_pixels: int,
    n_sources: int,
    photon_scale: float,
) -> TrialResult:
    """Put a trial's subproblem results together (assembleResults).

    Each subproblem's pixels and sources say where its footprints
    and traces go. Footprints and SNR do not depend on the scale; events,
    least squares and F0 go back to movie units. The F0 images of
    subproblems that share a pixel are averaged (in network gain modes
    each has its own gain there); there is a trial F0 image only when
    every subproblem has one, and core baselines (f0_core) only when
    every subproblem has them.

    Returns
    -------
    TrialResult
        The trial's footprints, events, least squares, F0 and SNR, in movie units.

    Raises
    ------
    ValueError
        If the subproblems and results do not pair up, or a result cannot be placed.
    """
    if len(subs) != len(results) or not results:
        raise ValueError(
            f"{len(subs)} subproblems and {len(results)} results: one "
            "result per subproblem is needed, and at least one"
        )
    n_ch, _, n_t = results[0].events.shape
    h = np.full((n_pixels, n_sources), np.nan, dtype=np.float32)
    shape = (n_ch, n_sources, n_t)
    ev, ls, f0 = (np.full(shape, np.nan) for _ in range(3))
    snr = np.full(n_sources, np.nan)
    with_image = all(r.f0_image is not None for r in results)
    with_core = all(r.f0_core is not None for r in results)
    f0_core = np.full(shape, np.nan) if with_core else None
    img_sum = np.zeros((n_ch, n_pixels))
    img_n = np.zeros(n_pixels)
    for sb, r in zip(subs, results):
        shapes = {name: getattr(r, name).shape for name in ("footprints", "events", "ls", "f0")}
        shapes["snr"] = np.shape(r.snr)
        if with_core:
            shapes["f0_core"] = np.shape(r.f0_core)
        check_result(sb.pixels, sb.sources, shapes, n_pixels, n_sources, (n_ch, n_t))
        h[np.ix_(sb.pixels, sb.sources)] = r.footprints
        ev[:, sb.sources] = r.events
        ls[:, sb.sources] = r.ls
        f0[:, sb.sources] = r.f0
        if with_core:
            f0_core[:, sb.sources] = r.f0_core
        snr[sb.sources] = r.snr
        if with_image:
            img = np.asarray(r.f0_image, dtype=np.float64)
            check_f0_image(img.shape, n_ch, r.footprints.shape[0])
            img_sum[:, sb.pixels] += img
            img_n[sb.pixels] += 1
    image = None
    if with_image:
        with np.errstate(invalid="ignore", divide="ignore"):
            image = np.where(img_n > 0, img_sum / img_n, np.nan) * photon_scale
    return TrialResult(
        footprints=h,
        events=ev * photon_scale,
        ls=ls * photon_scale,
        f0=f0 * photon_scale,
        snr=snr,
        f0_image=image,
        f0_core=None if f0_core is None else f0_core * photon_scale,
    )


@dataclass
class TrialActivity:
    """A trial's outputs as SILo stores them (MATLAB's processResult).

    Attributes
    ----------
    footprints : ndarray of shape (pixels, sources)
    events, denoised, ls : ndarray of shape (channels, sources, frames)
        NaN at the discarded frames (in legacy mode channel 2's events
        keep their values, as in MATLAB; in principled mode all channels
        are blanked).
    f0 : ndarray of shape (channels, sources, frames)
    snr : ndarray of shape (sources,)
    f0_image : ndarray of shape (channels, pixels) or None
        As :attr:`TrialResult.f0_image`.
    f0_core : ndarray of shape (channels, sources, frames) or None
        As :attr:`TrialResult.f0_core` (not blanked, as f0).
    """

    footprints: np.ndarray
    events: np.ndarray
    denoised: np.ndarray
    ls: np.ndarray
    f0: np.ndarray
    snr: np.ndarray
    f0_image: np.ndarray | None = None
    f0_core: np.ndarray | None = None


def conv_same(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Apply MATLAB convn(x, k, 'same') along the last axis (k of odd length).

    Returns
    -------
    np.ndarray
        The convolution, of the shape of x.
    """
    x = np.asarray(x, dtype=np.float64)
    c, n = len(k) // 2, x.shape[-1]
    rows = x.reshape(-1, n)
    out = np.stack([np.convolve(row, k)[c : c + n] for row in rows])
    return out.reshape(x.shape)


def process_result(trial: TrialResult, params: SolverParams, discard: np.ndarray) -> TrialActivity:
    """Compute a trial's activity traces (processResult).

    The denoised activity is the events convolved with the kernel (channel
    2 with its own); events, denoised activity and least squares are NaN
    at the discarded frames. In legacy mode channel 2's events keep their
    values, as in MATLAB; under ``variance_model='law'`` or
    ``ls_mode='wls'`` discarded frames are NaN across all channels.

    Returns
    -------
    TrialActivity
        The trial's outputs as SILo stores them.
    """
    discard = np.asarray(discard, dtype=bool).ravel()
    check_discard(discard.size, trial.events.shape[2])
    denoised = np.empty_like(trial.events)
    denoised[0] = conv_same(trial.events[0], params.k)
    for ch in range(1, trial.events.shape[0]):
        denoised[ch] = conv_same(trial.events[ch], params.k2)
    events, ls = trial.events.copy(), trial.ls.copy()
    if params.variance_model == "law" or params.ls_mode == "wls":
        events[:, :, discard] = np.nan
    else:
        events[0][:, discard] = np.nan
    denoised[:, :, discard] = np.nan
    ls[:, :, discard] = np.nan
    return TrialActivity(
        footprints=trial.footprints,
        events=events,
        denoised=denoised,
        ls=ls,
        f0=trial.f0,
        snr=trial.snr,
        f0_image=trial.f0_image,
        f0_core=trial.f0_core,
    )
