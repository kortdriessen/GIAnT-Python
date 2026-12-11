"""Spots: sets of nearby sources that may represent one object.

SILo can give one spot of the activity image several sources. On injected
ground truth (GIAnT-Python#51) this happens for three kinds of objects:

* one compact source cut in two: the parts share their events (their event
  trains correlate);
* a continuum, an object whose events occur at varying positions (for
  example over a spine head or a stretch of dendrite): the parts fire
  independently, and the events' positions form one cloud wider than a
  point source's;
* two sources close together that fire independently: from about 2 px
  apart the events' positions form two clusters; closer than about 1.5 px
  they cannot be told from a continuum.

This module labels each spot (sources linked within link_px) from two
tests, without changing the sources or their traces:

1. the correlation of the sources' event trains (:func:`event_train_corr`);
2. the event test: single events of the spot localized in the registered
   movie minus its baseline (:func:`localize_events`), and a mixture of
   Gaussians fitted to their positions with each event's own error
   (:func:`mixture_fit`, an extreme-deconvolution fit with a broad
   component for mislocalized events): the number of components K by
   BIC, the intrinsic spread of the events' cloud (its major SD with the
   errors removed), and the power to find K >= 2 were the spot's
   sources separate points (:func:`separation_power`).

Labels (:data:`LABELS`), in this order of precedence:

* 'single': one source;
* 'close_pair': K >= 2, the events form separate clusters (sources
  about 2 px apart or more that fire independently);
* 'merge': one source cut in two, which analyses may merge: the sources'
  event trains correlate at split_corr or more, or the events form one
  cloud no wider than compact_px (a point source's);
* 'continuum': K = 1 although the test had at least min_power to
  see the sources as separate points: one extended object whose events
  occur at varying positions, or sources closer than about 1.5 px. SILo's
  several sources describe where the events fall and help to fit the movie;
  an analysis may merge their traces;
* 'undecided': too few strong events, or too little power.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

LABELS = ("single", "close_pair", "merge", "continuum", "undecided")
_MAD = 1.4826

# position error model of single events, calibrated on injected point
# sources (GFP session 847983, events with SNR >= 6): SD^2 = (k * fit SE)^2
# + floor^2 per axis
ERROR_K = 0.60
ERROR_FLOOR_PX = 0.40
# the broad component that takes mislocalized events (px^2)
OUTLIER_VAR = 4.0
MIN_FIT_EVENTS = 5  # fewest events a cloud's mixture fit takes


@dataclass
class SpotSettings:
    """Settings of the spot annotation.

    Attributes
    ----------
    link_px : float
        Sources whose centroids lie within this distance belong to one spot
        (single linkage).
    split_corr : float
        Event-train correlation from which a spot's sources count as one
        source cut in two.
    min_snr : float
        Events of the event test: peaks of the spot's two-frame trace at
        least this many robust SDs high.
    min_events : int
        Events needed for the event test.
    min_power : float
        Power needed to call a spot with one event cluster a continuum.
    compact_px : float
        Intrinsic major SD (px) up to which one event cloud counts as one
        point source (injected point sources: 0.23-0.41 px; continua of
        radius 1-1.5 px: 0.45-0.8 px).
    bic_margin : float
        BIC difference that separate clusters need (6: strong evidence;
        injected single sources and continua never came below +6).
    trim_px : float
        Events farther than this beyond the spot's sources are left out.
    sigma_px : float
        Width of the Gaussian fitted to each event's image.
    n_sim : int
        Simulations of the power estimate.
    """

    link_px: float = 2.5
    split_corr: float = 0.3
    min_snr: float = 6.0
    min_events: int = 15
    min_power: float = 0.8
    compact_px: float = 0.45
    bic_margin: float = 6.0
    trim_px: float = 1.5
    sigma_px: float = 1.4
    n_sim: int = 20

    def to_dict(self) -> dict:
        """Return the settings as a dict.

        Returns
        -------
        dict
            Each settings field by name.
        """
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def link_groups(rc: np.ndarray, link_px: float) -> np.ndarray:
    """Spot of each position.

    Zero-based ids, single linkage within link_px; ids in order of the
    groups' first member.

    Returns
    -------
    np.ndarray
        The zero-based spot id of each position (int64); a position that is not finite
        forms a spot of its own.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
    n = rc.shape[0]
    lab = -np.ones(n, dtype=np.int64)
    ok = np.flatnonzero(np.isfinite(rc).all(1))
    g = 0
    if ok.size:
        pairs = cKDTree(rc[ok]).query_pairs(link_px, output_type="ndarray")
        adj = coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
            shape=(ok.size, ok.size),
        )
        _, comp = connected_components(adj, directed=False)
        # number the groups in the order of their first member
        _, first = np.unique(comp, return_index=True)
        order = np.argsort(first, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        lab[ok] = rank[comp]
        g = order.size
    for i in np.flatnonzero(lab < 0):  # sources without a position: alone
        lab[i] = g
        g += 1
    return lab


def event_train_corr(events: np.ndarray) -> float:
    """Mean pairwise correlation of event trains (sources, frames).

    Each train is smoothed over 3 frames (NaN as 0); NaN for fewer than two
    trains.

    Returns
    -------
    float
        The mean correlation over all pairs of trains; NaN for fewer than two trains.
    """
    ev = np.nan_to_num(np.asarray(events, dtype=np.float64))
    if ev.ndim != 2 or ev.shape[0] < 2:
        return float("nan")
    k = np.ones(3)
    sm = np.stack([np.convolve(v, k, mode="same") for v in ev])
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = np.corrcoef(sm)
    iu = np.triu_indices(ev.shape[0], 1)
    return float(np.nanmean(cc[iu])) if np.isfinite(cc[iu]).any() else float("nan")


def robust_sd(x: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """MAD-based SD, NaN left out.

    Returns
    -------
    np.ndarray or float
        The robust SD of x, along axis when given.
    """
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return _MAD * np.nanmedian(np.abs(x - med), axis=axis)


def _fit_event(
    img: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
    sd: np.ndarray,
    r0: float,
    c0: float,
    sigma: float,
    radius: float,
) -> tuple[float, float, float, float, float] | None:
    """Weighted fit of A G(r, c; sigma) + b to one event image.

    Returns the position, its standard errors and the amplitude, or None.

    Returns
    -------
    tuple[float, float, float, float, float] or None
        The fitted row and column, their standard errors (row, column) and the amplitude;
        None when the fit is not possible.
    """
    ok = np.isfinite(img) & np.isfinite(sd) & (sd > 0)
    if ok.sum() < 8:
        return None
    y, r, c, w = img[ok], rr[ok], cc[ok], 1.0 / sd[ok]

    def res(p: np.ndarray) -> np.ndarray:
        """Weighted residuals at parameters p.

        Returns
        -------
        np.ndarray
            The weighted differences between the model and the image at the valid pixels.
        """
        a, pr, pc, b = p
        g = np.exp(-((r - pr) ** 2 + (c - pc) ** 2) / (2 * sigma**2))
        return (a * g + b - y) * w

    a0 = max(float(np.nanmax(y) - np.nanmedian(y)), 1e-6)
    lo = [0.0, r0 - radius, c0 - radius, -np.inf]
    hi = [np.inf, r0 + radius, c0 + radius, np.inf]
    try:
        f = least_squares(res, [a0, r0, c0, float(np.nanmedian(y))], bounds=(lo, hi))
    except ValueError:
        return None
    dof = max(int(ok.sum()) - 4, 1)
    chi2 = float(np.sum(f.fun**2)) / dof
    try:
        cov = np.linalg.inv(f.jac.T @ f.jac) * max(chi2, 1.0)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return None
    return f.x[1], f.x[2], se[1], se[2], f.x[0]


def localize_events(
    x: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
    center: tuple,
    radius: float,
    settings: SpotSettings,
    weight_sd: float = 1.5,
    n_frames: int = 2,
) -> dict:
    """Single events of a spot in one trial, in the trial's frame.

    Parameters
    ----------
    x : ndarray of shape (frames, pixels)
        The movie minus its baseline at the spot's pixels (NaN at discarded
        frames and missing samples).
    rr, cc : ndarray of shape (pixels,)
        The pixels' rows and columns in the trial's registered image.
    center : (float, float)
        The spot's centre in the trial's image.
    radius : float
        Fitted positions are kept within this distance of the centre.
    settings : SpotSettings
    weight_sd, n_frames
        The spot trace's Gaussian weights (px) and the frames of each
        event's image.

    Returns
    -------
    dict of arrays frame, snr, r, c, se_r, se_c (one entry per event).
    """
    with warnings.catch_warnings():
        # all-NaN pixels and frames (discards, pixels outside the image)
        warnings.simplefilter("ignore", RuntimeWarning)
        return _localize(x, rr, cc, center, radius, settings, weight_sd, n_frames)


def _localize(
    x: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
    center: tuple[float, float],
    radius: float,
    settings: SpotSettings,
    weight_sd: float,
    n_frames: int,
) -> dict[str, np.ndarray]:
    """:func:`localize_events` itself.

    Returns
    -------
    dict[str, np.ndarray]
        As for :func:`localize_events`: frame, snr, r, c, se_r, se_c, one entry per event.
    """
    out = {k: [] for k in ("frame", "snr", "r", "c", "se_r", "se_c")}
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < n_frames + 2 or x.shape[1] < 9:
        return {k: np.asarray(v) for k, v in out.items()}
    d2 = (rr - center[0]) ** 2 + (cc - center[1]) ** 2
    w = np.exp(-d2 / (2 * weight_sd**2))
    good = np.isfinite(x)
    trace = np.where(good, x, 0.0) @ w / np.maximum(good.astype(float) @ w, 1e-12)
    trace[good.sum(1) < 0.5 * x.shape[1]] = np.nan
    n = len(trace) - n_frames + 1
    y = sum(trace[k : k + n] for k in range(n_frames))
    sd = robust_sd(y)
    if not np.isfinite(sd) or sd <= 0:
        return {k: np.asarray(v) for k, v in out.items()}
    z = np.nan_to_num(y / sd, nan=-np.inf)
    peak = (
        np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]) & (z[1:-1] > settings.min_snr)) + 1
    )
    taken: list = []
    for i in peak[np.argsort(-z[peak], kind="stable")]:
        if all(abs(i - j) >= 3 for j in taken):
            taken.append(int(i))
    xs = sum(x[k : k + n] for k in range(n_frames))
    px_sd = robust_sd(xs, axis=0) / n_frames
    for i in sorted(taken):
        with np.errstate(invalid="ignore"):
            img = np.nanmean(x[i : i + n_frames], 0)
        fit = _fit_event(img, rr, cc, px_sd, center[0], center[1], settings.sigma_px, radius)
        if fit is None:
            continue
        r, c, se_r, se_c, _ = fit
        for k, v in zip(out, (i, float(z[i]), r, c, se_r, se_c)):
            out[k].append(v)
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


# ------------------------------------------------------------ mixture fit


def _logn(x: np.ndarray, mu: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``log N(x | mu, T)`` and T^-1 for (n, 2) points, (n, 2, 2) T.

    Returns
    -------
    log_density : np.ndarray
        The log of the normal density of each point, shape (n,).
    inv : np.ndarray
        The inverse of each T, shape (n, 2, 2).
    """
    d = x - mu
    det = T[:, 0, 0] * T[:, 1, 1] - T[:, 0, 1] * T[:, 1, 0]
    inv = np.empty_like(T)
    inv[:, 0, 0], inv[:, 1, 1] = T[:, 1, 1] / det, T[:, 0, 0] / det
    inv[:, 0, 1], inv[:, 1, 0] = -T[:, 0, 1] / det, -T[:, 1, 0] / det
    m = np.einsum("ni,nij,nj->n", d, inv, d)
    return -0.5 * (m + np.log(det) + 2 * np.log(2 * np.pi)), inv


def error_cov(se_r: ArrayLike, se_c: ArrayLike) -> np.ndarray:
    """Each event's position error covariance (n, 2, 2).

    From the fit's standard errors (:data:`ERROR_K`, :data:`ERROR_FLOOR_PX`).

    Returns
    -------
    np.ndarray
        Diagonal covariance matrices of the row and column errors, shape (n, 2, 2).
    """
    se = np.c_[np.asarray(se_r, float), np.asarray(se_c, float)]
    se = np.where(np.isfinite(se), se, 1.0)
    v = (ERROR_K * se) ** 2 + ERROR_FLOOR_PX**2
    S = np.zeros((se.shape[0], 2, 2))
    S[:, 0, 0], S[:, 1, 1] = v[:, 0], v[:, 1]
    return S


@dataclass
class MixtureFit:
    """A K-component fit of event positions (plus the outlier component).

    Attributes
    ----------
    K : int
    loglik, bic : float
    weights : ndarray (K,)
    means : ndarray (K, 2)
    covs : ndarray (K, 2, 2)
        Each component's intrinsic covariance (the events' errors removed).
    outlier : float
        The outlier component's weight.
    """

    K: int
    loglik: float
    bic: float
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray
    outlier: float = 0.0


def _xd(
    x: np.ndarray,
    S: np.ndarray,
    K: int,
    center: ArrayLike,
    rng: np.random.Generator,
    n_init: int,
    iters: int,
    w: float = 1e-3,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Best of n_init extreme-deconvolution EM runs with K components.

    Plus the fixed outlier component at center.

    Returns
    -------
    loglik : float
        The log-likelihood of the best run.
    weights : np.ndarray
        The K components' weights.
    means : np.ndarray
        The K components' means, shape (K, 2).
    covs : np.ndarray
        The K components' intrinsic covariances, shape (K, 2, 2).
    outlier : float
        The outlier component's weight.
    """
    n = x.shape[0]
    lo_out, _ = _logn(x, np.asarray(center, float), OUTLIER_VAR * np.eye(2)[None] + S)
    best = None
    for _ in range(n_init):
        mu = x[rng.choice(n, K, replace=False)].copy()
        V = np.repeat(np.cov(x.T)[None] / K + w * np.eye(2), K, 0)
        al = np.full(K, 0.9 / K)
        a_out = 0.1
        ll_old = -np.inf
        for _ in range(iters):
            lq = np.empty((n, K + 1))
            invs = []
            for k in range(K):
                lq[:, k], inv = _logn(x, mu[k], V[k] + S)
                lq[:, k] += np.log(max(al[k], 1e-300))
                invs.append(inv)
            lq[:, K] = lo_out + np.log(max(a_out, 1e-300))
            mx = lq.max(1, keepdims=True)
            ll = float(np.sum(mx[:, 0] + np.log(np.exp(lq - mx).sum(1))))
            q = np.exp(lq - mx)
            q /= q.sum(1, keepdims=True)
            a_out = float(q[:, K].mean())
            for k in range(K):
                qk = q[:, k]
                sq = qk.sum()
                if sq < 1e-9:
                    continue
                VTi = np.einsum("ij,njk->nik", V[k], invs[k])
                b = mu[k] + np.einsum("nij,nj->ni", VTi, x - mu[k])
                B = V[k] - np.einsum("nij,jk->nik", VTi, V[k])
                al[k] = sq / n
                mu[k] = (qk[:, None] * b).sum(0) / sq
                db = b - mu[k]
                V[k] = (
                    np.einsum("n,ni,nj->ij", qk, db, db) + np.einsum("n,nij->ij", qk, B)
                ) / sq + w * np.eye(2)
            if ll - ll_old < 1e-6 * abs(ll):
                break
            ll_old = ll
        if best is None or ll > best[0]:
            best = (ll, al.copy(), mu.copy(), V.copy(), a_out)
    return best


def mixture_fit(
    x: np.ndarray,
    S: np.ndarray,
    center: ArrayLike,
    kmax: int = 3,
    n_init: int = 6,
    iters: int = 200,
    seed: int = 0,
    bic_margin: float = 0.0,
) -> tuple[MixtureFit, list[MixtureFit]]:
    """Fits with K = 1..kmax (at most one per 8 events).

    Returns the chosen fit and all fits: the one-component fit unless a fit
    with more components has a BIC lower by at least bic_margin, then the
    lowest.

    Parameters
    ----------
    x : ndarray (n, 2)
        Event positions.
    S : ndarray (n, 2, 2)
        Their error covariances (:func:`error_cov`).
    center : (float, float)
        Centre of the outlier component (the spot's centre).
    bic_margin : float
        BIC difference needed to prefer more than one component.

    Returns
    -------
    best : MixtureFit
        The chosen fit.
    fits : list[MixtureFit]
        The fits for K = 1 up to the largest K tried.
    """
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    fits = []
    for K in range(1, min(kmax, max(n // 8, 1)) + 1):
        ll, al, mu, V, a_out = _xd(x, S, K, center, rng, 1 if K == 1 else n_init, iters)
        p = 6 * K  # means, covariances, weights and the outlier weight
        fits.append(MixtureFit(K, ll, -2 * ll + p * np.log(n), al, mu, V, a_out))
    more = [f for f in fits[1:] if f.bic <= fits[0].bic - bic_margin]
    return (min(more, key=lambda f: f.bic) if more else fits[0]), fits


def bic_gain(fits: Sequence[MixtureFit]) -> float:
    """BIC of one component minus the lowest BIC with more.

    NaN without such a fit; positive values favour separate clusters.

    Returns
    -------
    float
        The BIC difference; NaN when fits has fewer than two fits.
    """
    if len(fits) < 2:
        return float("nan")
    return float(fits[0].bic - min(f.bic for f in fits[1:]))


def separation_power(
    points: ArrayLike,
    S: np.ndarray,
    outlier: float,
    center: ArrayLike,
    n_sim: int = 20,
    seed: int = 0,
    bic_margin: float = 0.0,
) -> float:
    """P(K >= 2, by BIC with bic_margin) for events drawn from point sources.

    Events are drawn equally from point sources at points with the events'
    own errors S and outlier share.

    Returns
    -------
    float
        The share of simulations in which K >= 2 was chosen; NaN with fewer than two points.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    n = S.shape[0]
    L = np.linalg.cholesky(S)
    hits = 0
    for _ in range(n_sim):
        lab = rng.integers(0, pts.shape[0], n)
        x = pts[lab] + np.einsum("nij,nj->ni", L, rng.standard_normal((n, 2)))
        out = rng.random(n) < outlier
        x[out] = np.asarray(center) + rng.standard_normal((int(out.sum()), 2)) * np.sqrt(
            OUTLIER_VAR
        )
        best, _ = mixture_fit(
            x,
            S,
            center,
            kmax=2,
            n_init=3,
            iters=150,
            seed=int(rng.integers(1 << 30)),
            bic_margin=bic_margin,
        )
        hits += best.K >= 2
    return hits / n_sim


@dataclass
class SpotResult:
    """One spot's annotation.

    Attributes
    ----------
    sources : ndarray of int
        The spot's sources (zero-based indices of the kept sources).
    label : str
        One of :data:`LABELS`.
    event_corr : float
    n_events : int
        Events of the event test (0 when it did not run).
    K : int
        Components of the event test's fit (0 when it did not run).
    power : float
        Power to see the sources as separate points (NaN when not run).
    cloud_major, cloud_minor : float
        Intrinsic SDs (px) of the one-component fit along its axes.
    bic_gain : float
        BIC of one component minus the lowest with more (:func:`bic_gain`).
    center : ndarray (2,)
    """

    sources: np.ndarray
    label: str
    event_corr: float = float("nan")
    n_events: int = 0
    K: int = 0
    power: float = float("nan")
    cloud_major: float = float("nan")
    cloud_minor: float = float("nan")
    bic_gain: float = float("nan")
    center: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))


def event_test(events: dict, source_rc: np.ndarray, settings: SpotSettings, seed: int = 0) -> dict:
    """Run the event test of one spot from its events' canvas positions.

    events holds r, c, se_r, se_c (all trials); the events used are
    those within trim_px of the circle around the sources' mean that
    holds them all. Returns n_events and, with at least
    min_events (and :data:`MIN_FIT_EVENTS`), K (more than one
    component only with a BIC lower by bic_margin), bic_gain,
    cloud_major, cloud_minor and (only when K == 1) power.

    Returns
    -------
    dict
        n_events and, when enough events remain, K, bic_gain, cloud_major,
        cloud_minor and (only when K == 1) power.
    """
    src = np.asarray(source_rc, dtype=np.float64).reshape(-1, 2)
    center = src.mean(0)
    rad = float(np.max(np.hypot(*(src - center).T))) + settings.trim_px
    x = np.c_[np.asarray(events["r"], float), np.asarray(events["c"], float)]
    keep = (
        np.isfinite(x).all(1) & (np.hypot(*(x - center).T) <= rad) if x.size else np.zeros(0, bool)
    )
    out = {"n_events": int(keep.sum())}
    if keep.sum() < max(settings.min_events, MIN_FIT_EVENTS):
        return out
    x = x[keep]
    S = error_cov(np.asarray(events["se_r"])[keep], np.asarray(events["se_c"])[keep])
    best, fits = mixture_fit(x, S, center, seed=seed, bic_margin=settings.bic_margin)
    w, _v = np.linalg.eigh(fits[0].covs[0])
    out.update(
        K=int(best.K),
        bic_gain=bic_gain(fits),
        cloud_major=float(np.sqrt(max(w[1], 0))),
        cloud_minor=float(np.sqrt(max(w[0], 0))),
    )
    if best.K == 1:
        out["power"] = separation_power(
            src,
            S,
            fits[0].outlier,
            center,
            settings.n_sim,
            seed,
            settings.bic_margin,
        )
    return out


def spot_label(n_sources: int, event_corr: float, test: dict, settings: SpotSettings) -> str:
    """Assign a spot's label (:data:`LABELS`) from its tests.

    Returns
    -------
    str
        One of single, close_pair, merge, continuum or undecided.
    """
    if n_sources < 2:
        return "single"
    k = test.get("K", 0)
    if k >= 2:
        return "close_pair"
    if np.isfinite(event_corr) and event_corr >= settings.split_corr:
        return "merge"
    if k == 1 and test.get("cloud_major", np.inf) <= settings.compact_px:
        return "merge"
    if k == 1 and test.get("power", 0.0) >= settings.min_power:
        return "continuum"
    return "undecided"
