"""Event statistics of a SILo run, for simulations matched to a recording.

Written by giant export-f0 --event-stats as event_statistics.json
next to the trial files. Per path:

* per source: position (canvas), footprint width, SNR, kinetics score, its
  noise, the number of events and the rate per minute of kept 200 Hz frames,
  the event sizes (the peak of dF_denoised in each event) in SILo's raw
  units and as dF/F (over F0 at the peak), as quantiles, and the rates at
  other thresholds (ratesPerMin: 3, 4, 5, 6 and 8 SDs);
* synchrony: for each event, whether another source has an onset within
  sync_frames 200 Hz frames, against the share expected if sources were
  independent (each source's own rate);
* SILo's kinetics constants (tau_s, tau2_s) and frame rate.

An event is a run of kept 200 Hz frames where dF_denoised exceeds k
times the source's noise (the robust SD of dF_ls - dF_denoised), with
k 6 by default. SILo's events trace also holds the many small events
it fits to noise, and dF_denoised crosses lower thresholds often without
activity: on the GFP control 847983 (every kept source false) the median
false rate is 62 per minute at 3 SDs (the activity mask's threshold, where
masking noise costs little), 15 at 4, 3 at 5, 0.6 at 6 and 0 at 8. Events
smaller than k SDs are not counted: the rates and sizes describe the
events above the detection limit. Sizes are in SILo's raw units: photons need
the session's gain (the registration statistics' photon model), which this
record does not assume.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .f0_mask import source_noise

if TYPE_CHECKING:
    from ..viewer.run import SiloRun

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
EVENT_K = 6.0
RATE_KS = (3.0, 4.0, 5.0, 6.0, 8.0)


def events(den: np.ndarray, threshold: float, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the runs of kept frames where den exceeds threshold.

    Return them as (starts, ends) (end exclusive).

    Returns
    -------
    starts : np.ndarray
        Frame index at which each run starts.
    ends : np.ndarray
        Frame index at which each run ends (exclusive).
    """
    on = np.isfinite(den) & (den > threshold) & keep
    if not on.any():
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def event_sizes(
    den: np.ndarray, f0: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Peak of dF_denoised in each event, raw and as dF/F.

    The dF/F size is the peak over F0 at the peak.

    Returns
    -------
    raw : np.ndarray
        Peak of den in each event.
    dff : np.ndarray
        Peak over F0 at the peak, for the events whose F0 there is finite and positive.
    """
    raw, dff = [], []
    for a, b in zip(starts, ends):
        k = a + int(np.nanargmax(den[a:b]))
        raw.append(float(den[k]))
        if np.isfinite(f0[k]) and f0[k] > 0:
            dff.append(float(den[k] / f0[k]))
    return np.asarray(raw), np.asarray(dff)


def _median(x: np.ndarray) -> float | None:
    """Median of the finite values (None without any).

    Returns
    -------
    float | None
        Median of the finite values of x, or None when there are none.
    """
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _quantiles(x: np.ndarray) -> dict:
    """Quantiles and mean of a sample (empty: None).

    Returns
    -------
    dict
        Finite-value quantiles keyed q10, q25, q50, q75 and q90, plus
        mean; None when the sample has no finite values.
    """
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    out = {f"q{int(100 * q)}": float(np.quantile(x, q)) for q in QUANTILES}
    out["mean"] = float(x.mean())
    return out


def synchrony(trials: list, window: int) -> dict[str, float | int | None]:
    """Share of events with another source's onset within window frames.

    Onsets count within the same trial, observed and expected for independent
    sources, both over the partners observed at the event: a source with
    no trace there can neither coincide nor count towards chance.
    trials: per trial, (starts, observed) with each source's onset
    frames (local to the trial) and its observed frames (bool, kept frames
    with a finite trace).

    Returns
    -------
    dict[str, float | int | None]
        observed (share of events with a coinciding partner onset), expected (the share
        expected by chance for independent sources) and events (the number of events
        counted); observed and expected are None when no event could be counted.
    """
    hits, tot, expect = 0, 0, 0.0
    w = 2 * int(window) + 1
    for starts, observed in trials:
        n = len(starts)
        if n < 2:
            continue
        obs = np.asarray(observed, bool)  # (sources, frames)
        T = obs.shape[1]
        cover = np.zeros((n, T), bool)
        for s, st in enumerate(starts):
            for dd in range(-window, window + 1):
                i = st + dd
                cover[s, i[(i >= 0) & (i < T)]] = True
        e = obs.sum(1)
        pr = np.array([min(1.0, st.size * w / ee) if ee > 0 else 0.0 for st, ee in zip(starts, e)])
        logq = np.log1p(-np.minimum(pr, 1 - 1e-12))  # log(1 - p) per source
        for s, st in enumerate(starts):
            if st.size == 0:
                continue
            seen = obs[:, st]  # (sources, events): partners observed there
            seen[s] = False
            others = (cover[:, st] & seen).sum(0)
            hits += int(np.sum(others > 0))
            tot += st.size
            expect += float(np.sum(1.0 - np.exp(logq @ seen)))
    if tot == 0:
        return {"observed": None, "expected": None, "events": 0}
    return {
        "observed": hits / tot,
        "expected": expect / tot,
        "events": int(tot),
    }


def path_statistics(run: SiloRun, d: int, sync_frames: int = 2, k: float = EVENT_K) -> dict:
    """Event statistics of path d (one-based) of a SILo run.

    The run is a :class:`~giant_python.viewer.run.SiloRun`; events cross k
    noise SDs. Events, peaks and synchrony stay within each trial (the traces are
    concatenated trials), and each source's exposure is its kept frames with
    a finite trace.

    Returns
    -------
    dict
        Path-level fields (path, analyzeHz, tau_s, tau2_s, thresholdSD,
        keptMinutes, synchronyFrames, synchrony) and sources, one entry per
        source with its position, noise, observed minutes, event count and rates, and size
        quantiles. unavailable gives the reason when the run has no dF_denoised traces.
    """
    p = run.path(d)
    hz = float(run.param("analyzeHz", 200.0) or 200.0)
    out = {
        "path": d,
        "analyzeHz": hz,
        "tau_s": float(run.param("tau_s", np.nan)),
        "tau2_s": float(run.param("tau2_s", np.nan)),
        "thresholdSD": float(k),
        "sources": [],
    }
    n = p.sources.n
    if n == 0:
        out["synchrony"] = synchrony([], sync_frames)
        return out
    tr = run.traces(d)
    if "dF_denoised" not in tr:  # nothing to count: say so
        out["unavailable"] = "SILo wrote no dF_denoised traces"
        out["synchrony"] = synchrony([], sync_frames)
        return out
    den = tr["dF_denoised"]
    f0 = tr["F0"] if "F0" in tr else np.full(den.shape, np.nan, np.float32)
    keep = ~np.asarray(p.discard, bool)
    sigma = source_noise(tr["dF_ls"], den, p.discard) if "dF_ls" in tr else np.full(n, np.nan)
    spans = [p.trial_span(t) for t in range(p.n_frames.size) if p.n_frames[t] > 0]
    ks = [float(k)] + [kk for kk in RATE_KS if kk != float(k)]
    counts = np.zeros((n, len(ks)), np.int64)
    exposure = np.zeros(n)
    raw_all, dff_all = [[] for _ in range(n)], [[] for _ in range(n)]
    per_trial = []
    for span in spans:
        starts_t, expo_t = [], []
        for s in range(n):
            x = den[span, s]
            ok = keep[span] & np.isfinite(x)
            expo_t.append(ok)
            exposure[s] += ok.sum()
            st = np.zeros(0, np.int64)
            for j, kk in enumerate(ks):
                thr = kk * sigma[s] if np.isfinite(sigma[s]) else np.inf
                a, b = events(x, thr, ok)
                counts[s, j] += a.size
                if j == 0:
                    st = a
                    r, f = event_sizes(x, f0[span, s], a, b)
                    raw_all[s].append(r)
                    dff_all[s].append(f)
            starts_t.append(st)
        per_trial.append((starts_t, expo_t))
    kept_any = keep[: den.shape[0]]
    for s in range(n):
        minutes = exposure[s] / hz / 60.0
        if not np.isfinite(sigma[s]) and (np.nan_to_num(den[kept_any, s]) > 0).any():
            # active without a noise estimate (no finite dF_ls): unavailable,
            # not zero events
            out["sources"].append({
                "rc": [float(v) for v in p.sources.rc[s]],
                "width": float(p.sources.width[s]),
                "snr": float(p.sources.snr[s]),
                "kineticScore": float(p.sources.kinetic_score[s]),
                "noise": None,
                "unavailable": "no noise estimate (no finite dF_ls residuals) for an active source",
                "observedMinutes": float(minutes),
                "events": None,
                "ratePerMin": None,
                "sizeRaw": None,
                "sizeDff": None,
                "ratesPerMin": None,
                "f0Median": _median(f0[keep, s]),
            })
            continue

        def rate(c: float | np.integer) -> float | None:
            """Events per observed minute (None without observed time).

            Returns
            -------
            float | None
                c divided by the observed minutes, or None when there are none.
            """
            return float(c / minutes) if minutes > 0 else None

        out["sources"].append({
            "rc": [float(v) for v in p.sources.rc[s]],
            "width": float(p.sources.width[s]),
            "snr": float(p.sources.snr[s]),
            "kineticScore": float(p.sources.kinetic_score[s]),
            "noise": float(sigma[s]),
            "observedMinutes": float(minutes),
            "events": int(counts[s, 0]),
            "ratePerMin": rate(counts[s, 0]),
            "sizeRaw": _quantiles(np.concatenate(raw_all[s] or [[]])),
            "sizeDff": _quantiles(np.concatenate(dff_all[s] or [[]])),
            "ratesPerMin": {f"{kk:g}": rate(counts[s, ks.index(kk)]) for kk in RATE_KS},
            "f0Median": _median(f0[keep, s]),
        })
    out["keptMinutes"] = float(keep.sum() / hz / 60.0)
    out["synchronyFrames"] = int(sync_frames)
    out["synchrony"] = synchrony(per_trial, sync_frames)
    return out
