"""Tests of the readout's quality columns and default image.

The module under test is :mod:`giant_python.spine.qc`.
"""

from collections.abc import Sequence

import numpy as np
import pytest

from giant_python.spine.qc import (
    primary_image,
    structural_change,
    structural_image,
    window_motion,
)
from giant_python.spine.rois import sources_roiset
from giant_python.spine.summary_io import TrialMap
from giant_python.spine.trends import shared_mode, step_at

from . import synthetic as syn


def _shift_field(
    shifts: Sequence[Sequence[float]], bump: tuple[int, int, int, float] | None = None
) -> TrialMap:
    """Build a displacement field per trial: the shifts everywhere, plus a bump.

    bump = (trial, row, col, amplitude): a Gaussian bump (sigma 2 px) of
    extra row displacement.

    Returns
    -------
    TrialMap
        Identity affines with the per-trial displacement fields.
    """
    T = len(shifts)
    disp = np.broadcast_to(np.asarray(shifts, float)[:, :, None, None], (T, 2, syn.H, syn.W)).copy()
    if bump is not None:
        t, r0, c0, a = bump
        rr, cc = np.mgrid[0 : syn.H, 0 : syn.W]
        disp[t, 0] += a * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 8.0)
    eye = np.zeros((T, 2, 3))
    eye[:, :, :2] = np.eye(2)
    return TrialMap(eye, disp)


def test_primary_and_structural_images() -> None:
    """The default image and the structural image are chosen in order.

    The default image is f0_gain, then f0_net, then the run's own F0 and the
    mean of the activity channel; the structural image is the first mean image
    of another channel.
    """
    names = ["mean_ch1", "mean_ch2", "f0_net", "f0_gain", "f0_silo_ch1"]
    assert primary_image(names, 1) == "f0_gain"
    assert primary_image(names[:3], 1) == "f0_net"
    assert primary_image(["mean_ch1", "mean_ch2", "f0_silo_ch2"], 2) == ("f0_silo_ch2")
    assert primary_image(["mean_ch1", "mean_ch2"], 2) == "mean_ch2"
    assert primary_image(["f0_silo_ch1"], 2) is None
    assert structural_image(names, 1) == "mean_ch2"
    assert structural_image(names, 2) == "mean_ch1"
    assert structural_image(["mean_ch3", "mean_ch2", "mean_ch1"], 1) == ("mean_ch2")
    assert structural_image(["mean_ch1", "f0_net"], 1) is None


def test_window_motion_is_zero_for_shifts_and_finds_a_local_warp() -> None:
    """Shifts move every window alike (0).

    A local warp in one trial moves the window it covers and hardly the others.
    """
    rs = sources_roiset(syn.footprints())
    valid = np.ones((syn.H, syn.W), bool)
    trials = np.arange(syn.N_TRIALS)
    shape = (syn.H, syn.W)
    m0 = window_motion(_shift_field(syn.SHIFTS), rs, valid, trials, shape)
    np.testing.assert_allclose(m0, 0, atol=1e-12)
    r0, c0 = syn.SOURCES[0]
    tm = _shift_field(syn.SHIFTS, bump=(2, r0, c0, 0.8))
    m = window_motion(tm, rs, valid, trials, shape)
    assert m[0] > 0.2
    assert m[1] < 0.05 * m[0]
    # one trial's offset among four: the spread of (0, 0, a, 0) in rows
    idx, w = rs.pixels(0)
    w = w / w.sum()
    rr, cc = np.divmod(idx, syn.W)
    a = (0.8 * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 8.0)) @ w
    assert m[0] == pytest.approx(np.std([0, 0, a, 0], ddof=1), rel=0.05)


def test_window_motion_of_affine_maps_ignores_the_index_base() -> None:
    """A rotation moves windows away from the centre.

    The index base only moves the translation, which the column removes.
    """
    rs = sources_roiset(syn.footprints())
    valid = np.ones((syn.H, syn.W), bool)
    T = 3
    aff = np.zeros((T, 2, 3))
    for t, ang in enumerate((0.0, 0.01, -0.01)):
        c, s = np.cos(ang), np.sin(ang)
        aff[t] = [[c, -s, 1.0], [s, c, -0.5]]
    shifted = aff.copy()
    shifted[:, :, 2] += aff[:, :, 0] + aff[:, :, 1] - 1
    shape = (syn.H, syn.W)
    m = window_motion(TrialMap(aff), rs, valid, np.arange(T), shape)
    m1 = window_motion(TrialMap(shifted), rs, valid, np.arange(T), shape)
    assert (m > 0).all()
    np.testing.assert_allclose(m, m1, atol=1e-9)


def test_window_motion_without_trials_or_pixels_is_nan() -> None:
    """Fewer than two aligned trials, or no valid pixel, give NaN."""
    rs = sources_roiset(syn.footprints())
    valid = np.ones((syn.H, syn.W), bool)
    shape = (syn.H, syn.W)
    tm = _shift_field(syn.SHIFTS)
    assert np.isnan(window_motion(tm, rs, valid, [1], shape)).all()
    none = np.zeros_like(valid)
    assert np.isnan(window_motion(tm, rs, none, [0, 1], shape)).all()
    # a trial without a map is left out
    tm.displacement[1] = np.nan
    m = window_motion(tm, rs, valid, [0, 1, 2], shape)
    np.testing.assert_allclose(m, 0, atol=1e-12)


def test_structural_change_is_the_step_beyond_the_trend_at_the_split() -> None:
    """The structural channel's change at given splits.

    With its own shared trend removed, it is the mean after minus the mean
    before.
    """
    rng = np.random.default_rng(5)
    T, n = 12, 20
    # a shared drift orthogonal to the planted step
    step = (np.arange(T) >= 6) - 0.5
    drift = np.linspace(-0.1, 0.1, T)
    drift -= (drift @ step) / (step @ step) * step
    L = rng.normal(size=(T, n)) * 0.01 + drift[:, None] * rng.normal(size=n)
    L[6:, 0] += 0.15
    L = L - L.mean(0)
    ok = np.ones(n, bool)
    ok[3] = False
    L[2, 4] = np.nan
    k = np.full(n, 6)
    k[7] = 0  # no split
    d = structural_change(L, ok, k)
    use = ok & np.isfinite(L).all(0)
    x = L[:, use].T
    v, _ = shared_mode(x)
    _, dd = step_at(x - np.outer(x @ v, v), k[use])
    np.testing.assert_allclose(d[use], dd)
    assert np.isnan(d[3]) and np.isnan(d[4]) and np.isnan(d[7])
    assert d[0] == pytest.approx(0.15, abs=0.03)
    # too few trials: nothing
    assert np.isnan(structural_change(L[:2], ok, np.ones(n, int))).all()


def test_structural_change_centres_a_subset_of_trials() -> None:
    """Over a subset of the trials the series are not centred.

    An offset per source must not take the place of the shared trend.
    """
    rng = np.random.default_rng(8)
    T, n = 12, 20
    step = (np.arange(T) >= 6) - 0.5
    drift = np.linspace(-0.1, 0.1, T)
    drift -= (drift @ step) / (step @ step) * step
    L = rng.normal(size=(T, n)) * 0.01 + drift[:, None] * rng.normal(size=n)
    L[6:, 0] += 0.15
    L = L - L.mean(0)
    ok = np.ones(n, bool)
    k = np.full(n, 6)
    offsets = rng.normal(size=n) * 0.5
    np.testing.assert_allclose(
        structural_change(L + offsets, ok, k),
        structural_change(L, ok, k),
        atol=1e-12,
    )
