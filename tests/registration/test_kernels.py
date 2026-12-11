"""Registration kernels against direct ports of the GIAnT-MATLAB code."""

import warnings
from collections.abc import Callable

import numpy as np
import pytest
import torch

from giant_python.registration.interpolation import interp_frame
from giant_python.registration.matching import (
    RegistrationError,
    correlation_map,
    match,
    match_maps,
    shift_index,
    shift_tables,
)
from giant_python.registration.multiroi import matlab_colon
from giant_python.registration.outputs import (
    downsample2,
    matlab_round,
    rec_neg_err,
)
from giant_python.registration.template import TemplateState


def xcorr_reference(
    frame: np.ndarray, fresh: np.ndarray, template: np.ndarray, s: int
) -> np.ndarray:
    """Loop port of xcorr2_nans_weighted (correlation map only).

    Returns
    -------
    np.ndarray
        Weighted correlation at each shift, shape (2 * s + 1, 2 * s + 1).
    """
    h, w = template.shape
    rows, cols = np.nonzero(~np.isnan(frame))
    out = np.full((2 * s + 1, 2 * s + 1), np.nan)
    for i, dr in enumerate(range(-s, s + 1)):
        for j, dc in enumerate(range(-s, s + 1)):
            r, c = rows + dr, cols + dc
            ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            t = np.full(rows.size, np.nan)
            t[ok] = template[r[ok], c[ok]]
            sel = ~np.isnan(t)
            f, t, wt = frame[rows, cols][sel], t[sel], fresh[rows, cols][sel]
            sw = wt.sum()
            df = f - (wt * f).sum() / sw
            dt = t - (wt * t).sum() / sw
            out[i, j] = (wt * df * dt).sum() / np.sqrt((wt * dt**2).sum() * (wt * df**2).sum())
    return out


def interp_reference(
    m1: np.ndarray, view_c: np.ndarray, view_r: np.ndarray, fresh: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gather port of interpFrame (one-based view coordinates).

    Returns
    -------
    frame : np.ndarray
        The bilinearly interpolated frame, freshness-weighted.
    vim : np.ndarray
        Reciprocal of the summed bilinear freshness weights, NaN where infinite.
    """
    h, w = m1.shape

    def corner(
        rfun: Callable[[np.ndarray], np.ndarray], cfun: Callable[[np.ndarray], np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Frame and freshness at one bilinear corner, NaN outside.

        Returns
        -------
        frame : np.ndarray
            The frame sampled at the corner, NaN outside the image.
        fresh : np.ndarray
            The freshness sampled at the corner, NaN outside the image.
        """
        rr = rfun(view_r).astype(int)
        cc = cfun(view_c).astype(int)
        bad_r = (rr < 1) | (rr > h)
        bad_c = (cc < 1) | (cc > w)
        rr[bad_r], cc[bad_c] = 1, 1
        a = m1[np.ix_(rr - 1, cc - 1)].astype(np.float64)
        f = fresh[np.ix_(rr - 1, cc - 1)].astype(np.float64)
        for x in (a, f):
            x[bad_r, :] = np.nan
            x[:, bad_c] = np.nan
        return a, f

    fc, fr = np.mod(view_c[0], 1), np.mod(view_r[0], 1)
    coef = [(1 - fc) * (1 - fr), fc * (1 - fr), (1 - fc) * fr, fc * fr]
    funcs = [
        (np.floor, np.floor),
        (np.floor, np.ceil),
        (np.ceil, np.floor),
        (np.ceil, np.ceil),
    ]
    num = den = 0
    for cf, (rf, cfun) in zip(coef, funcs):
        a, f = corner(rf, cfun)
        num = num + cf * f * a
        den = den + cf * f
    with np.errstate(divide="ignore", invalid="ignore"):
        vim = 1 / den
    vim[np.isinf(vim)] = np.nan
    return num / den, vim


def random_frame(
    rng: np.random.Generator, h: int = 18, w: int = 23, frac: float = 0.4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth frame with a NaN pattern, its freshness and a template.

    Returns
    -------
    frame : np.ndarray
        Noisy smooth frame with NaN at random pixels.
    fresh : np.ndarray
        Freshness weights, 0 where the frame is NaN.
    template : np.ndarray
        Shifted copy of the underlying image with some NaN pixels.
    """
    base = rng.random((h + 8, w + 8))
    img = (base[4:-4, 4:-4] + base[5:-3, 4:-4] + base[4:-4, 5:-3]) * 10
    frame = img + rng.normal(0, 0.5, img.shape)
    fresh = rng.random(img.shape) + 0.2
    frame[rng.random(img.shape) < frac] = np.nan
    fresh[np.isnan(frame)] = 0
    template = np.roll(img, (1, -2), (0, 1))
    template[rng.random(img.shape) < 0.2] = np.nan
    return frame, fresh, template


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_correlation_map_matches_matlab_loop(dtype: torch.dtype) -> None:
    """Weighted NCC equals the MATLAB loop at every shift."""
    rng = np.random.default_rng(0)
    frame, fresh, template = random_frame(rng)
    s = 4
    rows, cols = np.nonzero(~np.isnan(frame))
    f = torch.from_numpy(frame[rows, cols])[None]
    w = torch.from_numpy(fresh[rows, cols])[None]
    tables = shift_tables(
        torch.from_numpy(template),
        torch.from_numpy(rows),
        torch.from_numpy(cols),
        s,
        dtype,
    )
    got = correlation_map(f, w, tables, s)[0].double().numpy()
    want = xcorr_reference(frame, fresh, template, s)
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    np.testing.assert_allclose(got, want, atol=tol)


def test_match_recovers_shift_with_subpixel_sign() -> None:
    """A template shifted by (+1, -2) gives motion (-1, +2), MATLAB's sign."""
    rng = np.random.default_rng(1)
    frame, _fresh, template = random_frame(rng, frac=0.0)
    frame = np.roll(template, (-1, 2), (0, 1))
    frame[np.isnan(frame)] = 5.0
    rows, cols = np.nonzero(~np.isnan(frame))
    mot, peak = match(
        torch.from_numpy(frame[rows, cols])[None],
        torch.ones(1, rows.size, dtype=torch.float64),
        torch.from_numpy(template),
        torch.from_numpy(rows),
        torch.from_numpy(cols),
        4,
        torch.float64,
    )
    np.testing.assert_allclose(mot[0].numpy(), [-1, 2], atol=0.05)
    assert peak[0] > 0.9


def test_frame_without_valid_samples_has_nan_motion() -> None:
    """An undefined correlation map gives NaN motion, not a search edge.

    The other frame of the batch is unaffected, and match raises.
    """
    rng = np.random.default_rng(1)
    _, _, template = random_frame(rng, frac=0.0)
    good = np.roll(template, (-1, 2), (0, 1))
    good[np.isnan(good)] = 5.0
    rows, cols = np.nonzero(~np.isnan(good))
    frames = torch.from_numpy(np.stack([good[rows, cols]] * 2))
    weights = torch.ones(2, rows.size, dtype=torch.float64)
    frames[1] = float("nan")  # no valid samples
    weights[1] = 0
    args = (
        torch.from_numpy(template),
        torch.from_numpy(rows),
        torch.from_numpy(cols),
        4,
        torch.float64,
    )
    mot, peak, corr = match_maps(frames, weights, *args)
    assert torch.isnan(corr[1]).all()
    assert torch.isnan(peak[1]) and torch.isnan(mot[1]).all()
    want, want_peak = match(frames[:1], weights[:1], *args)
    np.testing.assert_allclose(mot[0].numpy(), want[0].numpy(), rtol=1e-12)
    np.testing.assert_allclose(peak[0].item(), want_peak[0].item())
    with pytest.raises(RegistrationError):
        match(frames, weights, *args)


def test_motion_failed_needs_two_frames_with_motion() -> None:
    """Missing frames are left out of the SD.

    A trial of several frames with fewer than two with motion fails (SILo
    cannot interpolate it).
    """
    from giant_python.registration.multiroi import motion_failed

    nan = np.nan
    assert not motion_failed(np.array([0.1, 0.3, nan]), np.zeros(3))
    assert motion_failed(np.array([0.0, 5.0, nan, -5.0]), np.zeros(4))
    assert motion_failed(np.array([nan, 0.2, nan]), np.zeros(3))
    assert motion_failed(np.full(3, nan), np.full(3, nan))
    assert motion_failed(np.array([0.1, 0.2]), np.array([0.0, nan]))
    with warnings.catch_warnings():  # SD of one value: NaN, as before
        warnings.simplefilter("ignore", RuntimeWarning)
        assert not motion_failed(np.array([0.2]), np.array([0.1]))
    assert motion_failed(np.array([nan]), np.array([nan]))


@pytest.mark.parametrize("mr,mc", [(0.0, 0.0), (0.3, -0.7), (-1.25, 2.5), (3.0, -0.4), (30, 2)])
def test_interp_frame_matches_matlab(mr: float, mc: float) -> None:
    """Resampling equals interpFrame, including NaN and edge behaviour."""
    rng = np.random.default_rng(2)
    frame, fresh, _ = random_frame(rng)
    frame = frame.astype(np.float32)
    fresh = fresh.astype(np.float32)
    m = 3
    h, w = frame.shape
    view_r = np.arange(1, h + 2 * m + 1) - m + mr
    view_c = np.arange(1, w + 2 * m + 1) - m + mc
    want_im, want_v = interp_reference(frame, view_c, view_r, fresh)
    im, v = interp_frame(torch.from_numpy(frame), torch.from_numpy(fresh), mr, mc, m)
    np.testing.assert_array_equal(np.isnan(im.numpy()), np.isnan(want_im))
    np.testing.assert_allclose(im.numpy(), want_im, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(v.numpy(), want_v, rtol=1e-5)


def test_matlab_helpers() -> None:
    """MATLAB rounding, colon and 2 x 2 downsampling semantics."""
    np.testing.assert_array_equal(matlab_round([-2.5, -0.5, 0.5, 1.5, 2.4]), [-3, -1, 1, 2, 2])
    ds = matlab_colon(1, 133.6, 1000)
    assert ds[0] == 1 and ds.size == 8 and ds[-1] <= 1000
    x = np.arange(30, dtype=np.float32).reshape(5, 6)
    x[0, 0] = np.nan
    y = downsample2(x)
    assert y.shape == (2, 3) and np.isnan(y[0, 0])
    assert y[1, 2] == x[2, 4] + x[2, 5] + x[3, 4] + x[3, 5]


def test_rec_neg_err_matches_definition() -> None:
    """Template excess over frames, with MATLAB's NaN handling."""
    rng = np.random.default_rng(3)
    movie = rng.random((30, 6, 7)).astype(np.float32) * 20
    movie[5, 2, 3] = np.nan
    movie[:, 0, 0] = np.nan
    err = rec_neg_err(movie, align_hz=80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tmpl = np.nanmedian(movie, 0)
    tmpl[np.isnan(movie).mean(0) > 0.2] = np.nan
    gam = np.sqrt(np.maximum(0, tmpl) + 10)
    for k in (0, 5):
        ex = (tmpl - movie[k]) / gam
        num = np.nansum(np.maximum(0, ex) ** 2) / ex.size
        den_v = (tmpl / gam) ** 2 + movie[k] * 0
        den = np.nanmean(den_v)
        np.testing.assert_allclose(err[k], np.sqrt(num / den), rtol=1e-5)


def test_template_state_matches_matlab_rules() -> None:
    """Sqrt of the mean, NaN below min_samples, and the T0 average."""
    total = torch.tensor([[4.0, 9.0], [0.0, 1.0]], dtype=torch.float64)
    count = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    t0 = torch.tensor([[1.0, float("nan")], [3.0, float("nan")]])
    state = TemplateState(total, count, t0.double(), min_samples=1)
    np.testing.assert_allclose(state.template.numpy(), [[2, 3], [np.nan, 1]], equal_nan=True)
    np.testing.assert_allclose(state.matching_template().numpy(), [[1.5, 3], [3, 1]])
    state.add(torch.tensor([[float("nan"), 7.0], [4.0, 3.0]]))
    np.testing.assert_allclose(state.template.numpy(), [[2, np.sqrt(8)], [2, np.sqrt(2)]])


@pytest.mark.parametrize("mr, mc", [(0.0, 0.0), (0.3, -1.6), (-2.0, 1.25)])
def test_interp_frame_resamples_channels_as_if_alone(mr: float, mc: float) -> None:
    """Resample a frame's channels together as if each were alone.

    The channels resampled together are, bit for bit, the channels resampled one at a time,
    with one variance factor.
    """
    rng = np.random.default_rng(5)
    frames = []
    for _ in range(2):
        frame, fresh, _ = random_frame(rng)
        frames.append(frame.astype(np.float32))
    stack = torch.from_numpy(np.stack(frames))
    fresh = torch.from_numpy(fresh.astype(np.float32))
    images, var = interp_frame(stack, fresh, mr, mc, 3)
    assert images.shape[0] == 2 and var.shape == images.shape[1:]
    for ch in range(2):
        alone, var_alone = interp_frame(stack[ch], fresh, mr, mc, 3)
        np.testing.assert_array_equal(images[ch].numpy(), alone.numpy())
        np.testing.assert_array_equal(var.numpy(), var_alone.numpy())


def test_shift_tables_take_a_ready_index() -> None:
    """Form the same shift tables with the shifted positions given.

    The tables formed with the pixels' shifted positions given are those formed without, and the
    positions do not depend on the template's values.
    """
    rng = np.random.default_rng(6)
    frame, _, template = random_frame(rng)
    rows, cols = (torch.from_numpy(x) for x in np.nonzero(~np.isnan(frame)))
    index = shift_index(rows, cols, template.shape[1], 2)
    assert index.shape == (rows.numel(), 25)
    for tmpl in (template, template[::-1].copy() * 3):
        t = torch.from_numpy(tmpl)
        want = shift_tables(t, rows, cols, 2)
        got = shift_tables(t, rows, cols, 2, index=index)
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_matching_template_of_a_part() -> None:
    """A part of the matching template is that part of the whole."""
    rng = np.random.default_rng(7)
    total = torch.from_numpy(rng.random((9, 11)) * 50)
    count = torch.from_numpy(rng.integers(0, 4, (9, 11)).astype(float))
    initial = torch.from_numpy(rng.random((9, 11)))
    initial[2, 3] = initial[5, 5] = float("nan")
    state = TemplateState(total, count, initial, min_samples=2)
    part = (slice(2, 8), slice(1, 7))
    np.testing.assert_array_equal(
        state.matching_template(part).numpy(),
        state.matching_template()[part].numpy(),
    )
