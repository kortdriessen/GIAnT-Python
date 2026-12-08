"""Tests of the affine and patchwise across-trial alignments and of their helpers.

The tests are ports of GIAnT-MATLAB's TestTrialAlignment.m.
"""

import multiprocessing
import os
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import fields
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest

from giant_python.extraction.raster import alignment as alignment_mod
from giant_python.extraction.raster.alignment import (
    CubicInterpolant,
    TrialWarp,
    align_trials_affine,
    align_trials_patchwise,
    interp2_cubic,
    interp2_linear,
    kmeans,
    make_patches,
    matlab_gradient,
    patch_field_apply,
    patch_field_matrix,
    warp_image_affine,
    warp_trial_image,
)
from giant_python.extraction.raster.plan import PlanParams

from .alignment_synthetic import field_error, neuron, trials

# the neuron's labeled image, its scanned pixels and the random generator that made them
SyntheticNeuron = tuple[np.ndarray, np.ndarray, np.random.Generator]


def test_cubic_reproduces_quadratics_and_grid_values() -> None:
    """Keys' convolution with MATLAB's boundary rows is exact for quadratics.

    This holds also next to the edges, and the image is returned on the grid;
    NaN outside the image.
    """
    rng = np.random.default_rng(0)
    rr, cc = np.mgrid[0:9, 0:11].astype(float)

    def f(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Return a quadratic surface.

        Returns
        -------
        np.ndarray
            The surface at rows r and columns c.
        """
        return 1 + 0.3 * r - 0.2 * c + 0.05 * r * r - 0.04 * r * c + 0.02 * c**2

    im = f(rr, cc)
    r = rng.uniform(0, 8, 500)
    c = rng.uniform(0, 10, 500)
    np.testing.assert_allclose(interp2_cubic(im, r, c), f(r, c), atol=1e-12)
    np.testing.assert_allclose(interp2_cubic(im, rr, cc), im, atol=1e-12)
    out = interp2_cubic(im, np.array([-0.1, 8.1, 3.0]), np.array([1, 1, 10.5]))
    assert np.isnan(out).all()


def test_cubic_nan_reaches_its_whole_stencil() -> None:
    """A NaN pixel makes every point whose 4 x 4 stencil holds it NaN.

    This includes a grid point next to it (MATLAB's interp2), unlike linear
    interpolation; the cubic warp falls back to linear there.
    """
    im = np.arange(80, dtype=float).reshape(8, 10)
    im[4, 5] = np.nan
    assert np.isnan(interp2_cubic(im, 4.0, 4.0))  # on the grid, next to it
    assert np.isnan(interp2_cubic(im, 2.5, 6.5))  # stencil rows 2-5
    assert not np.isnan(interp2_cubic(im, 1.5, 6.5))
    assert interp2_linear(im, 4.0, 4.0) == im[4, 4]
    a = np.array([[1.0, 0, 0.3], [0, 1, -0.6]])
    lin = warp_image_affine(im, a, "linear")
    cub = warp_image_affine(im, a, "cubic")
    np.testing.assert_array_equal(np.isnan(cub), np.isnan(lin))


def test_gradient_is_matlabs() -> None:
    """Central differences inside, one-sided differences at the edges."""
    im = np.array([[0.0, 1, 4, 9], [1, 3, 5, 7], [2, 2, 2, 2]])
    g_r, g_c = matlab_gradient(im)
    np.testing.assert_array_equal(g_c[0], [1, 2, 4, 5])
    np.testing.assert_array_equal(g_r[:, 0], [1, 1, 1])
    np.testing.assert_array_equal(g_r[1], [1, 0.5, -1, -3.5])


def test_field_reproduces_affine_map() -> None:
    """Displacements at the centres that follow an affine map give that map everywhere.

    This holds also far outside the centres.
    """
    rng = np.random.default_rng(1)
    nodes = np.column_stack([rng.random(12) * 200 + 50, rng.random(12) * 400 + 50])
    a = np.array([[1.004, 0.002, 0.7], [-0.003, 0.997, -1.2]])
    d = (a[:, :2] @ nodes.T + a[:, 2:3] - nodes.T).T
    cc, rr = np.meshgrid(np.linspace(-50, 550, 61), np.linspace(-50, 350, 41))
    u = patch_field_matrix(nodes, 30, rr, cc)[0] @ d
    pts = np.column_stack([rr.ravel(), cc.ravel()])
    u_a = (a[:, :2] @ pts.T + a[:, 2:3] - pts.T).T
    assert np.abs(u - u_a).max() < 1e-9
    warp = TrialWarp(a[None], nodes, 30.0, d[None])
    im = rng.random((300, 500))
    out = warp_trial_image(im, warp, 0)
    ref = warp_image_affine(im, a)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    assert np.nanmax(np.abs(out - ref)) < 1e-9


def test_field_apply_matches_field_matrix() -> None:
    """Evaluating a bent field without the field matrix gives the same displacements.

    This holds also with fewer than 3 centres (their mean).
    """
    rng = np.random.default_rng(2)
    nodes = np.column_stack([rng.random(40) * 200 + 50, rng.random(40) * 400 + 50])
    a = np.array([[1.004, 0.002, 0.7], [-0.003, 0.997, -1.2]])
    d = (a[:, :2] @ nodes.T + a[:, 2:3] - nodes.T).T
    d = d + 0.4 * rng.standard_normal(d.shape)
    r, c = rng.random(5000) * 300, rng.random(5000) * 500
    np.testing.assert_allclose(
        patch_field_apply(nodes, 25, r, c, d),
        patch_field_matrix(nodes, 25, r, c)[0] @ d,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        patch_field_apply(nodes[:2], 25, r, c, d[:2]),
        patch_field_matrix(nodes[:2], 25, r, c)[0] @ d[:2],
        atol=1e-10,
    )


def test_inverse_undoes_bent_field() -> None:
    """trialWarpInverse: back to the consensus points to 1e-5 px."""
    rng = np.random.default_rng(3)
    nodes = np.column_stack([rng.random(12) * 200 + 50, rng.random(12) * 400 + 50])
    a = np.array([[1.004, 0.002, 0.7], [-0.003, 0.997, -1.2]])
    d = (a[:, :2] @ nodes.T + a[:, 2:3] - nodes.T).T
    d = d + 0.4 * rng.standard_normal(d.shape)
    warp = TrialWarp(a[None], nodes, 30.0, d[None])
    r0, c0 = rng.random(1000) * 300, rng.random(1000) * 500
    r_t, c_t = warp.coords(0, r0, c0)
    r1, c1 = warp.inverse(0, r_t, c_t)
    assert max(np.abs(r1 - r0).max(), np.abs(c1 - c0).max()) < 1e-5
    rigid = TrialWarp.from_shifts([[0.25, -1.5]])
    r2, c2 = rigid.inverse(0, np.array([3.0]), np.array([4.0]))
    assert (r2[0], c2[0]) == (2.75, 5.5)


def test_matlab_conversion_of_a_field() -> None:
    """MATLAB's one-based centres and affine maps convert to zero-based.

    Displacements stay; the map of a point moves with the base.
    """
    rng = np.random.default_rng(4)
    nodes1 = np.column_stack([rng.random(8) * 50 + 10, rng.random(8) * 80 + 10])
    a1 = np.array([[[1.002, 0.001, 0.4], [0.0, 0.999, -0.3]]])
    d = 0.3 * rng.standard_normal((1, 8, 2))
    warp = TrialWarp.from_matlab(a1, nodes1, 12.0, d)
    np.testing.assert_allclose(warp.nodes, nodes1 - 1)
    r0 = rng.random(50) * 60
    c0 = rng.random(50) * 90
    r_t, c_t = warp.coords(0, r0, c0)
    one = TrialWarp(a1, nodes1, 12.0, d)  # read as zero-based: one-based maps
    r1, c1 = one.coords(0, r0 + 1, c0 + 1)
    np.testing.assert_allclose(r_t, r1 - 1, atol=1e-12)
    np.testing.assert_allclose(c_t, c1 - 1, atol=1e-12)
    np.testing.assert_allclose(warp.to_matlab(), a1)


def test_kmeans_finds_separated_clusters() -> None:
    """Three well separated clusters are found from k-means++ starts.

    An empty cluster restarts at the farthest point.
    """
    rng = np.random.default_rng(5)
    centres = np.array([[0.0, 0], [50, 0], [0, 50]])
    x = np.vstack([c + rng.standard_normal((200, 2)) for c in centres])
    labels, cen = kmeans(x, 3, rng, replicates=3)
    found = cen[np.argsort(cen[:, 0] + 2 * cen[:, 1])]
    np.testing.assert_allclose(found, centres, atol=0.5)
    assert np.bincount(labels).tolist() == [200, 200, 200]
    start = np.array([[0.0, 0], [0.5, 0], [1000, 1000]])
    labels, cen = kmeans(x, 3, start=start)
    assert np.bincount(labels, minlength=3).min() > 0
    # the farthest point of a singleton is not moved (that would empty it)
    pts = np.array([[0.0, 0], [10, 0], [11, 0]])
    labels, cen = kmeans(pts, 3, start=np.array([[5.0, 0], [10.5, 0], [1e3, 0]]))
    assert np.isfinite(cen).all()
    assert sorted(np.bincount(labels, minlength=3)) == [1, 1, 1]


def test_patch_size_is_bounded() -> None:
    """A patch needs at least one pixel; one pixel per patch at most."""
    valid = np.zeros((6, 8), bool)
    valid[1:4, 2:6] = True
    with pytest.raises(ValueError, match="patch_px"):
        make_patches(valid, 0.5)
    patch, nodes = make_patches(valid, 1)
    assert nodes.shape[0] == valid.sum()
    assert sorted(patch[valid]) == list(range(1, valid.sum() + 1))
    with pytest.raises(ValueError, match="align_patch_px"):
        PlanParams(align_patch_px=0.5)


def test_patches_have_their_size() -> None:
    """About patch_px pixels each, none under half of it.

    The patches are centred on their pixels.
    """
    valid = np.zeros((120, 160), bool)
    valid[10:100, 20:150] = True
    valid[40:60, 60:90] = False
    patch, nodes = make_patches(valid, 900)
    n = np.bincount(patch[valid], minlength=nodes.shape[0] + 1)[1:]
    assert (patch[~valid] == 0).all() and n.min() >= 450
    assert abs(n.size - valid.sum() / 900) <= 2
    rows, cols = np.nonzero(valid)
    for k in range(nodes.shape[0]):
        sel = patch[rows, cols] == k + 1
        np.testing.assert_allclose(nodes[k], [rows[sel].mean(), cols[sel].mean()], atol=1e-9)


@pytest.fixture(scope="module")
def synthetic_neuron() -> SyntheticNeuron:
    """Build the labeled neuron of MATLAB's test and its scanned pixels.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.random.Generator]
        The labeled neuron, its scanned pixels and the random generator that
        made them (shared by the tests).
    """
    rng = np.random.default_rng(1)
    truth, scan = neuron(rng)
    return truth, scan, rng


def test_affine_recovers_known_maps(synthetic_neuron: SyntheticNeuron) -> None:
    """The relative maps between trials are recovered to 0.05 px.

    This is much better than the rigid start.
    """
    truth, scan, rng = synthetic_neuron
    m, _, u, a0 = trials(truth, scan, False, rng)
    a, info = align_trials_affine(m, a0)
    warp = TrialWarp(a)
    err, err0 = field_error(warp.coords, u, a0, truth, scan)
    assert err < 0.05 and err < err0 / 5
    assert np.all(info.corr > 0.9)


def test_patchwise_recovers_bends(synthetic_neuron: SyntheticNeuron) -> None:
    """Smooth bends (over ~40 px) on top of affine maps are recovered to 0.08 px.

    This is much better than the rigid start and beyond an affine fit; no
    patch under half the target size.
    """
    truth, scan, rng = synthetic_neuron
    m, mh, u, a0 = trials(truth, scan, True, rng)
    fit, info = align_trials_patchwise(m, a0, mh, 1500)
    warp = TrialWarp(fit.affine, fit.nodes, fit.sigma, fit.disp, fit.patch)
    err, err0 = field_error(warp.coords, u, a0, truth, scan)
    assert err < 0.08 and err < err0 / 3
    assert fit.nodes.shape[0] > 10 and info.n_px.min() >= 750
    a, _ = align_trials_affine(m, a0)
    err_a, _ = field_error(TrialWarp(a).coords, u, a0, truth, scan)
    assert err < 0.7 * err_a
    # the plane is the field's affine part: equal at the plane's points
    plane = TrialWarp(fit.affine)
    np.testing.assert_allclose(np.mean(fit.affine[:, :, :2], axis=0), np.eye(2), atol=1e-3)
    assert np.isfinite(plane.coords(0, 1.0, 1.0)[0])


def test_patchwise_adds_nothing_without_bends(synthetic_neuron: SyntheticNeuron) -> None:
    """Affine maps only: the patchwise field is as good as the affine fit."""
    truth, scan, rng = synthetic_neuron
    m, mh, u, a0 = trials(truth, scan, False, rng)
    fit, _ = align_trials_patchwise(m, a0, mh, 1500)
    warp = TrialWarp(fit.affine, fit.nodes, fit.sigma, fit.disp)
    err, _ = field_error(warp.coords, u, a0, truth, scan)
    assert err < 0.05


def test_patchwise_given_patches_and_without_halves() -> None:
    """Given its own patches back, the fit is the same.

    Without halves the departures are kept as fitted (weight 1) and the fit
    still runs.
    """
    rng = np.random.default_rng(7)
    truth, scan = neuron(rng, (70, 90))
    m, mh, _, a0 = trials(truth, scan, True, rng, n_trials=3)
    fit, info = align_trials_patchwise(m, a0, mh, 600, n_rounds=1)
    again, _ = align_trials_patchwise(m, a0, mh, 600, n_rounds=1, patches=(fit.patch, fit.nodes))
    np.testing.assert_array_equal(again.disp, fit.disp)
    assert np.all((info.weight >= 0) & (info.weight <= 1))
    plain, plain_info = align_trials_patchwise(m, a0, None, 600, n_rounds=1)
    np.testing.assert_array_equal(plain_info.weight, 1.0)
    assert np.isnan(plain_info.noise_sd).all()
    assert np.isfinite(plain.disp).all()


def test_too_few_trials_or_pixels_keep_the_start() -> None:
    """With fewer than 2 trials to fit, the maps are the starting ones."""
    m = np.random.default_rng(6).random((2, 30, 40))
    a0 = np.array([np.eye(2, 3), np.full((2, 3), np.nan)])
    a, _info = align_trials_affine(m, a0)
    np.testing.assert_array_equal(a, a0)
    fit, _ = align_trials_patchwise(m, a0)
    assert fit.nodes.shape[0] == 0
    np.testing.assert_array_equal(fit.affine, a0)
    assert CubicInterpolant(m[0]).shape == (30, 40)


@pytest.fixture
def refiners(monkeypatch: pytest.MonkeyPatch) -> list[alignment_mod._TrialRefiner]:
    """Record the trial refiners the alignments make.

    Returns
    -------
    list
        The refiners made, in order of creation (filled while the test runs).
    """
    made = []

    class Recorded(alignment_mod._TrialRefiner):
        """A refiner that is recorded."""

        def __init__(self, *args: object, **kw: object) -> None:
            """Record it."""
            super().__init__(*args, **kw)
            made.append(self)

    monkeypatch.setattr(alignment_mod, "_TrialRefiner", Recorded)
    return made


def _blas_count() -> int:
    """Return the BLAS thread count of this process (skip where it cannot be read).

    Returns
    -------
    int
        The one BLAS thread count of this process.
    """
    from giant_python.parallel import blas_threads

    counts = blas_threads()
    if counts is None or len(set(counts.values())) != 1:
        pytest.skip("this process's BLAS thread count cannot be read")
    return next(iter(counts.values()))


def test_patchwise_refits_in_workers_are_the_same(
    synthetic_neuron: SyntheticNeuron,
    refiners: list[alignment_mod._TrialRefiner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trials refit by worker processes give every field of the fit, bit for bit.

    This holds for each round's and the halves' refits, and for the fit's
    diagnostics made here. The workers have this process's BLAS thread count,
    not the one its environment names, and OpenBLAS's idle timeout, which
    this process's environment keeps (starts 2 processes).
    """
    from giant_python.parallel import BLAS_IDLE

    truth, scan, _rng = synthetic_neuron
    m, mh, _, a0 = trials(truth, scan, True, np.random.default_rng(3), n_trials=8)
    here, info = align_trials_patchwise(m, a0, mh, 1500, n_rounds=1)
    assert refiners[-1].started is None and refiners[-1].in_workers == 0
    n = _blas_count()
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", str(1 if n != 1 else 2))
    monkeypatch.setenv(BLAS_IDLE[0], "28")
    there, info2 = align_trials_patchwise(m, a0, mh, 1500, n_rounds=1, workers=2)
    r = refiners[-1]
    fitted = np.isfinite(info.corr).sum()
    assert fitted == 8
    assert r.in_workers == 3 * fitted  # one round and two halves
    pids = {w["pid"] for w in r.started}
    assert len(pids) == 2 and os.getpid() not in pids
    for w in r.started:
        assert set(w["blas"].values()) == {n}
        assert w["env"][BLAS_IDLE[0]] == BLAS_IDLE[1]
    assert os.environ[BLAS_IDLE[0]] == "28"
    assert r.pool is None  # stopped
    for a, b in ((here, there), (info, info2)):
        for f in fields(a):
            x, y = getattr(a, f.name), getattr(b, f.name)
            assert np.asarray(x).tobytes() == np.asarray(y).tobytes(), f.name


def test_no_refit_workers_without_refits(
    synthetic_neuron: SyntheticNeuron, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without rounds and halves nothing is refit, and no worker starts."""

    def no_pool(*args: object, **kw: object) -> NoReturn:
        """Fail because a pool must not start.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("a pool was started")

    monkeypatch.setattr(alignment_mod, "spawn_pool", no_pool)
    truth, scan, _rng = synthetic_neuron
    m, _, _, a0 = trials(truth, scan, True, np.random.default_rng(3), n_trials=8)
    fit, _ = align_trials_patchwise(m, a0, None, 1500, n_rounds=0, workers=2)
    assert fit.nodes.shape[0] > 0


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "2", None])
def test_workers_must_be_a_positive_integer(bad: object) -> None:
    """The patchwise alignment, the refinement and the plan refuse a bad worker count.

    A number of workers that is not a positive integer is refused.
    """
    from giant_python.extraction.raster.plan import (
        plan_path,
        refine_alignment,
    )

    m = np.zeros((2, 4, 4))
    with pytest.raises(ValueError, match="workers"):
        align_trials_patchwise(m, np.zeros((2, 2, 3)), workers=bad)
    warp = TrialWarp.from_shifts(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="workers"):
        refine_alignment(warp, m, np.arange(2), PlanParams(), workers=bad)
    with pytest.raises(ValueError, match="workers"):
        plan_path([None], workers=bad)
    align_trials_patchwise(m, np.zeros((2, 2, 3)), workers=np.int64(3))


def test_bend_variance_is_reduced_once(synthetic_neuron: SyntheticNeuron) -> None:
    """The bends' variance across trials gives the reliability weight and bend_sd.

    One reduction, one overflow warning for huge maps.
    """
    truth, scan, _rng = synthetic_neuron
    m, _, _, a0 = trials(truth, scan, True, np.random.default_rng(3), n_trials=8)
    fit, _ = align_trials_patchwise(m, a0, None, 1500, n_rounds=0)
    a1 = a0.copy()
    a1[:, :, 2] += 1e200
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        align_trials_patchwise(m, a1, None, 1500, n_rounds=0, patches=(fit.patch, fit.nodes))
    overflow = [w for w in caught if "overflow" in str(w.message)]
    assert len(overflow) == 1


def test_trial_refiner_without_workers_refits_here() -> None:
    """With one worker the refiner refits in this process.

    The trials are refit in their order, as the layout's own refit.
    """
    from giant_python.extraction.raster.alignment import _TrialRefiner

    class Layout:
        """A layout whose refit adds the trial's image mean."""

        def refine(self, s_t: np.ndarray, template: np.ndarray, d: np.ndarray) -> np.ndarray:
            """Return a refit.

            Returns
            -------
            np.ndarray
                The displacements d plus the trial's image mean and the template's sum.
            """
            return d + s_t.mean() + template.sum()

    s = np.arange(12.0).reshape(3, 2, 2)
    disp = np.zeros((3, 2, 4))
    with _TrialRefiner(Layout(), 1) as r:
        assert r.pool is None
        out = r.refine(s, np.ones(1), disp, np.array([2, 0]))
    np.testing.assert_array_equal(out[:, 0, 0], [9.5 + 1, 1.5 + 1])


class _SqrtLayout:
    """A layout whose refit takes square roots of the trial's image and a product.

    The square roots give an invalid value and a warning for a negative pixel.
    """

    def refine(self, s_t: np.ndarray, template: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Return a refit.

        Returns
        -------
        np.ndarray
            The displacements d plus the sum of the square roots of the trial's
            image and the product term.
        """
        return d + np.sqrt(s_t).sum() + (s_t @ s_t.T).sum() * template.sum()


def _refit(
    workers: int,
    s: np.ndarray,
    errors: str = "warn",
    layout: "_SqrtLayout | _WarnThenRaiseLayout | None" = None,
) -> tuple[np.ndarray, alignment_mod._TrialRefiner]:
    """Refit the trials s with :class:`_SqrtLayout` (or layout) and the refiner.

    Returns
    -------
    out : np.ndarray
        The refit displacements.
    r : alignment_mod._TrialRefiner
        The refiner that made them.
    """
    disp = np.zeros((s.shape[0], 2, 3))
    lay = _SqrtLayout() if layout is None else layout
    with np.errstate(invalid=errors):
        with alignment_mod._TrialRefiner(lay, workers) as r:
            out = r.refine(s, np.ones(2), disp, np.arange(s.shape[0]))
    return out, r


class _WarnThenRaiseLayout:
    """A layout whose refit warns and then fails."""

    def refine(self, s_t: np.ndarray, template: np.ndarray, d: np.ndarray) -> NoReturn:
        """Warn and then fail, as a refit that fails.

        Raises
        ------
        FloatingPointError
            Always.
        """
        warnings.warn("first", RuntimeWarning)
        raise FloatingPointError("later")


def test_refit_workers_give_their_warnings_before_their_exception() -> None:
    """A refit that warns and then raises gives the warning and then the exception.

    This holds in a worker as here: with warnings as errors the warning is
    what is raised (starts 2 processes, twice).
    """
    _blas_count()
    s = np.ones((3, 2, 4))
    lay = _WarnThenRaiseLayout()
    for workers in (1, 2):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            with pytest.raises(FloatingPointError, match="later"):
                _refit(workers, s, layout=lay)
        assert [str(w.message) for w in got] == ["first"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeWarning, match="first"):
                _refit(workers, s, layout=lay)
    assert _no_children()


@pytest.mark.parametrize("where", ["probe", "start", "daemon"])
def test_refits_stay_here_when_workers_cannot_start(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """The trials are refit here when no worker can be used.

    This is so when this process's BLAS threads cannot be read (the probe
    fails), the workers cannot be started (a broken pool, as from a script
    read from standard input) or this process is daemonic (it may not have
    children: no start is tried); a failed start warns.
    """
    from concurrent.futures.process import BrokenProcessPool

    starts = []

    def probe() -> dict[str, int]:
        """Return a readable thread count, or fail as a probe that fails.

        Returns
        -------
        dict
            The BLAS thread counts by library.

        Raises
        ------
        OSError
            If where is "probe".
        """
        if where == "probe":
            raise OSError("no")
        return {"lib": 2}

    def start(*args: object, **kw: object) -> NoReturn:
        """Fail as a start that fails.

        Raises
        ------
        BrokenProcessPool
            Always.
        """
        starts.append(args)
        raise BrokenProcessPool("no")

    if where == "daemon":
        monkeypatch.setattr(multiprocessing.current_process(), "daemon", True)
    monkeypatch.setattr(alignment_mod, "blas_threads", probe)
    monkeypatch.setattr(alignment_mod, "spawn_pool", start)
    s = np.arange(24.0).reshape(3, 2, 4) + 1
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        out, r = _refit(2, s)
    told = [w for w in got if "could not be started" in str(w.message)]
    assert len(starts) == len(told) == (where == "start")
    assert r.pool is None and r.in_workers == 0
    assert out.tobytes() == _refit(1, s)[0].tobytes()


def test_unguarded_script_runs_once(tmp_path: Path) -> None:
    """A script that refits with workers at its top level runs once.

    The script refits outside if __name__ == "__main__":. Its workers,
    which import the script again, end at their own attempt to start workers
    instead of refitting here and running the rest of the script (starts a
    Python process, which starts 2 more). The script's process is told that
    its workers could not be started and refits in itself.
    """
    import subprocess
    import sys

    import giant_python

    script = tmp_path / "script.py"
    done = tmp_path / "done.txt"
    script.write_text(
        "import warnings\n"
        "import numpy as np\n"
        "from giant_python.extraction.raster import alignment\n"
        "class Layout:\n"
        "    def refine(self, s_t, template, d):\n"
        "        return d + s_t.sum()\n"
        "alignment.blas_threads = lambda: {'lib': 2}\n"
        "with warnings.catch_warnings(record=True) as got:\n"
        "    warnings.simplefilter('always')\n"
        "    with alignment._TrialRefiner(Layout(), 2) as r:\n"
        "        out = r.refine(np.ones((8, 2, 4)), np.ones(2),\n"
        "                       np.zeros((8, 2, 3)), np.arange(8))\n"
        "told = sum('could not be started' in str(w.message) for w in got)\n"
        f"with open({str(done)!r}, 'a') as f:\n"
        "    f.write(f'{out.shape} {told}\\n')\n"
    )
    src = os.path.dirname(os.path.dirname(giant_python.__file__))
    env = dict(os.environ, PYTHONPATH=src, OPENBLAS_NUM_THREADS="2")
    run = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    # once, in the script's own process, after its failed start
    assert done.read_text().splitlines() == ["(8, 2, 3) 1"]


def test_a_failed_refit_cancels_those_still_waiting() -> None:
    """When a refit fails in a worker, the refiner closes the iterator of the round's refits.

    That cancels those still waiting, before the error is raised.
    """

    class Pool:
        """A pool whose first refit fails.

        It records whether its iterator was closed, and how many results were
        taken.
        """

        closed, taken = False, 0

        def map(
            self, func: Callable[..., object], tasks: Iterable[object]
        ) -> Iterator[tuple[None, list, FloatingPointError | None]]:
            """Yield the first result with an error, then results for ever.

            Yields
            ------
            tuple
                A result of a refit: nothing, no warnings and the error, which is
                set only for the first.
            """
            try:
                yield None, [], FloatingPointError("first")
                while True:
                    Pool.taken += 1
                    yield None, [], None
            finally:
                Pool.closed = True

        def shutdown(self, *args: object, **kw: object) -> None:
            """Nothing to stop."""

    r = alignment_mod._TrialRefiner(_SqrtLayout(), 2)
    r._tried, r.pool = True, Pool()
    s = np.ones((5, 2, 4))
    with pytest.raises(FloatingPointError, match="first"):
        r.refine(s, np.ones(2), np.zeros((5, 2, 3)), np.arange(5))
    assert Pool.closed and Pool.taken == 0


def test_refits_stay_here_when_numpy_calls_a_function(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under np.errstate(invalid='call') no worker starts and the function is called here.

    Nor does one start under 'print'.
    """

    def no_pool(*args: object, **kw: object) -> NoReturn:
        """Fail because a pool must not start.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("a pool was started")

    monkeypatch.setattr(alignment_mod, "spawn_pool", no_pool)
    s = np.arange(24.0).reshape(3, 2, 4)
    s[1, 0, 0] = -1.0
    calls = []
    old = np.seterrcall(lambda kind, flag: calls.append(kind))
    try:
        out, r = _refit(2, s, "call")
    finally:
        np.seterrcall(old)
    assert calls and r.pool is None and r.in_workers == 0
    assert out.tobytes() == _refit(1, s)[0].tobytes()
    out, r = _refit(2, s, "print")
    assert r.pool is None and r.in_workers == 0


def test_refit_workers_keep_numpy_errors_and_warnings() -> None:
    """Refits in workers raise under np.errstate(invalid='raise') as here.

    The workers end, and give their warnings here, at the same places,
    through this process's filters (starts 2 processes, 3 times).
    """
    _blas_count()
    s = np.arange(24.0).reshape(3, 2, 4)
    s[1, 0, 0] = -1.0
    caught = {}
    for workers in (1, 2):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            out, r = _refit(workers, s)
        caught[workers] = [(type(w.message), str(w.message), w.filename, w.lineno) for w in got]
        if workers == 1:
            here = out
    assert r.in_workers == 3
    assert caught[1] and caught[2] == caught[1]
    assert out.tobytes() == here.tobytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning):
            _refit(2, s)
    with pytest.raises(FloatingPointError):
        _refit(1, s, "raise")
    with pytest.raises(FloatingPointError):
        _refit(2, s, "raise")
    assert _no_children()


def _no_children(seconds: float = 30.0) -> bool:
    """Whether this process's children end within seconds.

    A stopped pool's workers end by themselves once their refits have.

    Returns
    -------
    bool
        True if this process has no child left within seconds.
    """
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not multiprocessing.active_children():
            return True
        time.sleep(0.1)
    return False


def test_refit_workers_have_this_process_blas_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workers' BLAS has this process's thread count, whatever the environment says.

    OpenBLAS's idle timeout is set in the workers only, also when it was
    unset here (starts 2 processes).
    """
    from giant_python.parallel import BLAS_IDLE

    n = _blas_count()
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", str(1 if n != 1 else 2))
    monkeypatch.delenv(BLAS_IDLE[0], raising=False)
    _, r = _refit(2, np.ones((8, 2, 4)))
    assert r.in_workers == 8 and len(r.started) == 2
    for w in r.started:
        assert set(w["blas"].values()) == {n}
        assert w["env"][BLAS_IDLE[0]] == BLAS_IDLE[1]
        assert w["env"]["OPENBLAS_NUM_THREADS"] == str(n)
    assert BLAS_IDLE[0] not in os.environ
    assert os.environ["OPENBLAS_NUM_THREADS"] == str(1 if n != 1 else 2)


@pytest.mark.parametrize("counts", [None, {"a": 2, "b": 3}, {"a": 999}], ids=str)
def test_refits_stay_here_when_workers_cannot_match(
    monkeypatch: pytest.MonkeyPatch, counts: dict[str, int] | None
) -> None:
    """No worker starts when this process's BLAS thread count cannot be matched.

    It cannot be read or is not one number; workers whose count differs (999:
    more than OpenBLAS takes) are stopped. The trials are then refit here
    (999 starts 2 processes).
    """
    if counts is None or len(set(counts.values())) > 1:

        def no_pool(*args: object, **kw: object) -> NoReturn:
            """Fail because a pool must not start.

            Raises
            ------
            AssertionError
                Always.
            """
            raise AssertionError("a pool was started")

        monkeypatch.setattr(alignment_mod, "spawn_pool", no_pool)
    monkeypatch.setattr(alignment_mod, "blas_threads", lambda: counts)
    s = np.arange(24.0).reshape(3, 2, 4)
    out, r = _refit(2, s)
    assert r.pool is None and r.started is None and r.in_workers == 0
    assert out.tobytes() == _refit(1, s)[0].tobytes()
    assert _no_children()
