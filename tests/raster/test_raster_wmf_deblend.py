"""Numerical regressions for the sampled-source fit in findSourcesWMF."""

import numpy as np

from giant_python.extraction.raster.alignment import CubicInterpolant
from giant_python.extraction.raster.wmf import _design, _fit_seeds, _ridge_ls


def test_design_zeroes_exterior_samples_before_differencing() -> None:
    """A constant patch has nonzero gradients at its support boundary."""
    k = np.ones((9, 9))
    valid = np.ones_like(k, dtype=bool)
    p = np.array([[4.0, 4.0]])
    design, pix = _design(p, CubicInterpolant(k), 4, 9, 9, valid, deriv=True)
    np.testing.assert_array_equal(pix, np.arange(81))

    # MATLAB differences samples 0.25 px to either side. At each edge the
    # exterior sample is zero, giving a signed gradient of 1 / 0.5.
    ky = np.zeros_like(k)
    ky[0], ky[-1] = 2, -2
    expected = np.column_stack((k.T.ravel(), ky.T.ravel(), ky.ravel()))
    np.testing.assert_array_equal(design.toarray(), expected)

    coeff = np.array([1.7, 0.4, -0.2])
    diagonal = np.array([81, 72, 72])
    fitted = _ridge_ls(design, expected @ coeff)
    np.testing.assert_allclose(fitted, coeff * diagonal / (diagonal + 81e-6), rtol=1e-13)


def test_fit_shift_bound_applies_to_each_axis() -> None:
    """A diagonal displacement can exceed 1.5 px in Euclidean distance."""
    axis = np.arange(-4, 5)
    k = np.exp(-(axis[:, None] ** 2 + axis**2) / 2)
    k /= k.sum()
    z = np.zeros((17, 17))
    z[4:13, 4:13] = k  # source centred at [8, 8]
    p = np.array([[6.0, 6.0]])
    fitted, _, _ = _fit_seeds(z, p, p, CubicInterpolant(k), 4, z >= 0, 1.5)
    np.testing.assert_array_equal(fitted, [[7.5, 7.5]])
