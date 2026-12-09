"""Tests of the polynomial fits with rejection of polfit_residuals"""

import numpy as np
import pytest

from numina.array.display.polfit_residuals import (
    _cook_distance_closed_form,
    polfit_residuals,
    polfit_residuals_with_cook_rejection,
)


def cook_distance_refits(x, y, deg, reject):
    """Cook's distances with one fit without each point"""
    _, yres = polfit_residuals(x, y, deg, reject=reject)
    residual_variance = np.sum(yres * yres) / float(x.size - reject.sum() - deg - 1)
    distances = np.full(x.size, np.inf)
    for i in np.flatnonzero(~reject):
        reject_cook = reject.copy()
        reject_cook[i] = True
        _, yres_cook = polfit_residuals(x, y, deg, reject=reject_cook)
        distances[i] = np.sum(yres_cook[~reject] ** 2) / (2 * residual_variance)
    return yres, residual_variance, distances


@pytest.mark.parametrize("seed", range(10))
def test_cook_distance_closed_form(seed):
    rng = np.random.default_rng(seed)
    npoints = int(rng.integers(10, 60))
    deg = int(rng.integers(1, 5))
    x = np.sort(rng.uniform(0, 100, npoints))
    y = np.polynomial.polynomial.polyval(x / 100, rng.normal(size=deg + 1)) + rng.normal(0, 0.01, npoints)
    reject = np.zeros(npoints, dtype=bool)
    reject[rng.integers(0, npoints, 2)] = True
    yres, residual_variance, expected = cook_distance_refits(x, y, deg, reject)
    result = _cook_distance_closed_form(x, yres, deg, reject, residual_variance)
    assert np.all(np.isinf(result[reject]))
    assert np.allclose(result[~reject], expected[~reject], rtol=1e-8)


def test_cook_distance_closed_form_repeated_abscissae():
    """A point with leverage 1: the fits without each point are needed"""
    # without the last point only two different abscissae are left for a parabola
    x = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0])
    reject = np.zeros(6, dtype=bool)
    assert _cook_distance_closed_form(x, np.zeros(6), 2, reject, 1.0) is None
    x = np.full(6, 2.0)
    assert _cook_distance_closed_form(x, np.zeros(6), 1, reject, 1.0) is None


def test_cook_rejection_outlier():
    """The outlier is the only point rejected"""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 100, 40)
    y = 1.0 + 0.2 * x - 1e-3 * x**2 + rng.normal(0, 0.01, x.size)
    y[17] += 1.0
    _, _, reject = polfit_residuals_with_cook_rejection(x, y, 2, times_sigma_cook=10)
    assert np.flatnonzero(reject).tolist() == [17]
