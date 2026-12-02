"""Tests for the computation of the image3d IFU from the image2d RSS (method 1)"""

import astropy.units as u
import numpy as np
import pytest
from astropy.units import Quantity

from numina.instrument.simulation.ifu.compute_image3d_ifu_from_rss_method1 import (
    check_spkernel,
    compute_image3d_ifu_from_rss_method1,
)

NSLICES = 3
NOVERSAMPLING_SLICE_WIDTH = 2
NAXIS1_IFU = Quantity(value=NSLICES * NOVERSAMPLING_SLICE_WIDTH, unit=u.pix, dtype=int)
NAXIS2_IFU = Quantity(value=5, unit=u.pix, dtype=int)
NAXIS1_DETECTOR = Quantity(value=20, unit=u.pix, dtype=int)


def synthetic_rss():
    """RSS image with flux far from the borders of the spectral range"""
    rng = np.random.default_rng(1357)
    image2d_rss = np.zeros((NAXIS2_IFU.value * NSLICES, NAXIS1_DETECTOR.value))
    image2d_rss[:, 5:15] = rng.uniform(1, 10, size=(NAXIS2_IFU.value * NSLICES, 10))
    return image2d_rss


def compute_cube(image2d_rss, spkernel):
    return compute_image3d_ifu_from_rss_method1(
        image2d_rss_method1=image2d_rss,
        naxis1_detector=NAXIS1_DETECTOR,
        naxis1_ifu=NAXIS1_IFU,
        naxis2_ifu=NAXIS2_IFU,
        nslices=NSLICES,
        noversampling_slice_width=NOVERSAMPLING_SLICE_WIDTH,
        spkernel=spkernel,
    )


@pytest.mark.parametrize("spkernel", [None, np.array([[1.0]]), np.array([[0.25, 0.50, 0.25]])])
def test_check_spkernel_valid(spkernel):
    check_spkernel(spkernel)


@pytest.mark.parametrize(
    "spkernel, match",
    [
        ([[0.25, 0.50, 0.25]], "shape"),  # list instead of numpy.ndarray
        (np.array([0.25, 0.50, 0.25]), "shape"),  # 1D array
        (np.full((3, 3), 1 / 9), "shape"),  # 2D kernel
        (np.array([[0.5, 0.5]]), "odd number"),
        (np.array([[1.0, 1.0, 1.0]]), "normalized"),  # all ones: must not be taken as the identity
        (np.array([[2.0]]), "normalized"),
    ],
)
def test_check_spkernel_invalid(spkernel, match):
    with pytest.raises(ValueError, match=match):
        check_spkernel(spkernel)


def test_identity_kernel_equals_no_kernel():
    image2d_rss = synthetic_rss()
    np.testing.assert_array_equal(compute_cube(image2d_rss, None), compute_cube(image2d_rss, np.array([[1.0]])))


def test_kernel_conserves_flux_and_blurs():
    image2d_rss = synthetic_rss()
    cube_none = compute_cube(image2d_rss, None)
    cube_kernel = compute_cube(image2d_rss, np.array([[0.25, 0.50, 0.25]]))
    assert cube_kernel.shape == (NAXIS1_DETECTOR.value, NAXIS2_IFU.value, NAXIS1_IFU.value)
    np.testing.assert_allclose(np.sum(cube_kernel), np.sum(cube_none))
    np.testing.assert_allclose(np.sum(cube_none), np.sum(image2d_rss))
    # the convolution spreads the flux into the neighbouring wavelength pixels
    assert np.all(cube_none[4, :, :] == 0)
    assert np.all(cube_kernel[4, :, :] > 0)
    # the spectra are not shifted: the flux-weighted mean wavelength pixel is preserved
    k = np.arange(NAXIS1_DETECTOR.value)
    mean_none = np.sum(k[:, None, None] * cube_none) / np.sum(cube_none)
    mean_kernel = np.sum(k[:, None, None] * cube_kernel) / np.sum(cube_kernel)
    np.testing.assert_allclose(mean_kernel, mean_none)
