"""Tests for the simulation of photons following a 2D image read from a FITS file"""

import logging

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

from numina.instrument.simulation.ifu.simulate_image2d_from_fitsfile import simulate_image2d_from_fitsfile

PLATE_SCALE = 0.1 * u.arcsec / u.pix


def run_simulation(tmp_path, image2d, nphotons, seed=1234):
    """Simulate photons following image2d, with one image pixel per IFU pixel.

    The diagonal field of view is chosen so that the scale factors
    between the image pixels and the IFU pixels are equal to 1.
    """
    infile = tmp_path / "image2d.fits"
    fits.PrimaryHDU(image2d).writeto(infile, overwrite=True)
    naxis2, naxis1 = image2d.shape
    diagonal_fov_arcsec = np.sqrt(naxis1**2 + naxis2**2) * u.pix * PLATE_SCALE
    return simulate_image2d_from_fitsfile(
        infile=infile,
        diagonal_fov_arcsec=diagonal_fov_arcsec,
        plate_scale_x=PLATE_SCALE,
        plate_scale_y=PLATE_SCALE,
        nphotons=nphotons,
        rng=np.random.default_rng(seed),
        background_to_subtract="none",
        logger=logging.getLogger(__name__),
    )


def test_single_bright_pixel(tmp_path):
    """All the photons fall within the only pixel with signal (no leakage to other pixels)"""
    nphotons = 10000
    image2d = np.zeros((3, 4))
    image2d[1, 3] = 5.0  # last pixel of the central row
    x, y = run_simulation(tmp_path, image2d, nphotons)
    assert len(x) == len(y) == nphotons
    # pixel (i, j) spans [j - (naxis1 - 1) / 2 - 0.5, j - (naxis1 - 1) / 2 + 0.5] along X
    # and [i - (naxis2 - 1) / 2 - 0.5, i - (naxis2 - 1) / 2 + 0.5] along Y
    assert np.all((x >= 1.0) & (x <= 2.0))
    assert np.all((y >= -0.5) & (y <= 0.5))


def test_probability_proportional_to_signal(tmp_path):
    """The fraction of photons in each pixel is proportional to its signal"""
    nphotons = 100000
    image2d = np.array([[1.0, 0.0], [0.0, 3.0]])
    x, y = run_simulation(tmp_path, image2d, nphotons)
    # pixel (1, 1) spans [0, 1] along both axes; pixel (0, 0) spans [-1, 0]
    fraction_11 = np.sum((x > 0) & (y > 0)) / nphotons
    fraction_00 = np.sum((x < 0) & (y < 0)) / nphotons
    sigma = np.sqrt(0.75 * 0.25 / nphotons)  # binomial standard deviation
    assert fraction_11 == pytest.approx(0.75, abs=5 * sigma)
    assert fraction_00 + fraction_11 == 1.0


def test_uniform_image_centered(tmp_path):
    """The center of the image corresponds to offset (0, 0)"""
    nphotons = 200000
    naxis2, naxis1 = 4, 6
    x, y = run_simulation(tmp_path, np.ones((naxis2, naxis1)), nphotons)
    # the photons cover [-naxis1 / 2, naxis1 / 2] x [-naxis2 / 2, naxis2 / 2]
    assert np.all(np.abs(x) <= naxis1 / 2)
    assert np.all(np.abs(y) <= naxis2 / 2)
    assert np.ptp(x) > 0.999 * naxis1
    assert np.ptp(y) > 0.999 * naxis2
    # statistical uncertainty of the mean: ~naxis / sqrt(12 * nphotons) ~ 0.004
    assert np.mean(x) == pytest.approx(0.0, abs=0.03)
    assert np.mean(y) == pytest.approx(0.0, abs=0.03)


def test_image_without_signal(tmp_path):
    """An image without signal is rejected"""
    with pytest.raises(ValueError, match="No signal"):
        run_simulation(tmp_path, np.zeros((3, 4)), nphotons=10)
