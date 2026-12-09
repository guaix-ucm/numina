"""Tests for saving the detector image computed with method 0"""

import numpy as np
import pytest
from astropy.io import fits

from numina.instrument.simulation.ifu.save_image2d_detector_method0 import (
    image2d_detector_as_saved,
    save_image2d_detector_method0,
)


def synthetic_detector():
    """Detector image with negative, fractional and too large values"""
    return np.array(
        [
            [-3.2, -0.4, 0.0, 0.4],
            [0.6, 1.5, 2.5, 10.49],
            [100.51, 65534.6, 65535.0, 65535.4],
            [65535.6, 70000.0, 1.0e6, 12.0],
        ]
    )


def test_image2d_detector_as_saved_bitpix16():
    """BITPIX=16: values clipped to [0, 65535] and rounded, input not modified"""
    image2d = synthetic_detector()
    image2d_orig = image2d.copy()
    result = image2d_detector_as_saved(image2d, bitpix=16)
    np.testing.assert_array_equal(image2d, image2d_orig)
    assert result.dtype == np.uint16
    # note that np.round rounds half to even (1.5 -> 2, 2.5 -> 2)
    expected = np.array(
        [
            [0, 0, 0, 0],
            [1, 2, 2, 10],
            [101, 65535, 65535, 65535],
            [65535, 65535, 65535, 12],
        ]
    )
    np.testing.assert_array_equal(result, expected)


def test_image2d_detector_as_saved_bitpix_minus32():
    """BITPIX=-32: float32 copy of the input"""
    image2d = synthetic_detector()
    result = image2d_detector_as_saved(image2d, bitpix=-32)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, image2d.astype(np.float32))
    # the result is a new array, even if the input is already float32
    image2d_float32 = image2d.astype(np.float32)
    assert image2d_detector_as_saved(image2d_float32, bitpix=-32) is not image2d_float32


def test_image2d_detector_as_saved_invalid_bitpix():
    """Only BITPIX=16 and BITPIX=-32 are supported"""
    with pytest.raises(ValueError, match="Unsupported BITPIX"):
        image2d_detector_as_saved(synthetic_detector(), bitpix=8)


@pytest.mark.parametrize("bitpix", [16, -32])
def test_save_image2d_detector_method0_does_not_modify_input(tmp_path, bitpix):
    """The saved file contains the image returned by image2d_detector_as_saved"""
    image2d = synthetic_detector()
    image2d_orig = image2d.copy()
    save_image2d_detector_method0(
        header_keys=fits.Header(),
        image2d_detector_method0=image2d,
        prefix_intermediate_fits="test",
        bitpix=bitpix,
        output_dir=tmp_path,
    )
    np.testing.assert_array_equal(image2d, image2d_orig)
    with fits.open(tmp_path / "test_detector_2D_method0.fits") as hdul:
        assert hdul[0].header["BITPIX"] == bitpix
        np.testing.assert_array_equal(hdul[0].data, image2d_detector_as_saved(image2d_orig, bitpix=bitpix))
