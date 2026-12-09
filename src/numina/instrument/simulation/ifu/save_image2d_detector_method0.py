#
# Copyright 2024-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#
import logging

from astropy.io import fits
import numpy as np

from pathlib import Path


def image2d_detector_as_saved(image2d_detector_method0, bitpix, logger=None):
    """Return the detector image with the values and data type to be saved.

    The input array is not modified.

    Parameters
    ----------
    image2d_detector_method0 : `~numpy.ndarray`
        2D array containing the detector image.
    bitpix : int
        BITPIX value for the FITS file. Supported values are:
        - 16: unsigned short integer; the values are clipped to the
          interval [0, 65535] and rounded to the nearest integer
        - -32: 32-bit floating point
    logger : `~logging.Logger`, optional
        Logger for logging messages. If None, the root logger is used.

    Returns
    -------
    image2d_detector_saved : `~numpy.ndarray`
        New 2D array with the values to be saved in the FITS file, with
        data type `numpy.uint16` (BITPIX=16) or `numpy.float32`
        (BITPIX=-32).

    Raises
    ------
    ValueError
        If bitpix is not 16 or -32.
    """

    if logger is None:
        logger = logging.getLogger(__name__)

    if bitpix == 16:
        # avoid negative values
        if image2d_detector_method0.min() < 0:
            logger.warning(
                "Negative values found in the detector image but BITPIX=16 does not support negative values."
            )
            logger.warning("Negative values will be set to 0.")
        # avoid overflow
        if image2d_detector_method0.max() > 65535:
            logger.warning("The maximum value in the detector image is greater than 65535.")
            logger.warning("Values greater than 65535 will be set to 65535 to avoid overflow.")
        # clip (np.clip returns a new array), round to integer and convert to unsigned short
        image2d_detector_saved = np.round(np.clip(image2d_detector_method0, 0, 65535)).astype(np.uint16)
    elif bitpix == -32:
        # astype returns a new array
        image2d_detector_saved = image2d_detector_method0.astype(np.float32)
    else:
        raise ValueError(f"Unsupported BITPIX value: {bitpix}. Supported values are 16 and -32.")

    return image2d_detector_saved


def save_image2d_detector_method0(
    header_keys, image2d_detector_method0, prefix_intermediate_fits, bitpix, logger=None, output_dir="."
):
    """Save the detector image.

    The values and data type of the saved image are those returned by
    `image2d_detector_as_saved`. The input array is not modified.

    Parameters
    ----------
    header_keys : `~astropy.io.fits.header.Header`
        FITS header with additional keywords to be merged together with
        the default keywords.
    image2d_detector_method0 : `~numpy.ndarray`
        2D array containing the detector image.
    prefix_intermediate_fits : str
        Prefix for output intermediate FITS files. If the length of
        this string is 0, no output is generated.
    bitpix : int
        BITPIX value for the FITS file. Supported values are 16 and -32.
    logger : `~logging.Logger`, optional
        Logger for logging messages. If None, the root logger is used.
    output_dir : str or `~pathlib.Path`, optional
        Output directory to store results. Default is the current directory.
    """

    if logger is None:
        logger = logging.getLogger(__name__)

    if len(prefix_intermediate_fits) > 0:
        # --------------------------------------
        # spectroscopic 2D image in the detector
        # --------------------------------------
        hdu = fits.PrimaryHDU(image2d_detector_as_saved(image2d_detector_method0, bitpix=bitpix, logger=logger))
        pos0 = len(hdu.header) - 1
        hdu.header.update(header_keys)
        hdu.header.insert(pos0, ("COMMENT", "FITS (Flexible Image Transport System) format is defined in 'Astronomy"))
        hdu.header.insert(
            pos0 + 1, ("COMMENT", "and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H")
        )
        hdul = fits.HDUList([hdu])
        outfile = f"{prefix_intermediate_fits}_detector_2D_method0.fits"
        logger.info(f"Saving file: {outfile} (BITPIX={bitpix})")
        hdul.writeto(f"{Path(output_dir) / outfile}", overwrite=True)
