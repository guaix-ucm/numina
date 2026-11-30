#
# Copyright 2025-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#
"""Compute image3d IFU from RSS image"""

import logging

import numpy as np
from scipy.signal import convolve2d


def compute_image3d_ifu_from_rss_method1(
    image2d_rss_method1,
    naxis1_detector,
    naxis1_ifu,
    naxis2_ifu,
    nslices,
    noversampling_slice_width,
    spkernel=None,
    logger=None,
):
    """
    Compute the image3d IFU from the image2d RSS using method 1.

    Parameters
    ----------
    image2d_rss_method1 : numpy.ndarray
        The input RSS image.
    naxis1_detector : int
        Number of pixels in the first axis of the detector image
        (dispersion direction).
    naxis1_ifu : int
        Number of pixels in the first axis of the IFU image.
    naxis2_ifu : int
        Number of pixels in the second axis of the IFU image.
    nslices : int
        Number of slices in the IFU image.
    noversampling_slice_width : int
        Oversampling factor in the slice width direction.
    spkernel : numpy.ndarray, optional
        The kernel to be used for convolution in the spectral direction.
    logger : logging.Logger or None, optional
        Logger for logging messages. If None, a default logger will be used.

    Returns
    -------
    image3d_ifu_method1 : numpy.ndarray
        The output IFU image.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    logger.debug("[green]* Computing image3d IFU from image2d RSS method 1[/green]")

    # kernel in the spectral direction
    # TODO: this is valid only for FRIDA
    spkernel = np.array([[0.25, 0.50, 0.25]])
    if spkernel is None:
        convolved_data = image2d_rss_method1
    else:
        # check kernel is 1D
        if spkernel.ndim != 2 or spkernel.shape[0] != 1:
            raise ValueError("spkernel must be a 1D array with shape (1, N)")
        # convolve RSS image
        convolved_data = convolve2d(image2d_rss_method1, spkernel, boundary="fill", fillvalue=0, mode="same")

    # Compute the oversampling factor (number of pixels spanned by the width of the slices)
    image3d_ifu_method1 = np.zeros((naxis1_detector.value, naxis2_ifu.value, naxis1_ifu.value))
    logger.debug(f"{image3d_ifu_method1.shape=}")
    for islice in range(nslices):
        j1 = islice * noversampling_slice_width
        i1 = islice * naxis2_ifu.value
        i2 = i1 + naxis2_ifu.value
        for jdum in range(noversampling_slice_width):
            image3d_ifu_method1[:, :, j1 + jdum] = convolved_data[i1:i2, :].T

    image3d_ifu_method1 /= noversampling_slice_width  # normalize by the oversampling factor
    logger.debug(f"{np.sum(image2d_rss_method1)=}")
    logger.debug(f"{np.sum(convolved_data)=}")
    logger.debug(f"{np.sum(image3d_ifu_method1)=}")

    return image3d_ifu_method1
