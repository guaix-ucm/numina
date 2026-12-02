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


def check_spkernel(spkernel):
    """
    Check the kernel used for convolution in the spectral direction.

    Parameters
    ----------
    spkernel : numpy.ndarray or None
        Kernel to be checked. It must be None (no convolution) or a
        numpy.ndarray with shape (1, N), where N is odd, and whose
        elements add up to 1.

    Raises
    ------
    ValueError
        If the kernel is not None and it is not a numpy.ndarray with
        shape (1, N), N is even, or the sum of its elements is not 1.

    Notes
    -----
    The kernel is applied with ``scipy.signal.convolve2d`` using
    ``mode="same"``, which does not normalize the kernel: a kernel whose
    elements do not add up to 1 would scale the total flux. In addition,
    with ``mode="same"`` an even-length kernel would shift the spectra
    by half a pixel along the wavelength axis.
    """
    if spkernel is None:
        return
    if not isinstance(spkernel, np.ndarray) or spkernel.ndim != 2 or spkernel.shape[0] != 1:
        raise ValueError(f"spkernel must be a numpy.ndarray with shape (1, N), got {spkernel!r}")
    if spkernel.shape[1] % 2 == 0:
        raise ValueError(f"spkernel must have an odd number of elements, got shape {spkernel.shape}")
    if not np.isclose(np.sum(spkernel), 1.0):
        raise ValueError(f"spkernel must be normalized (sum of elements must be 1.0), got sum={np.sum(spkernel)}")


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
    spkernel : numpy.ndarray or None, optional
        The kernel to be used for convolution in the spectral direction.
        It must have shape (1, N), with N odd, and its elements must add
        up to 1 (see `check_spkernel`). If None (default) or with shape
        (1, 1), no convolution is applied.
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

    # check the spectral kernel
    logger.debug(f"{spkernel=}")
    check_spkernel(spkernel)
    if spkernel is None or spkernel.shape == (1, 1):
        # no kernel, or identity kernel (a single element, which must be 1
        # since the kernel is normalized)
        convolved_data = image2d_rss_method1
    else:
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
