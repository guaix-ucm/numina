#
# Copyright 2024-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

from astropy.units import Unit
import numpy as np

from numina.array.distortion import fmap


def update_image2d_rss_detector_method0(
    islice,
    noversampling_slice_width,
    simulated_x_ifu_all,
    simulated_y_ifu_all,
    simulated_wave_all,
    naxis2_ifu,
    bins_y_ifu,
    bins_wave,
    bins_x_detector,
    bins_y_detector,
    wv_cdelt1,
    extra_degradation_spectral_direction,
    dict_ifu2detector,
    image2d_rss_method0,
    image2d_detector_method0,
):
    """Update the two 2D images: RSS and detector.

    The function updates the following 2D arrays:
    - image2d_rss_method0,
    - image2d_detector_method0
    with the photons observed through the slice 'islice'.

    A photon is observed through the slice 'islice' (0-based) when its
    X coordinate in the IFU lies in the half-open interval
    [0.5 + islice * w, 0.5 + (islice + 1) * w), where
    w = noversampling_slice_width. A photon located exactly on the
    border between two slices is therefore assigned to the slice on its
    right, following the same convention as the bins of the 3D data cube
    computed with method 0.

    Note that both arrays are generated simultaneously in
    order to make use of the same value of
    'extra_degradation_spectral_direction'.

    This function can be executed in parallel.

    Parameters
    ----------
    islice : int
        Slice number.
    noversampling_slice_width : int
        Number of IFU pixels spanned by the width of each slice (along
        NAXIS1 of the IFU). The offset of each photon with respect to
        the slice centre (in IFU pixels) is added, with a scale of one
        detector pixel per IFU pixel, to its location along the
        dispersion direction.
    simulated_x_ifu_all : `~astropy.units.Quantity`
        Simulated X coordinates of the photons in the IFU.
    simulated_y_ifu_all : `~astropy.units.Quantity`
        Simulated Y coordinates of the photons in the IFU.
    simulated_wave_all : `~astropy.units.Quantity`
        Simulated wavelengths of the photons in the IFU.
    naxis2_ifu : `~astropy.units.Quantity`
        IFU NAXIS2 (along the slice)
    bins_y_ifu : `~numpy.ndarray`
        Bin edges in the naxis2_ifu direction
        (along the slice).
    bins_wave : `~numpy.ndarray`
        Bin edges in the wavelength direction.
    bins_x_detector : `~numpy.ndarray`
        Bin edges in the naxis1_detector direction
        (spectral direction).
    bins_y_detector : `~numpy.ndarray`
        Bin edges in the naxis2_detector direction
        (slices direction).
    wv_cdelt1 : `~astropy.units.Quantity`
        CDELT1 value along the spectral direction.
    extra_degradation_spectral_direction : `~astropy.units.Quantity`
        Additional degradation in the spectral direction, in units of
        the detector pixels, for each simulated photon.
    dict_ifu2detector : dict
        A Python dictionary containing the 2D polynomials that allow
        to transform (X, Y, wavelength) coordinates in the IFU focal
        plane to (X, Y) coordinates in the detector.
    image2d_rss_method0 : `~numpy.ndarray`
        2D array containing the RSS image. This array is
        updated by this function.
    image2d_detector_method0 : `~numpy.ndarray`
        2D array containing the detector image. This array is
        updated by this function.

    """
    if simulated_x_ifu_all is None or simulated_y_ifu_all is None or simulated_wave_all is None:
        nphotons_all = 0
    else:
        nphotons_all = len(simulated_x_ifu_all)
        if nphotons_all != len(simulated_y_ifu_all) or nphotons_all != len(simulated_wave_all):
            raise ValueError(
                "The input arrays simulated_x_ifu_all, simulated_y_ifu_all, and simulated_wave_all "
                "must have the same length."
            )

    # determine photons that pass through the considered slice: half-open
    # interval [x_ifu_lower, x_ifu_upper), as in np.histogramdd, so that a
    # photon on the border between two slices is not lost
    x_ifu_lower = 0.5 + noversampling_slice_width * islice
    x_ifu_upper = x_ifu_lower + noversampling_slice_width
    # center of the slice (reference for the offset in the dispersion direction)
    x_ifu_expected = 0.5 + noversampling_slice_width / 2 + noversampling_slice_width * islice
    if nphotons_all > 0:
        condition = (simulated_x_ifu_all.value >= x_ifu_lower) & (simulated_x_ifu_all.value < x_ifu_upper)
        iok = np.where(condition)[0]
        nphotons_slice = len(iok)
    else:
        nphotons_slice = 0

    if nphotons_slice > 0:
        # ------------------------------------------------
        # 1) spectroscopic 2D image with contiguous slices
        # ------------------------------------------------
        h, xedges, yedges = np.histogram2d(
            x=simulated_y_ifu_all.value[iok],
            y=simulated_wave_all.value[iok]
            + (simulated_x_ifu_all.value[iok] - x_ifu_expected) * wv_cdelt1.value
            + extra_degradation_spectral_direction.value[iok] * wv_cdelt1.value,
            bins=(bins_y_ifu.value, bins_wave.value),
        )
        # update the corresponding slice in the RSS image
        j1 = islice * naxis2_ifu.value
        j2 = j1 + naxis2_ifu.value
        # note: np.histogram2d returns a float64 array because it is designed
        # to handle the general case where weights could be floats. To mantain
        # consistency and flexibility, it always returns float64, regardless
        # of whether we are counting integer ocurrences
        image2d_rss_method0[j1:j2, :] += h.astype(int)

        # -----------------------------------------
        # 2) spectroscopic 2D image in the detector
        # -----------------------------------------
        # use models to predict location in Hawaii detector
        wavelength_unit = Unit(dict_ifu2detector["wavelength-unit"])
        dumdict = dict_ifu2detector["contents"][islice]
        order = dumdict["order"]
        aij = np.array(dumdict["aij"])
        bij = np.array(dumdict["bij"])
        x_hawaii, y_hawaii = fmap(
            order=order,
            aij=aij,
            bij=bij,
            x=simulated_y_ifu_all.value[iok],
            # important: use the wavelength unit employed to determine
            # the polynomial transformation
            y=simulated_wave_all.to(wavelength_unit).value[iok],
        )
        # disperse photons along the spectral direction according to their
        # location within the slice in the horizontal (X) direction
        x_hawaii += simulated_x_ifu_all[iok].value - x_ifu_expected
        # include additional degradation in spectral resolution
        x_hawaii += extra_degradation_spectral_direction.value[iok]
        # compute 2D histogram
        # important: reverse X <-> Y
        h, xedges, yedges = np.histogram2d(x=y_hawaii, y=x_hawaii, bins=(bins_y_detector, bins_x_detector))
        image2d_detector_method0 += h.astype(int)
