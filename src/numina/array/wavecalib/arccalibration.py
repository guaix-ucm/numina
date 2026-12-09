#
# Copyright 2015-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

"""Automatic identification of lines and wavelength calibration"""

from astropy.io import fits
from astropy.table import Table
import astropy.units as u
import itertools
import logging
import numpy as np
import os
from numpy.polynomial import Polynomial
from scipy.spatial import cKDTree
from scipy.special import comb

from ..display.iofunctions import readc
from ..display.iofunctions import readi
from ..display.iofunctions import readf
from ..display.matplotlib_utils import new_figure, set_window_geometry
from ..display.pause_debugplot import pause_debugplot
from ..display.polfit_residuals import polfit_residuals_with_cook_rejection
from ..display.polfit_residuals import polfit_residuals_with_sigma_rejection
from .log_spectrum import log_spectrum
from ..robustfit import fit_theil_sen
from ..stats import summary
from ..stats import robust_std
from .solutionarc import CrLinear, WavecalFeature, SolutionArcCalibration
from .peaks_spectrum import find_peaks_spectrum
from .peaks_spectrum import refine_peaks_spectrum
from .resample import resample_image2d_flux

xmin_previous = None
xmax_previous = None
ymin_previous = None
ymax_previous = None


def _wv_unit_and_label(wv_unit):
    """Return wavelength unit and its LaTeX representation for plot labels.

    Parameters
    ----------
    wv_unit : str, astropy.units.UnitBase or None
        Wavelength unit. If None, Angstrom is assumed.

    Returns
    -------
    wv_unit : astropy.units.UnitBase
        Wavelength unit.
    wv_unit_label : str
        LaTeX (matplotlib mathtext) representation of the unit.

    """
    if wv_unit is None:
        wv_unit = u.AA
    else:
        wv_unit = u.Unit(wv_unit)
    return wv_unit, wv_unit.to_string("latex_inline")


def select_data_for_fit(list_of_wvfeatures):
    """Select information from valid arc lines to facilitate posterior fits.

    Parameters
    ----------
    list_of_wvfeatures : list (of WavecalFeature instances)
        A list of size equal to the number of identified lines, which
        elements are instances of the class WavecalFeature, containing
        all the relevant information concerning the line
        identification.

    Returns
    -------
    nfit : int
        Number of valid points for posterior fits.
    ifit : list of int
        List of indices corresponding to the arc lines which
        coordinates are going to be employed in the posterior fits.
    xfit : 1d numpy aray
        X coordinate of points for posterior fits.
    yfit : numpy.ndarray
        1D array with the Y coordinate of points for posterior fits.
    wfit : numpy.ndarray
        1D array with the cost function of points for posterior fits. The inverse of
        these values can be employed for weighted fits.

    """

    nlines_arc = len(list_of_wvfeatures)

    nfit = 0
    ifit = []
    xfit = np.array([])
    yfit = np.array([])
    wfit = np.array([])
    for i in range(nlines_arc):
        if list_of_wvfeatures[i].line_ok:
            ifit.append(i)
            xfit = np.append(xfit, [list_of_wvfeatures[i].xpos])
            yfit = np.append(yfit, [list_of_wvfeatures[i].reference])
            wfit = np.append(wfit, [list_of_wvfeatures[i].funcost])
            nfit += 1

    return nfit, ifit, xfit, yfit, wfit


def fit_list_of_wvfeatures(
    list_of_wvfeatures,
    naxis1_arc,
    crpix1,
    poly_degree_wfit,
    weighted=False,
    plot_title=None,
    geometry=None,
    debugplot=0,
    wv_unit="Angstrom",
):
    """Fit polynomial to arc calibration list_of_wvfeatures.

    Parameters
    ----------
    list_of_wvfeatures : list (of WavecalFeature instances)
        A list of size equal to the number of identified lines, which
        elements are instances of the class WavecalFeature, containing
        all the relevant information concerning the line
        identification.
    naxis1_arc : int
        NAXIS1 of arc spectrum.
    crpix1 : float
        CRPIX1 value to be employed in the wavelength calibration.
    poly_degree_wfit : int
        Polynomial degree corresponding to the wavelength calibration
        function to be fitted.
    weighted : bool
        Determines whether the polynomial fit is weighted or not,
        using as weights the values of the cost function obtained in
        the line identification. Since the weights can be very
        different, typically weighted fits are not good because, in
        practice, they totally ignore the points with the smallest
        weights (which, in the other hand, are useful when handling
        the borders of the wavelength calibration range).
    plot_title : string or None
        Title for residuals plot.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.
    wv_unit : str, astropy.units.UnitBase or None
        Wavelength unit employed in the plot labels. If None,
        Angstrom is assumed.

    Returns
    -------
    solution_wv : SolutionArcCalibration instance
        Instance of class SolutionArcCalibration, containing the
        information concerning the arc lines that have been properly
        identified. The information about all the lines (including
        those initially found but at the end discarded) is stored in
        the list of WavecalFeature instances 'list_of_wvfeatures'.

    """
    logger = logging.getLogger(__name__)

    wv_unit, wv_unit_label = _wv_unit_and_label(wv_unit)

    nlines_arc = len(list_of_wvfeatures)

    # select information from valid lines.
    nfit, ifit, xfit, yfit, wfit = select_data_for_fit(list_of_wvfeatures)

    # select list of filtered out and unidentified lines
    list_r = []
    list_t = []
    list_p = []
    list_k = []
    list_unidentified = []
    for i in range(nlines_arc):
        if not list_of_wvfeatures[i].line_ok:
            if list_of_wvfeatures[i].category == "X":
                list_unidentified.append(i)
            elif list_of_wvfeatures[i].category == "R":
                list_r.append(i)
            elif list_of_wvfeatures[i].category == "T":
                list_t.append(i)
            elif list_of_wvfeatures[i].category == "P":
                list_p.append(i)
            elif list_of_wvfeatures[i].category == "K":
                list_k.append(i)
            else:
                raise ValueError('Unexpected "category"')

    # polynomial fit
    if weighted:
        weights = 1.0 / wfit
    else:
        weights = np.zeros_like(wfit) + 1.0

    if xfit.size <= poly_degree_wfit:
        raise ValueError("Insufficient number of points for fit.")
    poly, stats_list = Polynomial.fit(x=xfit, y=yfit, deg=poly_degree_wfit, full=True, w=weights)
    poly = Polynomial.cast(poly)
    coeff = poly.coef
    if len(xfit) > poly_degree_wfit + 1:
        residual_std = np.sqrt(stats_list[0] / (len(xfit) - poly_degree_wfit - 1))[0]
    else:
        residual_std = 0.0

    if abs(debugplot) >= 10:
        logger.info(f"Fitted coefficients:\n{coeff}")
        logger.info(f"Residual std.......: {residual_std}")

    # obtain CRVAL1 and CDELT1 for a linear wavelength scale from the
    # last polynomial fit
    crval1_linear = poly(crpix1)
    crmin1_linear = poly(1)
    crmax1_linear = poly(naxis1_arc)
    cdelt1_linear = (crmax1_linear - crval1_linear) / (naxis1_arc - crpix1)
    if abs(debugplot) >= 10:
        logger.info(f"CRVAL1 linear scale: {crval1_linear}")
        logger.info(f"CDELT1 linear scale: {cdelt1_linear}")

    # generate solution (note that the class SolutionArcCalibration
    # only sotres the information in list_of_wvfeatures corresponding
    # to lines that have been properly identified
    cr_linear = CrLinear(crpix1, crval1_linear, crmin1_linear, crmax1_linear, cdelt1_linear)

    solution_wv = SolutionArcCalibration(
        features=list_of_wvfeatures, coeff=coeff, residual_std=residual_std, cr_linear=cr_linear
    )

    if abs(debugplot) % 10 != 0:
        # polynomial fit
        xpol = np.linspace(1, naxis1_arc, naxis1_arc)
        ypol = poly(xpol) - (crval1_linear + (xpol - crpix1) * cdelt1_linear)
        # identified lines
        xp = np.copy(xfit)
        yp = yfit - (crval1_linear + (xp - crpix1) * cdelt1_linear)
        yres = yfit - poly(xp)  # residuals
        # include residuals plot with identified lines
        from numina.array.display.matplotlib_utils import plt

        fig = plt.figure()
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.set_xlim(1 - 0.05 * naxis1_arc, naxis1_arc + 0.05 * naxis1_arc)
        ax2.set_xlabel("pixel position in arc spectrum [from 1 to NAXIS1]")
        ax2.set_ylabel(f"residuals ({wv_unit_label})")
        ax2.plot(xp, yres, "go")
        ax2.axhline(y=0.0, color="black", linestyle="dashed")
        # residuals with R, T, P and K lines
        for val in zip(["R", "T", "P", "K"], [list_r, list_t, list_p, list_k], ["red", "blue", "magenta", "orange"]):
            list_x = val[1]
            if len(list_x) > 0:
                xxp = np.array([])
                yyp = np.array([])
                for i in list_x:
                    xxp = np.append(xxp, [list_of_wvfeatures[i].xpos])
                    yyp = np.append(yyp, [list_of_wvfeatures[i].reference])
                yyres = yyp - poly(xxp)
                ax2.plot(xxp, yyres, marker="x", markersize=15, c=val[2], linewidth=0)

        # plot with differences between linear fit and fitted
        # polynomial
        ax = fig.add_subplot(2, 1, 1, sharex=ax2)
        ax.set_xlim(1 - 0.05 * naxis1_arc, naxis1_arc + 0.05 * naxis1_arc)
        ax.set_ylabel(f"differences with\nlinear solution ({wv_unit_label})")
        # same differences in pixels, using the linear dispersion
        _add_pixel_yaxis(ax, cdelt1_linear, "differences with\nlinear solution (pixels)")
        ax.plot(xp, yp, "go", label="identified")
        for i in range(nfit):
            ax.text(xp[i], yp[i], list_of_wvfeatures[ifit[i]].category, fontsize=15)
        # polynomial fit
        ax.plot(xpol, ypol, "c-", label="fit")
        # unidentified lines
        if len(list_unidentified) > 0:
            ymin = np.concatenate((yp, ypol)).min()
            ymax = np.concatenate((yp, ypol)).max()
            for i in list_unidentified:
                xxp = np.array([list_of_wvfeatures[i].xpos, list_of_wvfeatures[i].xpos])
                yyp = np.array([ymin, ymax])
                if i == list_unidentified[0]:
                    ax.plot(xxp, yyp, "r--", label="unidentified")
                else:
                    ax.plot(xxp, yyp, "r--")
        # R, T, P and K lines
        for val in zip(["R", "T", "P", "K"], [list_r, list_t, list_p, list_k], ["red", "blue", "magenta", "orange"]):
            list_x = val[1]
            if len(list_x) > 0:
                xxp = np.array([])
                yyp = np.array([])
                for i in list_x:
                    xxp = np.append(xxp, [list_of_wvfeatures[i].xpos])
                    yyp = np.append(yyp, [list_of_wvfeatures[i].reference])
                yyp -= crval1_linear + (xxp - crpix1) * cdelt1_linear
                ax.plot(xxp, yyp, marker="x", markersize=15, c=val[2], linewidth=0, label="removed")
                for k in range(len(xxp)):
                    ax.text(xxp[k], yyp[k], val[0], fontsize=15)

        # legend
        ax.legend()

        # title
        if plot_title is None:
            title = "Wavelength calibration"
        else:
            title = plot_title

        title += " (NAXIS1 = " + str(naxis1_arc) + ", CRPIX1 = " + str(crpix1) + ")"
        title += "\nCRVAL1 = " + str(round(crval1_linear, 4)) + ", CDELT1 = " + str(round(cdelt1_linear, 4))
        title += "\nPol. degree = " + str(poly_degree_wfit)
        title += ", N fit = " + str(nfit)
        title += ", Residual std = " + str(round(residual_std, 4))

        ax.set_title(title)

        # set window geometry
        set_window_geometry(geometry)
        fig.tight_layout()
        pause_debugplot(debugplot, pltshow=True, tight_layout=False)

    return solution_wv


def gen_triplets_master(wv_master, geometry=None, debugplot=0):
    """Compute information associated to triplets in master table.

    Determine all the possible triplets that can be generated from the
    array `wv_master`. In addition, the relative position of the
    central line of each triplet is also computed.

    Parameters
    ----------
    wv_master : numpy.ndarray
        1D array of floats with wavelengths corresponding to the master table
        (any unit can be employed, since only distance ratios are computed).
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.

    Returns
    -------
    ntriplets_master : int
        Number of triplets built from master table.
    ratios_master_sorted : numpy.ndarray
        1D array of floats with values of the relative position of the central line
        of each triplet, sorted in ascending order.
    triplets_master_sorted_list : list of tuples
        List with tuples of three numbers, corresponding to the three
        line indices in the master table. The list is sorted to be in
        correspondence with `ratios_master_sorted`.

    """
    logger = logging.getLogger(__name__)

    nlines_master = wv_master.size

    # Check that the wavelengths in the master table are sorted
    wv_previous = wv_master[0]
    for i in range(1, nlines_master):
        if wv_previous >= wv_master[i]:
            raise ValueError(
                "Wavelengths:\n--> "
                + str(wv_previous)
                + "\n--> "
                + str(wv_master[i])
                + "\nin master table are duplicated or not sorted"
            )
        wv_previous = wv_master[i]

    # Generate all the possible triplets with the numbers of the lines
    # in the master table. Each triplet is defined as a tuple of three
    # numbers corresponding to the three line indices in the master
    # table. The collection of tuples is stored in an ordinary python
    # list.
    iter_comb_triplets = itertools.combinations(range(nlines_master), 3)
    triplets_master_list = [val for val in iter_comb_triplets]

    # Verify that the number of triplets coincides with the expected
    # value.
    ntriplets_master = len(triplets_master_list)
    if ntriplets_master == comb(nlines_master, 3, exact=True):
        if abs(debugplot) >= 10:
            logger.info(f"Total number of lines / triplets in master table: {nlines_master} / {ntriplets_master}")
    else:
        raise ValueError("Invalid number of combinations")

    # For each triplet, compute the relative position of the central
    # line.
    ratios_master = np.zeros(ntriplets_master)
    for index, value in enumerate(triplets_master_list):
        i1, i2, i3 = value
        delta1 = wv_master[i2] - wv_master[i1]
        delta2 = wv_master[i3] - wv_master[i1]
        ratios_master[index] = delta1 / delta2

    # Compute the array of indices that index the above ratios in
    # sorted order.
    isort_ratios_master = np.argsort(ratios_master)

    # Simultaneous sort of position ratios and triplets.
    ratios_master_sorted = ratios_master[isort_ratios_master]
    triplets_master_sorted_list = [triplets_master_list[i] for i in isort_ratios_master]

    if abs(debugplot) in [21, 22]:
        # compute and plot histogram with position ratios
        bins_in = np.linspace(0.0, 1.0, 41)
        hist, bins_out = np.histogram(ratios_master, bins=bins_in)
        #
        from numina.array.display.matplotlib_utils import plt

        fig = plt.figure()
        ax = fig.add_subplot(111)
        width_hist = 0.8 * (bins_out[1] - bins_out[0])
        center = (bins_out[:-1] + bins_out[1:]) / 2
        ax.bar(center, hist, align="center", width=width_hist)
        ax.set_xlabel("distance ratio in each triplet")
        ax.set_ylabel("Number of triplets")
        ax.set_title("Number of lines/triplets: " + str(nlines_master) + "/" + str(ntriplets_master))
        # set window geometry
        set_window_geometry(geometry)
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

    return ntriplets_master, ratios_master_sorted, triplets_master_sorted_list


def _funcost_layers(cdelt1, crval1, itriplet, cdelt1_layers, crval1_layers, nsum, chunk=20000):
    """Cost function of each potential solution of arccalibration_direct

    For each solution (cdelt1[k], crval1[k]) of the arc triplet itriplet[k],
    the squared distance to the nearest solution of every other layer (arc
    triplet), or infinity when that layer has no solutions; the cost is the
    sum of the nsum smallest values.

    The nearest solution of each layer is found with a KD-tree, and its
    squared distance is computed with the same expression as the direct
    search over the layer, so the cost is the same.

    Parameters
    ----------
    cdelt1, crval1 : numpy.ndarray
        Normalized CDELT1 and CRVAL1 of all the potential solutions.
    itriplet : numpy.ndarray
        Arc triplet (layer) of each solution.
    cdelt1_layers, crval1_layers : list of numpy.ndarray
        Normalized CDELT1 and CRVAL1 of the solutions of each layer.
    nsum : int
        Number of distances to sum, at most the number of layers minus 1.
    chunk : int
        Number of solutions processed at once, to limit the memory.

    Returns
    -------
    funcost : numpy.ndarray
        Cost function of each solution.
    """
    nsolutions = len(itriplet)
    nlayers = len(cdelt1_layers)
    trees = [
        cKDTree(np.column_stack((x1, y1))) if len(x1) > 0 else None for x1, y1 in zip(cdelt1_layers, crval1_layers)
    ]
    funcost = np.zeros(nsolutions)
    for start in range(0, nsolutions, chunk):
        stop = min(start + chunk, nsolutions)
        x0 = cdelt1[start:stop]
        y0 = crval1[start:stop]
        points = np.column_stack((x0, y0))
        dist_to_layers = np.full((stop - start, nlayers), np.inf)
        for i, tree in enumerate(trees):
            if tree is not None:
                _, nearest = tree.query(points)
                x1 = cdelt1_layers[i][nearest]
                y1 = crval1_layers[i][nearest]
                dist_to_layers[:, i] = (x0 - x1) ** 2 + (y0 - y1) ** 2
        # the layer of the solution itself is not used: as an infinite
        # distance it goes after the nsum smallest values
        dist_to_layers[np.arange(stop - start), itriplet[start:stop]] = np.inf
        dist_to_layers.sort(axis=1)
        funcost[start:stop] = dist_to_layers[:, :nsum].sum(axis=1)
    return funcost


def generate_table_wvfeatures(list_of_wvfeatures):
    nlines_arc = len(list_of_wvfeatures)
    table_wvfeatures = Table(
        names=["i", "xpos", "line_ok", "category", "lineid", "funcost", "reference"],
        dtype=[int, float, bool, str, int, float, float],
    )
    table_wvfeatures["xpos"].info.format = "1.2f"
    table_wvfeatures["funcost"].info.format = "1.4f"
    table_wvfeatures["reference"].info.format = "1.2f"
    for i in range(nlines_arc):
        table_wvfeatures.add_row(
            [
                i,
                list_of_wvfeatures[i].xpos,
                list_of_wvfeatures[i].line_ok,
                list_of_wvfeatures[i].category,
                list_of_wvfeatures[i].lineid,
                list_of_wvfeatures[i].funcost,
                list_of_wvfeatures[i].reference,
            ]
        )
    return table_wvfeatures


def arccalibration(
    wv_master,
    xpos_arc,
    naxis1_arc,
    crpix1,
    wv_ini_search,
    wv_end_search,
    wvmin_useful,
    wvmax_useful,
    error_xpos_arc,
    times_sigma_r,
    frac_triplets_for_sum,
    times_sigma_theil_sen,
    poly_degree_wfit,
    times_sigma_polfilt,
    times_sigma_cook,
    times_sigma_inclusion,
    geometry=None,
    debugplot=0,
    wv_unit="Angstrom",
):
    """Performs arc line identification for arc calibration.

    This function is a wrapper of two functions, which are responsible
    of computing all the relevant information concerning the triplets
    generated from the master table and the actual identification
    procedure of the arc lines, respectively.

    The separation of those computations in two different functions
    helps to avoid the repetition of calls to the first function when
    calibrating several arcs using the same master table.

    Parameters
    ----------
    wv_master : numpy.ndarray
        1D array of floats with wavelengths corresponding to the master table
        (in the unit given by 'wv_unit').
    xpos_arc : numpy.ndarray
        1D array of floats with the location of arc lines (pixels).
    naxis1_arc : int
        NAXIS1 for arc spectrum.
    crpix1 : float
        CRPIX1 value to be employed in the wavelength calibration.
    wv_ini_search : float
        Minimum expected wavelength in spectrum.
    wv_end_search : float
        Maximum expected wavelength in spectrum.
    wvmin_useful : float
        If not None, this value is used to clip detected lines below it.
    wvmax_useful : float
        If not None, this value is used to clip detected lines above it.
    error_xpos_arc : float
        Error in arc line position (pixels).
    times_sigma_r : float
        Times sigma to search for valid line position ratios.
    frac_triplets_for_sum : float
        Fraction of distances to different triplets to sum when
        computing the cost function.
    times_sigma_theil_sen : float
        Number of times the (robust) standard deviation around the
        linear fit (using the Theil-Sen method) to reject points.
    poly_degree_wfit : int
        Degree for polynomial fit to wavelength calibration.
    times_sigma_polfilt : float
        Number of times the (robust) standard deviation around the
        polynomial fit to reject points.
    times_sigma_cook : float
        Number of times the standard deviation of Cook's distances
        to detect outliers. If zero, this method of outlier detection
        is ignored.
    times_sigma_inclusion : float
        Number of times the (robust) standard deviation around the
        polynomial fit to include a new line in the set of identified
        lines.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.
    wv_unit : str, astropy.units.UnitBase or None
        Wavelength unit employed in the plot labels. If None,
        Angstrom is assumed.

    Returns
    -------
    list_of_wvfeatures : list (of WavecalFeature instances)
        A list of size equal to the number of identified lines, which
        elements are instances of the class WavecalFeature, containing
        all the relevant information concerning the line
        identification.

    """

    ntriplets_master, ratios_master_sorted, triplets_master_sorted_list = gen_triplets_master(
        wv_master=wv_master, geometry=geometry, debugplot=debugplot
    )

    list_of_wvfeatures = arccalibration_direct(
        wv_master=wv_master,
        ntriplets_master=ntriplets_master,
        ratios_master_sorted=ratios_master_sorted,
        triplets_master_sorted_list=triplets_master_sorted_list,
        xpos_arc=xpos_arc,
        naxis1_arc=naxis1_arc,
        crpix1=crpix1,
        wv_ini_search=wv_ini_search,
        wv_end_search=wv_end_search,
        wvmin_useful=wvmin_useful,
        wvmax_useful=wvmax_useful,
        error_xpos_arc=error_xpos_arc,
        times_sigma_r=times_sigma_r,
        frac_triplets_for_sum=frac_triplets_for_sum,
        times_sigma_theil_sen=times_sigma_theil_sen,
        poly_degree_wfit=poly_degree_wfit,
        times_sigma_polfilt=times_sigma_polfilt,
        times_sigma_cook=times_sigma_cook,
        times_sigma_inclusion=times_sigma_inclusion,
        geometry=geometry,
        debugplot=debugplot,
        wv_unit=wv_unit,
    )

    return list_of_wvfeatures


def arccalibration_direct(
    wv_master,
    ntriplets_master,
    ratios_master_sorted,
    triplets_master_sorted_list,
    xpos_arc,
    naxis1_arc,
    crpix1,
    wv_ini_search,
    wv_end_search,
    wvmin_useful=None,
    wvmax_useful=None,
    error_xpos_arc=1.0,
    times_sigma_r=3.0,
    frac_triplets_for_sum=0.50,
    times_sigma_theil_sen=10.0,
    poly_degree_wfit=3,
    times_sigma_polfilt=10.0,
    times_sigma_cook=10.0,
    times_sigma_inclusion=5.0,
    geometry=None,
    debugplot=0,
    wv_unit="Angstrom",
):
    """Performs line identification for arc calibration using line triplets.

    This function assumes that a previous call to the function
    responsible for the computation of information related to the
    triplets derived from the master table has been previously
    executed.

    Lines are assigned to different categories, depending on the reason why they
    have been selected or rejected. The categories are as follows:

    - A: line properly identified with three identical identifications.
    - B: line properly identified with two identical identifications and one
      different (keeping the line with two identifications).
    - C: line properly identified with three different identifications
      (keeping the one which is closest to a previously identified category B line)
    - D: line properly identified with only two identical identifications.
    - E: line properly identified with only one identification, when the two next
      (or previous) lines have been properly identified.
    - R: line rejected because there are duplicated identifications.
    - T: line rejected because it is an outlier in the Theil-Sen linear fit.
    - P: line rejected because it is an outlier in the polynomial fit after
      applying a robust filter.
    - K: line rejected because it is an outlier in Cook's distance.
    - I: line identified using the prediction to the previously identified lines.
    - X: line rejected because it has not been identified.

    Parameters
    ----------
    wv_master : numpy.ndarray
        1D array of floats with wavelengths corresponding to the master table
        (in the unit given by 'wv_unit').
    ntriplets_master : int
        Number of triplets built from master table.
    ratios_master_sorted : numpy.ndarray
        1D array of floats with values of the relative position of the central line
        of each triplet, sorted in ascending order.
    triplets_master_sorted_list : list of tuples
        List with tuples of three numbers, corresponding to the three
        line indices in the master table. The list is sorted to be in
        correspondence with `ratios_master_sorted`.
    xpos_arc : numpy.ndarray
        1D array of floats with the location of arc lines (pixels).
    naxis1_arc : int
        NAXIS1 for arc spectrum.
    crpix1 : float
        CRPIX1 value to be employed in the wavelength calibration.
    wv_ini_search : float
        Minimum expected wavelength in spectrum.
    wv_end_search : float
        Maximum expected wavelength in spectrum.
    wvmin_useful : float or None
        If not None, this value is used to clip detected lines below it.
    wvmax_useful : float or None
        If not None, this value is used to clip detected lines above it.
    error_xpos_arc : float
        Error in arc line position (pixels).
    times_sigma_r : float
        Times sigma to search for valid line position ratios.
    frac_triplets_for_sum : float
        Fraction of distances to different triplets to sum when
        computing the cost function.
    times_sigma_theil_sen : float
        Number of times the (robust) standard deviation around the
        linear fit (using the Theil-Sen method) to reject points.
    poly_degree_wfit : int
        Degree for polynomial fit to wavelength calibration.
    times_sigma_polfilt : float
        Number of times the (robust) standard deviation around the
        polynomial fit to reject points.
    times_sigma_cook : float
        Number of times the standard deviation of Cook's distances
        to detect outliers. If zero, this method of outlier detection
        is ignored.
    times_sigma_inclusion : float
        Number of times the (robust) standard deviation around the
        polynomial fit to include a new line in the set of identified
        lines.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.
    wv_unit : str, astropy.units.UnitBase or None
        Wavelength unit employed in the plot labels. If None,
        Angstrom is assumed.

    Returns
    -------
    list_of_wvfeatures : list (of WavecalFeature instances)
        A list of size equal to the number of identified lines, which
        elements are instances of the class WavecalFeature, containing
        all the relevant information concerning the line
        identification.

    """
    logger = logging.getLogger(__name__)

    wv_unit, wv_unit_label = _wv_unit_and_label(wv_unit)

    nlines_master = wv_master.size

    delta_wv = 0.20 * (wv_master.max() - wv_master.min())
    if wv_ini_search is None:
        wv_ini_search = wv_master.min() - delta_wv
    if wv_end_search is None:
        wv_end_search = wv_master.max() + delta_wv

    nlines_arc = xpos_arc.size
    if nlines_arc < 5:
        raise ValueError("Insufficient arc lines=" + str(nlines_arc))

    # ---
    # Generate triplets with consecutive arc lines. For each triplet,
    # compatible triplets from the master table are sought. Each
    # compatible triplet from the master table provides an estimate for
    # CRVAL1 and CDELT1. As an additional constraint, the only valid
    # solutions are those for which the initial and the final
    # wavelengths for the arc are restricted to a predefined wavelength
    # interval.
    crval1_parts = []
    cdelt1_parts = []
    error_crval1_parts = []
    error_cdelt1_parts = []
    itriplet_parts = []
    clabel_search = []
    # the three line indices of each triplet of the master table
    triplets_master_array = np.array(triplets_master_sorted_list, dtype=int).reshape(-1, 3)

    ntriplets_arc = nlines_arc - 2
    if abs(debugplot) >= 10:
        logger.info(f"Total number of arc lines / arc triplets: {nlines_arc} / {ntriplets_arc}")

    # maximum allowed value for CDELT1
    cdelt1_max = (wv_end_search - wv_ini_search) / float(naxis1_arc - 1)

    # Loop in all the arc line triplets. Note that only triplets built
    # from consecutive arc lines are considered.
    # rows of the table of arc triplets, only displayed with debugplot >= 10
    rows_triplets_arc = []
    for i in range(ntriplets_arc):
        i1, i2, i3 = i, i + 1, i + 2

        dist12 = xpos_arc[i2] - xpos_arc[i1]
        dist13 = xpos_arc[i3] - xpos_arc[i1]
        ratio_arc = dist12 / dist13

        pol_r = ratio_arc * (ratio_arc - 1) + 1
        error_ratio_arc = np.sqrt(2) * error_xpos_arc / dist13 * np.sqrt(pol_r)

        ratio_arc_min = max(0.0, ratio_arc - times_sigma_r * error_ratio_arc)
        ratio_arc_max = min(1.0, ratio_arc + times_sigma_r * error_ratio_arc)

        # determine compatible triplets from the master list
        j_loc_min = np.searchsorted(ratios_master_sorted, ratio_arc_min) - 1
        j_loc_max = np.searchsorted(ratios_master_sorted, ratio_arc_max) + 1

        if j_loc_min < 0:
            j_loc_min = 0
        if j_loc_max > ntriplets_master:
            j_loc_max = ntriplets_master

        if abs(debugplot) >= 10:
            rows_triplets_arc.append((i, ratio_arc_min, ratio_arc, ratio_arc_max, j_loc_min, j_loc_max))

        # each triplet from the master list provides a potential
        # solution for CRVAL1 and CDELT1 (computed for all of them at
        # once, with the same operations as one by one)
        j_loc = np.arange(j_loc_min, j_loc_max)
        j1 = triplets_master_array[j_loc, 0]
        j2 = triplets_master_array[j_loc, 1]
        j3 = triplets_master_array[j_loc, 2]
        # initial solutions for CDELT1, CRVAL1 and CRMAX1
        cdelt1_temp = (wv_master[j3] - wv_master[j1]) / dist13
        crval1_temp = wv_master[j2] - (xpos_arc[i2] - crpix1) * cdelt1_temp
        crmin1_temp = crval1_temp + float(1 - crpix1) * cdelt1_temp
        # crmax1_temp = crval1_temp + float(naxis1_arc-crpix1)*cdelt1_temp
        # check that CRMIN1 and CRMAX1 are within the valid limits
        valid = (wv_ini_search <= crmin1_temp) & (crmin1_temp <= wv_end_search) & (cdelt1_temp <= cdelt1_max)
        cdelt1_temp = cdelt1_temp[valid]
        # Compute errors
        error_crval1_temp = cdelt1_temp * error_xpos_arc * np.sqrt(1 + 2 * ((xpos_arc[i2] - crpix1) ** 2) / (dist13**2))
        error_cdelt1_temp = np.sqrt(2) * cdelt1_temp * error_xpos_arc / dist13
        # Store values and errors
        crval1_parts.append(crval1_temp[valid])
        cdelt1_parts.append(cdelt1_temp)
        error_crval1_parts.append(error_crval1_temp)
        error_cdelt1_parts.append(error_cdelt1_temp)
        # Store additional information about the triplets
        itriplet_parts.append(np.full(cdelt1_temp.size, i, dtype=int))
        clabel_search.extend(triplets_master_sorted_list[j] for j in j_loc[valid])
    crval1_search = np.concatenate(crval1_parts) if crval1_parts else np.array([])
    cdelt1_search = np.concatenate(cdelt1_parts) if cdelt1_parts else np.array([])
    error_crval1_search = np.concatenate(error_crval1_parts) if error_crval1_parts else np.array([])
    error_cdelt1_search = np.concatenate(error_cdelt1_parts) if error_cdelt1_parts else np.array([])
    itriplet_search = np.concatenate(itriplet_parts) if itriplet_parts else np.array([], dtype=int)
    if abs(debugplot) >= 10:
        table_triplets_arc = Table(
            rows=rows_triplets_arc,
            names=["i", "ratio_arc_min", "ratio_arc", "ratio_arc_max", "j_loc_min", "j_loc_max"],
            dtype=[int, float, float, float, int, int],
        )
        # format for i is integer
        table_triplets_arc["ratio_arc_min"].info.format = "1.4f"
        table_triplets_arc["ratio_arc"].info.format = "1.4f"
        table_triplets_arc["ratio_arc_max"].info.format = "1.4f"
        logger.info(table_triplets_arc)

    # normalize the values of CDELT1 and CRVAL1 to the interval [0,1]
    # in each case
    cdelt1_search_norm = cdelt1_search / cdelt1_max
    error_cdelt1_search_norm = error_cdelt1_search / cdelt1_max
    #
    crval1_search_norm = crval1_search - wv_ini_search
    crval1_search_norm /= wv_end_search - wv_ini_search
    error_crval1_search_norm = error_crval1_search
    error_crval1_search_norm /= wv_end_search - wv_ini_search

    # intermediate plots
    if abs(debugplot) in [21, 22]:
        from numina.array.display.matplotlib_utils import plt

        # CDELT1 vs CRVAL1 diagram (original coordinates)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel(f"cdelt1 ({wv_unit_label}/pixel)")
        ax.set_ylabel(f"crval1 ({wv_unit_label})")
        ax.scatter(cdelt1_search, crval1_search, s=200, alpha=0.1)
        xmin = 0.0
        xmax = cdelt1_max
        dx = xmax - xmin
        xmin -= dx / 20
        xmax += dx / 20
        ax.set_xlim(xmin, xmax)
        ymin = wv_ini_search
        ymax = wv_end_search
        dy = ymax - ymin
        ymin -= dy / 20
        ymax += dy / 20
        ax.set_ylim(ymin, ymax)
        xp_limits = np.array([0.0, cdelt1_max])
        yp_limits = wv_end_search - float(naxis1_arc - 1) * xp_limits
        xp_limits = np.concatenate((xp_limits, [xp_limits[0], xp_limits[0]]))
        yp_limits = np.concatenate((yp_limits, [yp_limits[1], yp_limits[0]]))
        ax.plot(xp_limits, yp_limits, linestyle="-", color="magenta")
        ax.set_title("Potential solutions within the valid parameter space")
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

        # CDELT1 vs CRVAL1 diagram (normalized coordinates)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel("normalized cdelt1")
        ax.set_ylabel("normalized crval1")
        ax.scatter(cdelt1_search_norm, crval1_search_norm, s=200, alpha=0.1)
        xmin = -0.05
        xmax = 1.05
        ymin = -0.05
        ymax = 1.05
        xp_limits = np.array([0.0, 1.0, 0.0, 0.0])
        yp_limits = np.array([1.0, 0.0, 0.0, 1.0])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.plot(xp_limits, yp_limits, linestyle="-", color="magenta")
        ax.set_title("Potential solutions within the valid parameter space")
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search_norm)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

        # CDELT1 vs CRVAL1 diagram (normalized coordinates)
        # with different color for each arc triplet and overplotting
        # the arc triplet number
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel("normalized cdelt1")
        ax.set_ylabel("normalized crval1")
        ax.scatter(cdelt1_search_norm, crval1_search_norm, s=200, alpha=0.1, c=itriplet_search)
        for i in range(len(itriplet_search)):
            ax.text(cdelt1_search_norm[i], crval1_search_norm[i], str(int(itriplet_search[i])), fontsize=6)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.plot(xp_limits, yp_limits, linestyle="-", color="magenta")
        ax.set_title("Potential solutions: arc line triplet number")
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search_norm)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

        # CDELT1 vs CRVAL1 diagram (normalized coordinates)
        # including triplet numbers
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel("normalized cdelt1")
        ax.set_ylabel("normalized crval1")
        ax.scatter(cdelt1_search_norm, crval1_search_norm, s=200, alpha=0.1, c=itriplet_search)
        for i in range(len(clabel_search)):
            ax.text(cdelt1_search_norm[i], crval1_search_norm[i], clabel_search[i], fontsize=6)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.plot(xp_limits, yp_limits, linestyle="-", color="magenta")
        ax.set_title("Potential solutions: master line triplets")
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search_norm)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

        # CDELT1 vs CRVAL1 diagram (normalized coordinates)
        # with error bars (note that errors in this plot are highly
        # correlated)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel("normalized cdelt1")
        ax.set_ylabel("normalized crval1")
        ax.errorbar(
            cdelt1_search_norm,
            crval1_search_norm,
            xerr=error_cdelt1_search_norm,
            yerr=error_crval1_search_norm,
            fmt="none",
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.plot(xp_limits, yp_limits, linestyle="-", color="magenta")
        ax.set_title("Potential solutions within the valid parameter space")
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search_norm)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

    # ---
    # Segregate the different solutions (normalized to [0,1]) by
    # triplet. In this way the solutions are saved in different layers
    # (a layer for each triplet). The solutions will be stored as python
    # lists of numpy arrays.
    ntriplets_layered_list = []
    cdelt1_layered_list = []
    error_cdelt1_layered_list = []
    crval1_layered_list = []
    error_crval1_layered_list = []
    itriplet_layered_list = []
    clabel_layered_list = []
    for i in range(ntriplets_arc):
        ldum = itriplet_search == i
        ntriplets_layered_list.append(ldum.sum())
        #
        cdelt1_dum = cdelt1_search_norm[ldum]
        cdelt1_layered_list.append(cdelt1_dum)
        error_cdelt1_dum = error_cdelt1_search_norm[ldum]
        error_cdelt1_layered_list.append(error_cdelt1_dum)
        #
        crval1_dum = crval1_search_norm[ldum]
        crval1_layered_list.append(crval1_dum)
        error_crval1_dum = error_crval1_search_norm[ldum]
        error_crval1_layered_list.append(error_crval1_dum)
        #
        itriplet_dum = itriplet_search[ldum]
        itriplet_layered_list.append(itriplet_dum)
        #
        clabel_dum = [k for (k, v) in zip(clabel_search, ldum) if v]
        clabel_layered_list.append(clabel_dum)

    if abs(debugplot) >= 10:
        logger.debug(
            "Total number of potential solutions: "
            + str(sum(ntriplets_layered_list))
            + " (double check ==) "
            + str(len(itriplet_search))
        )
        logger.debug("List with no. of solutions/triplet.:\n" + str(ntriplets_layered_list))

    # ---
    # Computation of the cost function.
    #
    # For each solution, corresponding to a particular triplet, find
    # the nearest solution in each of the remaining ntriplets_arc-1
    # layers. Compute the distance (in normalized coordinates) to those
    # closest solutions, and obtain the sum of distances considering
    # only a fraction of them (after sorting them in ascending order).
    ntriplets_for_sum = max(1, int(round(frac_triplets_for_sum * float(ntriplets_arc))))
    funcost_search = _funcost_layers(
        cdelt1_search_norm,
        crval1_search_norm,
        itriplet_search,
        cdelt1_layered_list,
        crval1_layered_list,
        ntriplets_for_sum,
    )

    # normalize the cost function
    funcost_min = min(funcost_search)
    logger.debug(f"funcost_min: {funcost_min}")
    if not np.isfinite(funcost_min) or funcost_min <= 0:
        # for example, the other triplets have no solutions,
        # the cost function can not be normalized
        raise ValueError(f"Invalid minimum of the cost function: {funcost_min}")
    funcost_search /= funcost_min

    # segregate the cost function by arc triplet.
    funcost_layered_list = []
    for i in range(ntriplets_arc):
        ldum = itriplet_search == i
        funcost_dum = funcost_search[ldum]
        funcost_layered_list.append(funcost_dum)
    if abs(debugplot) >= 10:
        for i in range(ntriplets_arc):
            if ntriplets_layered_list[i] > 0:
                jdum = funcost_layered_list[i].argmin()
                logger.debug(
                    f">>> {i} {jdum} {ntriplets_layered_list[i]} {funcost_layered_list[i][jdum]} "
                    f"{clabel_layered_list[i][jdum]} {cdelt1_layered_list[i][jdum]} {crval1_layered_list[i][jdum]}",
                )
            else:
                logger.debug(f">>> {i} {None} (None, None, None) {None} {None}")
        if logger.isEnabledFor(logging.DEBUG):
            pause_debugplot(debugplot)

    # intermediate plots
    if abs(debugplot) in [21, 22]:
        # pyplot is imported lazily (only when plotting) and with the numina
        # rcParams; do not replace with a module-level matplotlib.pyplot import
        from numina.array.display.matplotlib_utils import plt

        # CDELT1 vs CRVAL1 diagram (normalized coordinates) with symbol
        # size proportional to the inverse of the cost function
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel("normalized cdelt1")
        ax.set_ylabel("normalized crval1")
        ax.scatter(cdelt1_search_norm, crval1_search_norm, s=2000 / funcost_search, c=itriplet_search, alpha=0.2)
        xmin = -0.05
        xmax = 1.05
        ymin = -0.05
        ymax = 1.05
        xp_limits = np.array([0.0, 1.0, 0.0, 0.0])
        yp_limits = np.array([1.0, 0.0, 0.0, 1.0])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.plot(xp_limits, yp_limits, linestyle="-", color="red")
        ax.set_title(
            "Potential solutions within the valid parameter space\n" + "[symbol size proportional to 1/(cost function)]"
        )
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search_norm)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

        # CDELT1 vs CRVAL1 diagram (normalized coordinates)
        # with symbol size proportional to the inverse of the cost
        # function and over-plotting triplet number
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_xlabel("normalized cdelt1")
        ax.set_ylabel("normalized crval1")
        ax.scatter(cdelt1_search_norm, crval1_search_norm, s=2000 / funcost_search, c=itriplet_search, alpha=0.2)
        for i in range(len(itriplet_search)):
            ax.text(cdelt1_search_norm[i], crval1_search_norm[i], str(int(itriplet_search[i])), fontsize=6)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.plot(xp_limits, yp_limits, linestyle="-", color="red")
        ax.set_title(
            "Potential solutions: arc line triplet number\n" + "[symbol size proportional to 1/(cost function)]"
        )
        # set window geometry
        set_window_geometry(geometry)
        logger.info(f"Number of points in last plot: {len(cdelt1_search)}")
        pause_debugplot(debugplot, pltshow=True, tight_layout=True)

        # CDELT1 vs CRVAL1 diagram (normalized coordinates)
        # for i in range(ntriplets_arc):
        #     fig = plt.figure()
        #     ax = fig.add_subplot(111)
        #     ax.set_xlabel('normalized cdelt1')
        #     ax.set_ylabel('normalized crval1')
        #     xdum = cdelt1_layered_list[i]
        #     ydum = crval1_layered_list[i]
        #     sdum = 2000/funcost_layered_list[i]
        #     ax.scatter(xdum, ydum, s=sdum, alpha=0.8)
        #     ax.set_xlim(xmin, xmax)
        #     ax.set_ylim(ymin, ymax)
        #     ax.plot(xp_limits, yp_limits, linestyle='-', color='red')
        #     ax.set_title("Potential solutions: arc line triplet " + str(i) +
        #              " (from 0 to " + str(ntriplets_arc-1) + ")\n" +
        #              "[symbol size proportional to 1/(cost function)]")
        #     # set window geometry
        #     set_window_geometry(geometry)
        #     logger.info(f'Number of points in last plot: {xdum.size}')
        #     pause_debugplot(debugplot, pltshow=True, tight_layout=True)

    # ---
    # Line identification: several scenarios are considered.
    #
    # * Lines with three identifications:
    #   - Category A: the three identifications are identical. Keep the
    #     lowest value of the three cost functions.
    #   - Category B: two identifications are identical and one is
    #     different. Keep the line with two identifications and the
    #     lowest of the corresponding two cost functions.
    #   - Category C: the three identifications are different. Keep the
    #     one which is closest to a previously identified category B
    #     line. Use the corresponding cost function.
    #
    # * Lines with two identifications (second and penultimate lines).
    #   - Category D: the two identifications are identical. Keep the
    #     lowest cost function value.
    #
    # * Lines with only one identification (first and last lines).
    #   - Category E: the two lines next (or previous) to the considered
    #     line have been identified. Keep its cost function.
    #

    # We store the identifications of each line in a python list of
    # lists named diagonal_ids (which grows as the different triplets
    # are considered). A similar list of lists is also employed to
    # store the corresponding cost functions.
    # It is important to set the identification of the lines to None
    # when no valid master triplet has been associated to a given
    # arc line triplet.
    for i in range(ntriplets_arc):
        if ntriplets_layered_list[i] > 0:
            jdum = funcost_layered_list[i].argmin()
            k1, k2, k3 = clabel_layered_list[i][jdum]
            funcost_dum = funcost_layered_list[i][jdum]
        else:
            k1, k2, k3 = None, None, None
            funcost_dum = np.inf
        if i == 0:
            diagonal_ids = [[k1], [k2], [k3]]
            diagonal_funcost = [[funcost_dum], [funcost_dum], [funcost_dum]]
        else:
            diagonal_ids[i].append(k1)
            diagonal_ids[i + 1].append(k2)
            diagonal_ids.append([k3])
            diagonal_funcost[i].append(funcost_dum)
            diagonal_funcost[i + 1].append(funcost_dum)
            diagonal_funcost.append([funcost_dum])

    if abs(debugplot) >= 10:
        for i in range(nlines_arc):
            logger.debug(f"Line {i}: {diagonal_ids[i]} {diagonal_funcost[i]}")
        if logger.isEnabledFor(logging.DEBUG):
            pause_debugplot(debugplot)

    # The solutions are stored in a list of WavecalFeature instances.
    # Each WavecalFeature contains the following elements:
    # - line_ok: bool, indicates whether the line has been properly
    #   identified
    # - category: 'A','B','C','D','E',..., 'X'. Note that 'X' indicates
    #   that the line is still undefined.
    # - id: index of the line in the master table
    # - funcost: cost function associated the the line identification

    # initialize list_of_wvfeatures
    list_of_wvfeatures = []
    for i in range(nlines_arc):
        tmp_feature = WavecalFeature(
            line_ok=False,
            category="X",
            lineid=-1,
            funcost=np.inf,
            xpos=xpos_arc[i],
            ypos=0.0,
            peak=0.0,
            fwhm=0.0,
            reference=0.0,
        )
        list_of_wvfeatures.append(tmp_feature)

    # set clipping window (in the same unit as wv_master)
    # note that potential lines with wavelengths outside the interval
    # [wvmin_clip, wvmax_clip] will be ignored
    if wvmin_useful is None:
        wvmin_clip = 0.0
    else:
        wvmin_clip = wvmin_useful
    if wvmax_useful is None:
        wvmax_clip = 1.0e10
    else:
        wvmax_clip = wvmax_useful

    # Category A lines
    num_category_A = 0
    for i in range(2, nlines_arc - 2):
        j1, j2, j3 = diagonal_ids[i]
        if j1 == j2 == j3 and j1 is not None:
            if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                list_of_wvfeatures[i].line_ok = True
                list_of_wvfeatures[i].category = "A"
                list_of_wvfeatures[i].lineid = j1
                list_of_wvfeatures[i].funcost = min(diagonal_funcost[i])
                list_of_wvfeatures[i].reference = wv_master[j1]
                num_category_A += 1

    if abs(debugplot) >= 10:
        logger.info(f"\n* Including {num_category_A} category A lines:")
        table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
        logger.info(table_wvfeatures)

    # Category B lines
    num_category_B = 0
    for i in range(2, nlines_arc - 2):
        if not list_of_wvfeatures[i].line_ok:
            j1, j2, j3 = diagonal_ids[i]
            f1, f2, f3 = diagonal_funcost[i]
            if j1 == j2 and j1 is not None:
                if max(f1, f2) < f3:
                    if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                        list_of_wvfeatures[i].line_ok = True
                        list_of_wvfeatures[i].category = "B"
                        list_of_wvfeatures[i].lineid = j1
                        list_of_wvfeatures[i].funcost = min(f1, f2)
                        list_of_wvfeatures[i].reference = wv_master[j1]
            elif j1 == j3 and j1 is not None:
                if max(f1, f3) < f2:
                    if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                        list_of_wvfeatures[i].line_ok = True
                        list_of_wvfeatures[i].category = "B"
                        list_of_wvfeatures[i].lineid = j1
                        list_of_wvfeatures[i].funcost = min(f1, f3)
                        list_of_wvfeatures[i].reference = wv_master[j1]
            elif j2 == j3 and j2 is not None:
                if max(f2, f3) < f1:
                    if wvmin_clip <= wv_master[j2] <= wvmax_clip:
                        list_of_wvfeatures[i].line_ok = True
                        list_of_wvfeatures[i].category = "B"
                        list_of_wvfeatures[i].lineid = j2
                        list_of_wvfeatures[i].funcost = min(f2, f3)
                        list_of_wvfeatures[i].reference = wv_master[j2]
                        num_category_B += 1

    if abs(debugplot) >= 10:
        if num_category_B > 0:
            logger.info(f"\n* Including {num_category_B} category B lines:")
            table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
            logger.info(table_wvfeatures)
        else:
            logger.info("\n* No category B lines were found.")

    # Category C lines
    num_category_C = 0
    for i in range(2, nlines_arc - 2):
        if not list_of_wvfeatures[i].line_ok:
            j1, j2, j3 = diagonal_ids[i]
            f1, f2, f3 = diagonal_funcost[i]
            if list_of_wvfeatures[i - 1].category == "B":
                if min(f2, f3) > f1:
                    if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                        list_of_wvfeatures[i].line_ok = True
                        list_of_wvfeatures[i].category = "C"
                        list_of_wvfeatures[i].lineid = j1
                        list_of_wvfeatures[i].funcost = f1
                        list_of_wvfeatures[i].reference = wv_master[j1]
                        num_category_C += 1
            elif list_of_wvfeatures[i + 1].category == "B":
                if min(f1, f2) > f3:
                    if wvmin_clip <= wv_master[j3] <= wvmax_clip:
                        list_of_wvfeatures[i].line_ok = True
                        list_of_wvfeatures[i].category = "C"
                        list_of_wvfeatures[i].lineid = j3
                        list_of_wvfeatures[i].funcost = f3
                        list_of_wvfeatures[i].reference = wv_master[j3]
                        num_category_C += 1

    if abs(debugplot) >= 10:
        if num_category_C > 0:
            logger.info(f"\n* Including {num_category_C} category C lines:")
            table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
            logger.info(table_wvfeatures)
        else:
            logger.info("\n* No category C lines were found.")

    # Category D lines
    num_category_D = 0
    for i in [1, nlines_arc - 2]:
        j1, j2 = diagonal_ids[i]
        if j1 == j2 and j1 is not None:
            if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                f1, f2 = diagonal_funcost[i]
                list_of_wvfeatures[i].line_ok = True
                list_of_wvfeatures[i].category = "D"
                list_of_wvfeatures[i].lineid = j1
                list_of_wvfeatures[i].funcost = min(f1, f2)
                list_of_wvfeatures[i].reference = wv_master[j1]
                num_category_D += 1

    if abs(debugplot) >= 10:
        if num_category_D > 0:
            logger.info(f"\n* Including {num_category_D} category D lines:")
            table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
            logger.info(table_wvfeatures)
        else:
            logger.info("\n* No category D lines were found.")

    # Category E lines
    num_category_E = 0
    i = 0
    if list_of_wvfeatures[i + 1].line_ok and list_of_wvfeatures[i + 2].line_ok:
        j1 = diagonal_ids[i][0]
        if j1 is not None:
            if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                list_of_wvfeatures[i].line_ok = True
                list_of_wvfeatures[i].category = "E"
                list_of_wvfeatures[i].lineid = diagonal_ids[i][0]
                list_of_wvfeatures[i].funcost = diagonal_funcost[i][0]
                list_of_wvfeatures[i].reference = wv_master[j1]
                num_category_E += 1
    i = nlines_arc - 1
    if list_of_wvfeatures[i - 2].line_ok and list_of_wvfeatures[i - 1].line_ok:
        j1 = diagonal_ids[i][0]
        if j1 is not None:
            if wvmin_clip <= wv_master[j1] <= wvmax_clip:
                list_of_wvfeatures[i].line_ok = True
                list_of_wvfeatures[i].category = "E"
                list_of_wvfeatures[i].lineid = diagonal_ids[i][0]
                list_of_wvfeatures[i].funcost = diagonal_funcost[i][0]
                list_of_wvfeatures[i].reference = wv_master[j1]
                num_category_E += 1

    if abs(debugplot) >= 10:
        if num_category_E > 0:
            logger.info(f"\n* Including {num_category_E} category E lines:")
            table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
            logger.info(table_wvfeatures)
        else:
            logger.info("\n* No category E lines were found.")

    if abs(debugplot) >= 10:
        logger.info("\n* Fit of the identified lines...")
        fit_list_of_wvfeatures(
            list_of_wvfeatures,
            naxis1_arc,
            crpix1,
            poly_degree_wfit,
            weighted=False,
            geometry=geometry,
            debugplot=debugplot,
            wv_unit=wv_unit,
        )

    # ---
    # Check that the solutions do not contain duplicated values. If
    # they are present (probably due to the influence of an unknown
    # line that unfortunately falls too close to a real line in the
    # master table), we keep the solution with the lowest cost
    # function. The removed lines are labelled as category='R'. The
    # procedure is repeated several times in case a line appears more
    # than twice.
    lduplicated = True
    nduplicated = 0
    while lduplicated:
        lduplicated = False
        for i1 in range(nlines_arc):
            if list_of_wvfeatures[i1].line_ok:
                j1 = list_of_wvfeatures[i1].lineid
                for i2 in range(i1 + 1, nlines_arc):
                    if list_of_wvfeatures[i2].line_ok:
                        j2 = list_of_wvfeatures[i2].lineid
                        if j1 == j2:
                            lduplicated = True
                            nduplicated += 1
                            f1 = list_of_wvfeatures[i1].funcost
                            f2 = list_of_wvfeatures[i2].funcost
                            if f1 < f2:
                                list_of_wvfeatures[i2].line_ok = False
                                list_of_wvfeatures[i2].category = "R"
                                # do not uncomment the next line:
                                # list_of_wvfeatures[i2].reference = None
                            else:
                                list_of_wvfeatures[i1].line_ok = False
                                list_of_wvfeatures[i1].category = "R"
                                # do not uncomment the next line:
                                # list_of_wvfeatures[i1].reference = None
    if abs(debugplot) >= 10:
        if nduplicated > 0:
            logger.info(f"\n* Removing {nduplicated} category R (duplicated) lines:")
            table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
            logger.info(table_wvfeatures)
        else:
            logger.info("\n* No duplicated category R lines have been found")

    if abs(debugplot) >= 10:
        if nduplicated > 0:
            logger.info("\n* Fit of the identified lines...")
            fit_list_of_wvfeatures(
                list_of_wvfeatures,
                naxis1_arc,
                crpix1,
                poly_degree_wfit,
                weighted=False,
                geometry=geometry,
                debugplot=debugplot,
                wv_unit=wv_unit,
            )

    # ---
    # Filter out points with a large deviation from a robust linear
    # fit. The filtered lines are labelled as category='T'.
    logger.debug("\nTheil-Sen filtering...")
    nfit, ifit, xfit, yfit, wfit = select_data_for_fit(list_of_wvfeatures)
    if nfit < 5:
        nremoved = 0
        if abs(debugplot) >= 10:
            logger.info(f"nfit={nfit}")
            logger.info("=> Skipping Theil-Sen filtering!")
    else:
        intercept, slope = fit_theil_sen(xfit, yfit)
        if abs(debugplot) >= 10:
            cdelt1_approx = slope
            crval1_approx = intercept + slope * crpix1
            logger.info(f"Theil-Sen CRVAL1: {crval1_approx}")
            logger.info(f"Theil-Sen CDELT1: {cdelt1_approx}")
        rfit = yfit - (intercept + slope * xfit)
        if abs(debugplot) >= 10:
            logger.debug(f"rfit:\n{rfit}")
        sigma_rfit = robust_std(rfit)
        if abs(debugplot) >= 10:
            logger.info(f"robust std: {sigma_rfit}")
            logger.info(f"normal std: {np.std(rfit)}")
        nremoved = 0
        for i in range(nfit):
            if abs(rfit[i]) > times_sigma_theil_sen * sigma_rfit:
                list_of_wvfeatures[ifit[i]].line_ok = False
                list_of_wvfeatures[ifit[i]].category = "T"
                # do not uncomment the next line:
                # list_of_wvfeatures[ifit[i]].reference = None
                nremoved += 1

    if abs(debugplot) >= 10:
        if nremoved > 0:
            logger.info(f"\n* Removing {nremoved} category T lines:")
            table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
            logger.info(table_wvfeatures)
        else:
            logger.info("\n* No category T lines have been found and removed")

    if abs(debugplot) >= 10:
        if nremoved > 0:
            logger.info("\n* Fit of the identified lines...")
            fit_list_of_wvfeatures(
                list_of_wvfeatures,
                naxis1_arc,
                crpix1,
                poly_degree_wfit,
                weighted=False,
                geometry=geometry,
                debugplot=debugplot,
                wv_unit=wv_unit,
            )

    # ---
    # Filter out points that deviates from a polynomial fit. The
    # filtered lines are labelled as category='P'.
    if times_sigma_polfilt > 0:
        if abs(debugplot) >= 10:
            logger.info("Polynomial filtering...")
        nfit, ifit, xfit, yfit, wfit = select_data_for_fit(list_of_wvfeatures)
        if nfit <= poly_degree_wfit:
            raise ValueError(f"Insufficient number of points for fit, nfit={nfit}")
        # Note: do not use weighted fit because the weights can be very
        # different and the fit is, in practice, forced to pass through
        # some points while ignoring other points. Sometimes this leads to
        # the rejection of valid points (especially at the borders).
        poly = Polynomial.fit(x=xfit, y=yfit, deg=poly_degree_wfit)
        poly = Polynomial.cast(poly)
        rfit = yfit - poly(xfit)
        logger.debug(f"rfit: {rfit}")
        sigma_rfit = robust_std(rfit)
        if abs(debugplot) >= 10:
            logger.info(f"robust std: {sigma_rfit}")
            logger.info(f"normal std: {np.std(rfit)}")
        nremoved = 0
        for i in range(nfit):
            if abs(rfit[i]) > times_sigma_polfilt * sigma_rfit:
                list_of_wvfeatures[ifit[i]].line_ok = False
                list_of_wvfeatures[ifit[i]].category = "P"
                # do not uncomment the next line:
                # list_of_wvfeatures[ifit[i]].reference = None
                nremoved += 1

        if abs(debugplot) >= 10:
            if nremoved > 0:
                logger.info(f"\n* Removing {nremoved} category P lines:")
                table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
                logger.info(table_wvfeatures)
            else:
                logger.info("\n* No category P lines have been found and removed")

        if abs(debugplot) >= 10:
            if nremoved > 0:
                logger.info("\n* Fit of the identified lines...")
                fit_list_of_wvfeatures(
                    list_of_wvfeatures,
                    naxis1_arc,
                    crpix1,
                    poly_degree_wfit,
                    weighted=False,
                    geometry=geometry,
                    debugplot=debugplot,
                    wv_unit=wv_unit,
                )
    else:
        if abs(debugplot) >= 10:
            logger.info("\n=> Skipping polynomial filtering!")

    # ---
    # Remove outliers using the Cook distance. The filtered lines are
    # labelled as category='K'.
    if times_sigma_cook > 0:
        if abs(debugplot) >= 10:
            logger.info("\nRemoving outliers using Cook distance...")
        nfit, ifit, xfit, yfit, wfit = select_data_for_fit(list_of_wvfeatures)
        # There must be enough points to compute reasonable Cook distances
        if nfit <= poly_degree_wfit + 3:
            nremoved = 0
            if abs(debugplot) >= 10:
                logger.info(f"nfit={nfit}")
                logger.info("=> Skipping outliers detection using Cook distance!")
        else:
            poly, yres, reject = polfit_residuals_with_cook_rejection(
                x=xfit,
                y=yfit,
                deg=poly_degree_wfit,
                times_sigma_cook=times_sigma_cook,
                geometry=geometry,
                debugplot=debugplot,
            )
            nremoved = 0
            for i in range(nfit):
                if abs(reject[i]):
                    list_of_wvfeatures[ifit[i]].line_ok = False
                    list_of_wvfeatures[ifit[i]].category = "K"
                    # do not uncomment the next line:
                    # list_of_wvfeatures[ifit[i]].reference = None
                    nremoved += 1

        if abs(debugplot) >= 10:
            if nremoved > 0:
                logger.info(f"\n* Removing {nremoved} category K lines:")
                table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
                logger.info(table_wvfeatures)
            else:
                logger.info("\n* No category K lines have been found and removed")

        if abs(debugplot) >= 10:
            if nremoved > 0:
                logger.info("\n* Fit of the identified lines...")
                fit_list_of_wvfeatures(
                    list_of_wvfeatures,
                    naxis1_arc,
                    crpix1,
                    poly_degree_wfit,
                    weighted=False,
                    geometry=geometry,
                    debugplot=debugplot,
                    wv_unit=wv_unit,
                )
    else:
        if abs(debugplot) >= 10:
            logger.info("\nSkipping outlier detection using Cook distance!")

    # ---
    # If all the arc lines have been identified, compute the final
    # fit and exit
    line_ok = np.array([wvfeature.line_ok for wvfeature in list_of_wvfeatures])
    if np.all(line_ok):
        return list_of_wvfeatures

    # ---
    # Include unidentified lines by using the prediction of the
    # polynomial fit to the current set of identified lines. The
    # included lines are labelled as category='I'.
    loop_include_new_lines = True
    new_lines_included = False
    while loop_include_new_lines:
        logger.debug("\nPolynomial prediction of unknown lines...")
        nfit, ifit, xfit, yfit, wfit = select_data_for_fit(list_of_wvfeatures)
        if nfit <= poly_degree_wfit:
            raise ValueError("Insufficient number of points for fit.")
        poly = Polynomial.fit(x=xfit, y=yfit, deg=poly_degree_wfit)
        poly = Polynomial.cast(poly)
        rfit = yfit - poly(xfit)
        logger.debug(f"rfit:\n{rfit}")
        sigma_rfit = robust_std(rfit)
        logger.debug(f"robust std: {sigma_rfit}")
        logger.debug(f"normal std: {np.std(rfit)}")

        intercept, slope = fit_theil_sen(xfit, yfit)
        logger.debug(f"crval1, cdelt1 (linear fit): {intercept}, {slope}")

        list_id_already_found = []
        list_funcost_already_found = []
        for i in range(nlines_arc):
            if list_of_wvfeatures[i].line_ok:
                list_id_already_found.append(list_of_wvfeatures[i].lineid)
                list_funcost_already_found.append(list_of_wvfeatures[i].funcost)

        nnewlines = 0
        for i in range(nlines_arc):
            if not list_of_wvfeatures[i].line_ok:
                zfit = poly(xpos_arc[i])  # predicted wavelength
                isort = np.searchsorted(wv_master, zfit)
                if isort == 0:
                    ifound = 0
                    dlambda = wv_master[ifound] - zfit
                elif isort == nlines_master:
                    ifound = isort - 1
                    dlambda = zfit - wv_master[ifound]
                else:
                    dlambda1 = zfit - wv_master[isort - 1]
                    dlambda2 = wv_master[isort] - zfit
                    if dlambda1 < dlambda2:
                        ifound = isort - 1
                        dlambda = dlambda1
                    else:
                        ifound = isort
                        dlambda = dlambda2
                logger.debug(f"{i} {ifound} {wv_master[ifound]} {zfit} {dlambda}")
                if ifound not in list_id_already_found:  # unused line
                    condition1 = dlambda < times_sigma_inclusion * sigma_rfit
                    condition2 = dlambda / slope < error_xpos_arc
                    if condition1 or condition2:
                        list_id_already_found.append(ifound)
                        list_of_wvfeatures[i].line_ok = True
                        list_of_wvfeatures[i].category = "I"
                        list_of_wvfeatures[i].lineid = ifound
                        # assign the worse cost function value
                        list_of_wvfeatures[i].funcost = max(list_funcost_already_found)
                        list_of_wvfeatures[i].reference = wv_master[ifound]
                        nnewlines += 1

        if abs(debugplot) >= 10:
            if nnewlines > 0:
                logger.info(f"\n* Including {nnewlines} category I lines:")
                table_wvfeatures = generate_table_wvfeatures(list_of_wvfeatures)
                logger.info(table_wvfeatures)
            else:
                logger.info("\n* No additional category I lines have been found and added")

        if abs(debugplot) >= 10:
            if nnewlines > 0:
                new_lines_included = True
                fit_list_of_wvfeatures(
                    list_of_wvfeatures,
                    naxis1_arc,
                    crpix1,
                    poly_degree_wfit,
                    weighted=False,
                    geometry=geometry,
                    debugplot=debugplot,
                    wv_unit=wv_unit,
                )
            else:
                if new_lines_included:
                    logger.info("\nNo additional category I lines have been found and added")
                else:
                    logger.info("\nNo category I lines have been found and added")

        if nnewlines == 0:
            loop_include_new_lines = False

    return list_of_wvfeatures


def match_wv_arrays(wv_master, wv_expected_all_peaks, delta_wv_max):
    """Match two lists with wavelengths.

    Assign individual wavelengths from wv_master to each expected
    wavelength when the latter is within the maximum allowed range.

    Parameters
    ----------
    wv_master : numpy.ndarray
        Array containing the master wavelengths.
    wv_expected_all_peaks : numpy.ndarray
        Array containing the expected wavelengths (computed, for
        example, from an approximate polynomial calibration applied to
        the location of the line peaks).
    delta_wv_max : float
        Maximum distance to accept that the master wavelength
        corresponds to the expected wavelength.

    Returns
    -------
    wv_verified_all_peaks : numpy.ndarray
        Verified wavelengths from master list.

    """

    # initialize the output array to zero
    wv_verified_all_peaks = np.zeros_like(wv_expected_all_peaks)

    # initialize to True array to indicate that no peak has already
    # been verified (this flag avoids duplication)
    wv_unused = np.ones_like(wv_expected_all_peaks, dtype=bool)

    # initialize to np.inf array to store minimum distance to already
    # identified line
    minimum_delta_wv = np.ones_like(wv_expected_all_peaks, dtype=float)
    minimum_delta_wv *= np.inf

    # since it is likely that len(wv_master) < len(wv_expected_all_peaks),
    # it is more convenient to execute the search in the following order
    for i in range(len(wv_master)):
        j = np.searchsorted(wv_expected_all_peaks, wv_master[i])
        if j == 0:
            delta_wv = abs(wv_master[i] - wv_expected_all_peaks[j])
            if delta_wv < delta_wv_max:
                if wv_unused[j]:
                    wv_verified_all_peaks[j] = wv_master[i]
                    wv_unused[j] = False
                    minimum_delta_wv[j] = delta_wv
                else:
                    if delta_wv < minimum_delta_wv[j]:
                        wv_verified_all_peaks[j] = wv_master[i]
                        minimum_delta_wv[j] = delta_wv
        elif j == len(wv_expected_all_peaks):
            delta_wv = abs(wv_master[i] - wv_expected_all_peaks[j - 1])
            if delta_wv < delta_wv_max:
                if wv_unused[j - 1]:
                    wv_verified_all_peaks[j - 1] = wv_master[i]
                    wv_unused[j - 1] = False
                    minimum_delta_wv[j - 1] = delta_wv
                else:
                    if delta_wv < minimum_delta_wv[j - 1]:
                        wv_verified_all_peaks[j - 1] = wv_master[i]
                        minimum_delta_wv[j - 1] = delta_wv
        else:
            delta_wv1 = abs(wv_master[i] - wv_expected_all_peaks[j - 1])
            delta_wv2 = abs(wv_master[i] - wv_expected_all_peaks[j])
            if delta_wv1 < delta_wv2:
                if delta_wv1 < delta_wv_max:
                    if wv_unused[j - 1]:
                        wv_verified_all_peaks[j - 1] = wv_master[i]
                        wv_unused[j - 1] = False
                        minimum_delta_wv[j - 1] = delta_wv1
                    else:
                        if delta_wv1 < minimum_delta_wv[j - 1]:
                            wv_verified_all_peaks[j - 1] = wv_master[i]
                            minimum_delta_wv[j - 1] = delta_wv1
            else:
                if delta_wv2 < delta_wv_max:
                    if wv_unused[j]:
                        wv_verified_all_peaks[j] = wv_master[i]
                        wv_unused[j] = False
                        minimum_delta_wv[j] = delta_wv2
                    else:
                        if delta_wv2 < minimum_delta_wv[j]:
                            wv_verified_all_peaks[j] = wv_master[i]
                            minimum_delta_wv[j] = delta_wv2

    return wv_verified_all_peaks


def _disable_default_keys(fig, extra_keys=()):
    """Disable the keyboard shortcuts that close a figure window.

    The default matplotlib key handler of the figure is replaced by
    one that ignores the keys in the rcParams 'keymap.quit' and
    'keymap.quit_all' (e.g. 'q', 'ctrl+w', 'cmd+w'), as well as the
    keys in 'extra_keys', while keeping the remaining shortcuts
    (zoom, pan, home, etc.).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure displayed in a window.
    extra_keys : iterable of str
        Additional keys to be ignored by the default matplotlib key
        handler (e.g. keys used by an interactive menu).

    """
    from matplotlib import rcParams
    from matplotlib.backend_bases import key_press_handler

    manager = fig.canvas.manager
    handler_id = getattr(manager, "key_press_handler_id", None)
    if handler_id is None:
        # no default key handler (e.g. toolmanager in use)
        return

    def filtered_key_press_handler(evt):
        # the keymaps are read when the key is pressed, as matplotlib does
        ignored_keys = set(rcParams["keymap.quit"]) | set(rcParams["keymap.quit_all"]) | set(extra_keys)
        if evt.key not in ignored_keys:
            key_press_handler(evt)

    fig.canvas.mpl_disconnect(handler_id)
    manager.key_press_handler_id = fig.canvas.mpl_connect("key_press_event", filtered_key_press_handler)


def _activate_zoom_mode(fig):
    """Activate the zoom mode of the navigation toolbar of a figure.

    This is equivalent to pressing the zoom button of the toolbar (or
    the key 'o'). The mode is kept by the toolbar when the figure is
    cleared (fig.clf), so this function only needs to be called once,
    when the figure window is created.

    Nothing is done when the figure window has no navigation toolbar
    or when the toolbar is not a NavigationToolbar2 instance (e.g. when
    rcParams['toolbar'] is 'toolmanager').

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure displayed in a window.

    """
    from matplotlib.backend_bases import NavigationToolbar2

    toolbar = getattr(fig.canvas.manager, "toolbar", None)
    if isinstance(toolbar, NavigationToolbar2):
        toolbar.zoom()


def _add_pixel_yaxis(ax, cdelt1, ylabel):
    """Add a right y axis with wavelength differences in pixels.

    The left y axis of 'ax' must display wavelength differences. The
    secondary axis displays the same values divided by 'cdelt1'. When
    the wavelength calibration is not linear, this is an approximation
    of the local dispersion.

    Nothing is done when 'cdelt1' is zero or not finite (e.g. when no
    arc lines have been identified).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose left y axis displays wavelength differences.
    cdelt1 : float
        Linear dispersion (wavelength units per pixel).
    ylabel : str
        Label of the secondary y axis.

    Returns
    -------
    ax_pixels : matplotlib.axes.Axes or None
        Secondary y axis (None when it has not been created).

    """
    if not np.isfinite(cdelt1) or cdelt1 == 0:
        return None
    ax_pixels = ax.secondary_yaxis("right", functions=(lambda y: y / cdelt1, lambda y: y * cdelt1))
    ax_pixels.set_ylabel(ylabel)
    return ax_pixels


def _save_linear_wvcal_spectrum(sp, poly, crval1, cdelt1, naxis1_out, filename, wv_unit="Angstrom"):
    """Resample a spectrum to a linear wavelength scale and save it.

    The resampling preserves the flux (see
    numina.array.wavecalib.resample.resample_image2d_flux). Output
    pixels outside the wavelength range of the input spectrum are set
    to zero.

    Parameters
    ----------
    sp : numpy.ndarray
        1D array of length NAXIS1 containing the input spectrum.
    poly : Polynomial instance
        Wavelength calibration polynomial, providing the wavelength as
        a function of pixel number (running from 1 to NAXIS1).
    crval1 : float
        Wavelength at the center of the first pixel of the output
        spectrum (CRPIX1=1).
    cdelt1 : float
        Wavelength increment per pixel of the output spectrum.
    naxis1_out : int
        Number of pixels of the output spectrum.
    filename : str
        Output FITS file name (overwritten if it already exists).
    wv_unit : str, astropy.units.UnitBase or None
        Wavelength unit, stored in the CUNIT1 keyword. If None,
        Angstrom is assumed.

    Raises
    ------
    ValueError
        If cdelt1 is not positive, if naxis1_out is smaller than 1,
        or if the wavelength calibration polynomial is not
        monotonically increasing within the input spectrum.

    """
    if cdelt1 <= 0:
        raise ValueError(f"CDELT1 must be > 0 (CDELT1={cdelt1})")
    if naxis1_out < 1:
        raise ValueError(f"NAXIS1 must be >= 1 (NAXIS1={naxis1_out})")

    naxis1 = sp.shape[0]
    # wavelengths at the pixel borders of the input spectrum (pixel
    # coordinates running from 1 to NAXIS1, i.e., borders at 0.5, 1.5,
    # ..., NAXIS1 + 0.5); the flux-conserving interpolation requires
    # them to increase monotonically
    wv_borders = poly(np.arange(naxis1 + 1) + 0.5)
    if not np.all(np.diff(wv_borders) > 0):
        raise ValueError("the wavelength calibration polynomial is not monotonically increasing")

    # crpix1=1.0 indicates that the input pixel coordinates (where the
    # polynomial is evaluated) run from 1 to NAXIS1; the output pixel
    # centers are located at crval1 + cdelt1 * (0, 1, ..., naxis1_out - 1)
    sp_resampled = resample_image2d_flux(
        sp, naxis1=naxis1_out, cdelt1=cdelt1, crval1=crval1, crpix1=1.0, coeff=poly.coef
    )

    # unit string following the FITS standard when possible
    wv_unit, _ = _wv_unit_and_label(wv_unit)
    try:
        cunit1 = wv_unit.to_string("fits")
    except ValueError:
        cunit1 = wv_unit.to_string()

    hdu = fits.PrimaryHDU(sp_resampled.astype(np.float32))
    hdu.header["CRPIX1"] = (1.0, "reference pixel")
    hdu.header["CRVAL1"] = (crval1, "wavelength at reference pixel")
    hdu.header["CDELT1"] = (cdelt1, "wavelength increment per pixel")
    hdu.header["CTYPE1"] = "WAVE"
    hdu.header["CUNIT1"] = cunit1
    hdu.writeto(filename, overwrite=True)


def refine_arccalibration(
    sp,
    poly_initial,
    wv_master,
    poldeg,
    nrepeat=3,
    ntimes_match_wv=2,
    nwinwidth_initial=7,
    nwinwidth_refined=5,
    times_sigma_reject=5,
    interactive=False,
    threshold=0,
    plottitle=None,
    decimal_places=4,
    ylogscale=False,
    geometry=None,
    pdf=None,
    debugplot=0,
    sp_unfiltered=None,
    wv_unit="Angstrom",
):
    """Refine wavelength calibration using an initial polynomial.

    Parameters
    ----------
    sp : numpy.ndarray
        1D array of length NAXIS1 containing the input spectrum.
    poly_initial : Polynomial instance
        Initial wavelength calibration polynomial, providing the
        wavelength as a function of pixel number (running from 1 to
        NAXIS1).
    wv_master : numpy.ndarray
        Array containing the master list of arc line wavelengths.
    poldeg : int
        Polynomial degree of refined wavelength calibration. Note
        that this degree can be different from the polynomial degree
        of poly_initial.
    nrepeat : int
        Number of times lines are iteratively included in the initial
        fit.
    ntimes_match_wv : int
        Number of pixels around each line peak where the expected
        wavelength must match the tabulated wavelength in the master
        list.
    nwinwidth_initial : int
        Initial window width to search for line peaks in spectrum.
        It must be an odd integer >= 3.
    nwinwidth_refined : int
        Window width to refine line peak location. It must be an
        odd integer >= 3.
    times_sigma_reject : float
        Times sigma to reject points in the fit.
    interactive : bool
        If True, the function allows the user to modify the fit
        interactively.
    threshold : float
        Minimum signal in the peaks.
    plottitle : string or None
        Plot title.
    decimal_places : int
        Number of decimal places to be employed when displaying relevant
        fitted parameters.
    ylogscale : bool
        If True, the spectrum is displayed in logarithmic units. Note
        that this is only employed for display purposes. The line peaks
        are found in the original spectrum.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    pdf : PdfFile object or None
        If not None, output is sent to PDF file.
    debugplot : int
        Debugging level for messages and plots. For details see
        'numina.array.display.pause_debugplot.py'.
    sp_unfiltered : numpy.ndarray or None
        Original version of the input spectrum when 'sp' has been
        filtered (e.g. with a gaussian filter). If not None, the
        user is asked which version of the spectrum is saved when
        using the interactive option 's'.
    wv_unit : str, astropy.units.UnitBase or None
        Unit of the wavelengths in 'wv_master', employed in the plot
        labels and in the CUNIT1 keyword of the spectrum saved with
        the interactive option 's'. If None, Angstrom is assumed.

    Returns
    -------
    poly_refined : Polynomial instance
        Refined wavelength calibration polynomial.
    yres_summary : dictionary
        Statistical summary of the residuals.

    """
    logger = logging.getLogger(__name__)

    # check that nrepeat is larger than zero
    if nrepeat <= 0:
        raise ValueError("Unexpected nrepeat=", str(nrepeat))

    # check that the requested polynomial degree is equal or larger than
    # the degree of the initial polynomial
    if poldeg < len(poly_initial.coef) - 1:
        raise ValueError(
            "Polynomial degree of refined polynomial must be " "equal or larger than that of the initial polynomial"
        )

    # wavelength unit (Angstrom when undefined) and its LaTeX
    # representation for the plot labels
    wv_unit, wv_unit_label = _wv_unit_and_label(wv_unit)

    # check that interactive use takes place when plotting
    if interactive:
        if abs(debugplot) % 10 != 0:
            local_debugplot = debugplot
        else:
            local_debugplot = -12
    else:
        local_debugplot = debugplot

    local_ylogscale = ylogscale

    # latest limits
    xmin_previous = None
    xmax_previous = None
    ymin_previous = None
    ymax_previous = None

    # spectrum length
    naxis1 = sp.shape[0]

    # define default values in case no useful lines are identified
    fxpeaks = np.array([])
    poly_refined = np.polynomial.Polynomial([0.0])
    poldeg_effective = len(poly_refined.coef) - 1
    yres_summary = summary(np.array([]))

    # compute linear values from initial polynomial
    crmin1_linear = poly_initial(1)
    crmax1_linear = poly_initial(naxis1)
    cdelt1_linear = (crmax1_linear - crmin1_linear) / (naxis1 - 1)

    # find initial line peaks
    ixpeaks = find_peaks_spectrum(sp, nwinwidth=nwinwidth_initial, threshold=threshold)
    npeaks = len(ixpeaks)

    if npeaks > 0:

        # refine line peak locations
        fxpeaks, sxpeaks = refine_peaks_spectrum(sp, ixpeaks, nwinwidth=nwinwidth_refined, method="gaussian")

        # expected wavelength of all identified peaks
        wv_expected_all_peaks = poly_initial(fxpeaks + 1.0)

        # assign individual arc lines from master list to spectrum
        # line peaks when the expected wavelength is within the maximum
        # allowed range (+/- ntimes_match_wv * CDELT1 around the peak)
        delta_wv_max = ntimes_match_wv * cdelt1_linear
        wv_verified_all_peaks = match_wv_arrays(wv_master, wv_expected_all_peaks, delta_wv_max=delta_wv_max)

    loop = True

    # in interactive sessions the same figure is reused in every iteration
    fig = None
    fig_interactive = False

    # single-key options of the interactive menu ('n' asks for the
    # number of the line to be modified)
    menu_keys = "adeilnrswq"

    def print_menu():
        logger.info("[bold blue]Recalibration menu")
        logger.info("[bold blue]------------------")
        logger.info("[blue](i) insert new peak and restart")
        logger.info("[blue](d) delete all the identified lines")
        logger.info("[blue](r) restart from begining")
        logger.info("[blue](a) automatic line inclusion")
        logger.info("[blue](l) toggle logarithmic scale on/off")
        logger.info("[blue](e) evaluate current polynomial at a given pixel")
        logger.info("[blue](w) replot whole spectrum")
        logger.info("[blue](s) save wavelength calibrated spectrum (constant CDELT1) in FITS file")
        logger.info("[blue](q) quit without additional changes")
        logger.info(f"[blue](n) modify line #<number> (number from 1 to {len(ixpeaks)})")

    nrepeat_eff = nrepeat
    while loop:

        nlines_ok = 0
        xdum = np.array([])
        ydum = np.array([])
        reject = np.array([])

        if npeaks > 0:

            for irepeat in range(nrepeat_eff):
                # fit with sigma rejection
                lines_ok = np.where(wv_verified_all_peaks > 0)
                nlines_ok = len(lines_ok[0])

                # there are matched lines
                if nlines_ok > 0:
                    # select points to be fitted
                    xdum = (fxpeaks + 1.0)[lines_ok]
                    ydum = wv_verified_all_peaks[lines_ok]

                    # determine effective polynomial degree
                    if nlines_ok > poldeg:
                        poldeg_effective = poldeg
                    else:
                        poldeg_effective = nlines_ok - 1

                    # fit polynomial
                    poly_refined, yres, reject = polfit_residuals_with_sigma_rejection(
                        x=xdum, y=ydum, deg=poldeg_effective, times_sigma_reject=times_sigma_reject, debugplot=0
                    )

                    # effective number of points
                    yres_summary = summary(yres[np.logical_not(reject)])

                else:
                    poly_refined = np.polynomial.Polynomial([0.0])
                    yres_summary = summary(np.array([]))

                if irepeat < nrepeat_eff - 1:
                    delta_wv_max = ntimes_match_wv * cdelt1_linear
                    wv_verified_all_peaks = match_wv_arrays(
                        wv_master, poly_refined(fxpeaks + 1.0), delta_wv_max=delta_wv_max
                    )

        # update poldeg_effective
        poldeg_effective = len(poly_refined.coef) - 1

        # update linear values
        crpix1_linear = 1.0
        crval1_linear = poly_refined(crpix1_linear)
        crmin1_linear = poly_refined(1)
        crmax1_linear = poly_refined(naxis1)
        cdelt1_linear = (crmax1_linear - crmin1_linear) / (naxis1 - 1)

        if abs(debugplot) >= 10:
            logger.info(79 * "=")
            logger.info(f"poldeg (requested, effective)..: {poldeg}, {poldeg_effective}")
            logger.info(f"Fitted coefficients............:\n{poly_refined.coef}")
            logger.info(f"NAXIS1.........................: {naxis1}")
            logger.info(f"CRVAL1 linear scale............: {crval1_linear}")
            logger.info(f"CDELT1 linear scale............: {cdelt1_linear}")
            logger.info(79 * ".")
            logger.info(f"Number of peaks................: {npeaks}")
            logger.info(f"nlines identified (total, used): {nlines_ok}, {yres_summary['npoints']}")
            logger.info(f"robust_std.....................: {yres_summary['robust_std']}")
            logger.info(79 * "-")

        if (abs(local_debugplot) % 10 != 0) or (pdf is not None):

            from numina.array.display.matplotlib_utils import plt

            if pdf is not None:
                # the figure is only saved in the PDF file
                fig = new_figure(interactive=False, figsize=(11.69, 8.27), dpi=100)
            elif fig is None or not plt.fignum_exists(fig.number):
                # first iteration, or the window was closed by the user
                fig = new_figure()
                set_window_geometry(geometry)
                if interactive:
                    # the menu keys must not trigger matplotlib shortcuts
                    # (e.g. 'r' = home, 'l' = toggle y log scale)
                    _disable_default_keys(fig, extra_keys=menu_keys)
                    # start with the zoom mode of the navigation toolbar
                    # activated; the mode selected later by the user (zoom,
                    # pan or none) is kept in the next iterations
                    _activate_zoom_mode(fig)
            else:
                # reuse the window opened in a previous iteration
                fig.clf()

            # no explicit subplot parameters (left, top, hspace...) are set
            # in the gridspec, since they make it incompatible with
            # tight_layout (see fig.set_layout_engine below)
            grid = fig.add_gridspec(2, 1)

            # differences between linear fit and fitted polynomial
            # polynomial fit
            xpol = np.arange(1, naxis1 + 1)
            ylinear = crval1_linear + (xpol - crpix1_linear) * cdelt1_linear
            ypol = poly_refined(xpol) - ylinear
            # identified lines
            yp = ydum - (crval1_linear + (xdum - crpix1_linear) * cdelt1_linear)

            # upper plot
            ax1 = fig.add_subplot(grid[0, 0])
            ax1.set_xlim(1 - 0.02 * naxis1, naxis1 * 1.02)
            # x labels only in the lower panel (shared x axis)
            ax1.tick_params(labelbottom=False)
            if nlines_ok > 0:
                ax1.plot(xdum, yp, "mo", label="identified")
                if sum(reject) > 0:
                    ax1.plot(xdum[reject], yp[reject], "o", color="tab:gray", label="ignored")
                ax1.plot(xpol, ypol, "c-", label="fit")
            ax1.set_ylabel(f"polynomial - linear fit ({wv_unit_label})")
            # same differences in pixels, using the linear dispersion
            _add_pixel_yaxis(ax1, cdelt1_linear, "polynomial - linear fit (pixels)")
            ax1.text(
                0.01,
                0.97,
                f"CRVAL1 ({wv_unit_label}): " + str(round(crval1_linear, decimal_places)),
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                horizontalalignment="left",
                verticalalignment="top",
                transform=ax1.transAxes,
            )
            ax1.text(
                0.01,
                0.89,
                f"CDELT1 ({wv_unit_label}/pixel): " + str(round(cdelt1_linear, decimal_places)),
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                horizontalalignment="left",
                verticalalignment="top",
                transform=ax1.transAxes,
            )
            ax1.text(
                0.01,
                0.81,
                r"$\lambda_{\rm min}$" + f" ({wv_unit_label}): " + str(round(poly_refined(0.5), decimal_places)),
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                horizontalalignment="left",
                verticalalignment="top",
                transform=ax1.transAxes,
            )
            ax1.text(
                0.01,
                0.73,
                r"$\lambda_{\rm max}$"
                + f" ({wv_unit_label}): "
                + str(round(poly_refined(naxis1 + 0.5), decimal_places)),
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                horizontalalignment="left",
                verticalalignment="top",
                transform=ax1.transAxes,
            )
            ax1.text(
                0.99,
                0.97,
                f"robust std ({wv_unit_label}): " + str(round(yres_summary["robust_std"], decimal_places)),
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                horizontalalignment="right",
                verticalalignment="top",
                transform=ax1.transAxes,
            )
            if plottitle is None:
                title = "Refined wavelength calibration"
            else:
                title = plottitle
            title += f"\nNo. of points (total / used): {nlines_ok} / {yres_summary['npoints']}, "
            title += f"Polynomial degree: {poldeg_effective}"
            ax1.set_title(title)
            ax1.legend(numpoints=1, ncol=3, fancybox=True, loc="best")

            # lower plot
            if local_ylogscale:
                spectrum, ylabel_logspectrum = log_spectrum(sp)
            else:
                spectrum = sp.copy()
            ax2 = fig.add_subplot(grid[1, 0], sharex=ax1)
            ax2.set_xlim(1 - 0.02 * naxis1, naxis1 * 1.02)
            ymin = spectrum.min()
            ymax = spectrum.max()
            dy = ymax - ymin
            ymin -= dy / 40.0
            # larger upper margin to leave room for the labels of the
            # brightest lines (the labels are clipped to the axes area)
            ymax += dy / 10.0
            ax2.set_ylim(ymin, ymax)
            if xmin_previous is not None:
                ax2.set_xlim(xmin_previous, xmax_previous)
                ax2.set_ylim(ymin_previous, ymax_previous)
            ax2.plot(xpol, spectrum, "-")
            ax2.set_xlabel("pixel position (from 1 to NAXIS1)")
            if local_ylogscale:
                ax2.set_ylabel(ylabel_logspectrum)
            else:
                ax2.set_ylabel("number of counts")
            # mark peak location
            # ax2.plot(ixpeaks + 1, spectrum[ixpeaks], 'co',
            #          label="initial location")
            # ax2.plot(fxpeaks + 1, spectrum[ixpeaks], 'go',
            #          label="refined location")
            ax2.plot((fxpeaks + 1)[lines_ok], spectrum[ixpeaks][lines_ok], "mo", label="identified lines")
            # clip_on=True: labels outside the axes limits (e.g. after
            # zooming) are not drawn and are ignored by tight_layout,
            # which otherwise cannot be applied
            for i in range(len(ixpeaks)):
                if wv_verified_all_peaks[i] > 0:
                    ax2.text(
                        fxpeaks[i] + 1.0,
                        spectrum[ixpeaks[i]],
                        str(wv_verified_all_peaks[i]) + "(" + str(i + 1) + ")",
                        fontsize=8,
                        horizontalalignment="center",
                        clip_on=True,
                    )
                else:
                    ax2.text(
                        fxpeaks[i] + 1.0,
                        spectrum[ixpeaks[i]],
                        "(" + str(i + 1) + ")",
                        fontsize=8,
                        horizontalalignment="center",
                        clip_on=True,
                    )
            # display expected location of lines in master file
            for i in range(len(wv_master)):
                tempol = poly_refined.copy()
                tempol.coef[0] -= wv_master[i]
                # compute roots
                tmproots = tempol.roots()
                # select real solutions
                tmproots = tmproots.real[abs(tmproots.imag) < 1e-5]
                # choose values within valid channel range
                tmproots = tmproots[(tmproots >= 1) * (tmproots <= naxis1)]
                if len(tmproots) > 0:
                    ax2.plot(
                        [tmproots[0], tmproots[0]],
                        [ymin, ymax],
                        color="grey",
                        linestyle="dotted",
                        label="master line" if i == 0 else None,
                    )
            # legend
            ax2.legend(numpoints=1)
            # h_pad=0 to keep both panels as close as possible; the layout
            # engine (instead of a single call to fig.tight_layout) applies
            # tight_layout at every draw, so that it is recomputed when the
            # window gets its final size (when it is shown) or is resized
            fig.set_layout_engine("tight", h_pad=0)

            # option of the interactive menu selected in the figure window
            # (None if it has to be read from the terminal)
            ioption = None
            menu_printed = False

            if pdf is not None:
                pdf.savefig(fig)
            elif interactive:
                # display the figure without blocking and run the GUI event
                # loop (allowing zoom/pan) until a menu key (or RETURN, which
                # selects the default option 'w') is pressed in the figure
                # window or the window is closed; the menu keys are not
                # handled by the default matplotlib key handler (see
                # _disable_default_keys) and "enter" is not used in the
                # default matplotlib keymaps
                fig_interactive = True
                fig.canvas.draw_idle()
                plt.show(block=False)
                print_menu()
                menu_printed = True
                print(
                    "Zoom/Unzoom in the figure (RETURN = w)... ",
                    end="",
                    flush=True,
                )

                selected_key: list[str | None] = [None]

                def select_option(evt):
                    # evt.key may be None or a combination such as 'ctrl+a'
                    if evt.key is not None and len(evt.key) == 1 and evt.key in menu_keys:
                        selected_key[0] = evt.key
                    elif evt.key == "enter":
                        selected_key[0] = "w"
                    if selected_key[0] is not None:
                        fig.canvas.stop_event_loop()

                cid_key = fig.canvas.mpl_connect("key_press_event", select_option)
                # run the event loop in short slices and check whether the
                # window is still open, so that closing it by any means
                # (window button, OS shortcut) cannot leave this loop hanging
                while selected_key[0] is None and plt.fignum_exists(fig.number):
                    fig.canvas.start_event_loop(timeout=0.1)
                fig.canvas.mpl_disconnect(cid_key)
                ioption = selected_key[0]
                # end the prompt line, showing the selected option
                print(ioption if ioption is not None else "")
                # store the current limits to keep them when replotting
                xmin_previous, xmax_previous = ax2.get_xlim()
                ymin_previous, ymax_previous = ax2.get_ylim()
                # make sure the figure is fully drawn before reading from
                # the terminal (the window does not respond meanwhile)
                fig.canvas.flush_events()
            else:
                if local_debugplot in [-22, -12, 12, 22]:
                    pause_debugplot(
                        debugplot=local_debugplot,
                        optional_prompt="Zoom/Unzoom or " + "press RETURN to continue...",
                        tight_layout=False,
                        pltshow=True,
                    )
                else:
                    pause_debugplot(debugplot=local_debugplot, tight_layout=False, pltshow=True)

            # request next action in interactive session
            if interactive:
                nrepeat_eff = 1
                if ioption is None:
                    # no option selected in the figure window (window closed
                    # or PDF output): read it from the terminal, where the
                    # line number can also be given directly
                    if not menu_printed:
                        print_menu()
                    ioption = readi(
                        "Option", default="w", minval=1, maxval=len(ixpeaks), allowed_single_chars=menu_keys
                    )
                if ioption == "n":
                    if len(ixpeaks) > 0:
                        ioption = readi(
                            f"Number of the line to be modified (1 to {len(ixpeaks)})",
                            minval=1,
                            maxval=len(ixpeaks),
                        )
                    else:
                        logger.info("No lines available to be modified")
                        ioption = "w"
                if ioption == "d":
                    wv_verified_all_peaks = np.zeros(npeaks)
                elif ioption == "r":
                    delta_wv_max = ntimes_match_wv * cdelt1_linear
                    wv_expected_all_peaks = poly_initial(fxpeaks + 1.0)
                    wv_verified_all_peaks = match_wv_arrays(wv_master, wv_expected_all_peaks, delta_wv_max=delta_wv_max)
                elif ioption == "a":
                    delta_wv_max = ntimes_match_wv * cdelt1_linear
                    wv_verified_all_peaks = match_wv_arrays(
                        wv_master, poly_refined(fxpeaks + 1.0), delta_wv_max=delta_wv_max
                    )
                elif ioption == "l":
                    xmin_previous = None
                    xmax_previous = None
                    ymin_previous = None
                    ymax_previous = None
                    if local_ylogscale:
                        local_ylogscale = False
                    else:
                        local_ylogscale = True
                elif ioption == "e":
                    pixel = 1
                    while pixel != 0:
                        pixel = readf("Pixel coordinate (0=exit)", default=0)
                        logger.info(f"--> Wavelength: {poly_refined(pixel)}")
                elif ioption == "i":
                    ipixel = 1
                    # include new peaks
                    while ipixel != 0:
                        ipixel = readi(
                            "Closest pixel coordinate (integer) " "to insert peak (0=exit)",
                            default=0,
                            minval=0,
                            maxval=naxis1,
                        )
                        if ipixel > 0:
                            ixpeaks = np.concatenate((ixpeaks, np.array([ipixel - 1])))
                    # sort updated array
                    ixpeaks.sort()
                    npeaks = len(ixpeaks)
                    # refine line peak locations
                    fxpeaks, sxpeaks = refine_peaks_spectrum(
                        sp, ixpeaks, nwinwidth=nwinwidth_refined, method="gaussian"
                    )
                    # expected wavelength of all identified peaks
                    delta_wv_max = ntimes_match_wv * cdelt1_linear
                    wv_verified_all_peaks = match_wv_arrays(
                        wv_master, poly_refined(fxpeaks + 1.0), delta_wv_max=delta_wv_max
                    )
                elif ioption == "w":
                    xmin_previous = None
                    xmax_previous = None
                    ymin_previous = None
                    ymax_previous = None
                elif ioption == "s":
                    # resample the spectrum to a linear wavelength scale
                    # (using the current polynomial) and save it
                    if sp_unfiltered is not None:
                        cspectrum = readc("Spectrum to be saved: (o)riginal, (f)iltered", default="o", valid="of")
                        sp_to_save = sp_unfiltered if cspectrum == "o" else sp
                    else:
                        sp_to_save = sp
                    crval1_out = readf(
                        f"CRVAL1 (wavelength at the center of the first pixel, in {wv_unit})", default=crval1_linear
                    )
                    cdelt1_out = readf(f"CDELT1 (wavelength increment per pixel, in {wv_unit})", default=cdelt1_linear)
                    # default NAXIS1: number of output pixels whose center
                    # lies between CRVAL1 and the upper border of the last
                    # pixel of the input spectrum
                    naxis1_default = naxis1
                    if cdelt1_out > 0:
                        naxis1_default = max(
                            1, int(np.floor((poly_refined(naxis1 + 0.5) - crval1_out) / cdelt1_out)) + 1
                        )
                    naxis1_out = readi("NAXIS1 (number of pixels)", default=naxis1_default, minval=1)
                    default_filename = "wvcal_spectrum.fits"
                    filename = input(f"Output FITS file name [{default_filename}] ? ").strip()
                    if filename == "":
                        filename = default_filename
                    if os.path.exists(filename) and (
                        readc(f"File {filename} already exists. Overwrite (y/n)", default="n", valid="yn") != "y"
                    ):
                        logger.info("Spectrum not saved")
                    else:
                        try:
                            _save_linear_wvcal_spectrum(
                                sp_to_save,
                                poly_refined,
                                crval1=crval1_out,
                                cdelt1=cdelt1_out,
                                naxis1_out=naxis1_out,
                                filename=filename,
                                wv_unit=wv_unit,
                            )
                            logger.info(
                                f"Spectrum saved in {filename} "
                                f"(NAXIS1={naxis1_out}, CRVAL1={crval1_out}, CDELT1={cdelt1_out})"
                            )
                        except ValueError as e:
                            logger.warning(f"Spectrum not saved: {e}")
                elif ioption == "q":
                    # ask for confirmation; otherwise the figure is replotted
                    # keeping the current limits
                    if readc("Do you really want to quit (y/n)", default="n", valid="yn") == "y":
                        loop = False
                else:
                    logger.info(wv_master)
                    expected_value = poly_refined(fxpeaks[ioption - 1] + 1.0)
                    logger.info(f"Current expected wavelength for line #{ioption}: {expected_value}")
                    delta_wv_max = ntimes_match_wv * cdelt1_linear
                    close_value = match_wv_arrays(wv_master, np.array([expected_value]), delta_wv_max=delta_wv_max)
                    newvalue = readf(f"New value for line #{ioption} (0 to delete line)", default=close_value[0])
                    wv_verified_all_peaks[ioption - 1] = newvalue

            else:
                loop = False

        else:
            loop = False

    # close the figure reused in the interactive session
    if fig_interactive:
        from numina.array.display.matplotlib_utils import plt

        plt.close(fig)

    # if effective degree of poly_refined < poldeg, add zeros
    if poldeg_effective < poldeg:
        numzeros = poldeg - poldeg_effective
        final_coefficients = np.concatenate((poly_refined.coef, np.zeros(numzeros)))
        poly_refined = np.polynomial.Polynomial(final_coefficients)

    if abs(local_debugplot) >= 10:
        logger.info(f">>> Initial coefficients:\n{poly_initial.coef}")
        logger.info(">>> Refined coefficients:")
        for cdum in poly_refined.coef:
            logger.info(cdum)
        logger.info(f">>> Final CRVAL1 linear scale............: {crval1_linear}")
        logger.info(f">>> Final CDELT1 linear scale............: {cdelt1_linear}")

    return poly_refined, yres_summary
