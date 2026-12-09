#
# Copyright 2015-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

import argparse
from astropy.table import Table
import logging
import numbers

import numpy as np
from numpy.polynomial import Polynomial

from .matplotlib_utils import parse_geometry, set_window_geometry
from ..display.pause_debugplot import pause_debugplot


def polfit_residuals(
    x,
    y,
    deg,
    reject=None,
    color="b",
    size=75,
    xlim=None,
    ylim=None,
    ylimres_with_rejected=False,
    xlabel=None,
    ylabel=None,
    title=None,
    use_r=False,
    show=True,
    geometry=(0, 0, 640, 480),
    debugplot=0,
    pdffile=None,
    fig=None,
):
    """Polynomial fit with display of residuals and additional work with R.

    Parameters
    ----------
    x : 1d numpy array, float
        X coordinates of the data being fitted.
    y : 1d numpy array, float
        Y coordinates of the data being fitted.
    deg : int
        Degree of the fitting polynomial.
    reject : None or 1d numpy array (bool)
        If not None, it must be a boolean array indicating whether a
        particular point is rejected or not (i.e., the rejected points
        are flagged as True in this array). Rejected points are
        displayed but not used in the fit.
    color : single character or 1d numpy array of characters
        Color for all the symbols (single character) or for each
        individual symbol (array of color names with the same length as
        'x' or 'y'). If 'color' is a single character, the rejected
        points are displayed in red color, whereas when 'color' is an
        array of color names, rejected points are displayed with the
        color provided in this array.
    size : int
        Marker size for all the symbols (single character) or for each
        individual symbol (array of integers with the same length as
        'x' or 'y').
    xlim : tuple (floats)
        Plot limits in the X axis.
    ylim : tuple (floats)
        Plot limits in the Y axis.
    ylimres_with_rejected : bool
        If True, the limits in the Y axis of the residuals plot are
        computed with all the points. If False, the limits are computed
        without taking into account the rejected points.
    xlabel : string
        Character string for label in X axis.
    ylabel : string
        Character string for label in y axis.
    title : string
        Character string for graph title.
    use_r : bool
        If True, the function computes several fits, using R, to
        polynomials of degree deg, deg+1 and deg+2 (when possible).
    show : bool
        If True, the function shows the displayed image. Otherwise
        plt.show() is expected to be executed outside.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.
    pdffile : str or None
        Output PDF file name to save plot. This option is only
        employed when a plot has been generated.
    fig : `~matplotlib.figure.Figure`
        If not None, use this object to generate plot. A figure
        created without pyplot (for example, to be saved in a file)
        is never shown and its window geometry is not set.

    Return
    ------
    poly : instance of Polynomial (numpy)
        Result from the polynomial fit using numpy Polynomial. Only
        points not flagged as rejected are employed in the fit.
    yres : 1d numpy array, float
        Residuals from polynomial fit. Note that the residuals are
        computed for all the points, including the rejected ones. In
        this way the dimension of this array is the same as the
        dimensions of the input 'x' and 'y' arrays.

    """
    logger = logging.getLogger(__name__)

    # protections
    if type(x) is not np.ndarray:
        raise ValueError("x=" + str(x) + " must be a numpy.ndarray")
    elif x.ndim != 1:
        raise ValueError("x.ndim=" + str(x.ndim) + " must be 1")
    if type(y) is not np.ndarray:
        raise ValueError("y=" + str(y) + " must be a numpy.ndarray")
    elif y.ndim != 1:
        raise ValueError("y.ndim=" + str(y.ndim) + " must be 1")
    npoints = x.size
    if npoints != y.size:
        raise ValueError("x.size != y.size")
    if reject is not None:
        if npoints != reject.size:
            raise ValueError("x.size != reject.size")
    if not isinstance(deg, numbers.Integral):
        raise ValueError("deg=" + str(deg) + " is not a valid integer")

    # select points for fit
    if reject is None:
        xfitted = np.copy(x)
        yfitted = np.copy(y)
        xrejected = None
        yrejected = None
        nfitted = npoints
        nrejected = 0
    else:
        xfitted = x[np.logical_not(reject)]
        yfitted = y[np.logical_not(reject)]
        xrejected = x[reject]
        yrejected = y[reject]
        # update number of points for fit
        nfitted = xfitted.size
        nrejected = sum(reject)

    if deg > nfitted - 1:
        raise ValueError("Insufficient nfitted=" + str(nfitted) + " for deg=" + str(deg))

    # polynomial fits using R
    if use_r:
        from ..rutilities import LinearModelYvsX

        print("\nTotal number of points:", nfitted)
        # using orthogonal polynomials
        myfit = LinearModelYvsX(x=xfitted, y=yfitted, degree=deg, raw=False)
        print("Fit with R, using orthogonal polynomials:")
        print(myfit.summary)
        pause_debugplot(debugplot)
        # fit using raw polynomials
        myfit = LinearModelYvsX(x=xfitted, y=yfitted, degree=deg, raw=True)
        print("Fit with R, using raw polynomials:")
        print(myfit.summary)
        pause_debugplot(debugplot)

    # fit with requested degree (and raw polynomials)
    if deg == 0 and len(xfitted) == 1:  # constant (avoid fitting error)
        poly = Polynomial(yfitted[0])
    else:
        poly = Polynomial.fit(x=xfitted, y=yfitted, deg=deg)
    poly = Polynomial.cast(poly)

    # compute residuals
    yres = y - poly(x)  # of all the points
    yres_fitted = yfitted - poly(xfitted)  # points employed in the fit
    yres_rejected = None
    if nrejected > 0:
        yres_rejected = yrejected - poly(xrejected)  # points rejected

    logger.debug(f"Polynomial fit:\n{poly}")

    if abs(debugplot) % 10 != 0:
        # define colors, markers and sizes for symbols
        if np.array(color).size == 1:
            mycolor = np.array([color] * npoints)
            if reject is not None:
                mycolor[reject] = "r"
        elif np.array(color).size == npoints:
            mycolor = np.copy(np.array(color))
        elif np.array(color).shape[0] == npoints:  # assume rgb color
            mycolor = np.copy(np.array(color))
        else:
            raise ValueError("color=" + str(color) + " doesn't have the expected dimension")
        if np.array(size).size == 1:
            mysize = np.repeat([size], npoints)
        elif np.array(size).size == npoints:
            mysize = np.copy(np.array(size))
        else:
            raise ValueError("size=" + str(size) + " doesn't have the expected dimension")

        if reject is None:
            cfitted = np.copy(mycolor)
            crejected = None
            sfitted = np.copy(mysize)
            srejected = None
        else:
            cfitted = mycolor[np.logical_not(reject)]
            crejected = mycolor[reject]
            sfitted = mysize[np.logical_not(reject)]
            srejected = mysize[reject]

        if fig is None:
            from numina.array.display.matplotlib_utils import plt

            fig = plt.figure()

        # a figure created without pyplot has no window
        if fig.canvas.manager is not None:
            set_window_geometry(geometry)

        # residuals
        ax2 = fig.add_subplot(2, 1, 2)
        if xlabel is None:
            ax2.set_xlabel("x")
        else:
            ax2.set_xlabel(xlabel)
        ax2.set_ylabel("residuals")
        if xlim is None:
            xmin = min(x)
            xmax = max(x)
            dx = xmax - xmin
            if dx > 0:
                xmin -= dx / 20
                xmax += dx / 20
            else:
                xmin -= 0.5
                xmax += 0.5
        else:
            xmin, xmax = xlim
        ax2.set_xlim(xmin, xmax)
        if ylimres_with_rejected:
            if nrejected > 0:
                ymin = min(np.concatenate([yres_fitted, yres_rejected]))
                ymax = max(np.concatenate([yres_fitted, yres_rejected]))
            else:
                ymin = min(yres_fitted)
                ymax = max(yres_fitted)
        else:
            ymin = min(yres_fitted)
            ymax = max(yres_fitted)
        dy = ymax - ymin
        if dy > 0:
            ymin -= dy / 20
            ymax += dy / 20
        else:
            ymin -= 0.5
            ymax += 0.5
        ax2.set_ylim(ymin, ymax)
        ax2.axhline(y=0.0, color="black", linestyle="dashed")
        ax2.scatter(xfitted, yres_fitted, color=cfitted, marker="o", edgecolor="k", s=sfitted)
        if nrejected > 0:
            ax2.scatter(xrejected, yres_rejected, marker="x", s=srejected, color=crejected)

        # original data and polynomial fit
        ax = fig.add_subplot(2, 1, 1, sharex=ax2)
        if ylabel is None:
            ax.set_ylabel("y")
        else:
            ax.set_ylabel(ylabel)
        ax.set_xlim(xmin, xmax)
        if ylim is None:
            ymin = min(y)
            ymax = max(y)
            dy = ymax - ymin
            if dy > 0:
                ymin -= dy / 20
                ymax += dy / 20
            else:
                ymin -= 0.5
                ymax += 0.5
        else:
            ymin, ymax = ylim
        ax.set_ylim(ymin, ymax)
        ax.scatter(
            xfitted, yfitted, color=cfitted, marker="o", edgecolor="k", s=sfitted, label=f"fitted data ({len(xfitted)})"
        )
        xpol = np.linspace(start=xmin, stop=xmax, num=1000)
        ypol = poly(xpol)
        ax.plot(xpol, ypol, "c-", label=f"fit (deg={deg})")
        if nrejected > 0:
            ax.scatter(
                xrejected, yrejected, marker="x", s=srejected, color=crejected, label=f"rejected ({len(xrejected)})"
            )

        # put a legend
        ax.legend(numpoints=1)

        # graph title
        if title is not None:
            ax.set_title(title)

        # save PDF file
        if pdffile is not None:
            fig.savefig(pdffile, pad_inches=0.02, bbox_inches="tight")

        if show and fig.canvas.manager is not None:
            pause_debugplot(debugplot, pltshow=show, tight_layout=True, fig=fig)

    # return result
    return poly, yres


def polfit_residuals_with_sigma_rejection(
    x,
    y,
    deg,
    times_sigma_reject,
    color="b",
    size=75,
    xlim=None,
    ylim=None,
    ylimres_with_rejected=False,
    xlabel=None,
    ylabel=None,
    title=None,
    use_r=None,
    show=True,
    geometry=(0, 0, 640, 480),
    debugplot=0,
    pdffile=None,
    fig=None,
):
    """Polynomial fit with iterative rejection of points.

    This function makes use of function polfit_residuals for display
    purposes.

    Parameters
    ----------
    x : 1d numpy array, float
        X coordinates of the data being fitted.
    y : 1d numpy array, float
        Y coordinates of the data being fitted.
    deg : int
        Degree of the fitting polynomial.
    times_sigma_reject : float or None
        Number of times the standard deviation to reject points
        iteratively. If None, the fit does not reject any point.
    color : single character or 1d numpy array of characters
        Color for all the symbols (single character) or for each
        individual symbol (array of color names with the same length as
        'x' or 'y'). If 'color' is a single character, the rejected
        points are displayed in red color, whereas when 'color' is an
        array of color names, rejected points are displayed with the
        color provided in this array.
    size : int
        Marker size for all the symbols (single character) or for each
        individual symbol (array of integers with the same length as
        'x' or 'y').
    xlim : tuple (floats)
        Plot limits in the X axis.
    ylim : tuple (floats)
        Plot limits in the Y axis.
    ylimres_with_rejected : bool
        If True, the limits in the Y axis of the residuals plot are
        computed with all the points. If False, the limits are computed
        without taking into account the rejected points.
    xlabel : string
        Character string for label in X axis.
    ylabel : string
        Character string for label in y axis.
    title : string
        Character string for graph title.
    use_r : bool
        If True, the function computes several fits, using R, to
        polynomials of degree deg, deg+1 and deg+2 (when possible).
    show : bool
        If True, the function shows the displayed image. Otherwise
        plt.show() is expected to be executed outside.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.
    pdffile : str or None
        Output PDF file name to save plot. This option is only
        employed when a plot has been generated.
    fig : `~matplotlib.figure.Figure`
        If not None, use this object to generate plot. A figure
        created without pyplot (for example, to be saved in a file)
        is never shown and its window geometry is not set.

    Return
    ------
    poly : instance of Polynomial (numpy)
        Result from the polynomial fit using numpy Polynomial. Only
        points not flagged as rejected are employed in the fit.
    yres : 1d numpy array, float
        Residuals from polynomial fit. Note that the residuals are
        computed for all the points, including the rejected ones. In
        this way the dimension of this array is the same as the
        dimensions of the input 'x' and 'y' arrays.
    reject : 1d numpy array, bool
        Boolean array indicating rejected points.

    """

    # protections
    if type(x) is not np.ndarray:
        raise ValueError("x=" + str(x) + " must be a numpy.ndarray")
    elif x.ndim != 1:
        raise ValueError("x.ndim=" + str(x.ndim) + " must be 1")
    if type(y) is not np.ndarray:
        raise ValueError("y=" + str(y) + " must be a numpy.ndarray")
    elif y.ndim != 1:
        raise ValueError("y.ndim=" + str(y.ndim) + " must be 1")
    npoints = x.size
    if npoints != y.size:
        raise ValueError("x.size != y.size")
    if not isinstance(deg, numbers.Integral):
        raise ValueError("deg=" + str(deg) + " is not a valid integer")
    if deg >= npoints:
        raise ValueError("Polynomial degree=" + str(deg) + " can't be fitted with npoints=" + str(npoints))

    # initialize boolean rejection array
    reject = np.zeros(npoints, dtype=bool)

    # if there is no room to remove any point, compute a fit without
    # rejection
    if deg == npoints - 1:
        poly, yres = polfit_residuals(
            x=x,
            y=y,
            deg=deg,
            reject=None,
            color=color,
            size=size,
            xlim=xlim,
            ylim=ylim,
            ylimres_with_rejected=ylimres_with_rejected,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            use_r=use_r,
            show=show,
            geometry=geometry,
            debugplot=debugplot,
            pdffile=pdffile,
            fig=fig,
        )
        return poly, yres, reject

    # main loop to reject points iteratively
    loop_to_reject_points = True
    poly = None
    yres = None
    while loop_to_reject_points:
        if abs(debugplot) in [21, 22]:
            poly, yres = polfit_residuals(
                x=x,
                y=y,
                deg=deg,
                reject=reject,
                color=color,
                size=size,
                xlim=xlim,
                ylim=ylim,
                ylimres_with_rejected=ylimres_with_rejected,
                xlabel=xlabel,
                ylabel=ylabel,
                title=title,
                use_r=use_r,
                show=show,
                geometry=geometry,
                debugplot=debugplot,
                fig=fig,
            )
        else:
            poly, yres = polfit_residuals(x=x, y=y, deg=deg, reject=reject)
        # check that there is room to remove a point with the current
        # polynomial degree
        npoints_effective = npoints - np.sum(reject)
        if deg < npoints_effective - 1:
            # determine robust standard deviation, excluding points
            # already rejected
            # --- method 1 ---
            # yres_fitted = yres[np.logical_not(reject)]
            # q25, q75 = np.percentile(yres_fitted, q=[25.0, 75.0])
            # rms = 0.7413 * (q75 - q25)
            # --- method 2 ---
            yres_fitted = np.abs(yres[np.logical_not(reject)])
            rms = np.median(yres_fitted)
            if abs(debugplot) >= 10:
                print("--> robust rms:", rms)
            # reject fitted point exceeding the threshold with the
            # largest deviation (note: with this method only one point
            # is removed in each iteration of the loop; this allows the
            # recomputation of the polynomial fit which, sometimes,
            # transforms deviant points into good ones)
            index_to_remove = []
            for i in range(npoints):
                if not reject[i]:
                    if np.abs(yres[i]) > times_sigma_reject * rms:
                        index_to_remove.append(i)
                        if abs(debugplot) >= 10:
                            print("--> suspicious point #", i + 1)
            if len(index_to_remove) == 0:
                if abs(debugplot) >= 10:
                    print("==> no need to remove any point")
                loop_to_reject_points = False
            else:
                imax = np.argmax(np.abs(yres[index_to_remove]))
                reject[index_to_remove[imax]] = True
                if abs(debugplot) >= 10:
                    print("==> removing point #", index_to_remove[imax] + 1)
        else:
            loop_to_reject_points = False

    # plot final fit in case it has not been already shown
    if abs(debugplot) % 10 != 0:
        if abs(debugplot) not in [21, 22]:
            poly, yres = polfit_residuals(
                x=x,
                y=y,
                deg=deg,
                reject=reject,
                color=color,
                size=size,
                xlim=xlim,
                ylim=ylim,
                ylimres_with_rejected=ylimres_with_rejected,
                xlabel=xlabel,
                ylabel=ylabel,
                title=title,
                use_r=use_r,
                show=show,
                geometry=geometry,
                debugplot=debugplot,
                pdffile=pdffile,
                fig=fig,
            )
        else:
            if abs(debugplot) >= 10:
                print(" ")

    # return result
    return poly, yres, reject


def _cook_distance_closed_form(x, yres, deg, reject, residual_variance):
    """Cook's distances of polfit_residuals_with_cook_rejection from a single fit

    The distance of each fitted point i is the sum of the squared
    residuals, over all the fitted points, of the fit without point i,
    divided by 2 * residual_variance. With e the residuals of the fit with
    all the fitted points and h the diagonal of its hat matrix, the
    residual of point i in the fit without it is e_i / (1 - h_ii), and the
    sum of the squared residuals of the other points is
    sum(e**2) - e_i**2 / (1 - h_ii), so no new fit is needed.

    Parameters
    ----------
    x : numpy.ndarray
        Abscissae of all the points.
    yres : numpy.ndarray
        Residuals of all the points with respect to the fit to the points
        not rejected.
    deg : int
        Degree of the polynomial.
    reject : numpy.ndarray
        Boolean array, True for the rejected points.
    residual_variance : float
        Residual variance of the fit.

    Returns
    -------
    numpy.ndarray or None
        The distances (infinite for the rejected points), or None when a
        point has a leverage close to 1 (repeated abscissae, for example)
        and the fits without each point are needed.
    """
    fitted = np.logical_not(reject)
    xfitted = x[fitted]
    xmin, xmax = xfitted.min(), xfitted.max()
    if not xmax > xmin:
        return None
    # the same scaling of the abscissae as Polynomial.fit, for a well
    # conditioned Vandermonde matrix
    t = (2 * xfitted - (xmin + xmax)) / (xmax - xmin)
    q, _ = np.linalg.qr(np.polynomial.polynomial.polyvander(t, deg))
    leverage = np.sum(q * q, axis=1)
    if not np.all(leverage < 1 - 1e-8):
        return None
    e = yres[fitted]
    one_minus_h = 1 - leverage
    sum_loo = np.sum(e * e) - e * e / one_minus_h + (e / one_minus_h) ** 2
    cook_distance = np.full(x.size, np.inf)
    cook_distance[fitted] = sum_loo / (2 * residual_variance)
    return cook_distance


def polfit_residuals_with_cook_rejection(
    x,
    y,
    deg,
    times_sigma_cook,
    color="b",
    size=75,
    xlim=None,
    ylim=None,
    ylimres_with_rejected=False,
    xlabel=None,
    ylabel=None,
    title=None,
    use_r=None,
    show=True,
    geometry=(0, 0, 640, 480),
    debugplot=0,
    pdffile=None,
    fig=None,
):
    """Polynomial fit with iterative rejection of points.

    This function makes use of function polfit_residuals for display
    purposes.

    Parameters
    ----------
    x : 1d numpy array, float
        X coordinates of the data being fitted.
    y : 1d numpy array, float
        Y coordinates of the data being fitted.
    deg : int
        Degree of the fitting polynomial.
    times_sigma_cook : float or None
        Number of times the standard deviation of Cook's distances
        above the median value to reject points iteratively.
    color : single character or 1d numpy array of characters
        Color for all the symbols (single character) or for each
        individual symbol (array of color names with the same length as
        'x' or 'y'). If 'color' is a single character, the rejected
        points are displayed in red color, whereas when 'color' is an
        array of color names, rejected points are displayed with the
        color provided in this array.
    size : int
        Marker size for all the symbols (single character) or for each
        individual symbol (array of integers with the same length as
        'x' or 'y').
    xlim : tuple (floats)
        Plot limits in the X axis.
    ylim : tuple (floats)
        Plot limits in the Y axis.
    ylimres_with_rejected : bool
        If True, the limits in the Y axis of the residuals plot are
        computed with all the points. If False, the limits are computed
        without taking into account the rejected points.
    xlabel : string
        Character string for label in X axis.
    ylabel : string
        Character string for label in y axis.
    title : string
        Character string for graph title.
    use_r : bool
        If True, the function computes several fits, using R, to
        polynomials of degree deg, deg+1 and deg+2 (when possible).
    show : bool
        If True, the function shows the displayed image. Otherwise
        plt.show() is expected to be executed outside.
    geometry : tuple (4 integers) or None
        x, y, dx, dy values employed to set the window geometry.
    debugplot : int
        Determines whether intermediate computations and/or plots
        are displayed. The valid codes are defined in
        numina.array.display.pause_debugplot.
    pdffile : str or None
        Output PDF file name to save plot. This option is only
        employed when a plot has been generated.
    fig : `~matplotlib.figure.Figure`
        If not None, use this object to generate plot. A figure
        created without pyplot (for example, to be saved in a file)
        is never shown and its window geometry is not set.

    Return
    ------
    poly : instance of Polynomial (numpy)
        Result from the polynomial fit using numpy Polynomial. Only
        points not flagged as rejected are employed in the fit.
    yres : 1d numpy array, float
        Residuals from polynomial fit. Note that the residuals are
        computed for all the points, including the rejected ones. In
        this way the dimension of this array is the same as the
        dimensions of the input 'x' and 'y' arrays.
    reject : 1d numpy array, bool
        Boolean array indicating rejected points.

    """
    logger = logging.getLogger(__name__)

    # protections
    if type(x) is not np.ndarray:
        raise ValueError("x=" + str(x) + " must be a numpy.ndarray")
    elif x.ndim != 1:
        raise ValueError("x.ndim=" + str(x.ndim) + " must be 1")
    if type(y) is not np.ndarray:
        raise ValueError("y=" + str(y) + " must be a numpy.ndarray")
    elif y.ndim != 1:
        raise ValueError("y.ndim=" + str(y.ndim) + " must be 1")
    npoints = x.size
    if npoints != y.size:
        raise ValueError("x.size != y.size")
    if not isinstance(deg, numbers.Integral):
        raise ValueError("deg=" + str(deg) + " is not a valid integer")
    if deg >= npoints:
        raise ValueError("Polynomial degree=" + str(deg) + " can't be fitted with npoints=" + str(npoints))

    # initialize boolean rejection array
    reject = np.zeros(npoints, dtype=bool)

    # if there is no room to remove two points, compute a fit without
    # rejection
    if deg == npoints - 1 or deg == npoints - 2:
        poly, yres = polfit_residuals(
            x=x,
            y=y,
            deg=deg,
            reject=None,
            color=color,
            size=size,
            xlim=xlim,
            ylim=ylim,
            ylimres_with_rejected=ylimres_with_rejected,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            use_r=use_r,
            show=show,
            geometry=geometry,
            debugplot=debugplot,
            pdffile=pdffile,
            fig=fig,
        )
        return poly, yres, reject

    # main loop to reject points iteratively
    loop_to_reject_points = True
    poly = None
    yres = None
    any_point_removed = False
    while loop_to_reject_points:
        # fit to compute residual variance (neglecting already
        # rejected points)
        poly, yres = polfit_residuals(
            x=x,
            y=y,
            deg=deg,
            reject=reject,
            color=color,
            size=size,
            xlim=xlim,
            ylim=ylim,
            ylimres_with_rejected=ylimres_with_rejected,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            use_r=use_r,
            show=show,
            geometry=geometry,
            debugplot=debugplot,
            pdffile=pdffile,
            fig=fig,
        )
        npoints_effective = npoints - np.sum(reject)
        residual_variance = np.sum(yres * yres) / float(npoints_effective - deg - 1)
        # check that there is room to remove two points with the
        # current polynomial degree
        if deg <= npoints_effective - 2:
            cook_distance = _cook_distance_closed_form(x, yres, deg, reject, residual_variance)
            if cook_distance is None:
                # repeat the fit without each point
                cook_distance = np.zeros(npoints)
                for i in range(npoints):
                    if not reject[i]:
                        reject_cook = np.copy(reject)
                        reject_cook[i] = True
                        poly_cook, yres_cook = polfit_residuals(
                            x=x,
                            y=y,
                            deg=deg,
                            reject=reject_cook,
                            color=color,
                            size=size,
                            xlim=xlim,
                            ylim=ylim,
                            ylimres_with_rejected=ylimres_with_rejected,
                            xlabel=xlabel,
                            ylabel=ylabel,
                            title="Computing Cook's distance for point " + str(i + 1),
                            use_r=False,
                            debugplot=0,
                        )
                        yres_cook_fitted = yres_cook[np.logical_not(reject)]
                        cook_distance[i] = np.sum(yres_cook_fitted * yres_cook_fitted) / (2 * residual_variance)
                    else:
                        cook_distance[i] = np.inf
            if abs(debugplot) >= 10:
                table_cook_distance = Table(
                    [np.arange(npoints), cook_distance], names=["index", "cook_distance"], dtype=[int, float]
                )
                table_cook_distance["cook_distance"].info.format = ".3f"
                logger.info(table_cook_distance)
            # determine median absolute cook distance, excluding points
            # already rejected
            dist_cook_fitted = np.abs(cook_distance[np.logical_not(reject)])
            q50 = np.median(dist_cook_fitted)
            # rms computed from the previous data after removing the
            # point with the largest deviation
            rms = np.std(np.sort(dist_cook_fitted)[:-2])
            if abs(debugplot) >= 10:
                print("--> median.......:", q50)
                print("--> rms -2 points:", rms)
            # reject fitted point exceeding the threshold with the
            # largest Cook distance (note: with this method only one
            # point is removed in each iteration of the loop). If the
            # polynomial degree is larger than 1, only intermediate
            # points can be discarded (i.e., the first and last point
            # are never rejected because the curvature of the
            # extrapolated polynomials leads to false outliers)
            index_to_remove = []
            if deg > 1:
                n1 = 1
                n2 = npoints - 1
            else:
                n1 = 0
                n2 = npoints
            for i in range(n1, n2):
                if not reject[i]:
                    if np.abs(cook_distance[i] - q50) > times_sigma_cook * rms:
                        index_to_remove.append(i)
                        if abs(debugplot) >= 10:
                            print("--> suspicious point #", i + 1)
            if len(index_to_remove) == 0:
                if abs(debugplot) >= 10:
                    if any_point_removed:
                        print("==> no need to remove any additional point")
                    else:
                        print("==> no need to remove any point")
                loop_to_reject_points = False
            else:
                imax = np.argmax(np.abs(cook_distance[index_to_remove]))
                reject[index_to_remove[imax]] = True
                any_point_removed = True
                if abs(debugplot) >= 10:
                    print("==> removing point #", index_to_remove[imax] + 1)
        else:
            loop_to_reject_points = False

    # return result
    return poly, yres, reject


def main(args=None):

    # parse command-line options
    parser = argparse.ArgumentParser(prog="polfit_residuals")
    parser.add_argument("filename", help="ASCII file with data in columns")
    parser.add_argument("col1", help="Column number for X data", type=int)
    parser.add_argument("col2", help="Column number for Y data", type=int)
    parser.add_argument("polydeg", help="Polynomial degree", type=int)
    parser.add_argument(
        "--times_sigma_reject", help="Times sigma to reject points" + " (default=None)", default=None, type=float
    )
    parser.add_argument(
        "--times_sigma_cook", help="Times sigma to reject points" + " (default=None)", default=None, type=float
    )
    parser.add_argument("--geometry", help="tuple x,y,dx,dy", default="0,0,640,480", type=parse_geometry)
    parser.add_argument("--pdffile", help="Output PDF file name (default=None)", default=None, type=str)
    args = parser.parse_args(args)

    # ASCII file
    filename = args.filename

    # columns to be plotted (first column will be number 1 and not 0)
    col1 = args.col1 - 1
    col2 = args.col2 - 1

    # polynomial degree
    polydeg = args.polydeg

    # times_sigma_reject
    times_sigma_reject = args.times_sigma_reject

    # times_sigma_cook
    times_sigma_cook = args.times_sigma_cook

    # output PDF file name
    pdffile = args.pdffile

    # geometry
    geometry = args.geometry

    # check
    if times_sigma_reject is not None and times_sigma_cook is not None:
        raise ValueError("ERROR: times_sigma_reject and times_sigma_cook" + " cannot be employed simultaneously")

    # read ASCII file
    bigtable = np.genfromtxt(filename)
    x = bigtable[:, col1]
    y = bigtable[:, col2]

    # plot fit and residuals
    if times_sigma_reject is None and times_sigma_cook is None:
        polfit_residuals(x, y, polydeg, geometry=geometry, debugplot=12, pdffile=pdffile)
    elif times_sigma_reject is not None:
        polfit_residuals_with_sigma_rejection(
            x, y, polydeg, times_sigma_reject, geometry=geometry, debugplot=12, pdffile=pdffile
        )
    elif times_sigma_cook is not None:
        polfit_residuals_with_cook_rejection(
            x, y, polydeg, times_sigma_cook, geometry=geometry, debugplot=12, pdffile=pdffile
        )


if __name__ == "__main__":
    main()
