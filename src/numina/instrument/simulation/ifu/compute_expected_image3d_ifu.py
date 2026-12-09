#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#
"""Expected (noise-free) 3D data cube of the IFU simulator"""

import logging

import astropy.constants as constants
import astropy.units as u
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
import yaml

from .check_scene_block import check_scene_block
from .define_3d_wcs import get_wvparam_from_wcs3d
from .generate_geometry_for_scene_block import apply_differential_refraction
from .generate_geometry_for_scene_block import compute_gaussian_covariance
from .generate_geometry_for_scene_block import compute_source_center
from .generate_geometry_for_scene_block import parse_slice_numbers
from .load_atmosphere_transmission_curve import load_atmosphere_transmission_curve
from .raise_valueerror import raise_ValueError
from .read_spectrum_for_scene_block import read_spectrum_for_scene_block
from .set_wavelength_unit_and_range import set_wavelength_unit_and_range
from .simulate_delta_lines import compute_delta_lines_cdf
from .simulate_image2d_from_fitsfile import compute_image2d_probability_from_fitsfile
from .simulate_spectrum import compute_spectrum_cdf

# Shifts due to the differential atmospheric refraction are rounded to this
# value (in IFU pixels) to group the wavelength bins sharing the same spatial map
ADR_SHIFT_ROUNDING_PIXEL = 1.0e-3

# Number of standard deviations beyond which a Gaussian is truncated
NSIGMA_TRUNCATION = 8.0

# Number of subdivisions (per grid cell of 1/noversampling IFU pixels) of the
# pixels of the images employed by the 'from-FITS-image' geometry
NSUBSAMPLING_PER_CELL = 8


def compute_expected_image3d_ifu(
    wcs3d,
    nslices,
    scene_fname,
    flux_factor,
    seeing_fwhm_arcsec,
    seeing_psf,
    instrument_pa,
    airmass,
    parallactic_angle,
    atmosphere_transmission,
    faux_dict,
    noversampling=10,
    logger=None,
):
    """Compute the expected number of photons in each voxel of the IFU data cube.

    The result is the expected value of the 3D data cube computed with
    method 0 by `ifu_simulator` (file '*_ifu_3D_method0.fits'), i.e.,
    the data cube that would be obtained by averaging an infinite number
    of simulations with different random seeds. It is computed directly
    from the probability distributions defined in the scene file,
    without simulating photons.

    Parameters
    ----------
    wcs3d : `~astropy.wcs.wcs.WCS`
        WCS of the data cube. Its shape defines the shape of the
        result: (NAXIS3, NAXIS2, NAXIS1), with NAXIS3 the spectral axis.
    nslices : int
        Number of IFU slices (employed by the 'slices' geometry).
    scene_fname : str
        YAML scene file name.
    flux_factor : float
        Flux factor to be applied to the number of photons defined
        in the scene file.
    seeing_fwhm_arcsec : `~astropy.units.Quantity`
        Seeing FWHM.
    seeing_psf : str
        Seeing PSF. Only 'gaussian' is supported.
    instrument_pa : `~astropy.units.Quantity`
        Instrument position angle.
    airmass : float
        Airmass.
    parallactic_angle : `~astropy.units.Quantity`
        Parallactic angle. This number must be within the range
        [-90,+90] deg.
    atmosphere_transmission : str
        String indicating whether the atmosphere transmission of
        the atmosphere is applied or not. Two possible values are:
        - 'default': use default curve defined in 'faux_dict'
        - 'none': do not apply atmosphere transmission
    faux_dict : Python dictionary
        File names of auxiliary files:
        - skycalc: table with SKYCALC Sky Model Calculator predictions
        - flatpix2pix: pixel-to-pixel flat field
        - model_ifu2detector: 2D polynomial transformation
          x_ifu, y_ify, wavelength -> x_detector, y_detector
    noversampling : int, optional
        Oversampling factor (number of subdivisions of each IFU pixel)
        employed in the numerical integrations of the spatial
        distributions (see Notes). Default is 10.
    logger : logging.Logger or None, optional
        Logger for logging messages. If None, a default logger is used.

    Returns
    -------
    image3d_expected : `~numpy.ndarray`
        Expected number of photons in each voxel of the data cube,
        with shape (NAXIS3, NAXIS2, NAXIS1).

    Raises
    ------
    ValueError
        If the input parameters or the scene file are not valid.

    Notes
    -----
    The same scene blocks, spectra, atmosphere transmission, spatial
    distributions, seeing and differential atmospheric refraction (ADR)
    as in `ifu_simulator` are employed, and the photons outside the IFU
    field of view or outside the wavelength range of the data cube are
    discarded in the same way.

    Spectral direction:

    - Without Gaussian broadening ('convolve_sigma_km_s'), the
      fraction of photons in each wavelength bin is computed exactly:
      the wavelength distribution sampled by the simulator is uniform
      between consecutive tabulated wavelengths, and the transmission
      curve is interpolated linearly.
    - With Gaussian broadening, the spectrum is divided in intervals
      narrower than sigma/10, each one broadened with a Gaussian, and
      the result is integrated in wavelength intervals narrower than
      sigma/5 before applying the atmosphere transmission.
    - With wavelength_sampling='fixed', the simulator assigns the
      wavelengths deterministically (quantiles of the distribution);
      the expected cube corresponds to the underlying distribution,
      so that the photons in each wavelength bin can differ from
      those of the simulation by about one photon.

    Spatial directions:

    - 'flatfield' and 'slices': exact (uniform distributions
      convolved with the seeing).
    - 'point-like' and 'gaussian': the bivariate Gaussian (source
      convolved with the seeing) is integrated exactly along Y in
      'noversampling' subdivisions of each IFU pixel, and along X with
      a normal distribution with the mean and variance of X within each
      subdivision (relative errors typically below 1e-4 for
      noversampling=10). Without seeing, a 'point-like' source is
      assigned to the pixel containing its position.
    - 'from-FITS-image': each pixel of the FITS image is subdivided so
      that the subdivisions are not larger than
      1/(NSUBSAMPLING_PER_CELL*noversampling) IFU pixels, and they are
      accumulated in a grid of 1/noversampling IFU pixels; the seeing
      is applied to this grid with `scipy.ndimage.gaussian_filter`, and
      shifts that are not an integer number of grid cells are computed
      by linear interpolation. This linear interpolation smooths the
      edges of the image pixels at the scale of a grid cell: without
      seeing and with airmass > 1, the result in the IFU pixels crossed
      by sharp edges of the image can differ by several percent from
      the exact value (increase 'noversampling' to reduce this error).

    The ADR shift is computed at the center of each wavelength bin and
    rounded to ADR_SHIFT_ROUNDING_PIXEL IFU pixels.

    """

    if logger is None:
        logger = logging.getLogger(__name__)

    if not isinstance(nslices, (int, np.integer)) or nslices < 1:
        raise_ValueError(f"Invalid {nslices=}")
    if not isinstance(noversampling, (int, np.integer)) or noversampling < 1:
        raise_ValueError(f"Invalid {noversampling=}")

    naxis3_ifu, naxis2_ifu, naxis1_ifu = wcs3d.array_shape

    # Wavelength limits and wavelength bins (as in ifu_simulator)
    wv_cunit1, wv_crpix1, wv_crval1, wv_cdelt1 = get_wvparam_from_wcs3d(wcs3d)
    wmin = wv_crval1 + (0.5 * u.pix - wv_crpix1) * wv_cdelt1
    wmax = wmin + naxis3_ifu * u.pix * wv_cdelt1
    reference_wave_vacuum_differential_refraction = (wmin + wmax) / 2
    bins_wave = wv_crval1 + ((np.arange(naxis3_ifu + 1) + 1) * u.pix - wv_crpix1) * wv_cdelt1 - 0.5 * u.pix * wv_cdelt1
    bins_wave_value = bins_wave.to_value(wv_cunit1)
    wave_center_bins = (bins_wave_value[:-1] + bins_wave_value[1:]) / 2 * wv_cunit1

    # Spatial bins: 1-based pixel k spans [k - 0.5, k + 0.5]
    edges_x = 0.5 + np.arange(naxis1_ifu + 1)
    edges_y = 0.5 + np.arange(naxis2_ifu + 1)

    # Atmosphere transmission curve
    wave_transmission, curve_transmission = load_atmosphere_transmission_curve(
        atmosphere_transmission=atmosphere_transmission,
        wmin=wmin,
        wmax=wmax,
        wv_cunit1=wv_cunit1,
        faux_dict=faux_dict,
        logger=logger,
    )

    # Plate scale and seeing standard deviation (IFU pixels)
    plate_scale_x, plate_scale_y, _ = proj_plane_pixel_scales(wcs3d)
    plate_scale_x *= u.deg / u.pix
    plate_scale_y *= u.deg / u.pix
    factor_fwhm_to_sigma = 1 / (2 * np.sqrt(2 * np.log(2)))
    seeing_std_x = abs((seeing_fwhm_arcsec * factor_fwhm_to_sigma / plate_scale_x.to(u.arcsec / u.pix)).value)
    seeing_std_y = abs((seeing_fwhm_arcsec * factor_fwhm_to_sigma / plate_scale_y.to(u.arcsec / u.pix)).value)

    image3d_expected = np.zeros((naxis3_ifu, naxis2_ifu, naxis1_ifu))

    with open(scene_fname, "rt") as fstream:
        scene_dict = yaml.safe_load_all(fstream)
        for scene_block in scene_dict:
            # check scene block, insert default values and derive the parameters to render it
            block_parameters = check_scene_block(
                scene_fname=scene_fname,
                scene_block=scene_block,
                flux_factor=flux_factor,
                atmosphere_transmission=atmosphere_transmission,
                seeing_fwhm_arcsec=seeing_fwhm_arcsec,
                logger=logger,
            )
            nphotons = block_parameters["nphotons"]
            if nphotons == 0 or not block_parameters["render"]:
                logger.warning(
                    f"[cyan]WARNING -> skipping block with {nphotons=}, render: {block_parameters['render']}[/cyan]"
                )
                continue
            apply_seeing = block_parameters["apply_seeing"]
            if apply_seeing and seeing_psf != "gaussian":
                raise_ValueError(f"Unexpected {seeing_psf=}")

            # fraction of the photons of the block in each wavelength bin
            wave_unit, wave_min, wave_max = set_wavelength_unit_and_range(
                scene_fname=scene_fname, scene_block=scene_block, wmin=wmin, wmax=wmax, logger=logger
            )
            spectrum = read_spectrum_for_scene_block(
                scene_fname=scene_fname,
                scene_block=scene_block,
                faux_dict=faux_dict,
                wave_unit=wave_unit,
                logger=logger,
            )
            if block_parameters["apply_atmosphere_transmission"]:
                wave_tr = wave_transmission.to_value(wv_cunit1)
                curve_tr = np.asarray(curve_transmission, dtype=float)
            else:
                wave_tr = None
                curve_tr = None
            spectral_fraction = _spectral_fraction(
                spectrum=spectrum,
                wave_min=wave_min,
                wave_max=wave_max,
                wv_cunit1=wv_cunit1,
                bins_wave=bins_wave_value,
                wmin=wmin.to_value(wv_cunit1),
                wmax=wmax.to_value(wv_cunit1),
                wave_tr=wave_tr,
                curve_tr=curve_tr,
                logger=logger,
            )

            # spatial distribution of the photons of the block in the IFU, and
            # spatial shift (IFU pixels) of each wavelength bin due to the
            # differential atmospheric refraction
            map_for_shift, shift_x, shift_y = _spatial_map_function(
                scene_fname=scene_fname,
                scene_block=scene_block,
                nphotons=nphotons,
                wcs3d=wcs3d,
                plate_scale_x=plate_scale_x,
                plate_scale_y=plate_scale_y,
                instrument_pa=instrument_pa,
                std_x=seeing_std_x if apply_seeing else 0.0,
                std_y=seeing_std_y if apply_seeing else 0.0,
                nslices=nslices,
                edges_x=edges_x,
                edges_y=edges_y,
                noversampling=noversampling,
                airmass=airmass,
                parallactic_angle=parallactic_angle,
                reference_wave_vacuum_differential_refraction=reference_wave_vacuum_differential_refraction,
                wave_center_bins=wave_center_bins,
                logger=logger,
            )

            # accumulate the expected number of photons, grouping the wavelength
            # bins with the same (rounded) shift
            iok = np.flatnonzero(spectral_fraction > 0)
            if len(iok) == 0:
                logger.warning("[cyan]WARNING -> no photons of this block within the wavelength range[/cyan]")
                continue
            keys = np.round(np.column_stack((shift_x[iok], shift_y[iok])) / ADR_SHIFT_ROUNDING_PIXEL).astype(np.int64)
            unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
            inverse = inverse.ravel()
            for igroup in range(len(unique_keys)):
                planes = iok[inverse == igroup]
                spatial_map = map_for_shift(np.mean(shift_x[planes]), np.mean(shift_y[planes]))
                image3d_expected[planes] += nphotons * spectral_fraction[planes, None, None] * spatial_map[None, :, :]
            logger.debug(f"[blue]--> {np.sum(spectral_fraction) * nphotons:.2f} photons within the wavelength range")

    return image3d_expected


def _spectral_fraction(spectrum, wave_min, wave_max, wv_cunit1, bins_wave, wmin, wmax, wave_tr, curve_tr, logger):
    """Fraction of the photons of a scene block in each wavelength bin.

    The atmosphere transmission is included (when wave_tr is not None).
    All the wavelengths (bins_wave, wmin, wmax, wave_tr) are floats in
    the unit wv_cunit1. The photons outside [wmin, wmax] are not
    counted.
    """
    spectrum_type = spectrum["type"]
    if spectrum_type == "delta-lines":
        line_wave, line_flux, cumsum = compute_delta_lines_cdf(
            line_wave=spectrum["wave"], line_flux=spectrum["flux"], wmin=wave_min, wmax=wave_max
        )
        # probability of each line, as sampled by simulate_delta_lines
        probability = np.diff(np.concatenate(([0.0], cumsum)))
        return _delta_lines_fraction(
            line_wave=line_wave.to_value(wv_cunit1),
            probability=probability,
            bins_wave=bins_wave,
            wmin=wmin,
            wmax=wmax,
            wave_tr=wave_tr,
            curve_tr=curve_tr,
        )
    elif spectrum_type in ["skycalc-radiance", "tabulated-spectrum"]:
        convolve_sigma_km_s = spectrum["convolve_sigma_km_s"]
        if convolve_sigma_km_s.value < 0:
            raise_ValueError(f"Unexpected negative value for {convolve_sigma_km_s}")
        wave, flux, normalized_cumulative_area = compute_spectrum_cdf(
            wave=spectrum["wave"],
            flux=spectrum["flux"],
            flux_type=spectrum["flux_type"],
            wmin=wave_min,
            wmax=wave_max,
            plot_title=spectrum["plot_title"],
            logger=logger,
        )
        wave_cdf = wave.to_value(wv_cunit1)
        cdf = np.asarray(normalized_cumulative_area, dtype=float)
        sigma_over_lambda = (convolve_sigma_km_s / constants.c).decompose().value
    else:  # constant-flux: uniform distribution in [wave_min, wave_max]
        wave_cdf = np.array([wave_min.to_value(wv_cunit1), wave_max.to_value(wv_cunit1)])
        cdf = np.array([0.0, 1.0])
        sigma_over_lambda = 0.0

    if sigma_over_lambda > 0:
        return _continuous_fraction_with_broadening(
            wave_cdf=wave_cdf,
            cdf=cdf,
            sigma_over_lambda=sigma_over_lambda,
            bins_wave=bins_wave,
            wmin=wmin,
            wmax=wmax,
            wave_tr=wave_tr,
            curve_tr=curve_tr,
        )
    return _continuous_fraction(
        wave_cdf=wave_cdf, cdf=cdf, bins_wave=bins_wave, wmin=wmin, wmax=wmax, wave_tr=wave_tr, curve_tr=curve_tr
    )


def _bin_index(edges, values, closed_last):
    """Bin index of each value, with bins [edges[i], edges[i+1]).

    If closed_last is True, the last bin also includes edges[-1] (as in
    `numpy.histogramdd`). Values outside the bins get the index -1.
    """
    values = np.asarray(values, dtype=float)
    nbins = len(edges) - 1
    index = np.searchsorted(edges, values, side="right") - 1
    if closed_last:
        index[values == edges[-1]] = nbins - 1
    index[(index < 0) | (index >= nbins)] = -1
    return index


def _accumulate_in_bins(bins_wave, left_edges, masses):
    """Add the masses of intervals starting at left_edges to the wavelength bins containing them"""
    nbins = len(bins_wave) - 1
    index = _bin_index(bins_wave, left_edges, closed_last=False)
    valid = index >= 0
    return np.bincount(index[valid], weights=masses[valid], minlength=nbins)


def _delta_lines_fraction(line_wave, probability, bins_wave, wmin, wmax, wave_tr, curve_tr):
    """Fraction of photons in each wavelength bin for isolated lines"""
    nbins = len(bins_wave) - 1
    weight = probability.copy()
    if wave_tr is not None:
        weight *= np.interp(line_wave, wave_tr, curve_tr)
    index = _bin_index(bins_wave, line_wave, closed_last=True)
    valid = (index >= 0) & (line_wave >= wmin) & (line_wave <= wmax)
    return np.bincount(index[valid], weights=weight[valid], minlength=nbins)


def _continuous_fraction(wave_cdf, cdf, bins_wave, wmin, wmax, wave_tr, curve_tr):
    """Fraction of photons in each wavelength bin for a piecewise linear CDF.

    The CDF is interpolated linearly in the tabulated values (wave_cdf,
    cdf), i.e., the probability density is constant between consecutive
    tabulated wavelengths. The transmission curve is also interpolated
    linearly, so that the integral is exact when computed with the
    trapezoidal rule in the union of all the tabulated wavelengths and
    bin edges.
    """
    nbins = len(bins_wave) - 1
    lower = max(wave_cdf[0], wmin)
    upper = min(wave_cdf[-1], wmax)
    if lower >= upper:
        return np.zeros(nbins)
    grid = [np.array([lower, upper]), wave_cdf, bins_wave]
    if wave_tr is not None:
        grid.append(wave_tr)
    grid = np.unique(np.concatenate(grid))
    grid = grid[(grid >= lower) & (grid <= upper)]
    masses = np.diff(np.interp(grid, wave_cdf, cdf))
    if wave_tr is not None:
        transmission = np.interp(grid, wave_tr, curve_tr)
        masses *= (transmission[:-1] + transmission[1:]) / 2
    return _accumulate_in_bins(bins_wave, grid[:-1], masses)


def _subdivide(edges, max_width):
    """Subdivide the intervals defined by edges so that their width is not larger than max_width.

    max_width can be a scalar or an array with one value per interval.
    """
    widths = np.diff(edges)
    nsub = np.maximum(1, np.ceil(widths / max_width).astype(int))
    interval = np.repeat(np.arange(len(widths)), nsub)
    position = np.arange(np.sum(nsub)) - np.repeat(np.cumsum(nsub) - nsub, nsub)
    return np.append(edges[interval] + widths[interval] * position / nsub[interval], edges[-1])


def _continuous_fraction_with_broadening(wave_cdf, cdf, sigma_over_lambda, bins_wave, wmin, wmax, wave_tr, curve_tr):
    """Fraction of photons in each wavelength bin for a piecewise linear CDF with Gaussian broadening.

    Each photon sampled at wavelength w is shifted following a Gaussian
    with sigma = sigma_over_lambda * w (as in simulate_spectrum), and the
    atmosphere transmission is applied afterwards.
    """
    nbins = len(bins_wave) - 1
    # source intervals (only those that can contribute to [wmin, wmax])
    sigma_max = sigma_over_lambda * max(wave_cdf[-1], wmax)
    lower = max(wave_cdf[0], wmin - NSIGMA_TRUNCATION * sigma_max)
    upper = min(wave_cdf[-1], wmax + NSIGMA_TRUNCATION * sigma_max)
    if lower >= upper:
        return np.zeros(nbins)
    source_edges = np.unique(np.concatenate(([lower, upper], wave_cdf[(wave_cdf > lower) & (wave_cdf < upper)])))
    source_edges = _subdivide(source_edges, sigma_over_lambda * source_edges[:-1] / 10)
    source_mass = np.diff(np.interp(source_edges, wave_cdf, cdf))
    source_wave = (source_edges[:-1] + source_edges[1:]) / 2
    keep = source_mass > 0
    source_mass = source_mass[keep]
    source_wave = source_wave[keep]
    source_sigma = sigma_over_lambda * source_wave

    # observed intervals within [wmin, wmax]
    observed_edges = [np.array([wmin, wmax]), bins_wave]
    if wave_tr is not None:
        observed_edges.append(wave_tr)
    observed_edges = np.unique(np.concatenate(observed_edges))
    observed_edges = observed_edges[(observed_edges >= wmin) & (observed_edges <= wmax)]
    observed_edges = _subdivide(observed_edges, sigma_over_lambda * wmin / 5)
    ncells = len(observed_edges) - 1

    # Gaussian broadening of each source interval (truncated at NSIGMA_TRUNCATION)
    observed_mass = np.zeros(ncells)
    first = np.clip(np.searchsorted(observed_edges, source_wave - NSIGMA_TRUNCATION * source_sigma) - 1, 0, ncells)
    last = np.clip(np.searchsorted(observed_edges, source_wave + NSIGMA_TRUNCATION * source_sigma) + 1, 0, ncells)
    window = int(np.max(last - first)) + 1
    chunk = max(1, int(4_000_000 // window))
    for i1 in range(0, len(source_wave), chunk):
        i2 = min(i1 + chunk, len(source_wave))
        index = first[i1:i2, None] + np.arange(window)[None, :]
        index_clipped = np.minimum(index, ncells)
        z = (observed_edges[index_clipped] - source_wave[i1:i2, None]) / source_sigma[i1:i2, None]
        masses = np.diff(ndtr(z), axis=1) * source_mass[i1:i2, None]
        cells = index[:, :-1]
        valid = cells < ncells
        observed_mass += np.bincount(cells[valid], weights=masses[valid], minlength=ncells)

    if wave_tr is not None:
        transmission = np.interp(observed_edges, wave_tr, curve_tr)
        observed_mass *= (transmission[:-1] + transmission[1:]) / 2
    return _accumulate_in_bins(bins_wave, observed_edges[:-1], observed_mass)


def _gaussian_interval_masses(edges, mu, sigma):
    """Probability of a normal distribution N(mu, sigma**2) in each interval [edges[i], edges[i+1]).

    mu and sigma (> 0) can be arrays with shape (n, 1), returning an
    array with shape (n, len(edges) - 1).
    """
    za = (edges[:-1] - mu) / sigma
    zb = (edges[1:] - mu) / sigma
    # use the tail with the smallest probabilities to avoid cancellation errors
    return np.where(za > 0, ndtr(-za) - ndtr(-zb), ndtr(zb) - ndtr(za))


def _uniform_gaussian_interval_masses(edges, lower, upper, sigma):
    """Probability in each interval [edges[i], edges[i+1]) of a uniform distribution in [lower, upper]
    convolved with N(0, sigma**2) (sigma >= 0)."""
    if sigma > 0:

        def psi(t):
            # antiderivative of Phi(t / sigma)
            z = t / sigma
            return t * ndtr(z) + sigma * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    else:

        def psi(t):
            return np.maximum(t, 0.0)

    a = edges[:-1]
    b = edges[1:]
    result = (psi(b - lower) - psi(b - upper) - psi(a - lower) + psi(a - upper)) / (upper - lower)
    return np.maximum(result, 0.0)


def _gaussian_map(x_center, y_center, covariance, edges_x, edges_y, noversampling):
    """Probability of a bivariate normal distribution in each IFU pixel.

    The distribution is integrated exactly along Y in 'noversampling'
    subdivisions of each pixel. Within each subdivision, the
    distribution of X (a mixture of the conditional normal distributions
    of X given Y) is approximated by a normal distribution with the same
    mean and variance, and integrated exactly along X. Degenerate (zero
    variance) distributions are handled as Dirac deltas, using the same
    bin conventions as ifu_simulator: bins [a, b) in X, and in Y with
    the last one closed.
    """
    sxx, sxy, syy = covariance[0, 0], covariance[0, 1], covariance[1, 1]
    naxis1 = len(edges_x) - 1
    naxis2 = len(edges_y) - 1
    result = np.zeros((naxis2, naxis1))
    if syy > 0:
        sy = np.sqrt(syy)
        height = 1.0 / noversampling
        fine_edges_y = edges_y[0] + np.arange(naxis2 * noversampling + 1) * height
        weight_y = _gaussian_interval_masses(fine_edges_y, y_center, sy)
        # mean and variance of Y in each subdivision (truncated normal distribution)
        za = (fine_edges_y[:-1] - y_center) / sy
        zb = (fine_edges_y[1:] - y_center) / sy
        density_a = np.exp(-0.5 * za * za) / np.sqrt(2 * np.pi)
        density_b = np.exp(-0.5 * zb * zb) / np.sqrt(2 * np.pi)
        midpoint = (fine_edges_y[:-1] + fine_edges_y[1:]) / 2
        significant = weight_y > 1e-300
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (density_a - density_b) / weight_y
            y_mean = np.where(significant, y_center + sy * ratio, midpoint)
            y_variance = np.where(
                significant, syy * (1 + (za * density_a - zb * density_b) / weight_y - ratio**2), height**2 / 12
            )
        y_mean = np.clip(y_mean, fine_edges_y[:-1], fine_edges_y[1:])
        # the variance of a log-concave distribution within an interval is not
        # larger than that of the uniform distribution (clip rounding errors)
        y_variance = np.clip(y_variance, 0.0, height**2 / 12)
        # distribution of X: conditional mean and variance, plus the variance
        # introduced by the variation of Y within each subdivision
        slope = sxy / syy
        x_mean = x_center + slope * (y_mean - y_center)
        variance_x = max(sxx - sxy**2 / syy, 0.0) + slope**2 * y_variance
        probability_x = np.zeros((len(x_mean), naxis1))
        gaussian = variance_x > 1e-12 * sxx
        if np.any(gaussian):
            probability_x[gaussian] = _gaussian_interval_masses(
                edges_x, x_mean[gaussian, None], np.sqrt(variance_x[gaussian])[:, None]
            )
        if not np.all(gaussian):
            index = _bin_index(edges_x, x_mean, closed_last=False)
            delta = ~gaussian & (index >= 0)
            probability_x[np.flatnonzero(delta), index[delta]] = 1.0
        result = (weight_y[:, None] * probability_x).reshape(naxis2, noversampling, naxis1).sum(axis=1)
    else:
        # Y is fixed (and then X is independent of Y)
        j = _bin_index(edges_y, [y_center], closed_last=True)[0]
        if j >= 0:
            if sxx > 0:
                result[j] = _gaussian_interval_masses(edges_x, x_center, np.sqrt(sxx))
            else:
                i = _bin_index(edges_x, [x_center], closed_last=False)[0]
                if i >= 0:
                    result[j, i] = 1.0
    return result


def _adr_shifts(
    x_reference, y_reference, wave, airmass, parallactic_angle, reference_wave_vacuum_differential_refraction, wcs3d
):
    """Shift (IFU pixels) produced by the differential refraction at each wavelength, for a reference position"""
    nwave = len(wave)
    x_reference = float(x_reference)
    y_reference = float(y_reference)
    x_corrected, y_corrected = apply_differential_refraction(
        x_ifu=np.full(nwave, x_reference),
        y_ifu=np.full(nwave, y_reference),
        wave=wave,
        airmass=airmass,
        parallactic_angle=parallactic_angle,
        reference_wave_vacuum_differential_refraction=reference_wave_vacuum_differential_refraction,
        wcs3d=wcs3d,
    )
    return np.asarray(x_corrected) - x_reference, np.asarray(y_corrected) - y_reference


def _spatial_map_function(
    scene_fname,
    scene_block,
    nphotons,
    wcs3d,
    plate_scale_x,
    plate_scale_y,
    instrument_pa,
    std_x,
    std_y,
    nslices,
    edges_x,
    edges_y,
    noversampling,
    airmass,
    parallactic_angle,
    reference_wave_vacuum_differential_refraction,
    wave_center_bins,
    logger,
):
    """Spatial distribution of a scene block and shifts due to the differential refraction.

    Returns a function map_for_shift(shift_x, shift_y), which returns the
    probability of a photon of the scene block to fall in each IFU pixel
    (array with shape (NAXIS2, NAXIS1)) after applying the seeing and a
    shift (IFU pixels) due to the differential refraction, and the
    shifts (shift_x, shift_y) corresponding to each wavelength bin
    (zero for 'flatfield' or when airmass = 1, as in ifu_simulator).
    """
    naxis1 = len(edges_x) - 1
    naxis2 = len(edges_y) - 1
    min_x_ifu, max_x_ifu = edges_x[0], edges_x[-1]
    min_y_ifu, max_y_ifu = edges_y[0], edges_y[-1]
    cos_pa = np.cos(instrument_pa).value
    sin_pa = np.sin(instrument_pa).value
    geometry_type = scene_block["geometry"]["type"]

    def shifts(x_reference, y_reference):
        # shifts of each wavelength bin for a reference position
        if (geometry_type != "flatfield") and (airmass > 1.0):
            return _adr_shifts(
                x_reference=x_reference,
                y_reference=y_reference,
                wave=wave_center_bins,
                airmass=airmass,
                parallactic_angle=parallactic_angle,
                reference_wave_vacuum_differential_refraction=reference_wave_vacuum_differential_refraction,
                wcs3d=wcs3d,
            )
        return np.zeros(len(wave_center_bins)), np.zeros(len(wave_center_bins))

    if geometry_type == "flatfield" or "slices" in geometry_type:
        if geometry_type == "flatfield":
            intervals_x = [(min_x_ifu, max_x_ifu, 1.0)]
        else:
            # same distribution of photons among slices as in generate_geometry_for_scene_block
            # (the remainder of the integer division goes to the first slice in the list)
            slice_list = parse_slice_numbers(geometry_type)
            slice_width_x = (max_x_ifu - min_x_ifu) / nslices
            nphotons_per_slice = nphotons // len(slice_list)
            remainder_photons = nphotons % len(slice_list)
            intervals_x = []
            for k, islice in enumerate(slice_list):
                lower_x_ifu = min_x_ifu + (islice - 1) * slice_width_x
                upper_x_ifu = min_x_ifu + islice * slice_width_x
                nphotons_in_slice = nphotons_per_slice + (remainder_photons if k == 0 else 0)
                intervals_x.append((lower_x_ifu, upper_x_ifu, nphotons_in_slice / nphotons))

        def map_for_shift(shift_x, shift_y):
            probability_x = np.zeros(naxis1)
            for lower, upper, weight in intervals_x:
                probability_x += weight * _uniform_gaussian_interval_masses(
                    edges_x, lower + shift_x, upper + shift_x, std_x
                )
            probability_y = _uniform_gaussian_interval_masses(edges_y, min_y_ifu + shift_y, max_y_ifu + shift_y, std_y)
            return np.outer(probability_y, probability_x)

        # the differential refraction is computed at the IFU center
        x_reference, y_reference = wcs3d.celestial.wcs.crpix
        return (map_for_shift, *shifts(x_reference, y_reference))

    elif geometry_type in ["point-like", "gaussian"]:
        x_center, y_center = compute_source_center(scene_block=scene_block, wcs3d=wcs3d, logger=logger)
        x_center = float(x_center)
        y_center = float(y_center)
        covariance = np.zeros((2, 2))
        if geometry_type == "gaussian":
            covariance0 = compute_gaussian_covariance(
                scene_block=scene_block, plate_scale_x=plate_scale_x, plate_scale_y=plate_scale_y, logger=logger
            )
            # rotation due to the instrument position angle, as in generate_geometry_for_scene_block:
            # x = x0 * cos(pa) + y0 * sin(pa); y = -x0 * sin(pa) + y0 * cos(pa)
            rotation = np.array([[cos_pa, sin_pa], [-sin_pa, cos_pa]])
            covariance = rotation @ covariance0 @ rotation.T
        covariance = covariance + np.diag([std_x**2, std_y**2])

        def map_for_shift(shift_x, shift_y):
            return _gaussian_map(
                x_center=x_center + shift_x,
                y_center=y_center + shift_y,
                covariance=covariance,
                edges_x=edges_x,
                edges_y=edges_y,
                noversampling=noversampling,
            )

        return (map_for_shift, *shifts(x_center, y_center))

    elif geometry_type == "from-FITS-image":
        mandatory_keys = ["filename", "diagonal_fov_arcsec", "background_to_subtract"]
        for key in mandatory_keys:
            if key not in scene_block["geometry"]:
                raise_ValueError(f"Expected key '{key}' not found!")
        x_center, y_center = compute_source_center(scene_block=scene_block, wcs3d=wcs3d, logger=logger)
        x_center = float(x_center)
        y_center = float(y_center)
        probability2d, factor_x, factor_y = compute_image2d_probability_from_fitsfile(
            infile=scene_block["geometry"]["filename"],
            diagonal_fov_arcsec=scene_block["geometry"]["diagonal_fov_arcsec"] * u.arcsec,
            plate_scale_x=plate_scale_x,
            plate_scale_y=plate_scale_y,
            background_to_subtract=scene_block["geometry"]["background_to_subtract"],
            logger=logger,
        )
        # margin (IFU pixels) of the fine grid around the IFU, to include the
        # photons that can enter the IFU due to the seeing and the differential refraction
        shift_x, shift_y = shifts(x_center, y_center)
        max_shift = max(np.max(np.abs(shift_x)), np.max(np.abs(shift_y)))
        margin = int(np.ceil(max_shift + NSIGMA_TRUNCATION * max(std_x, std_y))) + 1
        fine_map = _fits_fine_map(
            probability2d=probability2d,
            factor_x=factor_x,
            factor_y=factor_y,
            x_center=x_center,
            y_center=y_center,
            cos_pa=cos_pa,
            sin_pa=sin_pa,
            naxis1=naxis1,
            naxis2=naxis2,
            noversampling=noversampling,
            margin=margin,
        )
        if std_x > 0 or std_y > 0:
            fine_map = gaussian_filter(
                fine_map,
                sigma=(std_y * noversampling, std_x * noversampling),
                mode="constant",
                cval=0.0,
                truncate=NSIGMA_TRUNCATION,
            )
        cache = {}

        def rebinned_map(icell_x, icell_y):
            # IFU map after shifting the fine map by an integer number of cells
            key = (icell_x, icell_y)
            if key not in cache:
                row0 = margin * noversampling - icell_y
                col0 = margin * noversampling - icell_x
                subimage = fine_map[row0 : row0 + naxis2 * noversampling, col0 : col0 + naxis1 * noversampling]
                cache[key] = subimage.reshape(naxis2, noversampling, naxis1, noversampling).sum(axis=(1, 3))
            return cache[key]

        def map_for_shift(shift_x, shift_y):
            # bilinear interpolation between shifts by an integer number of cells
            cells_x = shift_x * noversampling
            cells_y = shift_y * noversampling
            icell_x = int(np.floor(cells_x))
            icell_y = int(np.floor(cells_y))
            wx = cells_x - icell_x
            wy = cells_y - icell_y
            result = (1 - wx) * (1 - wy) * rebinned_map(icell_x, icell_y)
            if wx > 0:
                result = result + wx * (1 - wy) * rebinned_map(icell_x + 1, icell_y)
            if wy > 0:
                result = result + (1 - wx) * wy * rebinned_map(icell_x, icell_y + 1)
            if wx > 0 and wy > 0:
                result = result + wx * wy * rebinned_map(icell_x + 1, icell_y + 1)
            return result

        return map_for_shift, shift_x, shift_y

    else:
        raise_ValueError(f"Unexpected {geometry_type=} in file {scene_fname}")


def _fits_fine_map(
    probability2d, factor_x, factor_y, x_center, y_center, cos_pa, sin_pa, naxis1, naxis2, noversampling, margin
):
    """Distribution of the photons of a FITS image in a fine grid covering the IFU and a margin around it.

    The fine grid has cells of 1/noversampling IFU pixels, starting at
    0.5 - margin in both axes. Each pixel of the FITS image (uniform
    distribution within the pixel, as in simulate_image2d_from_fitsfile)
    is subdivided so that the subdivisions are not larger than half a
    grid cell, and each subdivision is rotated according to the
    instrument position angle and assigned to the cell containing it.
    """
    nfine_x = (naxis1 + 2 * margin) * noversampling
    nfine_y = (naxis2 + 2 * margin) * noversampling
    origin = 0.5 - margin
    nsub = max(1, int(np.ceil(NSUBSAMPLING_PER_CELL * noversampling * max(factor_x, factor_y))))
    # center of each subdivision within a pixel, as an offset from the pixel center (pixel units)
    offsets = (np.arange(nsub) + 0.5) / nsub - 0.5
    naxis2_image, naxis1_image = probability2d.shape
    jcenter = (naxis1_image - 1) / 2
    icenter = (naxis2_image - 1) / 2
    rows, cols = np.nonzero(probability2d)
    weights = probability2d[rows, cols] / nsub**2
    fine_map = np.zeros(nfine_y * nfine_x)
    chunk = max(1, 2_000_000 // nsub**2)
    for i1 in range(0, len(rows), chunk):
        i2 = min(i1 + chunk, len(rows))
        x0 = ((cols[i1:i2] - jcenter)[:, None, None] + offsets[None, None, :]) * factor_x
        y0 = ((rows[i1:i2] - icenter)[:, None, None] + offsets[None, :, None]) * factor_y
        x0, y0 = np.broadcast_arrays(x0, y0)
        x = x0 * cos_pa + y0 * sin_pa + x_center
        y = -x0 * sin_pa + y0 * cos_pa + y_center
        w = np.broadcast_to(weights[i1:i2, None, None], x.shape)
        ix = np.floor((x - origin) * noversampling).astype(np.int64)
        iy = np.floor((y - origin) * noversampling).astype(np.int64)
        valid = (ix >= 0) & (ix < nfine_x) & (iy >= 0) & (iy < nfine_y)
        fine_map += np.bincount(iy[valid] * nfine_x + ix[valid], weights=w[valid], minlength=nfine_y * nfine_x)
    return fine_map.reshape(nfine_y, nfine_x)
