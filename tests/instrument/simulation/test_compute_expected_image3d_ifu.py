"""Tests for the expected (noise-free) 3D data cube of the IFU simulator"""

import logging

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.units import Quantity
from rich.console import Console
import yaml

from numina.instrument.simulation.ifu.compute_expected_image3d_ifu import _gaussian_map
from numina.instrument.simulation.ifu.compute_expected_image3d_ifu import compute_expected_image3d_ifu
from numina.instrument.simulation.ifu.define_3d_wcs import define_3d_wcs
from numina.instrument.simulation.ifu.generate_geometry_for_scene_block import apply_differential_refraction
from numina.instrument.simulation.ifu.generate_geometry_for_scene_block import compute_source_center
from numina.instrument.simulation.ifu.ifu_simulator import ifu_simulator
from numina.instrument.simulation.ifu.linear_wavelength_calibration import LinearWaveCal
from tests.instrument.simulation.test_ifu_simulator import (
    NAXIS1_DETECTOR,
    NAXIS1_IFU,
    NAXIS2_DETECTOR,
    NAXIS2_IFU,
    NOVERSAMPLING_SLICE_WIDTH,
    NSLICES,
    WV_CDELT1,
    WV_CRPIX1,
    WV_CRVAL1,
)

LOGGER = logging.getLogger(__name__)
SPATIAL_SCALE = 0.1 * u.arcsec / u.pix


def synthetic_wcs3d_pa(instrument_pa):
    """3D WCS of the small synthetic IFU of test_ifu_simulator, with an instrument position angle"""
    wv_lincal = LinearWaveCal(
        crpix1_wavecal=WV_CRPIX1,
        crval1_wavecal=WV_CRVAL1,
        cdelt1_wavecal=WV_CDELT1,
        naxis1_wavecal=NAXIS1_DETECTOR * u.pix,
        default_wavelength_unit=u.m,
    )
    return define_3d_wcs(
        naxis1_ifu=NAXIS1_IFU * u.pix,
        naxis2_ifu=NAXIS2_IFU * u.pix,
        skycoord_center=SkyCoord(ra=0 * u.deg, dec=0 * u.deg),
        spatial_scale=SPATIAL_SCALE,
        wv_lincal=wv_lincal,
        instrument_pa=instrument_pa,
    )


@pytest.fixture
def aux_files(tmp_path):
    """Auxiliary files: SKYCALC-like tables, tabulated spectrum, lines and FITS image"""
    aux = tmp_path / "aux"
    aux.mkdir()
    rng = np.random.default_rng(97531)
    # SKYCALC-like tables (lam in nm); the data cube covers 1499.5-1563.5 nm
    lam = np.arange(1400.0, 1700.0, 0.05)
    flux = 1.0 + rng.uniform(0, 1, size=lam.size) + 50 * np.exp(-0.5 * ((lam - 1530.0) / 0.2) ** 2)
    for name, trans in [("skycalc", 0.55 + 0.4 * np.sin(lam / 3.0)), ("skycalc_half", np.full(lam.size, 0.5))]:
        columns = [
            fits.Column(name="lam", format="D", unit="nm", array=lam),
            fits.Column(name="flux", format="D", array=flux),
            fits.Column(name="trans", format="D", array=trans),
        ]
        fits.BinTableHDU.from_columns(columns).writeto(aux / f"{name}.fits")
    # tabulated spectrum (micron, flam)
    wave = np.linspace(1.3, 1.6, 2001)
    flux = 2.0 + np.cos(wave * 200) + 30 * np.exp(-0.5 * ((wave - 1.42) / 0.0005) ** 2)
    np.savetxt(aux / "tabulated.txt", np.column_stack([wave, flux]))
    # isolated lines (micron): the last one is outside the wavelength range of the data cube
    np.savetxt(aux / "lines.txt", np.column_stack([[1.5102, 1.5251, 1.5498, 1.7], [1.0, 2.0, 5.0, 100.0]]))
    # asymmetric FITS image with a background level
    image = 10.0 + rng.uniform(0, 1, size=(9, 7))
    image[2, 5] += 200.0
    image[6, 1] += 80.0
    fits.PrimaryHDU(image).writeto(aux / "image.fits")
    return {
        "skycalc": str(aux / "skycalc.fits"),
        "skycalc_half": str(aux / "skycalc_half.fits"),
        "tabulated": str(aux / "tabulated.txt"),
        "lines": str(aux / "lines.txt"),
        "image": str(aux / "image.fits"),
    }


def scene_block(spectrum, geometry, nphotons, sampling="random", atmosphere=False, seeing=False, render=True):
    """YAML scene block"""
    return (
        "scene_block_name: test\n"
        f"spectrum:\n{spectrum}"
        f"geometry:\n{geometry}"
        f"nphotons: {nphotons}\n"
        f"wavelength_sampling: {sampling}\n"
        f"apply_atmosphere_transmission: {str(atmosphere).lower()}\n"
        f"apply_seeing: {str(seeing).lower()}\n"
        f"render: {str(render).lower()}\n"
    )


SPEC_CONSTANT = "  type: constant-flux\n"
SPEC_SKYCALC = "  type: skycalc-radiance\n"
GEO_FLATFIELD = "  type: flatfield\n"


def spec_tabulated(aux_files, convolve=True):
    if convolve:
        return (
            f"  type: tabulated-spectrum\n  filename: {aux_files['tabulated']}\n  wave_unit: micron\n"
            "  wave_column: 1\n  flux_column: 2\n  flux_type: flam\n  redshift: 0.06\n  convolve_sigma_km_s: 150\n"
        )
    return (
        f"  type: tabulated-spectrum\n  filename: {aux_files['tabulated']}\n  wave_unit: micron\n"
        "  wave_column: 1\n  flux_column: 2\n  flux_type: photlam\n  wave_min: 1.51\n  wave_max: 1.55\n"
    )


def spec_lines(aux_files):
    return (
        f"  type: delta-lines\n  filename: {aux_files['lines']}\n  wave_unit: micron\n"
        "  wave_column: 1\n  flux_column: 2\n"
    )


def geo_point(delta_ra_arcsec=0.0, delta_dec_arcsec=0.0):
    return (
        "  type: point-like\n  ra_deg: 0.0\n  dec_deg: 0.0\n"
        f"  delta_ra_arcsec: {delta_ra_arcsec}\n  delta_dec_arcsec: {delta_dec_arcsec}\n"
    )


GEO_GAUSSIAN = (
    "  type: gaussian\n  ra_deg: 0.0\n  dec_deg: 0.0\n  delta_ra_arcsec: -0.1\n  delta_dec_arcsec: 0.15\n"
    "  fwhm_ra_arcsec: 0.4\n  fwhm_dec_arcsec: 0.15\n  position_angle_deg: 25\n"
)


def geo_fits(filename, diagonal_fov_arcsec=1.0, background="median", delta_ra_arcsec=0.05):
    return (
        f"  type: from-FITS-image\n  filename: {filename}\n  diagonal_fov_arcsec: {diagonal_fov_arcsec}\n"
        f"  background_to_subtract: {background}\n  ra_deg: 0.0\n  dec_deg: 0.0\n"
        f"  delta_ra_arcsec: {delta_ra_arcsec}\n"
    )


def simulation_parameters(
    tmp_path,
    scene,
    aux_files=None,
    instrument_pa=0 * u.deg,
    airmass=1.0,
    seeing_fwhm_arcsec=0.0,
    atmosphere_transmission="none",
    skycalc="skycalc",
):
    """Parameters shared by compute_expected_image3d_ifu and ifu_simulator"""
    scene_fname = tmp_path / "scene.yaml"
    scene_fname.write_text(scene)
    faux_dict = {} if aux_files is None else {"skycalc": aux_files[skycalc]}
    return {
        "wcs3d": synthetic_wcs3d_pa(instrument_pa),
        "scene_fname": str(scene_fname),
        "flux_factor": 1.0,
        "seeing_fwhm_arcsec": seeing_fwhm_arcsec * u.arcsec,
        "seeing_psf": "gaussian",
        "instrument_pa": instrument_pa,
        "airmass": airmass,
        "parallactic_angle": 30 * u.deg,
        "atmosphere_transmission": atmosphere_transmission,
        "faux_dict": faux_dict,
    }


def expected_cube(parameters, **kwargs):
    return compute_expected_image3d_ifu(nslices=NSLICES, logger=LOGGER, **parameters, **kwargs)


def simulated_cube(tmp_path, parameters, seed=24680):
    """3D data cube computed with method 0 by ifu_simulator (stopping after computing it)"""
    output_dir = tmp_path / f"simulation_{seed}"
    output_dir.mkdir()
    with pytest.raises(SystemExit):
        ifu_simulator(
            header_keys=fits.Header(),
            naxis1_detector=Quantity(value=NAXIS1_DETECTOR, unit=u.pix, dtype=int),
            naxis2_detector=Quantity(value=NAXIS2_DETECTOR, unit=u.pix, dtype=int),
            nslices=NSLICES,
            noversampling_slice_width=NOVERSAMPLING_SLICE_WIDTH,
            noversampling_whitelight=1,
            flatpix2pix="none",
            bias=0 * u.adu,
            rnoise=0 * u.adu,
            spectral_blurring_pixel=1.0 * u.pix,
            spkernel=None,
            bitpix_detector=-32,
            rng=np.random.default_rng(seed),
            prefix_intermediate_fits="test",
            stop_after_ifu_3D_method0=True,
            logger=LOGGER,
            console=Console(quiet=True),
            output_dir=output_dir,
            **parameters,
        )
    return fits.getdata(output_dir / "test_ifu_3D_method0.fits").astype(float)


def normalized_residuals(observed, expected, minimum_expected=10):
    """(observed - expected) / sqrt(expected) where expected > minimum_expected"""
    mask = expected > minimum_expected
    return (observed[mask] - expected[mask]) / np.sqrt(expected[mask])


def test_flatfield_constant_flux(tmp_path):
    """Uniform distribution: the same number of photons in every voxel"""
    nphotons = 60000
    parameters = simulation_parameters(tmp_path, scene_block(SPEC_CONSTANT, GEO_FLATFIELD, nphotons))
    cube = expected_cube(parameters)
    assert cube.shape == (NAXIS1_DETECTOR, NAXIS2_IFU, NAXIS1_IFU)
    np.testing.assert_allclose(cube, nphotons / cube.size, rtol=1e-10)


def test_flux_factor_and_render(tmp_path):
    """flux_factor scales the number of photons; blocks with render: false are ignored"""
    nphotons = 60000
    scene = "---\n".join(
        [
            scene_block(SPEC_CONSTANT, GEO_FLATFIELD, nphotons),
            scene_block(SPEC_CONSTANT, geo_point(), 1000, render=False),
        ]
    )
    parameters = simulation_parameters(tmp_path, scene)
    parameters["flux_factor"] = 2.5
    cube = expected_cube(parameters)
    np.testing.assert_allclose(cube, 2.5 * nphotons / cube.size, rtol=1e-10)


def test_atmosphere_transmission(tmp_path, aux_files):
    """A constant transmission of 0.5 halves the number of photons"""
    nphotons = 60000
    scene = scene_block(SPEC_CONSTANT, GEO_FLATFIELD, nphotons, atmosphere=True)
    parameters = simulation_parameters(
        tmp_path, scene, aux_files, atmosphere_transmission="default", skycalc="skycalc_half"
    )
    np.testing.assert_allclose(expected_cube(parameters), 0.5 * nphotons / (NAXIS1_DETECTOR * NAXIS2_IFU * NAXIS1_IFU))
    # the atmosphere transmission is not applied when atmosphere_transmission='none'
    parameters["atmosphere_transmission"] = "none"
    np.testing.assert_allclose(np.sum(expected_cube(parameters)), nphotons)


def test_point_like_delta_lines(tmp_path, aux_files):
    """Point-like source at the IFU center with isolated lines: exact voxels and fractions.

    The IFU center (X, Y) = (4.5, 6.5) is the border between two pixels in
    both directions. The photons are assigned to the pixel containing the
    position of the source, with bins [a, b) as in ifu_simulator (note
    that the position returned by the WCS for Y is slightly smaller than
    6.5). The line outside the wavelength range is ignored, and the fluxes
    of the remaining lines (1, 2, 5) give the fraction of photons in each
    line.
    """
    nphotons = 8000
    scene = scene_block(spec_lines(aux_files), geo_point(), nphotons)
    parameters = simulation_parameters(tmp_path, scene)
    cube = expected_cube(parameters)
    x_center, y_center = compute_source_center(yaml.safe_load(scene), parameters["wcs3d"])
    # 1-based pixel k spans [k - 0.5, k + 0.5)
    i = int(np.floor(float(x_center) - 0.5))
    j = int(np.floor(float(y_center) - 0.5))
    expected = np.zeros_like(cube)
    for iwave, fraction in [(10, 1 / 8), (25, 2 / 8), (50, 5 / 8)]:
        expected[iwave, j, i] = fraction * nphotons
    np.testing.assert_allclose(cube, expected, atol=1e-9)
    # all the simulated photons are in the same voxels
    simulated = simulated_cube(tmp_path, parameters)
    np.testing.assert_array_equal(simulated > 0, expected > 0)
    assert np.sum(simulated) == nphotons


def test_slices_with_remainder(tmp_path):
    """Photons in selected slices: the remainder of the integer division goes to the first slice"""
    nphotons = 10001
    scene = scene_block(SPEC_CONSTANT, "  type: slices 1, 3-4\n", nphotons)
    cube = expected_cube(simulation_parameters(tmp_path, scene))
    # each slice spans NOVERSAMPLING_SLICE_WIDTH pixels along NAXIS1
    photons_per_slice = cube.sum(axis=(0, 1)).reshape(NSLICES, NOVERSAMPLING_SLICE_WIDTH).sum(axis=1)
    np.testing.assert_allclose(photons_per_slice, [3335, 0, 3333, 3333], atol=1e-8)


@pytest.mark.parametrize("instrument_pa_deg", [0, 90])
def test_from_fits_image_aligned_with_ifu(tmp_path, instrument_pa_deg):
    """FITS image with pixels matching the IFU pixels: exact probability of each pixel.

    The 4x2 image is centered at the IFU center (X, Y) = (4.5, 6.5), so that
    the borders of its pixels coincide with those of the IFU pixels.
    """
    image = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    image_fname = tmp_path / "image4x2.fits"
    fits.PrimaryHDU(image).writeto(image_fname)
    diagonal_fov_arcsec = np.sqrt(4**2 + 2**2) * SPATIAL_SCALE.value  # 1 image pixel = 1 IFU pixel
    nphotons = 36000
    geometry = geo_fits(image_fname, diagonal_fov_arcsec=diagonal_fov_arcsec, background="none", delta_ra_arcsec=0)
    parameters = simulation_parameters(
        tmp_path, scene_block(SPEC_CONSTANT, geometry, nphotons), instrument_pa=instrument_pa_deg * u.deg
    )
    white = expected_cube(parameters).sum(axis=0)
    expected = np.zeros((NAXIS2_IFU, NAXIS1_IFU))
    probability = image / np.sum(image)
    for i, j in np.ndindex(image.shape):
        if instrument_pa_deg == 0:
            expected[5 + i, 2 + j] = probability[i, j] * nphotons
        else:
            # x = y0, y = -x0 (rotation of the offsets with respect to the image center)
            expected[7 - j, 3 + i] = probability[i, j] * nphotons
    np.testing.assert_allclose(white, expected, atol=1e-8)


def test_gaussian_map_matches_numerical_integration():
    """Probability of a rotated bivariate normal distribution in each pixel"""
    edges_x = 0.5 + np.arange(NAXIS1_IFU + 1)
    edges_y = 0.5 + np.arange(NAXIS2_IFU + 1)
    angle = np.radians(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    covariance = rotation @ np.diag([1.3**2, 0.5**2]) @ rotation.T
    x_center, y_center = 4.2, 6.7
    result = _gaussian_map(x_center, y_center, covariance, edges_x, edges_y, noversampling=10)
    # midpoint rule with 100 x 100 points per pixel
    nsub = 100
    x = 0.5 + (np.arange(NAXIS1_IFU * nsub) + 0.5) / nsub
    y = 0.5 + (np.arange(NAXIS2_IFU * nsub) + 0.5) / nsub
    xx, yy = np.meshgrid(x - x_center, y - y_center)
    inverse = np.linalg.inv(covariance)
    density = np.exp(-0.5 * (inverse[0, 0] * xx**2 + 2 * inverse[0, 1] * xx * yy + inverse[1, 1] * yy**2))
    density /= 2 * np.pi * np.sqrt(np.linalg.det(covariance)) * nsub**2
    reference = density.reshape(NAXIS2_IFU, nsub, NAXIS1_IFU, nsub).sum(axis=(1, 3))
    np.testing.assert_allclose(result, reference, atol=2e-5)
    assert 0.9 < np.sum(result) < 1.0  # a small fraction falls outside the IFU


def test_differential_refraction_point_like(tmp_path):
    """The differential refraction moves a point-like source between two pixels, as in ifu_simulator.

    With parallactic angle 0 the shift is along Y, from +0.08 to -0.08 pixels
    within the wavelength range (airmass 2). The source is placed at
    Y = 7.54, so that it crosses the border Y = 7.5 between pixels.
    """
    nphotons = 64000
    scene = scene_block(SPEC_CONSTANT, geo_point(delta_ra_arcsec=0.03, delta_dec_arcsec=0.104), nphotons)
    parameters = simulation_parameters(tmp_path, scene, airmass=2.0)
    parameters["parallactic_angle"] = 0 * u.deg
    cube = expected_cube(parameters)
    # all the photons of each wavelength bin in a single pixel
    nonzero = cube > 0
    assert np.all(np.sum(nonzero, axis=(1, 2)) == 1)
    iwave, j, i = np.nonzero(nonzero)
    assert np.all(i == 3)  # X = 4.2
    assert set(j) == {6, 7}
    # pixel predicted for the center of each wavelength bin
    wcs3d = parameters["wcs3d"]
    x_center, y_center = compute_source_center(yaml.safe_load(scene), wcs3d)
    wave = (WV_CRVAL1 + np.arange(NAXIS1_DETECTOR) * u.pix * WV_CDELT1).to(u.m)
    _, y = apply_differential_refraction(
        np.full(NAXIS1_DETECTOR, float(x_center)),
        np.full(NAXIS1_DETECTOR, float(y_center)),
        wave,
        2.0,
        0 * u.deg,
        (wave[0] + wave[-1]) / 2,
        wcs3d,
    )
    np.testing.assert_array_equal(j, np.floor(y - 0.5).astype(int))
    # same pixels as in the simulation (except close to the wavelength where
    # the border is crossed, since the simulated photons have different
    # wavelengths within each bin)
    simulated = simulated_cube(tmp_path, parameters)
    simulated_row = np.argmax(simulated.sum(axis=2), axis=1)
    far_from_border = np.abs(y - 7.5) > 0.01
    np.testing.assert_array_equal(simulated_row[far_from_border], j[far_from_border])


def test_invalid_seeing_psf(tmp_path):
    scene = scene_block(SPEC_CONSTANT, GEO_FLATFIELD, 1000, seeing=True)
    parameters = simulation_parameters(tmp_path, scene, seeing_fwhm_arcsec=0.3)
    parameters["seeing_psf"] = "moffat"
    with pytest.raises(ValueError, match="seeing_psf"):
        expected_cube(parameters)


# Comparison with ifu_simulator: (spectrum, geometry, apply seeing, airmass, wavelength sampling)
STATISTICAL_CASES = {
    "flatfield-constant": (lambda aux: SPEC_CONSTANT, lambda aux: GEO_FLATFIELD, True, 1.5, "random"),
    "slices-skycalc": (lambda aux: SPEC_SKYCALC, lambda aux: "  type: slices 1, 3-4\n", True, 1.5, "random"),
    "point-lines": (spec_lines, lambda aux: geo_point(0.13, -0.21), True, 1.5, "random"),
    "point-lines-fixed": (spec_lines, lambda aux: geo_point(0.13, -0.21), True, 1.5, "fixed"),
    "point-constant-no-seeing": (lambda aux: SPEC_CONSTANT, lambda aux: geo_point(0.13, -0.21), False, 1.5, "random"),
    "gaussian-tabulated-broadening": (spec_tabulated, lambda aux: GEO_GAUSSIAN, True, 1.5, "random"),
    "gaussian-skycalc-no-seeing": (lambda aux: SPEC_SKYCALC, lambda aux: GEO_GAUSSIAN, False, 1.0, "random"),
    "fits-tabulated": (
        lambda aux: spec_tabulated(aux, convolve=False),
        lambda aux: geo_fits(aux["image"]),
        True,
        1.5,
        "random",
    ),
    "fits-constant-no-seeing": (lambda aux: SPEC_CONSTANT, lambda aux: geo_fits(aux["image"]), False, 1.0, "random"),
}


def check_agreement(tmp_path, aux_files, case, nphotons):
    """Compare the expected cube with a simulation (instrument_pa=30 deg, seeing, atmosphere transmission)"""
    spectrum, geometry, seeing, airmass, sampling = STATISTICAL_CASES[case]
    scene = scene_block(spectrum(aux_files), geometry(aux_files), nphotons, sampling, atmosphere=True, seeing=seeing)
    parameters = simulation_parameters(
        tmp_path,
        scene,
        aux_files,
        instrument_pa=30 * u.deg,
        airmass=airmass,
        seeing_fwhm_arcsec=0.25,
        atmosphere_transmission="default",
    )
    expected = expected_cube(parameters)
    simulated = simulated_cube(tmp_path, parameters)
    # total number of photons
    assert abs(np.sum(simulated) - np.sum(expected)) < 4 * np.sqrt(np.sum(expected))
    # voxels
    z = normalized_residuals(simulated, expected)
    assert len(z) > 50
    assert abs(np.mean(z)) < 0.15
    assert 0.8 < np.std(z) < 1.2
    # wavelength bins and IFU pixels
    for axis in [(1, 2), 0]:
        z = normalized_residuals(simulated.sum(axis=axis), expected.sum(axis=axis))
        assert np.std(z) < 1.4
        assert np.max(np.abs(z)) < 5


@pytest.mark.parametrize("case", list(STATISTICAL_CASES))
def test_agreement_with_simulation(tmp_path, aux_files, case):
    """The simulated cube is compatible with the expected cube for every spectrum and geometry type"""
    check_agreement(tmp_path, aux_files, case, nphotons=1000000)
