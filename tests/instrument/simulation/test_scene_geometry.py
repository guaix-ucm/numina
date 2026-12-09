"""Geometry of the photons of a scene block in the IFU"""

import logging

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from numina.instrument.simulation.ifu.generate_geometry_for_scene_block import generate_geometry_for_scene_block


def wcs_cube():
    """WCS of a data cube of 64x64 pixels of 0.1 arcsec, in microns"""
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN", "WAVE"]
    wcs.wcs.cunit = ["deg", "deg", "m"]
    wcs.wcs.crpix = [32.5, 32.5, 1.0]
    wcs.wcs.crval = [0.0, 0.0, 1.5e-6]
    wcs.wcs.cd = np.diag([-0.1 / 3600, 0.1 / 3600, 1e-10])
    return wcs


@pytest.mark.parametrize("airmass", [1.0, 1.5])
def test_point_like_with_differential_refraction(airmass):
    """With airmass > 1, the photons are displaced by the differential refraction"""
    nphotons = 100
    rng = np.random.default_rng(1234)
    simulated_wave = rng.uniform(1.4, 1.6, size=nphotons) * u.micron
    x, y = generate_geometry_for_scene_block(
        scene_fname="scene.yaml",
        scene_block={"geometry": {"type": "point-like"}},
        nphotons=nphotons,
        apply_seeing=False,
        seeing_fwhm_arcsec=0.0 * u.arcsec,
        seeing_psf="gaussian",
        airmass=airmass,
        parallactic_angle=0 * u.deg,
        reference_wave_vacuum_differential_refraction=1.5 * u.micron,
        simulated_wave=simulated_wave,
        instrument_pa=0 * u.deg,
        wcs3d=wcs_cube(),
        min_x_ifu=0.5 * u.pix,
        max_x_ifu=64.5 * u.pix,
        min_y_ifu=0.5 * u.pix,
        max_y_ifu=64.5 * u.pix,
        nslices=32,
        rng=rng,
        logger=logging.getLogger(__name__),
        plots=False,
    )
    assert len(x) == len(y) == nphotons
    spread = np.ptp(np.hypot(x.value, y.value))
    if airmass == 1.0:
        assert spread == pytest.approx(0.0)
    else:
        assert spread > 0.0


def test_slices_geometry_along_x():
    """Photons of the 'slices' geometry fill the selected vertical slices.

    The slices are parallel to the Y axis (NAXIS2) and slice number k
    (1-based) spans X in [0.5 + (k - 1) * w, 0.5 + k * w], with
    w = NAXIS1 / nslices.
    """
    nphotons = 1001  # odd number: the remainder goes to the first slice in the list
    nslices = 32
    naxis1_ifu = 64
    naxis2_ifu = 64
    slice_width = naxis1_ifu / nslices
    rng = np.random.default_rng(4321)
    simulated_wave = rng.uniform(1.4, 1.6, size=nphotons) * u.micron
    x, y = generate_geometry_for_scene_block(
        scene_fname="scene.yaml",
        scene_block={"geometry": {"type": "slices 2,4"}},
        nphotons=nphotons,
        apply_seeing=False,
        seeing_fwhm_arcsec=0.0 * u.arcsec,
        seeing_psf="gaussian",
        airmass=1.0,
        parallactic_angle=0 * u.deg,
        reference_wave_vacuum_differential_refraction=1.5 * u.micron,
        simulated_wave=simulated_wave,
        instrument_pa=0 * u.deg,
        wcs3d=wcs_cube(),
        min_x_ifu=0.5 * u.pix,
        max_x_ifu=(naxis1_ifu + 0.5) * u.pix,
        min_y_ifu=0.5 * u.pix,
        max_y_ifu=(naxis2_ifu + 0.5) * u.pix,
        nslices=nslices,
        rng=rng,
        logger=logging.getLogger(__name__),
        plots=False,
    )
    assert len(x) == len(y) == nphotons
    # 0-based index of the slice that contains each photon
    islice = np.floor((x.value - 0.5) / slice_width).astype(int)
    assert set(np.unique(islice)) == {1, 3}
    assert np.sum(islice == 1) == nphotons // 2 + 1
    assert np.sum(islice == 3) == nphotons // 2
    # the photons cover the whole length of the slices
    assert np.all((y.value >= 0.5) & (y.value <= naxis2_ifu + 0.5))
    assert np.ptp(y.value) > 0.9 * naxis2_ifu


def wcs_cube_with_pa(instrument_pa):
    """WCS of a data cube of 64x64 pixels of 0.1 arcsec rotated by the instrument PA.

    The CD matrix follows the same layout as in
    `numina.instrument.simulation.ifu.define_3d_wcs.define_3d_wcs`.
    """
    scale = 0.1 / 3600  # deg/pix
    cos_pa = np.cos(instrument_pa).value
    sin_pa = np.sin(instrument_pa).value
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN", "WAVE"]
    wcs.wcs.cunit = ["deg", "deg", "m"]
    wcs.wcs.crpix = [32.5, 32.5, 1.0]
    wcs.wcs.crval = [30.0, 20.0, 1.5e-6]
    wcs.wcs.cd = np.array(
        [
            [-scale * cos_pa, scale * sin_pa, 0.0],
            [scale * sin_pa, scale * cos_pa, 0.0],
            [0.0, 0.0, 1e-10],
        ]
    )
    return wcs


@pytest.mark.parametrize("instrument_pa", [0, 30, 135] * u.deg)
def test_gaussian_geometry_with_instrument_pa(instrument_pa):
    """The sky position, size and orientation of a gaussian source do not depend on the instrument PA.

    The photons are transformed back to (RA, Dec) with the WCS of the IFU,
    which includes the instrument position angle. Their centroid must
    coincide with the source position, and the major axis must be oriented
    with the requested position angle (measured from North towards East).
    """
    nphotons = 20000
    fwhm_ra_arcsec = 0.3
    fwhm_dec_arcsec = 0.9
    position_angle_deg = 25.0
    wcs3d = wcs_cube_with_pa(instrument_pa)
    rng = np.random.default_rng(2024)
    simulated_wave = rng.uniform(1.4, 1.6, size=nphotons) * u.micron
    geometry = {
        "type": "gaussian",
        "ra_deg": 30.0,
        "dec_deg": 20.0,
        "delta_ra_arcsec": 0.8,
        "delta_dec_arcsec": -0.5,
        "fwhm_ra_arcsec": fwhm_ra_arcsec,
        "fwhm_dec_arcsec": fwhm_dec_arcsec,
        "position_angle_deg": position_angle_deg,
    }
    x, y = generate_geometry_for_scene_block(
        scene_fname="scene.yaml",
        scene_block={"geometry": geometry},
        nphotons=nphotons,
        apply_seeing=False,
        seeing_fwhm_arcsec=0.0 * u.arcsec,
        seeing_psf="gaussian",
        airmass=1.0,
        parallactic_angle=0 * u.deg,
        reference_wave_vacuum_differential_refraction=1.5 * u.micron,
        simulated_wave=simulated_wave,
        instrument_pa=instrument_pa,
        wcs3d=wcs3d,
        min_x_ifu=0.5 * u.pix,
        max_x_ifu=64.5 * u.pix,
        min_y_ifu=0.5 * u.pix,
        max_y_ifu=64.5 * u.pix,
        nslices=32,
        rng=rng,
        logger=logging.getLogger(__name__),
        plots=False,
    )
    assert len(x) == len(y) == nphotons
    # source position (the offset in RA is added to RA, as in generate_geometry_for_scene_block)
    source = SkyCoord(ra=(30.0 * 3600 + 0.8) * u.arcsec, dec=(20.0 * 3600 - 0.5) * u.arcsec)
    # sky coordinates of the photons (pixel_to_world uses 0-based pixel coordinates)
    photons = wcs3d.celestial.pixel_to_world(x.value - 1, y.value - 1)
    # offsets towards East and North (arcsec)
    offset_east, offset_north = source.spherical_offsets_to(photons)
    offset_east = offset_east.to_value(u.arcsec)
    offset_north = offset_north.to_value(u.arcsec)
    # centroid: the statistical uncertainty is ~0.003 arcsec
    assert np.mean(offset_east) == pytest.approx(0.0, abs=0.02)
    assert np.mean(offset_north) == pytest.approx(0.0, abs=0.02)
    # size and orientation of the major and minor axes
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(offset_east, offset_north))
    factor_sigma_to_fwhm = 2 * np.sqrt(2 * np.log(2))
    assert np.sqrt(eigenvalues[0]) * factor_sigma_to_fwhm == pytest.approx(fwhm_ra_arcsec, rel=0.03)
    assert np.sqrt(eigenvalues[1]) * factor_sigma_to_fwhm == pytest.approx(fwhm_dec_arcsec, rel=0.03)
    major_east, major_north = eigenvectors[:, 1]
    pa_major_deg = np.degrees(np.arctan2(major_east, major_north)) % 180
    assert pa_major_deg == pytest.approx(position_angle_deg, abs=1.0)
