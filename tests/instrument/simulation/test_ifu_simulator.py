"""Tests for the IFU simulator with slices oriented along NAXIS2 of the IFU"""

import json
import logging

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.units import Quantity
from rich.console import Console

from numina.instrument.simulation.ifu.compute_image2d_rss_from_detector_method1 import (
    compute_image2d_rss_from_detector_method1,
)
from numina.instrument.simulation.ifu.define_3d_wcs import define_3d_wcs
from numina.instrument.simulation.ifu.generate_geometry_for_scene_block import generate_geometry_for_scene_block
from numina.instrument.simulation.ifu.ifu_simulator import _worker_init_method0, _worker_method0, ifu_simulator
from numina.instrument.simulation.ifu.linear_wavelength_calibration import LinearWaveCal
from numina.instrument.simulation.ifu.update_image2d_rss_detector_method0 import update_image2d_rss_detector_method0

# Small non-square IFU: the slices run along NAXIS2 (Y) and islice steps along
# NAXIS1 (X), so that NAXIS1 = NSLICES * NOVERSAMPLING_SLICE_WIDTH
NSLICES = 4
NOVERSAMPLING_SLICE_WIDTH = 2
NAXIS1_IFU = NSLICES * NOVERSAMPLING_SLICE_WIDTH
NAXIS2_IFU = 12
# Square detector (bins_wave in ifu_simulator is computed from naxis2_detector)
NAXIS1_DETECTOR = 64
NAXIS2_DETECTOR = 64
# Linear wavelength calibration (FITS convention: 1-based reference pixel)
WV_CRPIX1 = 1.0 * u.pix
WV_CRVAL1 = 1.5 * u.micron
WV_CDELT1 = 0.001 * u.micron / u.pix


def synthetic_ifu2detector(nslices, naxis2_ifu, wv_crpix1, wv_crval1, wv_cdelt1):
    """Linear IFU-to-detector model with contiguous slices in the detector.

    For each slice, with x = Y coordinate in the IFU (along the slice) and
    y = wavelength (in the units of 'wavelength-unit'), the order-1
    polynomials evaluated by `numina.array.distortion.fmap`, with terms
    ordered as [1, x, y], give (1-based pixel coordinates):
    - x_detector = crpix1 + (wave - crval1) / cdelt1 + dx  (spectral direction)
    - y_detector = islice * naxis2_ifu + y_ifu + dy        (spatial direction)

    The sub-pixel offsets dx, dy avoid pixel edges in the detector that
    coincide exactly with those of the rectified image, a degenerate case
    for the polygon clipping used by `numina.array.distortion.rectify2d`
    ("Number of corners exceeds maximum value").
    """
    dx = 0.2
    dy = 0.3
    wavelength_unit = wv_crval1.unit
    crpix = wv_crpix1.value
    crval = wv_crval1.to_value(wavelength_unit)
    cdelt = wv_cdelt1.to_value(wavelength_unit / u.pix)
    contents = []
    for islice in range(nslices):
        contents.append(
            {
                "order": 1,
                "aij": [crpix - crval / cdelt + dx, 0.0, 1.0 / cdelt],
                "bij": [islice * naxis2_ifu + dy, 1.0, 0.0],
            }
        )
    return {"wavelength-unit": wavelength_unit.to_string(), "contents": contents}


def synthetic_method0_inputs(nphotons=20000, seed=1234):
    """Simulated photons and binning used by update_image2d_rss_detector_method0."""
    rng = np.random.default_rng(seed)
    wmin = WV_CRVAL1 + (0.5 * u.pix - WV_CRPIX1) * WV_CDELT1
    wmax = wmin + NAXIS1_DETECTOR * u.pix * WV_CDELT1
    inputs = {
        "simulated_x_ifu_all": rng.uniform(0.5, NAXIS1_IFU + 0.5, size=nphotons) * u.pix,
        "simulated_y_ifu_all": rng.uniform(0.5, NAXIS2_IFU + 0.5, size=nphotons) * u.pix,
        "simulated_wave_all": rng.uniform(wmin.value, wmax.value, size=nphotons) * wmin.unit,
        "naxis2_ifu": Quantity(value=NAXIS2_IFU, unit=u.pix, dtype=int),
        "naxis1_detector": Quantity(value=NAXIS1_DETECTOR, unit=u.pix, dtype=int),
        "naxis2_detector": Quantity(value=NAXIS2_DETECTOR, unit=u.pix, dtype=int),
        "nslices": NSLICES,
        "noversampling_slice_width": NOVERSAMPLING_SLICE_WIDTH,
        "bins_y_ifu": (0.5 + np.arange(NAXIS2_IFU + 1)) * u.pix,
        # wavelength bin edges: 1-based pixel k spans [k - 0.5, k + 0.5]
        "bins_wave": WV_CRVAL1 + ((np.arange(NAXIS1_DETECTOR + 1) + 0.5) * u.pix - WV_CRPIX1) * WV_CDELT1,
        "bins_x_detector": np.linspace(start=0.5, stop=NAXIS1_DETECTOR + 0.5, num=NAXIS1_DETECTOR + 1),
        "bins_y_detector": np.linspace(start=0.5, stop=NAXIS2_DETECTOR + 0.5, num=NAXIS2_DETECTOR + 1),
        "wv_cdelt1": WV_CDELT1,
        "extra_degradation_spectral_direction": rng.normal(loc=0.0, scale=0.5, size=nphotons) * u.pix,
        "dict_ifu2detector": synthetic_ifu2detector(NSLICES, NAXIS2_IFU, WV_CRPIX1, WV_CRVAL1, WV_CDELT1),
    }
    return inputs


def test_worker_method0_matches_direct_call():
    """The Pool worker for method 0 gives the same result as the sequential call"""
    inputs = synthetic_method0_inputs()
    # initialise the module-level worker inputs in this process (no Pool)
    _worker_init_method0(**inputs)
    for islice in range(NSLICES):
        local_rss, local_detector = _worker_method0(islice)

        expected_rss = np.zeros((NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR), dtype=int)
        expected_detector = np.zeros((NAXIS2_DETECTOR, NAXIS1_DETECTOR))
        update_image2d_rss_detector_method0(
            islice=islice,
            noversampling_slice_width=inputs["noversampling_slice_width"],
            simulated_x_ifu_all=inputs["simulated_x_ifu_all"],
            simulated_y_ifu_all=inputs["simulated_y_ifu_all"],
            simulated_wave_all=inputs["simulated_wave_all"],
            naxis2_ifu=inputs["naxis2_ifu"],
            bins_y_ifu=inputs["bins_y_ifu"],
            bins_wave=inputs["bins_wave"],
            bins_x_detector=inputs["bins_x_detector"],
            bins_y_detector=inputs["bins_y_detector"],
            wv_cdelt1=inputs["wv_cdelt1"],
            extra_degradation_spectral_direction=inputs["extra_degradation_spectral_direction"],
            dict_ifu2detector=inputs["dict_ifu2detector"],
            image2d_rss_method0=expected_rss,
            image2d_detector_method0=expected_detector,
        )

        assert local_rss.shape == expected_rss.shape
        assert local_detector.shape == expected_detector.shape
        # avoid a trivial comparison of empty images
        assert np.sum(expected_rss) > 0
        assert np.sum(expected_detector) > 0
        np.testing.assert_array_equal(local_rss, expected_rss)
        np.testing.assert_array_equal(local_detector, expected_detector)
        # only the RSS rows of the current slice receive photons
        i1 = islice * NAXIS2_IFU
        i2 = i1 + NAXIS2_IFU
        assert np.sum(local_rss[:i1, :]) == 0
        assert np.sum(local_rss[i2:, :]) == 0


SCENE_FLATFIELD = """\
scene_block_name: flatfield
spectrum:
  type: constant-flux
geometry:
  type: flatfield
nphotons: 20000
wavelength_sampling: random
apply_atmosphere_transmission: false
apply_seeing: false
render: true
"""


def synthetic_wcs3d(naxis1_wavecal=NAXIS1_DETECTOR):
    """3D WCS of the small synthetic IFU (0.1 arcsec/pix, wavelength in m).

    The number of pixels along the spectral axis (NAXIS3) is naxis1_wavecal.
    """
    wv_lincal = LinearWaveCal(
        crpix1_wavecal=WV_CRPIX1,
        crval1_wavecal=WV_CRVAL1,
        cdelt1_wavecal=WV_CDELT1,
        naxis1_wavecal=naxis1_wavecal * u.pix,
        default_wavelength_unit=u.m,
    )
    return define_3d_wcs(
        naxis1_ifu=NAXIS1_IFU * u.pix,
        naxis2_ifu=NAXIS2_IFU * u.pix,
        skycoord_center=SkyCoord(ra=0 * u.deg, dec=0 * u.deg),
        spatial_scale=0.1 * u.arcsec / u.pix,
        wv_lincal=wv_lincal,
        instrument_pa=0 * u.deg,
    )


def run_ifu_simulator(
    tmp_path,
    ncores,
    seed=2468,
    nslices=NSLICES,
    noversampling_slice_width=NOVERSAMPLING_SLICE_WIDTH,
    naxis2_detector=NAXIS2_DETECTOR,
    spkernel=None,
    flatpix2pix_data=None,
    scene=SCENE_FLATFIELD,
    gain=1.0 * u.electron / u.adu,
    wcs3d=None,
    bitpix_detector=-32,
    rnoise=0 * u.adu,
    expected_ifu_3D="no",
):
    """Run the full IFU simulator on the small synthetic instrument.

    The output FITS files are stored in tmp_path / f"ncores{ncores}".
    The slice layout can be modified through nslices and
    noversampling_slice_width (the IFU size is kept fixed), the
    detector size in the spatial direction through naxis2_detector,
    and the spectral kernel employed in method 1 through spkernel.
    If flatpix2pix_data is not None, this array is saved as the
    pixel-to-pixel flatfield and applied with flatpix2pix='default'.
    The YAML scene to be simulated is given by the string scene, and
    the detector gain by gain. If wcs3d is None, the WCS returned by
    synthetic_wcs3d() is employed. The BITPIX of the detector image and
    the readout noise are given by bitpix_detector and rnoise, and the
    computation of the expected data cube by expected_ifu_3D.
    """
    if wcs3d is None:
        wcs3d = synthetic_wcs3d()

    output_dir = tmp_path / f"ncores{ncores}"
    output_dir.mkdir()

    scene_fname = tmp_path / "scene.yaml"
    scene_fname.write_text(scene)

    model_fname = tmp_path / "model_ifu2detector.json"
    model_fname.write_text(json.dumps(synthetic_ifu2detector(NSLICES, NAXIS2_IFU, WV_CRPIX1, WV_CRVAL1, WV_CDELT1)))
    faux_dict = {"model_ifu2detector": str(model_fname)}

    if flatpix2pix_data is None:
        flatpix2pix = "none"
    else:
        flatpix2pix = "default"
        flatpix2pix_fname = tmp_path / "flatpix2pix.fits"
        fits.PrimaryHDU(flatpix2pix_data).writeto(flatpix2pix_fname)
        faux_dict["flatpix2pix"] = str(flatpix2pix_fname)

    ifu_simulator(
        wcs3d=wcs3d,
        header_keys=fits.Header(),
        naxis1_detector=Quantity(value=NAXIS1_DETECTOR, unit=u.pix, dtype=int),
        naxis2_detector=Quantity(value=naxis2_detector, unit=u.pix, dtype=int),
        nslices=nslices,
        noversampling_slice_width=noversampling_slice_width,
        noversampling_whitelight=1,
        scene_fname=str(scene_fname),
        flux_factor=1.0,
        seeing_fwhm_arcsec=0.0 * u.arcsec,
        seeing_psf="gaussian",
        instrument_pa=0 * u.deg,
        airmass=1.0,
        parallactic_angle=0 * u.deg,
        flatpix2pix=flatpix2pix,
        atmosphere_transmission="none",
        bias=0 * u.adu,
        rnoise=rnoise,
        spectral_blurring_pixel=1.0 * u.pix,
        spkernel=spkernel,
        bitpix_detector=bitpix_detector,
        faux_dict=faux_dict,
        rng=np.random.default_rng(seed),
        ncores=ncores,
        prefix_intermediate_fits="test",
        logger=logging.getLogger(__name__),
        console=Console(quiet=True),
        plots=False,
        output_dir=output_dir,
        gain=gain,
        expected_ifu_3D=expected_ifu_3D,
    )
    return output_dir


def assert_same_outputs(dir_seq, dir_par):
    """Check that two runs of the IFU simulator produce the same FITS files"""
    files_seq = sorted(f.name for f in dir_seq.glob("*.fits"))
    files_par = sorted(f.name for f in dir_par.glob("*.fits"))
    assert files_seq == files_par
    assert "test_rss_2D_method0.fits" in files_seq
    assert "test_rss_2D_method1.fits" in files_seq
    assert "test_ifu_3D_method1.fits" in files_seq

    for fname in files_seq:
        data_seq = fits.getdata(dir_seq / fname)
        data_par = fits.getdata(dir_par / fname)
        assert data_seq.shape == data_par.shape, fname
        if fname == "test_rss_2D_method0.fits":
            # integer photon counts: must be identical
            assert data_seq.shape == (NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR)
            assert np.sum(data_seq) > 0
            np.testing.assert_array_equal(data_seq, data_par)
        else:
            # floating point images: the order of the final reduction may differ
            np.testing.assert_allclose(data_seq, data_par, rtol=1e-6, atol=1e-6, err_msg=fname)


def test_ifu_simulator_parallel_matches_sequential(tmp_path):
    """ncores=1 and ncores=2 produce the same output images"""
    dir_seq = run_ifu_simulator(tmp_path, ncores=1)
    dir_par = run_ifu_simulator(tmp_path, ncores=2)
    assert_same_outputs(dir_seq, dir_par)


def test_slices_geometry_consistent_with_rss_method0():
    """Photons of the geometry 'slices 2,4' end up only in RSS slices 2 and 4"""
    nphotons = 4000
    selected_slices = [2, 4]  # 1-based slice numbers
    inputs = synthetic_method0_inputs()
    rng = np.random.default_rng(97531)
    # restrict the wavelengths to the central half of the spectral range, so that the
    # shift in the spectral direction due to the location of each photon within the
    # slice width does not push any photon outside the RSS image
    wmin = inputs["bins_wave"][0]
    wmax = inputs["bins_wave"][-1]
    delta_wave = wmax - wmin
    simulated_wave = (
        rng.uniform((wmin + delta_wave / 4).value, (wmax - delta_wave / 4).value, size=nphotons) * wmin.unit
    )
    simulated_x_ifu, simulated_y_ifu = generate_geometry_for_scene_block(
        scene_fname="scene.yaml",
        scene_block={"geometry": {"type": "slices " + ",".join(str(k) for k in selected_slices)}},
        nphotons=nphotons,
        apply_seeing=False,
        seeing_fwhm_arcsec=0.0 * u.arcsec,
        seeing_psf="gaussian",
        airmass=1.0,
        parallactic_angle=0 * u.deg,
        reference_wave_vacuum_differential_refraction=(wmin + wmax) / 2,
        simulated_wave=simulated_wave,
        instrument_pa=0 * u.deg,
        wcs3d=synthetic_wcs3d(),
        min_x_ifu=0.5 * u.pix,
        max_x_ifu=(NAXIS1_IFU + 0.5) * u.pix,
        min_y_ifu=0.5 * u.pix,
        max_y_ifu=(NAXIS2_IFU + 0.5) * u.pix,
        nslices=NSLICES,
        rng=rng,
        logger=logging.getLogger(__name__),
        plots=False,
    )

    image2d_rss = np.zeros((NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR), dtype=int)
    image2d_detector = np.zeros((NAXIS2_DETECTOR, NAXIS1_DETECTOR))
    for islice in range(NSLICES):
        update_image2d_rss_detector_method0(
            islice=islice,
            noversampling_slice_width=NOVERSAMPLING_SLICE_WIDTH,
            simulated_x_ifu_all=simulated_x_ifu,
            simulated_y_ifu_all=simulated_y_ifu,
            simulated_wave_all=simulated_wave,
            naxis2_ifu=inputs["naxis2_ifu"],
            bins_y_ifu=inputs["bins_y_ifu"],
            bins_wave=inputs["bins_wave"],
            bins_x_detector=inputs["bins_x_detector"],
            bins_y_detector=inputs["bins_y_detector"],
            wv_cdelt1=inputs["wv_cdelt1"],
            extra_degradation_spectral_direction=np.zeros(nphotons) * u.pix,
            dict_ifu2detector=inputs["dict_ifu2detector"],
            image2d_rss_method0=image2d_rss,
            image2d_detector_method0=image2d_detector,
        )

    # every photon is assigned to one of the selected slices
    assert np.sum(image2d_rss) == nphotons
    for islice in range(NSLICES):
        i1 = islice * NAXIS2_IFU
        i2 = i1 + NAXIS2_IFU
        flux_slice = np.sum(image2d_rss[i1:i2, :])
        if islice + 1 in selected_slices:
            assert flux_slice == nphotons // len(selected_slices)
            # the whole length of the slice is illuminated
            assert np.all(np.sum(image2d_rss[i1:i2, :], axis=1) > 0)
        else:
            assert flux_slice == 0


@pytest.mark.parametrize(
    "nslices, noversampling_slice_width",
    [
        (NSLICES - 1, NOVERSAMPLING_SLICE_WIDTH),  # slices do not cover the whole IFU
        (NSLICES + 1, NOVERSAMPLING_SLICE_WIDTH),  # slices extend beyond the IFU
        (NSLICES, NOVERSAMPLING_SLICE_WIDTH + 1),  # wrong slice width
    ],
)
def test_ifu_simulator_invalid_slice_layout(tmp_path, nslices, noversampling_slice_width):
    """nslices * noversampling_slice_width must be equal to NAXIS1 of the IFU"""
    with pytest.raises(ValueError, match="Unexpected slice layout"):
        run_ifu_simulator(tmp_path, ncores=1, nslices=nslices, noversampling_slice_width=noversampling_slice_width)
    # the check is performed before generating any output
    assert list((tmp_path / "ncores1").iterdir()) == []


@pytest.mark.parametrize(
    "cpu_count, ncores, ncores_expected, warning",
    [
        # more processes than available cores (single-core machine): sequential path
        (1, 2, 1, "exceeds available CPU cores"),
        # more processes than slices: one process per slice
        (16, 2 * NSLICES, NSLICES, "exceeds number of slices"),
    ],
)
def test_ifu_simulator_ncores_capped(tmp_path, monkeypatch, caplog, cpu_count, ncores, ncores_expected, warning):
    """ncores is capped at os.cpu_count() and at nslices"""
    dir_seq = run_ifu_simulator(tmp_path, ncores=1)
    monkeypatch.setattr("os.cpu_count", lambda: cpu_count)
    with caplog.at_level(logging.INFO):
        dir_capped = run_ifu_simulator(tmp_path, ncores=ncores)
    assert warning in caplog.text
    assert f"using ncores={ncores_expected} for parallel computation" in caplog.text
    assert_same_outputs(dir_seq, dir_capped)


@pytest.mark.parametrize("naxis2_detector", [56, 80])
def test_ifu_simulator_non_square_detector(tmp_path, naxis2_detector):
    """The spectral axis is defined by NAXIS1 of the detector, not NAXIS2"""
    nphotons = 20000  # number of photons in SCENE_FLATFIELD
    assert naxis2_detector != NAXIS1_DETECTOR
    assert naxis2_detector >= NAXIS2_IFU * NSLICES + 1  # room for all the slices (see synthetic model)
    output_dir = run_ifu_simulator(tmp_path, ncores=1, naxis2_detector=naxis2_detector)

    expected_shapes = {
        "test_ifu_white2D_method0_os1.fits": (NAXIS2_IFU, NAXIS1_IFU),
        "test_ifu_3D_method0.fits": (NAXIS1_DETECTOR, NAXIS2_IFU, NAXIS1_IFU),
        "test_rss_2D_method0.fits": (NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR),
        "test_detector_2D_method0.fits": (naxis2_detector, NAXIS1_DETECTOR),
        "test_rss_2D_method1.fits": (NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR),
        "test_ifu_3D_method1.fits": (NAXIS1_DETECTOR, NAXIS2_IFU, NAXIS1_IFU),
    }
    for fname, shape in expected_shapes.items():
        assert fits.getdata(output_dir / fname).shape == shape, fname

    # all the photons are within the spectral range of the method 0 data cube
    assert np.sum(fits.getdata(output_dir / "test_ifu_3D_method0.fits")) == nphotons
    # a small fraction of photons leave the RSS image through the spectral edges
    # (spectral blurring and location of the photons within the slice width)
    assert np.sum(fits.getdata(output_dir / "test_rss_2D_method0.fits")) > 0.98 * nphotons


@pytest.mark.parametrize(
    "spkernel, match",
    [
        (np.array([0.25, 0.50, 0.25]), "shape"),  # 1D array instead of (1, N)
        (np.array([[0.5, 0.5]]), "odd number"),  # even number of elements
        (np.array([[1.0, 1.0, 1.0]]), "normalized"),  # sum != 1
    ],
)
def test_ifu_simulator_invalid_spkernel(tmp_path, spkernel, match):
    """An invalid spkernel is rejected before generating any output"""
    with pytest.raises(ValueError, match=match):
        run_ifu_simulator(tmp_path, ncores=1, spkernel=spkernel)
    assert list((tmp_path / "ncores1").iterdir()) == []


def test_ifu_simulator_spkernel(tmp_path):
    """A normalized spkernel blurs the method 1 3D cube without changing its total flux"""
    (tmp_path / "none").mkdir()
    (tmp_path / "kernel").mkdir()
    dir_none = run_ifu_simulator(tmp_path / "none", ncores=1)
    dir_kernel = run_ifu_simulator(tmp_path / "kernel", ncores=1, spkernel=np.array([[0.25, 0.50, 0.25]]))
    # the spectral kernel is only applied when computing the 3D cube with method 1
    for fname in ["test_rss_2D_method0.fits", "test_rss_2D_method1.fits"]:
        np.testing.assert_allclose(
            fits.getdata(dir_none / fname), fits.getdata(dir_kernel / fname), rtol=1e-6, atol=1e-6, err_msg=fname
        )
    cube_none = fits.getdata(dir_none / "test_ifu_3D_method1.fits")
    cube_kernel = fits.getdata(dir_kernel / "test_ifu_3D_method1.fits")
    assert not np.allclose(cube_none, cube_kernel)
    # flux is lost only at the borders of the spectral range (zero padding)
    edge_flux = np.sum(cube_none[[0, -1], :, :])
    assert abs(np.sum(cube_kernel) - np.sum(cube_none)) <= 0.25 * edge_flux + 1e-3


def test_ifu_simulator_flatpix2pix(tmp_path):
    """The detector image is multiplied by the pixel-to-pixel response"""
    flatpix2pix_data = np.ones((NAXIS2_DETECTOR, NAXIS1_DETECTOR), dtype=np.float32)
    flatpix2pix_data[:, : NAXIS1_DETECTOR // 2] = 2.0
    flatpix2pix_data[NAXIS2_DETECTOR // 2 :, NAXIS1_DETECTOR // 2 :] = 0.5
    (tmp_path / "none").mkdir()
    (tmp_path / "flat").mkdir()
    dir_none = run_ifu_simulator(tmp_path / "none", ncores=1)
    dir_flat = run_ifu_simulator(tmp_path / "flat", ncores=1, flatpix2pix_data=flatpix2pix_data)
    detector_none = fits.getdata(dir_none / "test_detector_2D_method0.fits")
    detector_flat = fits.getdata(dir_flat / "test_detector_2D_method0.fits")
    # avoid a trivial comparison of empty images in the regions with response != 1
    assert np.sum(detector_none[flatpix2pix_data == 2.0]) > 0
    assert np.sum(detector_none[flatpix2pix_data == 0.5]) > 0
    # the flatfield is not random: same photons in both runs (rnoise = 0)
    np.testing.assert_allclose(detector_flat, detector_none * flatpix2pix_data, rtol=1e-6)
    # the RSS image computed with method 0 does not include the flatfield
    np.testing.assert_array_equal(
        fits.getdata(dir_flat / "test_rss_2D_method0.fits"), fits.getdata(dir_none / "test_rss_2D_method0.fits")
    )


def test_photons_on_slice_borders():
    """Photons located exactly on the left border of a slice are assigned to that slice"""
    nphotons_per_border = 500
    inputs = synthetic_method0_inputs()
    # left border of each slice (the first one is the left border of the IFU)
    x_borders = 0.5 + NOVERSAMPLING_SLICE_WIDTH * np.arange(NSLICES)
    nphotons = nphotons_per_border * NSLICES
    simulated_x_ifu = np.repeat(x_borders, nphotons_per_border) * u.pix
    rng = np.random.default_rng(13579)
    simulated_y_ifu = rng.uniform(0.5, NAXIS2_IFU + 0.5, size=nphotons) * u.pix
    # central half of the spectral range: the offset of the photons with respect
    # to the slice center does not push any photon outside the RSS image
    wmin = inputs["bins_wave"][0]
    wmax = inputs["bins_wave"][-1]
    delta_wave = wmax - wmin
    simulated_wave = (
        rng.uniform((wmin + delta_wave / 4).value, (wmax - delta_wave / 4).value, size=nphotons) * wmin.unit
    )

    image2d_rss = np.zeros((NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR), dtype=int)
    image2d_detector = np.zeros((NAXIS2_DETECTOR, NAXIS1_DETECTOR))
    for islice in range(NSLICES):
        update_image2d_rss_detector_method0(
            islice=islice,
            noversampling_slice_width=NOVERSAMPLING_SLICE_WIDTH,
            simulated_x_ifu_all=simulated_x_ifu,
            simulated_y_ifu_all=simulated_y_ifu,
            simulated_wave_all=simulated_wave,
            naxis2_ifu=inputs["naxis2_ifu"],
            bins_y_ifu=inputs["bins_y_ifu"],
            bins_wave=inputs["bins_wave"],
            bins_x_detector=inputs["bins_x_detector"],
            bins_y_detector=inputs["bins_y_detector"],
            wv_cdelt1=inputs["wv_cdelt1"],
            extra_degradation_spectral_direction=np.zeros(nphotons) * u.pix,
            dict_ifu2detector=inputs["dict_ifu2detector"],
            image2d_rss_method0=image2d_rss,
            image2d_detector_method0=image2d_detector,
        )

    # every photon is counted once, in the slice that starts at its X coordinate
    assert np.sum(image2d_rss) == nphotons
    assert np.sum(image2d_detector) == nphotons
    for islice in range(NSLICES):
        i1 = islice * NAXIS2_IFU
        i2 = i1 + NAXIS2_IFU
        assert np.sum(image2d_rss[i1:i2, :]) == nphotons_per_border


SCENE_POINT_LIKE_CENTER = """\
scene_block_name: point-like source at the IFU center
spectrum:
  type: constant-flux
geometry:
  type: point-like
  ra_deg: 0.0
  dec_deg: 0.0
nphotons: 5000
wavelength_sampling: random
apply_atmosphere_transmission: false
apply_seeing: false
render: true
"""


def test_ifu_simulator_point_like_on_slice_border(tmp_path):
    """A point-like source at the IFU center, on the border between two slices, is not lost.

    With an even number of slices, the center of the IFU (X = 0.5 + NAXIS1 / 2)
    is the border between slices NSLICES/2 - 1 and NSLICES/2 (0-based). Without
    seeing, all the photons fall exactly on that border.
    """
    nphotons = 5000  # number of photons in SCENE_POINT_LIKE_CENTER
    assert NSLICES % 2 == 0
    output_dir = run_ifu_simulator(tmp_path, ncores=1, scene=SCENE_POINT_LIKE_CENTER)
    cube = fits.getdata(output_dir / "test_ifu_3D_method0.fits")
    rss = fits.getdata(output_dir / "test_rss_2D_method0.fits")
    detector = fits.getdata(output_dir / "test_detector_2D_method0.fits")
    assert np.sum(cube) == nphotons
    # in the data cube, the photons are in the first IFU column of the slice on the right
    islice = NSLICES // 2
    assert np.sum(cube[:, :, islice * NOVERSAMPLING_SLICE_WIDTH]) == nphotons
    # the same slice receives the photons in the RSS image; a small fraction of
    # photons leave the RSS image through the spectral edges (spectral blurring
    # and location of the photons within the slice width)
    i1 = islice * NAXIS2_IFU
    i2 = i1 + NAXIS2_IFU
    assert np.sum(rss[i1:i2, :]) == np.sum(rss)
    assert np.sum(rss) > 0.95 * nphotons
    assert np.sum(detector) > 0.95 * nphotons


def test_ifu_simulator_gain(tmp_path):
    """The gain converts the detector image (and the method 1 images) from electrons to ADU"""
    (tmp_path / "gain1").mkdir()
    (tmp_path / "gain2").mkdir()
    dir_gain1 = run_ifu_simulator(tmp_path / "gain1", ncores=1)
    dir_gain2 = run_ifu_simulator(tmp_path / "gain2", ncores=1, gain=2.0 * u.electron / u.adu)
    # images computed with method 0 in the IFU and RSS: number of photons
    for fname in ["test_ifu_3D_method0.fits", "test_rss_2D_method0.fits"]:
        np.testing.assert_array_equal(fits.getdata(dir_gain2 / fname), fits.getdata(dir_gain1 / fname), err_msg=fname)
    # detector image and images derived from it: ADU (bias = 0 and rnoise = 0)
    assert np.sum(fits.getdata(dir_gain1 / "test_detector_2D_method0.fits")) > 0
    for fname in ["test_detector_2D_method0.fits", "test_rss_2D_method1.fits", "test_ifu_3D_method1.fits"]:
        np.testing.assert_allclose(
            fits.getdata(dir_gain2 / fname),
            fits.getdata(dir_gain1 / fname) / 2,
            rtol=1e-6,
            atol=1e-6,
            err_msg=fname,
        )


@pytest.mark.parametrize(
    "gain",
    [
        0.0 * u.electron / u.adu,  # not positive
        -2.0 * u.electron / u.adu,  # not positive
        2.0,  # not a Quantity
        2.0 * u.adu,  # wrong unit
    ],
)
def test_ifu_simulator_invalid_gain(tmp_path, gain):
    """An invalid gain is rejected before generating any output"""
    with pytest.raises(ValueError, match="gain"):
        run_ifu_simulator(tmp_path, ncores=1, gain=gain)
    assert list((tmp_path / "ncores1").iterdir()) == []


def test_ifu_simulator_naxis3_different_from_naxis1_detector(tmp_path):
    """The spectral axis of the data cube must have NAXIS1 of the detector pixels"""
    wcs3d = synthetic_wcs3d(naxis1_wavecal=NAXIS1_DETECTOR + 1)
    with pytest.raises(ValueError, match="Unexpected NAXIS3"):
        run_ifu_simulator(tmp_path, ncores=1, wcs3d=wcs3d)
    assert list((tmp_path / "ncores1").iterdir()) == []


def test_ifu_simulator_method1_from_saved_detector(tmp_path):
    """Method 1 uses the detector image as saved (clipped to [0, 65535] and rounded for BITPIX=16)"""
    output_dir = run_ifu_simulator(tmp_path, ncores=1, bitpix_detector=16, rnoise=3.0 * u.adu)
    detector = fits.getdata(output_dir / "test_detector_2D_method0.fits")
    assert detector.dtype == np.uint16
    # many pixels without photons become negative with the readout noise
    # (clipped to 0), and the rest of the pixels are rounded to integers
    assert np.sum(detector == 0) > 0.1 * detector.size
    # RSS image computed with method 1 from the saved detector image
    image2d_rss_method1 = compute_image2d_rss_from_detector_method1(
        image2d_detector_method0=detector.astype(np.float64),
        naxis1_detector=Quantity(value=NAXIS1_DETECTOR, unit=u.pix, dtype=int),
        naxis2_ifu=Quantity(value=NAXIS2_IFU, unit=u.pix, dtype=int),
        nslices=NSLICES,
        dict_ifu2detector=synthetic_ifu2detector(NSLICES, NAXIS2_IFU, WV_CRPIX1, WV_CRVAL1, WV_CDELT1),
        wcs3d=synthetic_wcs3d(),
        ncores=1,
        logger=logging.getLogger(__name__),
        console=Console(quiet=True),
    )
    np.testing.assert_allclose(
        fits.getdata(output_dir / "test_rss_2D_method1.fits"), image2d_rss_method1, rtol=1e-6, atol=1e-4
    )


def test_compute_image2d_rss_from_detector_method1_without_console(caplog, capsys):
    """With console=None, the progress dots are printed with a default console.

    The progress dots are only displayed in the sequential path (ncores=1)
    when the logging level is above DEBUG.
    """
    logger = logging.getLogger(f"{__name__}.method1")
    with caplog.at_level(logging.INFO, logger=logger.name):
        image2d_rss_method1 = compute_image2d_rss_from_detector_method1(
            image2d_detector_method0=np.ones((NAXIS2_DETECTOR, NAXIS1_DETECTOR)),
            naxis1_detector=Quantity(value=NAXIS1_DETECTOR, unit=u.pix, dtype=int),
            naxis2_ifu=Quantity(value=NAXIS2_IFU, unit=u.pix, dtype=int),
            nslices=NSLICES,
            dict_ifu2detector=synthetic_ifu2detector(NSLICES, NAXIS2_IFU, WV_CRPIX1, WV_CRVAL1, WV_CDELT1),
            wcs3d=synthetic_wcs3d(),
            ncores=1,
            logger=logger,
        )
    assert image2d_rss_method1.shape == (NAXIS2_IFU * NSLICES, NAXIS1_DETECTOR)
    assert np.sum(image2d_rss_method1) > 0
    assert "." * NSLICES in capsys.readouterr().out


def test_ifu_simulator_expected_ifu_3D(tmp_path):
    """The expected (noise-free) data cube is saved without modifying the simulated images"""
    for mode in ["no", "yes", "only"]:
        (tmp_path / mode).mkdir()
    dir_no = run_ifu_simulator(tmp_path / "no", ncores=1)
    dir_yes = run_ifu_simulator(tmp_path / "yes", ncores=1, expected_ifu_3D="yes")
    dir_only = run_ifu_simulator(tmp_path / "only", ncores=1, expected_ifu_3D="only")
    files_no = sorted(f.name for f in dir_no.glob("*.fits"))
    assert sorted(f.name for f in dir_yes.glob("*.fits")) == sorted(files_no + ["test_ifu_3D_expected.fits"])
    assert [f.name for f in dir_only.glob("*.fits")] == ["test_ifu_3D_expected.fits"]
    # the simulated images do not change (the random number generator is not employed)
    for fname in files_no:
        np.testing.assert_array_equal(fits.getdata(dir_yes / fname), fits.getdata(dir_no / fname), err_msg=fname)
    # expected data cube: BITPIX=-32 and the same WCS as the data cube computed with method 0
    with fits.open(dir_only / "test_ifu_3D_expected.fits") as hdul:
        header = hdul[0].header
        expected = hdul[0].data
    assert header["BITPIX"] == -32
    header_method0 = fits.getheader(dir_no / "test_ifu_3D_method0.fits")
    wcs_keys = [key for key in header_method0 if key.startswith(("NAXIS", "CTYPE", "CUNIT", "CRPIX", "CRVAL", "CD"))]
    assert len(wcs_keys) > 15
    for key in wcs_keys:
        assert header[key] == header_method0[key], key
    # uniform distribution of the 20000 photons of the flatfield scene (no atmosphere, no seeing)
    np.testing.assert_allclose(expected, 20000 / expected.size, rtol=1e-6)
    np.testing.assert_array_equal(fits.getdata(dir_yes / "test_ifu_3D_expected.fits"), expected)


def test_ifu_simulator_invalid_expected_ifu_3D(tmp_path):
    """An invalid expected_ifu_3D is rejected before generating any output"""
    with pytest.raises(ValueError, match="expected_ifu_3D"):
        run_ifu_simulator(tmp_path, ncores=1, expected_ifu_3D="maybe")
    assert list((tmp_path / "ncores1").iterdir()) == []
