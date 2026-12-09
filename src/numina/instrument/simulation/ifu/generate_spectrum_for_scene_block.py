#
# Copyright 2024-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

import logging

from .fapply_atmosphere_transmission import fapply_atmosphere_transmission
from .read_spectrum_for_scene_block import read_spectrum_for_scene_block
from .simulate_constant_photlam import simulate_constant_photlam
from .simulate_delta_lines import simulate_delta_lines
from .simulate_spectrum import simulate_spectrum


def generate_spectrum_for_scene_block(
    scene_fname,
    scene_block,
    faux_dict,
    wave_unit,
    wave_min,
    wave_max,
    nphotons,
    wavelength_sampling,
    apply_atmosphere_transmission,
    wave_transmission,
    curve_transmission,
    rng,
    naxis1_detector,
    logger,
    plots,
):
    """Generate photons for the scene block.

    Parameters
    ----------
    scene_fname : str
        YAML scene file name.
    scene_block : dict
        Dictonary storing a scene block.
    faux_dict : Python dictionary
        File names of auxiliary files:
        - skycalc: table with SKYCALC Sky Model Calculator predictions
        - flatpix2pix: pixel-to-pixel flat field
        - model_ifu2detector: 2D polynomial transformation
          x_ifu, y_ify, wavelength -> x_detector, y_detector
    wave_unit : `~astropy.units.core.Unit`
        Wavelength unit to be used in the scene block.
    wave_min : `~astropy.units.Quantity`
        Minimum wavelength to be used in the scene block.
    wave_max : `~astropy.units.Quantity`
        Maximum wavelength to be used in the scene block.
    nphotons : int
        Number of photons to be generated in the scene block.
    wavelength_sampling : str
        Method to sample the wavelength values. Two options are valid:
        - 'random': the wavelengt of each photon is randomly determined
          using the spectrum shape as the density probability function.
        - 'fixed': the wavelength of each photon is exactly determined
          using the spectrum shape as the density probability function.
    rng : `~numpy.random._generator.Generator`
        Random number generator.
    apply_atmosphere_transmission : bool
        If True, apply atmosphere transmission to simulated photons.
    wave_transmission : `~astropy.units.Quantity`
        Wavelength column of the tabulated transmission curve.
    curve_transmission : `~astropy.units.Quantity`
        Transmission values for the wavelengths given in
        'wave_transmission'.
    naxis1_detector : `~astropy.units.Quantity`
        Detector NAXIS1, dispersion direction.
    logger : logging.Logger
        Logger for logging messages.
    plots : bool
        If True, plot intermediate results.

    Returns
    -------
    simulated_wave : '~numpy.ndarray'
        Array containing `nphotons` simulated photons with the
        spectrum requested in the scene block.

    """

    if logger is None:
        logger = logging.getLogger(__name__)

    # read the spectrum defined in the scene block
    spectrum = read_spectrum_for_scene_block(
        scene_fname=scene_fname, scene_block=scene_block, faux_dict=faux_dict, wave_unit=wave_unit, logger=logger
    )
    spectrum_type = spectrum["type"]
    if spectrum_type == "delta-lines":
        simulated_wave = simulate_delta_lines(
            line_wave=spectrum["wave"],
            line_flux=spectrum["flux"],
            nphotons=nphotons,
            wavelength_sampling=wavelength_sampling,
            rng=rng,
            wmin=wave_min,
            wmax=wave_max,
            plots=plots,
            plot_title=spectrum["plot_title"],
        )
    elif spectrum_type in ["skycalc-radiance", "tabulated-spectrum"]:
        simulated_wave = simulate_spectrum(
            wave=spectrum["wave"],
            flux=spectrum["flux"],
            flux_type=spectrum["flux_type"],
            nphotons=nphotons,
            wavelength_sampling=wavelength_sampling,
            rng=rng,
            wmin=wave_min,
            wmax=wave_max,
            convolve_sigma_km_s=spectrum["convolve_sigma_km_s"],
            nbins_histo=naxis1_detector.value,
            plots=plots,
            plot_title=spectrum["plot_title"],
            logger=logger,
        )
    else:  # constant-flux (the spectrum type has already been checked)
        simulated_wave = simulate_constant_photlam(
            wmin=wave_min, wmax=wave_max, nphotons=nphotons, wavelength_sampling=wavelength_sampling, rng=rng
        )

    # apply atmosphere transmission
    if apply_atmosphere_transmission:
        fapply_atmosphere_transmission(
            simulated_wave=simulated_wave,
            wave_transmission=wave_transmission,
            curve_transmission=curve_transmission,
            rng=rng,
            verbose=False,
            plots=plots,
        )

    return simulated_wave
