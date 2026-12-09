#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#
"""Check a scene block of the IFU simulator"""

import logging

from rich.pretty import pretty_repr

from .raise_valueerror import raise_ValueError

REQUIRED_KEYS_IN_SCENE_BLOCK = {
    "scene_block_name",
    "spectrum",
    "geometry",
    "nphotons",
    "wavelength_sampling",  # default: random
    "apply_atmosphere_transmission",  # default: True
    "apply_seeing",  # default: True
    "render",  # default: True
}


def check_scene_block(scene_fname, scene_block, flux_factor, atmosphere_transmission, seeing_fwhm_arcsec, logger=None):
    """Check a scene block and derive the parameters to render it.

    The default values of the optional keys not provided in the scene
    block are inserted in 'scene_block' (which is modified in place).

    Parameters
    ----------
    scene_fname : str
        YAML scene file name (employed in the messages).
    scene_block : dict
        Dictionary storing the scene block.
    flux_factor : float
        Flux factor to be applied to the number of photons defined
        in the scene block.
    atmosphere_transmission : str
        Atmosphere transmission option of the simulation ('default'
        or 'none'). When it is 'none', the atmosphere transmission is
        not applied, whatever the value of the key
        'apply_atmosphere_transmission' in the scene block.
    seeing_fwhm_arcsec : `~astropy.units.Quantity`
        Seeing FWHM. When it is zero, the seeing is not applied,
        whatever the value of the key 'apply_seeing' in the scene
        block.
    logger : logging.Logger or None, optional
        Logger for logging messages. If None, a default logger is used.

    Returns
    -------
    block_parameters : dict
        Parameters to render the scene block:
        - 'nphotons': int, number of photons (after applying
          'flux_factor')
        - 'wavelength_sampling': str, 'random' or 'fixed'
        - 'apply_atmosphere_transmission': bool
        - 'apply_seeing': bool
        - 'render': bool

    Raises
    ------
    ValueError
        If the scene block has missing or unexpected keys, an invalid
        'wavelength_sampling', or if seeing is requested with a
        negative seeing FWHM.

    """

    if logger is None:
        logger = logging.getLogger(__name__)

    if "scene_block_name" not in scene_block.keys():
        logger.info(" ")
        logger.info(f"[red]ERROR while processing {scene_fname}[/red]")
        raise_ValueError("key scene_block_name not found!")
    scene_block_name = scene_block["scene_block_name"]
    logger.info(f"[green]* Processing: {scene_block_name}[/green]")
    # insert default values for keys not provided
    if "wavelength_sampling" not in scene_block.keys():
        scene_block["wavelength_sampling"] = "random"
        logger.info(f"[cyan]WARNING: asumming {scene_block['wavelength_sampling']=}[/cyan]")
    if "render" not in scene_block.keys():
        scene_block["render"] = True
        logger.info(f"[cyan]WARNING: asumming {scene_block['render']=}[/cyan]")
    if "apply_atmosphere_transmission" not in scene_block.keys():
        scene_block["apply_atmosphere_transmission"] = True
        logger.info(f"[cyan]WARNING: asumming {scene_block['apply_atmosphere_transmission']=}[/cyan]")
    if "apply_seeing" not in scene_block.keys():
        scene_block["apply_seeing"] = True
        logger.info(f"[cyan]WARNING: asumming {scene_block['apply_seeing']=}[/cyan]")
    scene_block_keys = set(scene_block.keys())
    # check that the keys are the expected ones
    if scene_block_keys != REQUIRED_KEYS_IN_SCENE_BLOCK:
        logger.info(f"[red]ERROR while processing: {scene_fname}[/red]")
        logger.info(f"[blue]expected keys..: [/blue]{REQUIRED_KEYS_IN_SCENE_BLOCK}")
        logger.info(f"[blue]keys found.....: [/blue]{scene_block_keys}")
        list_unexpected_keys = list(scene_block_keys.difference(REQUIRED_KEYS_IN_SCENE_BLOCK))
        if len(list_unexpected_keys) > 0:
            logger.info(f"[red]unexpected keys: [/red]{list_unexpected_keys}")
        list_missing_keys = list(REQUIRED_KEYS_IN_SCENE_BLOCK.difference(scene_block_keys))
        if len(list_missing_keys) > 0:
            logger.info(f"[red]missing keys...: [/red]{list_missing_keys}")
        logger.info(f"scene_block={pretty_repr(scene_block)}")
        raise_ValueError(f"Invalid format in file: {scene_fname}")
    logger.debug(f"scene_block={pretty_repr(scene_block)}")

    nphotons = int(float(scene_block["nphotons"]) * flux_factor)
    logger.info(f"Number of photons to be simulated for this block: {nphotons}")
    wavelength_sampling = scene_block["wavelength_sampling"]
    if wavelength_sampling not in ["random", "fixed"]:
        raise_ValueError(f"Unexpected {wavelength_sampling=}")
    apply_atmosphere_transmission = scene_block["apply_atmosphere_transmission"]
    if atmosphere_transmission == "none" and apply_atmosphere_transmission:
        logger.info(f"[cyan]WARNING: {apply_atmosphere_transmission=} when {atmosphere_transmission=}[/cyan]")
        logger.info(f"{atmosphere_transmission=} overrides {apply_atmosphere_transmission=}")
        logger.info("The atmosphere transmission will not be applied!")
        apply_atmosphere_transmission = False
    apply_seeing = scene_block["apply_seeing"]
    if apply_seeing:
        if seeing_fwhm_arcsec.value < 0:
            raise_ValueError(f"Unexpected {seeing_fwhm_arcsec=}")
        elif seeing_fwhm_arcsec == 0:
            logger.info(f"[cyan]WARNING: {apply_seeing=} when {seeing_fwhm_arcsec=}[/cyan]")
            logger.info("Seeing effect will not be applied!")
            apply_seeing = False
    render = scene_block["render"]

    return {
        "nphotons": nphotons,
        "wavelength_sampling": wavelength_sampling,
        "apply_atmosphere_transmission": apply_atmosphere_transmission,
        "apply_seeing": apply_seeing,
        "render": render,
    }
