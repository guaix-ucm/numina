#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#
"""Read the spectrum defined in a scene block of the IFU simulator"""

import logging
import os

from astropy.io import fits
from astropy.units import Unit
import astropy.units as u
import numpy as np

from .raise_valueerror import raise_ValueError


def read_spectrum_for_scene_block(scene_fname, scene_block, faux_dict, wave_unit, logger=None):
    """Read the spectrum defined in a scene block.

    Parameters
    ----------
    scene_fname : str
        YAML scene file name (employed in the messages).
    scene_block : dict
        Dictionary storing the scene block.
    faux_dict : Python dictionary
        File names of auxiliary files:
        - skycalc: table with SKYCALC Sky Model Calculator predictions
        - flatpix2pix: pixel-to-pixel flat field
        - model_ifu2detector: 2D polynomial transformation
          x_ifu, y_ify, wavelength -> x_detector, y_detector
    wave_unit : `~astropy.units.core.Unit` or str
        Wavelength unit to be used in the scene block.
    logger : logging.Logger or None, optional
        Logger for logging messages. If None, a default logger is used.

    Returns
    -------
    spectrum : dict
        Dictionary with the key 'type' (the spectrum type given in the
        scene block). Depending on this type, it also contains:
        - 'delta-lines': 'wave' (`~astropy.units.Quantity`, wavelength
          of each line), 'flux' (`~numpy.ndarray`, flux of each line)
          and 'plot_title' (str).
        - 'skycalc-radiance' and 'tabulated-spectrum': 'wave'
          (`~astropy.units.Quantity`, tabulated wavelengths, including
          the redshift), 'flux' (`~numpy.ndarray`, tabulated flux),
          'flux_type' (str, 'flam' or 'photlam'), 'convolve_sigma_km_s'
          (`~astropy.units.Quantity`, Gaussian broadening) and
          'plot_title' (str).
        - 'constant-flux': no additional keys.

    Raises
    ------
    ValueError
        If the spectrum type is not valid, a mandatory key is missing
        or the tabulated wavelengths are not sorted.

    """

    if logger is None:
        logger = logging.getLogger(__name__)

    spectrum_type = scene_block["spectrum"]["type"]
    if spectrum_type == "delta-lines":
        mandatory_keys = ["filename", "wave_column", "flux_column"]
        for key in mandatory_keys:
            if key not in scene_block["spectrum"]:
                raise_ValueError(f"Expected key '{key}' not found!")
        filename = scene_block["spectrum"]["filename"]
        wave_column = scene_block["spectrum"]["wave_column"] - 1
        flux_column = scene_block["spectrum"]["flux_column"] - 1
        if filename[0] == "@":
            # retrieve file name from dictionary of auxiliary
            # file names for the considered instrument
            filename = faux_dict[filename[1:]]
        catlines = np.genfromtxt(filename)
        line_wave = catlines[:, wave_column] * Unit(wave_unit)
        if not np.all(np.diff(line_wave.value) > 0):
            raise_ValueError(f"Wavelength array {line_wave=} is not sorted!")
        line_flux = catlines[:, flux_column]
        spectrum = {"type": spectrum_type, "wave": line_wave, "flux": line_flux, "plot_title": filename}
    elif spectrum_type == "skycalc-radiance":
        faux_skycalc = faux_dict["skycalc"]
        with fits.open(faux_skycalc) as hdul:
            skycalc_table = hdul[1].data
        if wave_unit != Unit("nm"):
            logger.info(f"Ignoring wave_unit: {wave_unit} (assuming {u.nm})")
        wave = skycalc_table["lam"] * u.nm
        if not np.all(np.diff(wave.value) > 0):
            raise_ValueError(f"Wavelength array {wave=} is not sorted!")
        flux = skycalc_table["flux"]
        spectrum = {
            "type": spectrum_type,
            "wave": wave,
            "flux": flux,
            "flux_type": "photlam",
            "convolve_sigma_km_s": 0 * u.km / u.s,
            "plot_title": os.path.basename(faux_skycalc),
        }
    elif spectrum_type == "tabulated-spectrum":
        mandatory_keys = ["filename", "wave_column", "flux_column", "flux_type"]
        for key in mandatory_keys:
            if key not in scene_block["spectrum"]:
                raise_ValueError(f"Expected key '{key}' not found!")
        filename = scene_block["spectrum"]["filename"]
        wave_column = scene_block["spectrum"]["wave_column"] - 1
        flux_column = scene_block["spectrum"]["flux_column"] - 1
        flux_type = scene_block["spectrum"]["flux_type"]
        if "redshift" in scene_block["spectrum"]:
            redshift = float(scene_block["spectrum"]["redshift"])
        else:
            logger.debug("[faint]Assuming redshift: 0[/faint]")
            redshift = 0.0
        if "convolve_sigma_km_s" in scene_block["spectrum"]:
            convolve_sigma_km_s = float(scene_block["spectrum"]["convolve_sigma_km_s"])
        else:
            logger.debug("[faint]Assuming convolve_sigma_km_s: 0[/faint]")
            convolve_sigma_km_s = 0.0
        convolve_sigma_km_s *= u.km / u.s
        # read data
        table_data = np.genfromtxt(filename)
        wave = table_data[:, wave_column] * (1 + redshift) * Unit(wave_unit)
        if not np.all(np.diff(wave.value) > 0):
            raise_ValueError(f"Wavelength array {wave=} is not sorted!")
        flux = table_data[:, flux_column]
        spectrum = {
            "type": spectrum_type,
            "wave": wave,
            "flux": flux,
            "flux_type": flux_type,
            "convolve_sigma_km_s": convolve_sigma_km_s,
            "plot_title": os.path.basename(filename),
        }
    elif spectrum_type == "constant-flux":
        spectrum = {"type": spectrum_type}
    else:
        spectrum = None  # avoid PyCharm warning (not aware of raise ValueError)
        raise_ValueError(f"Unexpected {spectrum_type=} in file {scene_fname}")

    return spectrum
