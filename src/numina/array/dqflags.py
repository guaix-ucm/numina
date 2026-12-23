#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

"""Flags of the quality of the pixels

A mask of pixel quality is an integer image where each pixel is the OR
of the flags of :class:`DQFlag` that apply to it, 0 for a good pixel.
The flags describe the defect; each step of a reduction chooses which
flags it treats (for example, which pixels it interpolates), and which
it only keeps as marks.

The bad pixel masks of the detectors (dead, low response, hot... pixels)
use the first flags, the masks of each image (saturation, cosmic rays)
the last ones.
"""

import enum


class DQFlag(enum.IntFlag):
    """Flags of the quality of a pixel"""

    GOOD = 0
    #: No response
    DEAD = 1
    #: Response much lower than the neighbours, not corrected by a flat field
    LOWRESP = 2
    #: High dark current
    HOT = 4
    #: Response somewhat lower than the neighbours, corrected by a flat field
    REDUCED = 8
    #: Dark current above the normal pixels, below the hot ones
    WARM = 16
    #: Charge trap
    TRAP = 32
    #: Unstable value (random telegraph noise)
    UNSTABLE = 64
    #: Saturated, in one image
    SATURATED = 128
    #: Cosmic ray, in one image
    COSMIC = 256


#: All the flags
ALL = DQFlag(sum(flag.value for flag in DQFlag))

#: Flags of the defects of the detector, in the bad pixel masks
DETECTOR_FLAGS = (
    DQFlag.DEAD | DQFlag.LOWRESP | DQFlag.HOT | DQFlag.REDUCED | DQFlag.WARM | DQFlag.TRAP | DQFlag.UNSTABLE
)

#: Flags of the pixels of each image, not of the detector
IMAGE_FLAGS = DQFlag.SATURATED | DQFlag.COSMIC


def flag_names(value):
    """The names of the flags set in `value`, in the order of their bits

    Bits that are not flags of :class:`DQFlag` are not included, see
    :func:`unknown_bits`.
    """
    value = int(value)
    return [str(flag.name) for flag in DQFlag if flag.value and value & flag.value]


def unknown_bits(value):
    """The bits of `value` that are not flags of :class:`DQFlag`"""
    return int(value) & ~int(ALL)


def flags_table():
    """A mapping from the name of each flag to its value, without GOOD"""
    return {flag.name: flag.value for flag in DQFlag if flag.value}
