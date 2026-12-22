#
# Copyright 2008-2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

import numpy
import pytest

from numina.array.cosmetics import HIGH_SIGMA, LOW_SIGMA, ccdmask, comp_ratio, cosmetics
from numina.array.dqflags import DQFlag


def noisy_flat(shape, seed):
    rng = numpy.random.default_rng(seed)
    return rng.normal(1.0, 0.01, size=shape)


def test_cosmetics_flat2_None():
    flat1 = numpy.ones((20, 20))
    mascara = cosmetics(flat1)
    assert not bool(mascara.all())


def test_cosmetics_no_mask():
    flat1 = numpy.ones((20, 20))
    flat2 = flat1
    mascara = cosmetics(flat1, flat2)
    assert not mascara.all()


def test_cosmetics_mask():
    flat1 = numpy.ones((2, 2))
    flat2 = flat1
    mask = numpy.zeros((2, 2), dtype="int")
    mascara = cosmetics(flat1, flat2, mask)
    assert not mascara.all()


def test_cosmetics_mask_2():
    size = 200
    flat1 = numpy.ones((size, size))
    flat1[0:100, 0] = 0
    flat2 = flat1
    mask = numpy.zeros((size, size), dtype="int")
    mask[0:10, 0] = 1
    mascara = cosmetics(flat1, flat2, mask)
    expected_mask = numpy.zeros((size, size), dtype="int")
    expected_mask[0:100, 0] = 1
    expected_mask = expected_mask.astype("bool")
    assert mascara.all() == expected_mask.all()


def test_ccdmask_flat2_None():
    flat1 = noisy_flat((20, 20), seed=1)
    bpm2 = ccdmask(flat1)
    assert not bpm2[1].all()


@pytest.mark.parametrize("with_mask", [False, True])
def test_ccdmask(with_mask):
    flat1 = noisy_flat((2000, 2000), seed=1)
    flat1[0:100, 0] = 0
    flat2 = noisy_flat((2000, 2000), seed=2)
    mask = numpy.zeros((2000, 2000), dtype="int") if with_mask else None
    ratio, bpm, sigma = ccdmask(flat1, flat2, mask, mode="full")
    assert bpm.sum() == 100
    assert bpm[0:100, 0].all()
    assert numpy.isfinite(ratio).all()
    assert sigma.min() > 0


def test_ccdmask_mask():
    flat1 = noisy_flat((2000, 2000), seed=1)
    flat1[0:100, 0] = 0
    flat2 = noisy_flat((2000, 2000), seed=2)
    mask = numpy.zeros((2000, 2000), dtype="int")
    mask[0:10, 1] = 1
    ratio, bpm, sigma = ccdmask(flat1, flat2, mask, mode="full")
    assert bpm.sum() == 110
    assert bpm[0:100, 0].all()
    assert bpm[0:10, 1].all()


def test_ccdmask_region():
    flat1 = noisy_flat((200, 200), seed=1)
    flat1[0:10, 0] = 0
    flat2 = noisy_flat((200, 200), seed=2)
    ratio, bpm, sigma = ccdmask(flat1, flat2)
    assert bpm.sum() == 10
    assert bpm[0:10, 0].all()


def test_ccdmask_hot_and_dead():
    """Hot and dead pixels have different values, the flags HOT and DEAD (numina#243)"""
    flat1 = noisy_flat((200, 200), seed=1)
    flat2 = noisy_flat((200, 200), seed=2)
    flat2[5, 5] = 2.0
    flat2[7, 7] = 0.5
    ratio, bpm, sigma = ccdmask(flat1, flat2, mode="full")
    assert bpm[5, 5] == DQFlag.HOT
    assert bpm[7, 7] == DQFlag.DEAD
    assert numpy.count_nonzero(bpm) == 2


def test_ccdmask_input_flags():
    """Pixels of the input mask keep their values, hot ones get a high ratio"""
    flat1 = noisy_flat((200, 200), seed=1)
    flat2 = noisy_flat((200, 200), seed=2)
    mask = numpy.zeros((200, 200), dtype="int")
    mask[1, 1] = DQFlag.HOT
    mask[2, 2] = DQFlag.DEAD
    mask[3, 3] = DQFlag.WARM
    ratio, bpm, sigma = ccdmask(flat1, flat2, mask, mode="full")
    assert ratio[1, 1] == HIGH_SIGMA
    assert ratio[2, 2] == LOW_SIGMA
    assert (bpm[1, 1], bpm[2, 2], bpm[3, 3]) == (DQFlag.HOT, DQFlag.DEAD, DQFlag.WARM)


def test_comp_ratio_any_flag():
    """Any nonzero value of the mask makes the pixel invalid, not only 1"""
    img = numpy.ones((3, 3))
    mask = numpy.zeros((3, 3), dtype="int")
    mask[0, 0] = DQFlag.HOT
    mask[1, 1] = DQFlag.DEAD
    ratio, invalid = comp_ratio(img, img, mask)
    assert invalid[0, 0] and invalid[1, 1]
    assert numpy.count_nonzero(invalid) == 2
