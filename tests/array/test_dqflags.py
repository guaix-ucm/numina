"""Flags of the quality of the pixels"""

from numina.array.dqflags import ALL, DETECTOR_FLAGS, IMAGE_FLAGS, DQFlag, flag_names, flags_table, unknown_bits


def test_values():
    """The flags of the bad pixel masks keep their values (stored in the calibration files)"""
    assert DQFlag.GOOD == 0
    assert DQFlag.DEAD == 1
    assert DQFlag.LOWRESP == 2
    assert DQFlag.HOT == 4
    assert DQFlag.REDUCED == 8
    assert DQFlag.WARM == 16
    assert DQFlag.TRAP == 32
    assert DQFlag.UNSTABLE == 64
    assert DQFlag.SATURATED == 128
    assert DQFlag.COSMIC == 256


def test_all():
    assert int(ALL) == 511
    for flag in DQFlag:
        assert ALL & flag == flag


def test_flag_names():
    assert flag_names(0) == []
    assert flag_names(DQFlag.REDUCED | DQFlag.WARM) == ["REDUCED", "WARM"]
    assert flag_names(1024 + 4) == ["HOT"]


def test_unknown_bits():
    assert unknown_bits(511) == 0
    assert unknown_bits(1024 + 1) == 1024


def test_flags_table():
    table = flags_table()
    assert "GOOD" not in table
    assert table["DEAD"] == 1
    assert len(table) == 9


def test_detector_and_image_flags():
    """The flags are of the detector or of each image, not both"""
    assert DETECTOR_FLAGS & IMAGE_FLAGS == 0
    assert DETECTOR_FLAGS | IMAGE_FLAGS == ALL
