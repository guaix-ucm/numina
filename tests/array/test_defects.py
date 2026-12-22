"""Tables of the defects of a detector"""

import datetime

import numpy
import pytest
from astropy.table import Table

from numina.array.defects import DefectTable, Region, parse_date
from numina.array.dqflags import DQFlag

SHAPE = (10, 8)


def write_table(path, rows, shape=SHAPE, comment=True, **meta):
    names = ["row_start", "row_end", "col_start", "col_end", "flags", "valid_from", "valid_to"]
    columns = [[row[idx] for row in rows] for idx in range(len(names))]
    dtypes = [int] * 5 + [str, str]
    if comment:
        names.append("comment")
        columns.append([f"region {idx}" for idx in range(len(rows))])
        dtypes.append(str)
    table = Table(columns, names=names, dtype=dtypes)
    table.meta["envelope"] = 1
    table.meta["type"] = "MasterBPM"
    table.meta["format"] = 2
    table.meta["uuid"] = "4b0f3a52-2f7c-4d11-9a4a-1f2a3b4c5d6e"
    table.meta["shape"] = list(shape)
    table.meta.update(meta)
    table.write(path, format="ascii.ecsv")
    return path


def test_parse_date():
    assert parse_date(None) is None
    assert parse_date("") is None
    assert parse_date("2020-03-02") == datetime.datetime(2020, 3, 2)
    assert parse_date("2020-03-02T12:30:00") == datetime.datetime(2020, 3, 2, 12, 30)
    assert parse_date("2020-03-02T12:30:00+01:00") == datetime.datetime(2020, 3, 2, 11, 30)
    assert parse_date(datetime.date(2020, 3, 2)) == datetime.datetime(2020, 3, 2)


def test_from_ecsv(tmp_path):
    path = write_table(tmp_path / "bpm.ecsv", [(2, 4, 3, 3, 1, "", ""), (6, 6, 1, 2, 4, "2020-01-01", "")])
    table = DefectTable.from_ecsv(path)
    assert len(table) == 2
    assert table.shape == SHAPE
    assert table.uuid == "4b0f3a52-2f7c-4d11-9a4a-1f2a3b4c5d6e"
    assert table.dated
    first = table.regions("2019-06-01")
    assert first == [Region(2, 4, 3, 3, 1, None, None, "region 0")]


def test_from_ecsv_without_comment(tmp_path):
    path = write_table(tmp_path / "bpm.ecsv", [(2, 4, 3, 3, 1, "", "")], comment=False)
    table = DefectTable.from_ecsv(path)
    assert table.regions()[0].comment == ""


def test_mask_without_dates():
    table = DefectTable([Region(2, 4, 3, 3, DQFlag.DEAD), Region(0, 0, 0, 1, DQFlag.WARM)], SHAPE)
    mask = table.mask()
    assert mask.dtype == numpy.uint16
    assert mask.shape == SHAPE
    assert numpy.count_nonzero(mask) == 5
    assert (mask[2:5, 3] == 1).all()
    assert (mask[0, 0:2] == 16).all()
    # only some flags
    assert numpy.count_nonzero(table.mask(flags=DQFlag.WARM)) == 2


def test_mask_dates():
    """valid_from is included, valid_to excluded"""
    region = Region(1, 1, 1, 1, DQFlag.HOT, datetime.datetime(2020, 3, 1), datetime.datetime(2022, 1, 15))
    table = DefectTable([region], SHAPE)
    assert table.mask("2020-02-29T23:59:59")[1, 1] == 0
    assert table.mask("2020-03-01")[1, 1] == 4
    assert table.mask("2022-01-14T23:59:59")[1, 1] == 4
    assert table.mask("2022-01-15")[1, 1] == 0


def test_pixel_changes_kind():
    """Low response first, dead later: two regions, the flags of both after the second date"""
    table = DefectTable(
        [
            Region(3, 3, 4, 4, DQFlag.LOWRESP, datetime.datetime(2020, 5, 1)),
            Region(3, 3, 4, 4, DQFlag.DEAD, datetime.datetime(2023, 10, 1)),
        ],
        SHAPE,
    )
    assert table.mask(datetime.datetime(2019, 1, 1))[3, 4] == 0
    assert table.mask(datetime.datetime(2021, 1, 1))[3, 4] == DQFlag.LOWRESP
    assert table.mask(datetime.datetime(2024, 1, 1))[3, 4] == DQFlag.LOWRESP | DQFlag.DEAD


def test_overlapping_regions():
    table = DefectTable([Region(0, 5, 2, 2, DQFlag.DEAD), Region(3, 3, 0, 7, DQFlag.REDUCED)], SHAPE)
    mask = table.mask()
    assert mask[3, 2] == DQFlag.DEAD | DQFlag.REDUCED
    assert mask[3, 5] == DQFlag.REDUCED


def test_mask_cache_read_only():
    table = DefectTable([Region(1, 1, 1, 1, DQFlag.HOT, datetime.datetime(2020, 3, 1))], SHAPE)
    first = table.mask("2021-01-01")
    assert table.mask("2022-01-01") is first
    with pytest.raises(ValueError):
        first[0, 0] = 1


def test_date_needed():
    table = DefectTable([Region(1, 1, 1, 1, DQFlag.HOT, datetime.datetime(2020, 3, 1))], SHAPE)
    with pytest.raises(ValueError, match="a date is needed"):
        table.mask()


@pytest.mark.parametrize(
    "region, message",
    [
        (Region(8, 10, 0, 0, 1), "rows 8-10 outside 0-9"),
        (Region(5, 4, 0, 0, 1), "rows 5-4"),
        (Region(0, 0, 0, 8, 1), "columns 0-8 outside 0-7"),
        (Region(0, 0, 0, 0, 0), "no flags"),
        (Region(0, 0, 0, 0, 1024), "not defined"),
        (Region(0, 0, 0, 0, DQFlag.COSMIC), "COSMIC are flags of each image"),
        (Region(0, 0, 0, 0, DQFlag.DEAD | DQFlag.SATURATED), "SATURATED are flags of each image"),
        (Region(0, 0, 0, 0, 1, datetime.datetime(2021, 1, 1), datetime.datetime(2020, 1, 1)), "before it starts"),
    ],
)
def test_invalid_region(region, message):
    with pytest.raises(ValueError, match=message):
        DefectTable([region], SHAPE)


def test_missing_columns(tmp_path):
    path = tmp_path / "bad.ecsv"
    Table([[1], [2]], names=["row_start", "row_end"], meta={"shape": [10, 8]}).write(path, format="ascii.ecsv")
    with pytest.raises(ValueError, match="no columns col_start, col_end, flags, valid_from, valid_to"):
        DefectTable.from_ecsv(path)


def test_missing_shape(tmp_path):
    path = write_table(tmp_path / "bpm.ecsv", [(2, 4, 3, 3, 1, "", "")])
    table = Table.read(path, format="ascii.ecsv")
    del table.meta["shape"]
    table.write(path, format="ascii.ecsv", overwrite=True)
    with pytest.raises(ValueError, match="has no shape"):
        DefectTable.from_ecsv(path)


def test_main_dated(tmp_path, capsys):
    """The mask of the date, with the flags of the regions, and the header"""
    from astropy.io import fits

    from numina.array.defects import main

    table = write_table(
        tmp_path / "bpm.ecsv",
        [(2, 4, 3, 3, 1, "", ""), (6, 6, 1, 2, 4, "2020-01-01", ""), (0, 0, 0, 0, 8, "", "2019-01-01")],
        profile="ca3558e3-e50d-4bbc-86bd-da50a0998a48",
        instrument="TEST1",
    )
    out = tmp_path / "mask.fits"
    assert main([str(table), str(out), "--date", "2021-05-01T22:00:00"]) == 0

    with fits.open(out) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
    assert data.dtype.kind == "i" and data.dtype.itemsize == 2
    assert numpy.count_nonzero(data) == 5
    assert (data[2:5, 3] == 1).all() and (data[6, 1:3] == 4).all()
    assert hdr["DQTABLE"] == "4b0f3a52-2f7c-4d11-9a4a-1f2a3b4c5d6e"
    assert hdr["DQDATE"] == "2021-05-01T22:00:00"
    assert hdr["INSCONF"] == "ca3558e3-e50d-4bbc-86bd-da50a0998a48"
    assert hdr["INSTRUME"] == "TEST1"
    assert "DEAD (1): 3" in capsys.readouterr().out


def test_main_image_date_and_flags(tmp_path):
    from astropy.io import fits

    from numina.array.defects import main

    table = write_table(tmp_path / "bpm.ecsv", [(2, 4, 3, 3, 1, "", ""), (6, 6, 1, 2, 4, "2020-01-01", "")])
    image = tmp_path / "image.fits"
    hdu = fits.PrimaryHDU(numpy.zeros(SHAPE))
    hdu.header["DATE-OBS"] = "2019-06-01T00:00:00"
    hdu.writeto(image)
    out = tmp_path / "mask.fits"
    main([str(table), str(out), "--image", str(image), "--flags", "DEAD,HOT"])
    assert numpy.count_nonzero(fits.getdata(out)) == 3

    main([str(table), str(out), "--date", "2021-01-01", "--flags", "4", "--overwrite"])
    assert numpy.count_nonzero(fits.getdata(out)) == 2


def test_main_needs_date(tmp_path, capsys):
    from numina.array.defects import main

    table = write_table(tmp_path / "bpm.ecsv", [(6, 6, 1, 2, 4, "2020-01-01", "")])
    with pytest.raises(SystemExit):
        main([str(table), str(tmp_path / "mask.fits")])
    assert "give --date or --image" in capsys.readouterr().err


def test_main_unknown_flag(tmp_path, capsys):
    from numina.array.defects import main

    table = write_table(tmp_path / "bpm.ecsv", [(6, 6, 1, 2, 4, "", "")])
    with pytest.raises(SystemExit):
        main([str(table), str(tmp_path / "mask.fits"), "--flags", "DEAD,BROKEN"])
    assert "unknown flag BROKEN" in capsys.readouterr().err
