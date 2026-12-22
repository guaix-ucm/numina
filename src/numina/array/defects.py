#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of Numina
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

"""Tables of the defects of a detector, with their dates

A table of defects describes a bad pixel mask as a list of rectangular
regions of pixels. Each region has the flags of :class:`numina.array.dqflags.DQFlag`
of its defects and the dates between which they apply. The mask of an
image is the OR of the regions valid on its date, see :meth:`DefectTable.mask`.

A pixel that changes its kind of defect has a region for each kind,
for example low response since one date and dead since a later one, and
a defect that disappears has the date on which it stops.

In an ECSV file, the table has the columns:

``row_start``, ``row_end``, ``col_start``, ``col_end``
    The rows and columns of the region, counted from 0, both ends
    included.
``flags``
    The flags of the region (OR of the values of ``DQFlag``), only flags
    of the defects of the detector (``DETECTOR_FLAGS``): the flags of
    each image, SATURATED and COSMIC, are not accepted.
``valid_from``, ``valid_to``
    ISO 8601 dates. The region applies from ``valid_from``, included,
    to ``valid_to``, excluded. An empty value means no limit.
``comment``
    Optional, a description of the region.

and the meta has ``shape``, the shape of the image of the mask (rows,
columns), and, as the other calibration files, the envelope of numina
(``uuid``, ``profile``...).

The script ``numina-defects-mask`` writes the mask of a table on a date in
a FITS file, to display it (with ds9, for example) or to use it as a mask
without dates.
"""

import argparse
import datetime
import os
import sys
import typing
import uuid

import numpy

from numina.array.dqflags import ALL, IMAGE_FLAGS, DQFlag, flag_names, unknown_bits

#: Columns that the table must have
REQUIRED_COLUMNS = ("row_start", "row_end", "col_start", "col_end", "flags", "valid_from", "valid_to")


class Region(typing.NamedTuple):
    """A rectangular region of pixels with defects, both ends included"""

    row_start: int
    row_end: int
    col_start: int
    col_end: int
    flags: int
    valid_from: typing.Optional[datetime.datetime] = None
    valid_to: typing.Optional[datetime.datetime] = None
    comment: str = ""

    def valid(self, date):
        """True if the region applies on `date`"""
        if self.valid_from is not None and date < self.valid_from:
            return False
        if self.valid_to is not None and date >= self.valid_to:
            return False
        return True

    @property
    def dated(self):
        """True if the region has a date of start or of end"""
        return self.valid_from is not None or self.valid_to is not None


def parse_date(value):
    """Convert `value` to a naive datetime in UTC, None if it is empty

    `value` may be a datetime, a date, or an ISO 8601 string. A date
    without time is the start of the day.
    """
    if value is None or numpy.ma.is_masked(value):
        return None
    if isinstance(value, datetime.datetime):
        date = value
    elif isinstance(value, datetime.date):
        date = datetime.datetime(value.year, value.month, value.day)
    else:
        text = str(value).strip()
        if not text:
            return None
        date = datetime.datetime.fromisoformat(text)
    if date.tzinfo is not None:
        date = date.astimezone(datetime.UTC).replace(tzinfo=None)
    return date


class DefectTable:
    """A table of the defects of a detector, with their dates

    Parameters
    ----------
    regions : list of Region
    shape : tuple of int
        Shape of the image of the mask (rows, columns).
    uuid : str, optional
        Identifier of the table.
    profile : str, optional
        Identifier of the profile of the instrument the table belongs to.
    meta : dict, optional
        Other metadata.
    source : str, optional
        Where the table was read from, used in the messages.

    Raises
    ------
    ValueError
        If a region is outside the image, has its ends reversed, has no
        flags or flags that are not in ``DQFlag``, or ends before it starts.
    """

    def __init__(self, regions, shape, uuid=None, profile=None, meta=None, source=None):
        self.shape = tuple(int(n) for n in shape)
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError(f"{source or 'table of defects'}: shape must be two positive numbers, not {shape}")
        self.uuid = uuid
        self.profile = profile
        self.meta = dict(meta or {})
        self.source = source
        self._regions = [self._check(idx, region) for idx, region in enumerate(regions)]
        self._cache = {}

    def _check(self, idx, region):
        """Check a region, return it"""
        where = f"{self.source or 'table of defects'}, region {idx}"
        nrows, ncols = self.shape
        if not 0 <= region.row_start <= region.row_end < nrows:
            raise ValueError(f"{where}: rows {region.row_start}-{region.row_end} outside 0-{nrows - 1}")
        if not 0 <= region.col_start <= region.col_end < ncols:
            raise ValueError(f"{where}: columns {region.col_start}-{region.col_end} outside 0-{ncols - 1}")
        if region.flags <= 0:
            raise ValueError(f"{where}: no flags")
        if unknown_bits(region.flags):
            raise ValueError(f"{where}: flags {region.flags} have bits that are not defined")
        if region.flags & IMAGE_FLAGS:
            names = ", ".join(flag_names(region.flags & IMAGE_FLAGS))
            raise ValueError(f"{where}: {names} are flags of each image, not defects of the detector")
        if region.valid_from is not None and region.valid_to is not None and region.valid_to <= region.valid_from:
            raise ValueError(f"{where}: ends ({region.valid_to}) before it starts ({region.valid_from})")
        return region

    @classmethod
    def from_ecsv(cls, path):
        """Read the table from the ECSV file `path`, see the module documentation"""
        from astropy.table import Table

        source = os.fspath(path)
        table = Table.read(source, format="ascii.ecsv")
        missing = [name for name in REQUIRED_COLUMNS if name not in table.colnames]
        if missing:
            raise ValueError(f"{source}: the table of defects has no columns {', '.join(missing)}")
        meta = dict(table.meta)
        if "shape" not in meta:
            raise ValueError(f"{source}: the meta of the table of defects has no shape")
        has_comment = "comment" in table.colnames
        regions = []
        for row in table:
            comment = row["comment"] if has_comment else ""
            regions.append(
                Region(
                    int(row["row_start"]),
                    int(row["row_end"]),
                    int(row["col_start"]),
                    int(row["col_end"]),
                    int(row["flags"]),
                    parse_date(row["valid_from"]),
                    parse_date(row["valid_to"]),
                    "" if numpy.ma.is_masked(comment) else str(comment),
                )
            )
        return cls(regions, meta["shape"], uuid=meta.get("uuid"), profile=meta.get("profile"), meta=meta, source=source)

    def __len__(self):
        return len(self._regions)

    def __repr__(self):
        return f"DefectTable(regions={len(self)}, shape={self.shape}, uuid={self.uuid!r})"

    @property
    def dated(self):
        """True if some region has a date of start or of end"""
        return any(region.dated for region in self._regions)

    def _selected(self, date):
        """The indices of the regions valid on `date`"""
        if date is None:
            if self.dated:
                raise ValueError(f"{self.source or 'table of defects'}: the regions have dates, a date is needed")
            return tuple(range(len(self._regions)))
        date = parse_date(date)
        return tuple(idx for idx, region in enumerate(self._regions) if region.valid(date))

    def regions(self, date=None):
        """The regions valid on `date`

        `date` may be None only if no region has dates.

        Raises
        ------
        ValueError
            If `date` is None and some region has dates.
        """
        return [self._regions[idx] for idx in self._selected(date)]

    def mask(self, date=None, flags=ALL):
        """The mask on `date`: an image of the OR of the flags of the valid regions

        Parameters
        ----------
        date : datetime or str, optional
            Date of the image. It may be None only if no region has dates.
        flags : int
            Only these flags are set in the mask.

        Returns
        -------
        numpy.ndarray
            A uint16 image with the shape of the table. Do not modify it,
            the same array is returned for the dates with the same regions.
        """
        selected = self._selected(date)
        key = (selected, int(flags))
        if key not in self._cache:
            mask = numpy.zeros(self.shape, dtype="uint16")
            for idx in selected:
                region = self._regions[idx]
                value = region.flags & int(flags)
                if value:
                    rows = slice(region.row_start, region.row_end + 1)
                    cols = slice(region.col_start, region.col_end + 1)
                    mask[rows, cols] |= numpy.uint16(value)
            mask.setflags(write=False)
            self._cache[key] = mask
        return self._cache[key]


def mask_hdu(table, date=None, flags=ALL):
    """The mask of `table` on `date` as a FITS primary HDU

    The data are 16 bit integers with the flags of :class:`DQFlag`. The
    header has a new ``UUID``, ``INSTRUME`` and ``INSCONF`` from the
    table, and the table, the date and the flags used.
    """
    from astropy.io import fits

    date = parse_date(date)
    mask = table.mask(date, flags=flags)
    hdu = fits.PrimaryHDU(mask.astype("int16"))
    hdr = hdu.header
    if table.meta.get("instrument"):
        hdr["INSTRUME"] = table.meta["instrument"]
    if table.profile:
        hdr["INSCONF"] = (table.profile, "Profile of the instrument")
    hdr["UUID"] = (str(uuid.uuid4()), "Identifier of this mask")
    if table.uuid:
        hdr["DQTABLE"] = (table.uuid, "UUID of the table of defects")
    hdr["DQDATE"] = (date.isoformat() if date is not None else "none", "Date of the mask")
    hdr["DQFLAGS"] = (int(flags), "Flags of the table included in the mask")
    if table.source:
        hdr["history"] = f"Mask of the table of defects {os.path.basename(table.source)}"
    for flag in DQFlag:
        if flag.value:
            hdr["comment"] = f"pixel value with flag {flag.name}: {flag.value}"
    return hdu


def _parse_flags(text):
    """Flags given as an integer or as names separated by commas, DEAD,HOT"""
    text = text.strip()
    if text.isdigit():
        value = int(text)
    else:
        value = 0
        for name in text.split(","):
            name = name.strip().upper()
            if name not in DQFlag.__members__:
                raise argparse.ArgumentTypeError(f"unknown flag {name}, the flags are {', '.join(flag_names(ALL))}")
            value |= DQFlag[name].value
    if unknown_bits(value):
        raise argparse.ArgumentTypeError(f"{value} has bits that are not flags of DQFlag")
    return value


def main(args=None):
    """Write the mask of a table of defects on a date in a FITS file"""
    parser = argparse.ArgumentParser(
        prog="numina-defects-mask",
        description="Write the mask of a table of defects (ECSV) on a date in a FITS file, with the flags of DQFlag",
    )
    parser.add_argument("table", help="table of defects, ECSV")
    parser.add_argument("outfile", help="output FITS file")
    when = parser.add_mutually_exclusive_group()
    when.add_argument("--date", help="date of the mask, ISO 8601 (needed if the regions of the table have dates)")
    when.add_argument("--image", help="FITS image, the date of the mask is its DATE-OBS")
    parser.add_argument(
        "--flags",
        type=_parse_flags,
        default=int(ALL),
        help="flags included in the mask, an integer or names separated by commas (DEAD,HOT); default: all",
    )
    parser.add_argument("--overwrite", action="store_true", help="overwrite the output file")
    args = parser.parse_args(args)

    table = DefectTable.from_ecsv(args.table)
    date = args.date
    if args.image:
        from astropy.io import fits

        date = fits.getheader(args.image).get("DATE-OBS")
        if date is None:
            parser.error(f"{args.image} has no DATE-OBS")
    if date is None and table.dated:
        parser.error("the regions of the table have dates, give --date or --image")
    try:
        hdu = mask_hdu(table, date, flags=args.flags)
    except ValueError as err:
        parser.error(str(err))
    hdu.writeto(args.outfile, overwrite=args.overwrite)

    mask = hdu.data
    when_text = f"on {hdu.header['DQDATE']}" if date is not None else "without date"
    print(f"{args.outfile}: mask of {os.path.basename(args.table)} {when_text}, {numpy.count_nonzero(mask)} pixels")
    for flag in DQFlag:
        if flag.value:
            count = numpy.count_nonzero(mask & flag.value)
            if count:
                print(f"  {flag.name} ({flag.value}): {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
