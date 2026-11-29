# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes as ct
import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from osgeo import gdal

import numpy as np

import cugeo.raster
from cugeo.raster.io.sentinel2 import Sentinel2Band, Sentinel2Conversion, Sentinel2Product, Sentinel2Radiometry, Sentinel2SourceOffset, Sentinel2SourceOffsetState
from cugeo.raster.io import sentinel2
from cugeo.raster.io.jpeg2000 import Jpeg2000Source


ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/data/sentinel2_safe"
BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
NATIVE = {"B02": 10, "B03": 10, "B04": 10, "B08": 10, "B01": 60, "B09": 60, "B10": 60}


def _dirty_error():
    error = sentinel2._core._error()
    error.code = 255
    error.message = b"\xff" * 511
    return error


def _write_safe(root: pathlib.Path, level: str, images: dict[str, str | None]) -> pathlib.Path:
    """Write a compact synthetic SAFE; ``images`` maps stems to fixture names or None."""
    short = level[1:]
    root.mkdir(parents=True)
    references = []
    for stem, fixture in images.items():
        references.append(f"<IMAGE_FILE>GRANULE/G/IMG_DATA/{stem}</IMAGE_FILE>")
        if fixture is not None:
            target = root / "GRANULE/G/IMG_DATA" / f"{stem}.jp2"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(FIXTURES / fixture, target)
    if level == "L1C":
        radiometry = "<QUANTIFICATION_VALUE>10000</QUANTIFICATION_VALUE><Radiometric_Offset_List>"
        radiometry += "".join(
            f'<RADIO_ADD_OFFSET band_id="{i}">-1000</RADIO_ADD_OFFSET>' for i in range(13)
        )
        radiometry += "</Radiometric_Offset_List>"
    else:
        radiometry = (
            "<QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE>10000"
            "</BOA_QUANTIFICATION_VALUE></QUANTIFICATION_VALUES_LIST><BOA_ADD_OFFSET_VALUES_LIST>"
        )
        radiometry += "".join(
            f'<BOA_ADD_OFFSET band_id="{i}">-1000</BOA_ADD_OFFSET>' for i in range(13)
        )
        radiometry += "</BOA_ADD_OFFSET_VALUES_LIST>"
    spectral = "".join(
        f'<Spectral_Information bandId="{i}" physicalBand="{name.replace("B0", "B")}">'
        f"<RESOLUTION>{NATIVE.get(name, 20)}</RESOLUTION></Spectral_Information>"
        for i, name in enumerate(BANDS)
    )
    (root / f"MTD_MSIL{short}.xml").write_text(
        f'<n1:Level-{short}_User_Product xmlns:n1="https://example.invalid/psd">'
        f"<n1:General_Info><Product_Info><PRODUCT_TYPE>S2MSI{short}</PRODUCT_TYPE>"
        f"<PROCESSING_LEVEL>Level-{short}</PROCESSING_LEVEL>"
        "<PROCESSING_BASELINE>05.10</PROCESSING_BASELINE><Product_Organisation><Granule_List>"
        f'<Granule granuleIdentifier="S2_TL" imageFormat="JPEG2000">{"".join(references)}'
        "</Granule></Granule_List></Product_Organisation></Product_Info>"
        "<Product_Image_Characteristics><Special_Values><SPECIAL_VALUE_TEXT>NODATA"
        "</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>"
        f"{radiometry}<Spectral_Information_List>{spectral}</Spectral_Information_List>"
        f"</Product_Image_Characteristics></n1:General_Info></n1:Level-{short}_User_Product>"
    )
    grids = "".join(
        f'<Size resolution="{r}"><NROWS>{6 * 10 // r}</NROWS><NCOLS>{12 * 10 // r}</NCOLS></Size>'
        f'<Geoposition resolution="{r}"><ULX>300000</ULX><ULY>4700040</ULY>'
        f"<XDIM>{r}</XDIM><YDIM>-{r}</YDIM></Geoposition>"
        for r in (10, 20, 60)
    )
    (root / "GRANULE/G").mkdir(parents=True, exist_ok=True)
    (root / "GRANULE/G/MTD_TL.xml").write_text(
        f'<n1:Level-{short}_Tile_ID xmlns:n1="https://example.invalid/tile"><n1:Geometric_Info>'
        f"<Tile_Geocoding><HORIZONTAL_CS_CODE>EPSG:32619</HORIZONTAL_CS_CODE>{grids}"
        f"</Tile_Geocoding></n1:Geometric_Info></n1:Level-{short}_Tile_ID>"
    )
    return root


def _size(key, width, height):
    return f'<Size resolution="{key}"><NROWS>{height}</NROWS><NCOLS>{width}</NCOLS></Size>'


def _position(key, x, y, pixel_size=10):
    return (f'<Geoposition resolution="{key}"><ULX>{x}</ULX><ULY>{y}</ULY>'
            f'<XDIM>{pixel_size}</XDIM><YDIM>-{pixel_size}</YDIM></Geoposition>')


class Sentinel2GridTests(unittest.TestCase):
    """Merge-tier grid comparisons against the pinned SAFE driver."""

    @classmethod
    def setUpClass(cls):
        if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
            raise RuntimeError("Sentinel-2 grid comparisons require GDAL 3.8.4")
        gdal.UseExceptions()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = pathlib.Path(directory.name)

    def product(self, level, records, width=12, height=6, embedded=False):
        root = self.directory / f"{level}.SAFE"
        if root.exists():
            shutil.rmtree(root)
        stem = "T_B02" if level == "L1C" else "R10m/G_B02_10m"
        _write_safe(root, level, {stem: "band_10m.jp2" if embedded else "band_10m_plain.jp2"})
        metadata = root / f"MTD_MSI{level}.xml"
        metadata.write_text(metadata.read_text().replace(
            "<Product_Organisation>",
            f"<PRODUCT_URI>S2A_MSI{level}_SYNTHETIC.SAFE</PRODUCT_URI>"
            "<Query_Options><PRODUCT_FORMAT>SAFE_COMPACT</PRODUCT_FORMAT>"
            "<Band_List><BAND_NAME>B2</BAND_NAME></Band_List></Query_Options>"
            "<Product_Organisation>"))
        tile = root / "GRANULE/G/MTD_TL.xml"
        tree = ET.parse(tile)
        coding = tree.find("./{*}Geometric_Info/Tile_Geocoding")
        for record in list(coding):
            if record.tag in ("Size", "Geoposition"):
                coding.remove(record)
        for record in records:
            coding.append(ET.fromstring(record))
        tree.write(tile, encoding="utf-8", xml_declaration=True)
        if (width, height) != (12, 6):
            asset = root / "GRANULE/G/IMG_DATA" / f"{stem}.jp2"
            dataset = gdal.Translate(str(asset), str(FIXTURES / "band_10m_plain.jp2"),
                                     format="JP2OpenJPEG", width=width, height=height,
                                     creationOptions=["REVERSIBLE=YES"])
            self.assertIsNotNone(dataset)
            dataset = None
        return root

    def compare(self, level, records, width=12, height=6):
        root = self.product(level, records, width, height)
        stem = "T_B02" if level == "L1C" else "R10m/G_B02_10m"
        plain = gdal.Open(str(root / "GRANULE/G/IMG_DATA" / f"{stem}.jp2"))
        self.assertIsNone(plain.GetSpatialRef())
        self.assertIsNone(plain.GetGeoTransform(can_return_null=True))
        plain = None
        metadata = root / f"MTD_MSI{level}.xml"
        oracle = gdal.Open(f"SENTINEL2_{level}:{metadata}:10m:EPSG_32619")
        self.assertIsNotNone(oracle)
        with cugeo.raster.open(root) as product, product.open_band("B02") as reader:
            self.assertEqual((reader.width, reader.height),
                             (oracle.RasterXSize, oracle.RasterYSize))
            self.assertEqual(reader.transform.to_gdal(), oracle.GetGeoTransform())
            self.assertEqual(reader.crs.to_epsg(), int(oracle.GetSpatialRef().GetAuthorityCode(None)))
        oracle = None

    def test_numeric_resolution_keys_match(self):
        for level in ("L1C", "L2A"):
            for size_key, position_key in (
                ("010", "10"), ("10", "+010"), (" +010 ", "010"),
                ("&#x9;+010&#xD;&#xA;", "10"), ("10", "&#x9;+010&#xD;&#xA;"),
            ):
                with self.subTest(level=level, size=size_key, position=position_key):
                    self.compare(level, [_size(size_key, 12, 6),
                                         _position(position_key, 300000, 4700040)])

    def test_duplicate_grids_match_gdal_in_both_orders(self):
        for level in ("L1C", "L2A"):
            for kind in ("Size", "Geoposition", "both"):
                for conflicting in (False, True):
                    for reverse in (False, True):
                        sizes = [_size("10", 12, 6)]
                        positions = [_position("10", 300000, 4700040)]
                        width, height = 12, 6
                        if kind in ("Size", "both"):
                            sizes.append(_size("010", 6 if conflicting else 12,
                                               3 if conflicting else 6))
                            if reverse:
                                sizes.reverse()
                            if conflicting and not reverse:
                                width, height = 6, 3
                        if kind in ("Geoposition", "both"):
                            positions.append(_position("010", 300120 if conflicting else 300000,
                                                       4700100 if conflicting else 4700040))
                            if not reverse:
                                positions.reverse()
                        with self.subTest(level=level, kind=kind, conflicting=conflicting,
                                          reverse=reverse):
                            self.compare(level, positions[:1] + sizes + positions[1:], width, height)

    def test_malformed_required_records_are_invalid(self):
        size = _size("10", 12, 6)
        position = _position("10", 300000, 4700040)
        malformed = [
            size.replace('<NCOLS>12</NCOLS>', ''),
            _size("10", 0, 6), _size("10.0", 12, 6), _size("30", 12, 6),
            _position("bad", 300000, 4700040),
            position.replace('<ULX>300000</ULX>', ''),
            _position("10", "nan", 4700040),
            position.replace('<XDIM>10</XDIM>', '<XDIM>20</XDIM>'),
            position.replace('<YDIM>-10</YDIM>', '<YDIM>10</YDIM>'),
        ]
        for level in ("L1C", "L2A"):
            for record in malformed:
                for reverse in (False, True):
                    records = [record, size, position]
                    if reverse:
                        records.reverse()
                    with self.subTest(level=level, record=record, reverse=reverse):
                        root = self.product(level, records)
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                            cugeo.raster.open(root)
                        self.assertEqual(caught.exception.code, 1)

    def test_source_grid_disagreements_are_invalid(self):
        for level in ("L1C", "L2A"):
            for records in (
                [_size("10", 6, 3), _position("10", 300000, 4700040)],
                [_size("10", 12, 6), _position("10", 300120, 4700100)],
            ):
                with self.subTest(level=level, records=records):
                    root = self.product(level, records, embedded=True)
                    with cugeo.raster.open(root) as product:
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                            product.open_band("B02")
                        self.assertEqual(caught.exception.code, 1)

    def test_grid_keys_reject_non_xml_whitespace(self):
        valid = [_size("10", 12, 6), _position("10", 300000, 4700040)]
        for level in ("L1C", "L2A"):
            for whitespace in ("\u00a0", "\u2003"):
                key = f"{whitespace}10{whitespace}"
                for malformed in (_size(key, 12, 6), _position(key, 300120, 4700100)):
                    for reverse in (False, True):
                        records = [malformed] + valid
                        if reverse:
                            records.reverse()
                        with self.subTest(level=level, record=malformed, reverse=reverse):
                            root = self.product(level, records)
                            with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                                cugeo.raster.open(root)
                            self.assertEqual(caught.exception.code, 1)

    def test_complete_unsupported_grid_pairs_are_invalid(self):
        valid = [_size("10", 12, 6), _position("10", 300000, 4700040)]
        for level in ("L1C", "L2A"):
            for resolution in (0, 15, 30, 90):
                invalid = [_size(str(resolution), 12, 6),
                           _position(str(resolution), 300000, 4700040, resolution)]
                for reverse in (False, True):
                    records = invalid + valid
                    if reverse:
                        records.reverse()
                    with self.subTest(level=level, resolution=resolution, reverse=reverse):
                        root = self.product(level, records)
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                            cugeo.raster.open(root)
                        self.assertEqual(caught.exception.code, 1)


class Sentinel2ProductTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = pathlib.Path(directory.name)

    def test_common_grid_reader_preserves_metadata_and_cpu_only_refusal(self):
        from cugeo.raster.windows import Window

        names = ("B12", "B05", "B07", "B8A", "B06", "B11", "B12")
        path = FIXTURES / "SUBDATASETS/L1C.SAFE"
        with cugeo.raster.open(path) as product:
            with self.assertRaises(cugeo.raster.CugeoRasterError) as invalid:
                product.open_bands(("B02", "B05"))
            self.assertEqual(invalid.exception.code, 1)
            reader = product.open_bands(names, resolution_metres=20)
        with reader:
            self.assertEqual(tuple(band.name for band in reader.bands), names)
            self.assertEqual(reader.bands[0], reader.bands[-1])
            self.assertEqual({band.resolution_metres for band in reader.bands}, {20})
            self.assertTrue(all(band.transform == reader.bands[0].transform for band in reader.bands))
            if not sentinel2._core.capabilities()["nvjpeg2k"]:
                with self.assertRaises(cugeo.raster.UnsupportedError) as unsupported:
                    reader.read_many((Window(0, 0, 3, 2),))
                self.assertEqual(unsupported.exception.code, 2)
        self.assertTrue(reader.closed)

    def test_idle_common_grid_reader_close_reports_native_error_and_retries(self):
        from unittest.mock import patch
        from cugeo.raster.windows import Window

        path = FIXTURES / "SUBDATASETS/L1C.SAFE"
        with cugeo.raster.open(path) as product:
            reader = product.open_bands(("B02", "B03"))
        with patch.object(sentinel2._core, "capabilities", return_value={"nvjpeg2k": False}):
            with self.assertRaises(cugeo.raster.UnsupportedError):
                reader.read_many((Window(0, 0, 3, 2),))
        library = sentinel2._library()
        native_close = library.cugeo_raster_sentinel2_reader_close_v1
        owner = reader._owner
        handle = owner.handle.value
        attempts = []

        def close(slot, error):
            attempts.append(slot._obj.value)
            if len(attempts) == 1:
                error._obj.code = 4
                error._obj.message = b"injected close failure"
                return 4
            return native_close(slot, error)

        with patch.object(library, "cugeo_raster_sentinel2_reader_close_v1", side_effect=close):
            with self.assertRaises(cugeo.raster.CugeoRasterError) as refused:
                reader.close()
            self.assertEqual(refused.exception.code, 4)
            self.assertFalse(reader.closed)
            reader.close()
            self.assertTrue(reader.closed)
            reader.close()
        self.assertEqual(attempts, [handle, handle])
        self.assertFalse(owner.handle)

    @unittest.skipUnless(
        os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
        "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build",
    )
    def test_common_grid_reader_returns_gdal_pixels_for_repeated_bands_and_windows(self):
        from concurrent.futures import ThreadPoolExecutor
        import json
        from threading import Event
        from unittest.mock import patch

        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool
        from cugeo.raster.windows import Window

        names = ("B12", "B05", "B07", "B8A", "B06", "B11", "B12")
        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        product = next(product for product in packet["products"] if product["level"] == "1C")
        group = next(group for group in product["groups"] if group["selector"] == "20m")
        width, height = group["size"]
        indexes = tuple(
            next(index for index, tag in enumerate(group["band_tags"])
                 if tag["BANDNAME"] == name.replace("B0", "B"))
            for name in names
        )
        full = np.fromfile(fixture / group["samples"]["full"]["path"], dtype="<u2").reshape(-1, height, width)
        windows = (Window(20, 5, 4, 3), Window(14, 2, 4, 3), Window(14, 2, 4, 3))
        expected = np.stack([
            full[indexes, y:y + h, x:x + w]
            for x, y, w, h in (window.flatten() for window in windows)
        ])
        self.assertEqual(expected.shape, (3, 7, 3, 4))
        self.assertFalse(np.array_equal(expected[:, 0], expected[:, 1]))
        with cugeo.raster.open(fixture / "L1C.SAFE") as product:
            reader = product.open_bands(names, resolution_metres=20)
        with reader, cp.cuda.Stream(non_blocking=True) as stream:
            backing = cp.full((3, 8, 3, 4), 4242, dtype=cp.uint16)
            output = backing[:, :7]
            row_padded = cp.full((3, 7, 3, 5), 4242, dtype=cp.uint16)
            with self.assertRaises(cugeo.raster.UnsupportedError) as unsupported:
                reader.read_many(windows, out=row_padded[..., :4], stream=stream)
            self.assertEqual(unsupported.exception.code, 2)
            np.testing.assert_array_equal(row_padded.get(), 4242)

            library = sentinel2._library()
            native_read = library.cugeo_raster_sentinel2_reader_read_many_v1
            option_pointer = ct.POINTER(sentinel2._core._Jpeg2000BatchOptionsV1)
            identity = tuple(range(1, len(names) + 1))
            for order in (identity, identity[::-1]):
                native_indexes = (ct.c_uint32 * len(order))(*order)

                def read_with_map(*args):
                    options = ct.cast(args[4], option_pointer).contents
                    options.band_indexes = native_indexes
                    options.band_index_count = len(native_indexes)
                    return native_read(*args)

                with self.subTest(native_band_map=order):
                    with patch.object(library, "cugeo_raster_sentinel2_reader_read_many_v1", read_with_map):
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as refused:
                            reader.read_many(windows, out=output, stream=stream)
                    self.assertEqual(refused.exception.code, 1)
                    np.testing.assert_array_equal(backing.get(), 4242)

            data, receipt = reader.read_many(windows, out=output, stream=stream, return_receipt=True)
            self.assertIs(data, output)
            self.assertEqual(receipt.request_count, 3)
            self.assertEqual(receipt.requested_bytes, expected.nbytes)
            self.assertIsNone(receipt.reused_request_count)
            self.assertIsNone(receipt.iterator_budget_bytes)
            allocated = reader.read_many(windows, stream=stream)
            np.testing.assert_array_equal(backing[:, 7].get(), 4242)
            np.testing.assert_array_equal(data.get(), expected, strict=True)

            entered, proceed = Event(), Event()

            def blocked_read(*args):
                entered.set()
                self.assertTrue(proceed.wait(15))
                return native_read(*args)

            def inspect_pool_and_close_reader(pool):
                with cp.cuda.Device():
                    cp.cuda.runtime.free(0)
                    pool.info()
                reader.close()

            def read_on_worker(pool):
                with cp.cuda.Device(), cp.cuda.ExternalStream(stream.ptr) as active_stream:
                    cp.cuda.runtime.free(0)
                    return reader.read_many(windows, out=output, stream=active_stream, session=pool)

            pool = Jpeg2000Pool.lookup_default()
            self.assertIsNotNone(pool)
            with pool, ThreadPoolExecutor(max_workers=2) as workers, patch.object(
                library, "cugeo_raster_sentinel2_reader_read_many_v1", side_effect=blocked_read,
            ):
                read = workers.submit(read_on_worker, pool)
                try:
                    if not entered.wait(5):
                        read.result(timeout=5)
                        self.fail("read did not reach the native call")
                    workers.submit(inspect_pool_and_close_reader, pool).result(timeout=5)
                    self.assertTrue(reader.closed)
                finally:
                    proceed.set()
                np.testing.assert_array_equal(read.result(timeout=5).get(), expected, strict=True)
        np.testing.assert_array_equal(allocated.get(), expected, strict=True)

    def test_subdatasets_reopen_with_complete_pinned_metadata(self):
        import json

        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        l1c = next(product for product in packet["products"] if product["level"] == "1C")
        path = self.directory / "area: with spaces.SAFE"
        shutil.copytree(fixture / "L1C.SAFE", path)
        with cugeo.raster.open(path) as catalog:
            names = catalog.subdatasets
            self.assertEqual(len(names), 4)
            copy = catalog.subdatasets
            copy.clear()
            self.assertEqual(catalog.subdatasets, names)
            with self.assertRaises(cugeo.raster.UnsupportedError) as unsupported:
                catalog.tags(ns="SUBDATASETS")
            self.assertEqual(unsupported.exception.code, 2)
        with self.assertRaises(ValueError):
            _ = catalog.subdatasets
        with cugeo.raster.open(path / "MTD_MSIL1C.xml") as from_xml:
            self.assertEqual(from_xml.subdatasets, names)
        for name, expected in zip(names, l1c["groups"], strict=True):
            with self.subTest(selector=expected["selector"]), cugeo.raster.open(name) as group:
                self.assertIsInstance(group, cugeo.raster.io.DatasetReader)
                self.assertEqual(group.name, name)
                self.assertEqual(group.indexes, tuple(expected["indexes"]))
                self.assertEqual(group.dtypes, tuple(expected["dtypes"]))
                self.assertEqual(group.descriptions, tuple(expected["descriptions"]))
                self.assertEqual(group.nodatavals, tuple(expected["nodatavals"]))
                self.assertEqual(group.scales, tuple(expected["scales"]))
                self.assertEqual(group.offsets, tuple(expected["offsets"]))
                self.assertEqual(tuple(color.name for color in group.colorinterp), tuple(expected["colorinterp"]))
                self.assertEqual([group.width, group.height], expected["size"])
                self.assertEqual(list(group.transform.to_gdal()), expected["transform"])
                self.assertEqual(group.tags(), expected["tags"])
                self.assertEqual([group.tags(i) for i in group.indexes], expected["band_tags"])
                self.assertEqual(group.subdatasets, [])
                self.assertEqual(group.tags(ns="SUBDATASETS"), {})
        with self.assertRaises(ValueError):
            _ = group.subdatasets
        wrong = names[0].rsplit(":", 1)[0] + ":EPSG_32631"
        with self.assertRaises(cugeo.raster.CugeoRasterError) as invalid:
            cugeo.raster.open(wrong)
        self.assertEqual(invalid.exception.code, 1)
        with self.assertRaises(cugeo.raster.CugeoRasterError) as invalid:
            cugeo.raster.open(names[0].replace("MTD_", "MTD_\x00"))
        self.assertEqual(invalid.exception.code, 1)
        for variant in (
            names[0].replace(":10m:", ":10metres:"),
            names[0].replace(":EPSG_", ":EPSG_0"),
        ):
            with self.assertRaises(cugeo.raster.UnsupportedError) as unsupported:
                cugeo.raster.open(variant)
            self.assertEqual(unsupported.exception.code, 2)

    def test_l2a_groups_have_complete_gdal_membership_and_metadata(self):
        import json

        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        l2a = next(product for product in packet["products"] if product["level"] == "2A")
        with cugeo.raster.open(fixture / "L2A.SAFE") as product:
            names = product.subdatasets
            for resolution in (10, 20, 60):
                with product.open_band("B02", resolution_metres=resolution) as reader:
                    self.assertEqual(reader.radiometry.resolution_metres, resolution)
        self.assertEqual(len(names), 4)
        for name, expected in zip(names, l2a["groups"], strict=True):
            with self.subTest(selector=expected["selector"]), cugeo.raster.open(name) as group:
                self.assertEqual(group.indexes, tuple(expected["indexes"]))
                self.assertEqual(group.dtypes, tuple(expected["dtypes"]))
                self.assertEqual(group.descriptions, tuple(expected["descriptions"]))
                self.assertEqual(group.nodatavals, tuple(expected["nodatavals"]))
                self.assertEqual(group.scales, tuple(expected["scales"]))
                self.assertEqual(group.offsets, tuple(expected["offsets"]))
                self.assertEqual(tuple(color.name for color in group.colorinterp), tuple(expected["colorinterp"]))
                self.assertEqual([group.width, group.height], expected["size"])
                self.assertEqual(list(group.transform.to_gdal()), expected["transform"])
                self.assertEqual(group.tags(), expected["tags"])
                self.assertEqual([group.tags(i) for i in group.indexes], expected["band_tags"])

    def test_product_opens_with_validated_baseline_without_a_copied_tag(self):
        for baseline in ("05.13", "005.013", "invalid"):
            with self.subTest(baseline=baseline):
                path = self.directory / f"baseline-{baseline}.SAFE"
                shutil.copytree(FIXTURES / "SUBDATASETS" / "L1C.SAFE", path)
                xml = path / "MTD_MSIL1C.xml"
                source = xml.read_bytes()
                node = b"<PROCESSING_BASELINE>05.13</PROCESSING_BASELINE>"
                self.assertEqual(source.count(node), 1)
                xml.write_bytes(source.replace(
                    node, f'<PROCESSING_BASELINE marker="present">{baseline}</PROCESSING_BASELINE>'.encode(),
                ))

                if baseline == "invalid":
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as rejected:
                        cugeo.raster.open(path)
                    self.assertEqual(rejected.exception.code, 1)
                    continue

                reference = gdal.Open(str(xml))
                self.assertNotIn("PROCESSING_BASELINE", reference.GetMetadata())
                with cugeo.raster.open(path) as product:
                    self.assertEqual(product.processing_baseline, baseline)
                    self.assertNotIn("PROCESSING_BASELINE", product.tags())
                    self.assertEqual(len(product.subdatasets), 4)
                    with cugeo.raster.open(product.subdatasets[0]) as group:
                        self.assertEqual(group.processing_baseline, baseline)

    def test_metadata_nesting_is_admitted_to_the_xml_depth_limit(self):
        import itertools
        import json
        import xml.etree.ElementTree as ElementTree

        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        expected = next(product for product in packet["products"] if product["level"] == "1C")["groups"]

        def depth(path):
            level = deepest = 0
            for event, _ in ElementTree.iterparse(path, events=("start", "end")):
                level += 1 if event == "start" else -1
                deepest = max(deepest, level)
            return deepest

        limit = 128
        for document in ("MTD_MSIL1C.xml", "GRANULE/*/MTD_TL.xml"):
            for nested, leaf in itertools.product((limit, limit + 1, 1 << 20), ("<d></d>", "<d/>")):
                with self.subTest(document=document, nested=nested, leaf=leaf):
                    path = self.directory / f"nested-{nested}.SAFE"
                    shutil.copytree(fixture / "L1C.SAFE", path)
                    xml = next(path.glob(document))
                    source = xml.read_text()
                    close = source.rindex("</")
                    padding = nested - 2
                    chain = "<d>" * padding + leaf + "</d>" * padding
                    xml.write_text(source[:close] + chain + source[close:])
                    if nested < 1 << 20:
                        self.assertEqual(depth(xml), nested)
                    if nested <= limit:
                        with cugeo.raster.open(path) as catalog:
                            names = catalog.subdatasets
                        for name, group in zip(names, expected, strict=True):
                            with cugeo.raster.open(name) as reader:
                                self.assertEqual(reader.tags(), group["tags"])
                                self.assertEqual(list(reader.transform.to_gdal()), group["transform"])
                    else:
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as rejected:
                            cugeo.raster.open(path)
                        self.assertEqual(rejected.exception.code, 1)
                    shutil.rmtree(path)
        with cugeo.raster.open(fixture / "L1C.SAFE") as catalog:
            self.assertEqual(len(catalog.subdatasets), len(expected))

    def test_metadata_attributes_are_admitted_to_the_xml_attribute_limit(self):
        fixture = FIXTURES / "SUBDATASETS"
        limit = 256
        for document in ("MTD_MSIL1C.xml", "GRANULE/*/MTD_TL.xml"):
            for attributes in (limit, limit + 1, 499000):
                with self.subTest(document=document, attributes=attributes):
                    path = self.directory / f"attributes-{attributes}.SAFE"
                    shutil.copytree(fixture / "L1C.SAFE", path)
                    xml = next(path.glob(document))
                    source = xml.read_text()
                    close = source.rindex("</")
                    flood = "<d" + "".join(f" n{index}=''" for index in range(attributes)) + "/>"
                    xml.write_text(source[:close] + flood + source[close:])
                    if attributes <= limit:
                        with cugeo.raster.open(path) as catalog:
                            self.assertEqual(len(catalog.subdatasets), 4)
                    else:
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as rejected:
                            cugeo.raster.open(path)
                        self.assertEqual(rejected.exception.code, 1)
                    shutil.rmtree(path)

    def test_metadata_namespace_declarations_are_admitted_to_the_xml_limit(self):
        import re

        fixture = FIXTURES / "SUBDATASETS"
        limit = 1024
        for document in ("MTD_MSIL1C.xml", "GRANULE/*/MTD_TL.xml"):
            for excess in (0, 1, 100000):
                with self.subTest(document=document, excess=excess):
                    path = self.directory / f"namespaces-{excess}.SAFE"
                    shutil.copytree(fixture / "L1C.SAFE", path)
                    xml = next(path.glob(document))
                    source = xml.read_text()
                    declared = len(re.findall(r"\sxmlns(?::[\w.-]+)?\s*=", source))
                    close = source.rindex("</")
                    flood = "".join(f"<d xmlns:n{index}='u{index}'/>" for index in range(limit - declared + excess))
                    xml.write_text(source[:close] + flood + source[close:])
                    if excess == 0:
                        with cugeo.raster.open(path) as catalog:
                            self.assertEqual(len(catalog.subdatasets), 4)
                    else:
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as rejected:
                            cugeo.raster.open(path)
                        self.assertEqual(rejected.exception.code, 1)
                    shutil.rmtree(path)

    def test_l2a_group_copies_gdal_source_text(self):
        path = self.directory / "l2a-source-text.SAFE"
        shutil.copytree(FIXTURES / "SUBDATASETS" / "L2A.SAFE", path)
        xml = path / "MTD_MSIL2A.xml"
        source = xml.read_bytes()
        edits = (
            (b"</Product_Info>",
             b"<PADDED>  first <INNER/>second</PADDED>"
             b"<EMPTY_CDATA><![CDATA[]]>after</EMPTY_CDATA></Product_Info>"),
            (b">05.13</PROCESSING_BASELINE>", b">05.<![CDATA[13]]></PROCESSING_BASELINE>"),
            (b">10000</BOA_QUANTIFICATION_VALUE>", b">  10000  </BOA_QUANTIFICATION_VALUE>"),
            (b">1000</AOT_QUANTIFICATION_VALUE>", b">1000  </AOT_QUANTIFICATION_VALUE>"),
            (b">1000</WVP_QUANTIFICATION_VALUE>", b">1000<!-- source --></WVP_QUANTIFICATION_VALUE>"),
            (b">1000</SOLAR_IRRADIANCE>", b"><![CDATA[]]></SOLAR_IRRADIANCE>"),
            (b'<BOA_ADD_OFFSET band_id="1">-1000<', b'<BOA_ADD_OFFSET band_id="1">  -1000  <'),
        )
        for before, after in edits:
            self.assertEqual(source.count(before), 1)
            source = source.replace(before, after)
        xml.write_bytes(source)

        product_reference = gdal.Open(str(xml))
        product_tags = product_reference.GetMetadata()
        self.assertEqual(product_tags["EMPTY_CDATA"], "")
        self.assertNotIn("WVP_QUANTIFICATION_VALUE", product_tags)
        copied = ("PADDED", "EMPTY_CDATA", "BOA_QUANTIFICATION_VALUE", "AOT_QUANTIFICATION_VALUE")
        with cugeo.raster.open(path) as catalog:
            names = catalog.subdatasets
            self.assertEqual(len(names), 4)
            self.assertEqual(catalog.processing_baseline, "05.13")
            with catalog.open_band("B02", resolution_metres=10) as band:
                for tags in (catalog.tags(), band.tags()):
                    self.assertEqual({key: tags.get(key) for key in copied},
                                     {key: product_tags[key] for key in copied})
                    self.assertNotIn("WVP_QUANTIFICATION_VALUE", tags)
                    self.assertEqual(tags["PROCESSING_BASELINE"], "05.13")
        for name in names:
            reference = gdal.Open(name)
            expected = reference.GetMetadata()
            self.assertEqual(expected["PADDED"], "first ")
            self.assertEqual(expected["PROCESSING_BASELINE"], "05.")
            self.assertEqual(expected["BOA_QUANTIFICATION_VALUE"], "10000  ")
            self.assertEqual(expected["AOT_QUANTIFICATION_VALUE"], "1000  ")
            self.assertNotIn("WVP_QUANTIFICATION_VALUE", expected)
            with self.subTest(name=name), cugeo.raster.open(name) as group:
                self.assertEqual(group.tags(), expected)
                self.assertEqual(group.processing_baseline, "05.13")
                for index in group.indexes:
                    self.assertEqual(group.tags(index), reference.GetRasterBand(index).GetMetadata())
                indexes = {group.tags(index)["BANDNAME"]: index for index in group.indexes}
                if ":10m:" in name:
                    with group._select((indexes["B2"],)) as reader:
                        (blue,) = reader.bands
                        self.assertEqual(blue.baseline, "05.13")
                        self.assertEqual(blue.source_offset.value, -1000.0)
                        self.assertEqual(blue.quantification, 10000.0)
                if ":20m:" in name:
                    with group._select((indexes["AOT"], indexes["WVP"])) as reader:
                        aot, wvp = reader.bands
                        self.assertEqual((aot.quantification, wvp.quantification), (1000.0, 1000.0))

    def test_l2a_discovery_requires_auxiliary_group_references(self):
        safe = self.directory / "missing-snow-reference.SAFE"
        shutil.copytree(FIXTURES / "SUBDATASETS" / "L2A.SAFE", safe)
        with cugeo.raster.open(safe) as catalog:
            original = next(name for name in catalog.subdatasets if ":20m:" in name)
        (xml,) = safe.glob("GRANULE/*/MTD_TL.xml")
        document = ET.parse(xml)
        (parent, member), = ((parent, member) for parent in document.iter()
                             for member in parent.findall("MASK_FILENAME")
                             if member.text.endswith("MSK_SNWPRB_20m.jp2"))
        parent.remove(member)
        document.write(xml)
        with cugeo.raster.open(safe) as catalog:
            selectors = tuple(name.rsplit(":", 2)[1] for name in catalog.subdatasets)
        self.assertEqual(selectors, ("10m", "60m", "TCI"))
        with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
            cugeo.raster.open(original)
        self.assertEqual(error.exception.code, 1)

    def test_l2a_groups_keep_scl_samples_without_scene_classes(self):
        safe = self.directory / "missing-scene-classes.SAFE"
        shutil.copytree(FIXTURES / "SUBDATASETS" / "L2A.SAFE", safe)
        xml = safe / "MTD_MSIL2A.xml"
        metadata, removed = re.subn(
            r"<Scene_Classification_List>.*?</Scene_Classification_List>", "", xml.read_text(), flags=re.S,
        )
        self.assertEqual(removed, 1)
        xml.write_text(metadata)
        with cugeo.raster.open(safe) as catalog:
            names = catalog.subdatasets
            with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                catalog.open_asset("SCL", resolution_metres=20)
            self.assertEqual(error.exception.code, 1)
        oracle = gdal.Open(str(xml))
        self.assertIsNotNone(oracle)
        references = [name for name, _ in oracle.GetSubDatasets()]
        self.assertEqual([name.rsplit(":", 2)[1:] for name in names],
                         [name.rsplit(":", 2)[1:] for name in references])
        for reference, name in zip(references, names, strict=True):
            resolution = name.rsplit(":", 2)[1]
            if resolution not in ("20m", "60m"):
                continue
            with self.subTest(resolution=resolution), cugeo.raster.open(name) as group:
                expected = gdal.Open(reference)
                self.assertEqual(group.count, expected.RasterCount)
                (scl,) = (index for index in group.indexes if group.tags(index)["BANDNAME"] == "SCL")
                band = expected.GetRasterBand(scl)
                self.assertEqual(band.GetMetadataItem("BANDNAME"), "SCL")
                self.assertIsNone(band.GetNoDataValue())
                with group._select((scl,)) as selected:
                    self.assertEqual(selected.bands[0].name, "SCL")
                    self.assertIsNone(selected.bands[0].nodata)
                if os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1":
                    np.testing.assert_array_equal(group.read(scl).get(), band.ReadAsArray(), strict=True)

    def test_l2a_group_reader_keeps_native_auxiliary_metadata(self):
        fixture = FIXTURES / "SUBDATASETS" / "L2A.SAFE"
        with cugeo.raster.open(fixture) as catalog:
            name = next(name for name in catalog.subdatasets if ":20m:" in name)
        with cugeo.raster.open(name) as group, group._select((1, 7, 9)) as selected:
            spectral, aot, scl = selected.bands
            self.assertEqual((spectral.name, aot.name, scl.name), ("B05", "AOT", "SCL"))
            self.assertEqual(aot.quantification, 1000.0)
            self.assertEqual(aot.source_offset.state, sentinel2.Sentinel2SourceOffsetState.NOT_APPLICABLE)
            self.assertIsNone(aot.conversion)
            self.assertEqual(scl.nodata, 0)
            self.assertIsNone(group.nodatavals[8])
            with selected._retain_owner() as owner:
                for index, expected in ((0, 4), (1, 2**32 - 1), (2, 2**32 - 1)):
                    info = sentinel2._BandMetadataV1()
                    info.abi_size = ct.sizeof(info)
                    error = sentinel2._core._error()
                    sentinel2._core._check(sentinel2._library().cugeo_raster_sentinel2_reader_band_v1(
                        owner.handle, index, ct.byref(info), ct.byref(error),
                    ), error)
                    self.assertEqual(info.band_id, expected)

    def test_l2a_group_keeps_unselected_missing_files_lazy(self):
        fixture = FIXTURES / "SUBDATASETS"
        safe = self.directory / "partial.SAFE"
        shutil.copytree(fixture / "L2A.SAFE", safe)
        with cugeo.raster.open(safe) as catalog:
            aot = next(asset for asset in catalog.assets
                       if asset.kind.value == "AOT" and asset.resolution_metres == 20)
        (safe / aot.path).unlink()
        with cugeo.raster.open(safe) as catalog:
            name = next(name for name in catalog.subdatasets if ":20m:" in name)
        with cugeo.raster.open(name) as group:
            self.assertEqual(group.count, 11)
            with group._select((9, 1, 9)) as selected:
                self.assertEqual(tuple(band.name for band in selected.bands), ("SCL", "B05", "SCL"))
            with self.assertRaises(cugeo.raster.CugeoRasterError) as missing:
                group.read(7)
            self.assertEqual(missing.exception.code, 4)

    def test_group_product_tags_use_gdal_reference_band_and_inspection_keys(self):
        expected = {"REFERENCE_BAND": "B6", "FORMAT_CORRECTNESS": "PASSED", "SENSOR_QUALITY": "FAILED"}
        for level in ("L1C", "L2A"):
            with self.subTest(level=level):
                root = self.directory / f"{level}.SAFE"
                shutil.copytree(FIXTURES / "SUBDATASETS" / root.name, root)
                xml = root / f"MTD_MSI{level}.xml"
                metadata = xml.read_text()
                metadata = metadata.replace(
                    "</Product_Image_Characteristics>",
                    "<REFERENCE_BAND>5</REFERENCE_BAND></Product_Image_Characteristics>",
                )
                metadata = metadata.replace(
                    "<Quality_Inspections />",
                    '<Quality_Inspections><quality_check checkType="FORMAT_CORRECTNESS">PASSED</quality_check>'
                    '<quality_check checkType="SENSOR_QUALITY">FAILED</quality_check></Quality_Inspections>',
                )
                xml.write_text(metadata)
                with cugeo.raster.open(root) as product:
                    name = product.subdatasets[-1]
                with cugeo.raster.open(name) as reader:
                    tags = reader.tags()
                    self.assertEqual({key: tags[key] for key in expected}, expected)
                    self.assertNotIn("quality_check", tags)

    def test_explicit_tci_assets_retain_the_stored_grid(self):
        import json
        from cugeo.raster.io.sentinel2 import Sentinel2AssetKind

        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        for product in packet["products"]:
            level = "L" + product["level"]
            tci = next(group for group in product["groups"] if group["selector"] == "TCI")
            with self.subTest(level=level), cugeo.raster.open(fixture / f"{level}.SAFE") as catalog:
                asset, = (asset for asset in catalog.assets if asset.kind is Sentinel2AssetKind.TCI)
                self.assertIs(asset.kind, Sentinel2AssetKind.TCI)
                self.assertEqual(asset.resolution_metres, 10)
                self.assertTrue(asset.present)
                expected_grid = tci["transform"]
                with cugeo.raster.open(catalog.subdatasets[-1]) as group:
                    self.assertEqual(group.dtypes, ("uint8",) * 3)
                    self.assertEqual(group.indexes, tuple(tci["indexes"]))
                    self.assertEqual(group.descriptions, tuple(tci["descriptions"]))
                    self.assertEqual(group.nodatavals, tuple(tci["nodatavals"]))
                    self.assertEqual(group.scales, tuple(tci["scales"]))
                    self.assertEqual(group.offsets, tuple(tci["offsets"]))
                    self.assertEqual([color.name for color in group.colorinterp], tci["colorinterp"])
                    self.assertEqual(group.tags(), tci["tags"])
                    self.assertEqual([group.tags(i) for i in group.indexes], tci["band_tags"])
                    self.assertEqual(list(group.transform.to_gdal()), expected_grid)
                reader = catalog.open_asset(asset.kind)
                catalog.close()
                with reader:
                    self.assertIs(reader.sentinel2_asset.kind, asset.kind)
                    self.assertEqual(reader.sentinel2_asset.resolution_metres, 10)
                    self.assertEqual(reader.dtypes, ("uint8",) * 3)
                    self.assertEqual(list(reader.transform.to_gdal()), expected_grid)
                    self.assertEqual(list(reader.refresh().georeference.transform.to_gdal()), expected_grid)

    @unittest.skipUnless(
        os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
        "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build",
    )
    def test_standalone_tci_pixel_and_mask_geometry(self):
        import cupy as cp
        from cugeo.raster.io.sentinel2 import Sentinel2AssetKind
        from cugeo.raster.windows import Window

        fixture = FIXTURES / "SUBDATASETS"
        for level in ("L1C", "L2A"):
            root = fixture / f"{level}.SAFE"
            with self.subTest(level=level), cugeo.raster.open(root) as catalog:
                (asset,) = (item for item in catalog.assets if item.kind is Sentinel2AssetKind.TCI)
                oracle = gdal.OpenEx(str(root / asset.path), gdal.OF_RASTER,
                                     allowed_drivers=["JP2OpenJPEG"])
                self.assertIsNotNone(oracle)
                with catalog.open_asset(asset.kind) as reader, cp.cuda.Stream(non_blocking=True) as stream:
                    for options in (
                        {"window": Window(-1, 0, 5, 5), "boundless": True},
                        {"window": Window(reader.width, 0, 5, 5), "boundless": True},
                        {"window": Window(1, 0, 5, 5), "out_shape": (3, 2, 2)},
                    ):
                        with self.subTest(options=options):
                            with self.assertRaises(cugeo.raster.UnsupportedError) as raised:
                                reader.read(stream=stream, **options)
                            self.assertEqual(raised.exception.code, 2)

                    for x, clipped_x in ((-1, 0), (reader.width - 4, reader.width - 4)):
                        with self.subTest(edge=x):
                            actual = reader.read(window=Window(x, 0, 5, 5), stream=stream).get()
                            expected = oracle.ReadAsArray(clipped_x, 0, 4, 5)
                            np.testing.assert_array_equal(actual, expected, strict=True)

                    empty = reader.read(window=Window(reader.width, 0, 5, 5), stream=stream)
                    self.assertEqual(empty.shape, (3, 5, 0))

                    mask = oracle.GetRasterBand(1).GetMaskBand()
                    resized = mask.ReadAsArray(1, 0, 5, 5, buf_xsize=2, buf_ysize=2)
                    actual = reader.read_masks(1, window=Window(1, 0, 5, 5),
                                               out_shape=(2, 2), stream=stream).get()
                    np.testing.assert_array_equal(actual, resized, strict=True)
                    padded = np.pad(mask.ReadAsArray(0, 0, 4, 5), ((0, 0), (1, 0)))
                    actual = reader.dataset_mask(window=Window(-1, 0, 5, 5), boundless=True,
                                                 stream=stream).get()
                    np.testing.assert_array_equal(actual, padded, strict=True)

    @unittest.skipUnless(
        os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
        "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build",
    )
    def test_l2a_standalone_tci_reads_each_stored_grid(self):
        from contextlib import ExitStack

        import cupy as cp
        from cugeo.raster.io.sentinel2 import Sentinel2AssetKind
        from cugeo.raster.windows import Window

        original = FIXTURES / "SUBDATASETS" / "L2A.SAFE"
        root = self.directory / original.name
        shutil.copytree(original, root)
        xml = root / "MTD_MSIL2A.xml"
        tree = ET.parse(xml)
        granule = tree.find(".//Granule")
        (tci,) = [entry.text for entry in granule.findall("IMAGE_FILE") if "_TCI_" in entry.text]
        driver = gdal.GetDriverByName("JP2OpenJPEG")
        self.assertIsNotNone(driver)
        expected = {}
        for metres in (20, 60):
            name = f"SENTINEL2_L2A:{original / xml.name}:{metres}m:EPSG_32619"
            grid = gdal.Open(name, gdal.GA_ReadOnly)
            self.assertIsNotNone(grid)
            rows, cols = grid.RasterYSize, grid.RasterXSize
            x, y = np.arange(cols), np.arange(rows)[:, None]
            source = gdal.GetDriverByName("MEM").Create("", cols, rows, 3, gdal.GDT_Byte)
            source.SetGeoTransform(grid.GetGeoTransform())
            source.SetSpatialRef(grid.GetSpatialRef())
            for band, color in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand), 1):
                channel = source.GetRasterBand(band)
                channel.SetColorInterpretation(color)
                channel.WriteArray(((band * x + (5 - band) * y + metres * band) % 256).astype("uint8"))
            stem = tci.replace("/R10m/", f"/R{metres}m/").replace("_TCI_10m", f"_TCI_{metres}m")
            ET.SubElement(granule, "IMAGE_FILE").text = stem
            path = root / f"{stem}.jp2"
            encoded = driver.CreateCopy(
                str(path), source, options=["REVERSIBLE=YES", "QUALITY=100", "GMLJP2=NO"],
            )
            self.assertIsNotNone(encoded)
            encoded = None
            oracle = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=["JP2OpenJPEG"])
            self.assertIsNotNone(oracle)
            actual = oracle.ReadAsArray()
            np.testing.assert_array_equal(actual, source.ReadAsArray(), strict=True)
            self.assertFalse(np.array_equal(actual[0, 4:7, 2:9], actual[2, 4:7, 2:9]))
            expected[metres] = (grid.GetGeoTransform(), actual)
        tree.write(xml, encoding="utf-8", xml_declaration=True)

        with ExitStack() as stack:
            with cugeo.raster.open(root) as catalog:
                descriptors = [asset for asset in catalog.assets if asset.kind is Sentinel2AssetKind.TCI]
                self.assertEqual([asset.resolution_metres for asset in descriptors], [10, 20, 60])
                self.assertTrue(all(asset.present for asset in descriptors))
                with self.assertRaises(cugeo.raster.CugeoRasterError) as ambiguous:
                    catalog.open_asset("TCI")
                self.assertEqual(ambiguous.exception.code, 1)
                (tci_name,) = [name for name in catalog.subdatasets if name.endswith(":TCI:EPSG_32619")]
                with cugeo.raster.open(tci_name) as group:
                    self.assertEqual(group.count, 3)
                    self.assertEqual(group.transform.a, 10)
                readers = {
                    metres: stack.enter_context(catalog.open_asset("TCI", resolution_metres=metres))
                    for metres in expected
                }
            stream = stack.enter_context(cp.cuda.Stream(non_blocking=True))
            for metres, reader in readers.items():
                with self.subTest(metres=metres):
                    transform, pixels = expected[metres]
                    self.assertEqual(reader.sentinel2_asset.resolution_metres, metres)
                    self.assertEqual(reader.transform.to_gdal(), transform)
                    self.assertEqual(reader.dtypes, ("uint8",) * 3)
                    full = reader.read(stream=stream).get()
                    np.testing.assert_array_equal(full, pixels, strict=True)
                    indexed = reader.read((3, 1, 3), Window(2, 4, 7, 3), stream=stream).get()
                    np.testing.assert_array_equal(indexed, pixels[[2, 0, 2], 4:7, 2:9], strict=True)

    def test_referenced_missing_tci_reports_io_for_asset_and_group(self):
        from cugeo.raster.io.sentinel2 import Sentinel2AssetKind

        path = self.directory / "missing-tci.SAFE"
        shutil.copytree(FIXTURES / "SUBDATASETS" / "L1C.SAFE", path)
        with cugeo.raster.open(path) as catalog:
            (tci,) = catalog.assets
        (path / tci.path).unlink()
        with cugeo.raster.open(path) as catalog:
            (tci,) = catalog.assets
            self.assertFalse(tci.present)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                catalog.open_asset(Sentinel2AssetKind.TCI)
            self.assertEqual(error.exception.code, 4)
            name = catalog.subdatasets[-1]
        with cugeo.raster.open(name) as group:
            with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                group.read(1)
            self.assertEqual(error.exception.code, 4)

    def test_l2a_catalog_refuses_invalid_present_auxiliary_metadata(self):
        fixture = FIXTURES / "SUBDATASETS" / "L2A.SAFE"
        safe = self.directory / fixture.name
        shutil.copytree(fixture, safe)
        product_xml = safe / "MTD_MSIL2A.xml"
        (tile_xml,) = safe.glob("GRANULE/*/MTD_TL.xml")
        cases = (
            (product_xml, ">SC_SATURATED_DEFECTIVE<", ">SC_NODATA<"),
            (product_xml, ">SC_NODATA<", ">SC_UNKNOWN<"),
            (product_xml, 'unit="none">1000</AOT_QUANTIFICATION_VALUE>', 'unit="none">0</AOT_QUANTIFICATION_VALUE>'),
            (product_xml, 'unit="cm">1000</WVP_QUANTIFICATION_VALUE>', 'unit="cm">0</WVP_QUANTIFICATION_VALUE>'),
            (tile_xml, '/QI_DATA/MSK_CLDPRB_20m.jp2', '/IMG_DATA/MSK_CLDPRB_20m.jp2'),
            (tile_xml, '/QI_DATA/MSK_CLDPRB_20m.jp2', '/QI_DATA/../../../MSK_CLDPRB_20m.jp2'),
        )
        for xml, old, new in cases:
            with self.subTest(field=old):
                original = xml.read_text()
                self.assertIn(old, original)
                xml.write_text(original.replace(old, new, 1))
                try:
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                        cugeo.raster.open(safe)
                    self.assertEqual(error.exception.code, 1)
                finally:
                    xml.write_text(original)

        tile = ET.parse(tile_xml)
        masks = {
            pathlib.PurePosixPath(mask.text).name: mask
            for mask in tile.findall(".//MASK_FILENAME")
            if mask.text
        }
        cloud = masks["MSK_CLDPRB_20m.jp2"]
        snow = masks["MSK_SNWPRB_20m.jp2"]
        cloud.text, snow.text = snow.text, cloud.text
        tile.write(tile_xml)
        with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
            cugeo.raster.open(safe)
        self.assertEqual(error.exception.code, 1)

    def test_l2a_auxiliary_reads_require_only_selected_asset_inputs(self):
        fixture = FIXTURES / "SUBDATASETS" / "L2A.SAFE"
        safe = self.directory / fixture.name
        shutil.copytree(fixture, safe)
        product_xml = safe / "MTD_MSIL2A.xml"
        product = ET.parse(product_xml)
        parent = product.find(".//Scene_Classification_List/..")
        parent.remove(parent.find("Scene_Classification_List"))
        product.write(product_xml)
        with cugeo.raster.open(safe) as catalog:
            with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                with catalog.open_asset("SCL", resolution_metres=20):
                    self.fail("SCL opened without declared classes")
            self.assertEqual(error.exception.code, 1)
            with catalog.open_asset("CLD", resolution_metres=20) as cloud:
                self.assertEqual(cloud.sentinel2_asset.resolution_metres, 20)

        (cloud_path,) = safe.glob("GRANULE/*/QI_DATA/MSK_CLDPRB_20m.jp2")
        cloud_path.unlink()
        with cugeo.raster.open(safe) as catalog:
            with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                with catalog.open_asset("CLD", resolution_metres=20):
                    self.fail("CLD opened without its selected asset")
            self.assertEqual(error.exception.code, 4)
            with catalog.open_asset("CLD", resolution_metres=60) as cloud:
                self.assertEqual(cloud.sentinel2_asset.resolution_metres, 60)
            with catalog.open_band("B05", resolution_metres=20) as band:
                self.assertEqual(band.count, 1)

    def test_l2a_auxiliary_asset_metadata_uses_its_own_source_facts(self):
        catalog = cugeo.raster.open(FIXTURES / "SUBDATASETS" / "L2A.SAFE")
        with catalog:
            self.assertEqual(len(catalog.assets), 11)
            with self.assertRaises(cugeo.raster.UnsupportedError):
                catalog.open_asset("AOT", resolution_metres=10)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                catalog.open_asset("AOT")
            self.assertEqual(error.exception.code, 1)
            scl = catalog.open_asset("SCL", resolution_metres=20)
            wvp = catalog.open_asset("WVP", resolution_metres=60)
            with catalog.open_asset("CLD", resolution_metres=20) as cloud:
                self.assertEqual(cloud.sentinel2_asset.units, "%")
        with scl, wvp:
            self.assertEqual(scl.dtypes, ("uint8",))
            self.assertEqual(scl.sentinel2_asset.nodata, 0)
            self.assertEqual(scl.sentinel2_asset.classes[6], "SC_WATER")
            self.assertEqual(wvp.dtypes, ("uint16",))
            self.assertEqual(wvp.sentinel2_asset.quantification, 1000)
            self.assertEqual(wvp.sentinel2_asset.units, "cm")

    @unittest.skipUnless(
        os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
        "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build",
    )
    def test_l2a_auxiliary_raw_pixels_match_gdal_group_planes(self):
        import json
        import cupy as cp
        from cugeo.raster.windows import Window

        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        product = next(product for product in packet["products"] if product["level"] == "2A")
        with cugeo.raster.open(fixture / "L2A.SAFE") as catalog:
            descriptors = [descriptor for descriptor in catalog.assets if descriptor.kind.value != "TCI"]
            self.assertCountEqual(
                [(descriptor.kind.value, descriptor.resolution_metres) for descriptor in descriptors],
                [(kind, metres) for kind in ("SCL", "CLD", "SNW", "AOT", "WVP") for metres in (20, 60)],
            )
            readers = [
                catalog.open_asset(descriptor.kind, resolution_metres=descriptor.resolution_metres)
                for descriptor in descriptors
            ]
        with contextlib.ExitStack() as stack:
            stream = stack.enter_context(cp.cuda.Stream(non_blocking=True))
            for reader in readers:
                stack.enter_context(reader)
            for reader in readers:
                asset = reader.sentinel2_asset
                group = next(group for group in product["groups"]
                             if group["selector"] == f"{asset.resolution_metres}m")
                channel = next(i for i, tags in enumerate(group["band_tags"])
                               if tags["BANDNAME"] == asset.kind.value)
                width, height = group["size"]
                oracle = np.memmap(fixture / group["samples"]["full"]["path"], dtype="<u2",
                                   mode="r", shape=(len(group["indexes"]), height, width))
                x, y, w, h = 9, 5, 7, 3
                expected = oracle[channel, y:y + h, x:x + w]
                samples = reader.read(1, Window(x, y, w, h), stream=stream).get()
                np.testing.assert_array_equal(samples, expected.astype(reader.dtypes[0]), strict=True)

    def test_numeric_subdataset_missing_source_is_selected_lazily(self):
        from unittest.mock import patch

        fixture = FIXTURES / "SUBDATASETS"
        path = self.directory / "missing.SAFE"
        shutil.copytree(fixture / "L1C.SAFE", path)
        with cugeo.raster.open(path) as catalog:
            name = catalog.subdatasets[0]
            blue = next(band for band in catalog.bands if band.name == "B02")
        (path / blue.path).unlink()
        with cugeo.raster.open(name) as group:
            self.assertEqual(group.count, 4)
            with patch.object(sentinel2._core, "capabilities", return_value={"nvjpeg2k": False}):
                for indexes in (1, (1, 1)):
                    with self.subTest(indexes=indexes):
                        with self.assertRaises(cugeo.raster.UnsupportedError) as refused:
                            group.read(indexes)
                        self.assertEqual(refused.exception.code, 2)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as missing:
                group.read(3)
            self.assertEqual(missing.exception.code, 4)

    def test_numeric_subdataset_refuses_sampling_and_chip_iteration(self):
        from cugeo.raster.errors import RasterIOError
        from cugeo.raster.windows import Window

        with cugeo.raster.open(FIXTURES / "SUBDATASETS/L1C.SAFE") as catalog:
            name = catalog.subdatasets[0]
        with cugeo.raster.open(name) as group:
            cases = {"sample": lambda: group.sample(()), "iter_chips": lambda: next(group.iter_chips(4))}
            for operation, call in cases.items():
                with self.subTest(operation=operation):
                    with self.assertRaises(cugeo.raster.UnsupportedError) as refused:
                        call()
                    self.assertEqual(refused.exception.code, 2)
        for call in (lambda: group.read(1), lambda: group.read_many((Window(0, 0, 1, 1),))):
            with self.assertRaises(RasterIOError):
                call()

    def test_live_numeric_subdataset_finalizes_once(self):
        from unittest.mock import patch
        from cugeo.raster.io import _safe_subdataset

        with cugeo.raster.open(FIXTURES / "SUBDATASETS/L1C.SAFE") as catalog:
            group = cugeo.raster.open(catalog.subdatasets[0])
        handle = group._group
        self.assertTrue(handle)
        library = _safe_subdataset._library()
        symbol = "cugeo_raster_sentinel2_subdataset_close_v1"
        close = getattr(library, symbol)
        try:
            with (
                patch.object(library, symbol, wraps=close) as native_close,
                patch("sys.unraisablehook") as unraisable,
            ):
                del group
                native_close.assert_called_once()
                unraisable.assert_not_called()
                self.assertFalse(handle)
        finally:
            if handle:
                error = _safe_subdataset._core._error()
                _safe_subdataset._core._check(close(ct.byref(handle), ct.byref(error)), error)

    def test_closed_numeric_subdataset_finalizes_after_module_cleanup(self):
        from unittest.mock import patch
        from cugeo.raster.io import _safe_subdataset

        with cugeo.raster.open(FIXTURES / "SUBDATASETS/L1C.SAFE") as catalog:
            group = cugeo.raster.open(catalog.subdatasets[0])
        group.close()
        with patch.object(_safe_subdataset, "_LIFECYCLE", None), patch("sys.unraisablehook") as unraisable:
            del group
            unraisable.assert_not_called()

    def test_subdataset_tags_match_gdal_quality_attribute_rules(self):
        fixture = FIXTURES / "SUBDATASETS"
        path = self.directory / "quality.SAFE"
        shutil.copytree(fixture / "L1C.SAFE", path)
        xml = path / "MTD_MSIL1C.xml"
        source = ET.parse(xml)
        info = source.find(".//Product_Info")
        quality = source.find(".//{*}Quality_Indicators_Info")
        inspections = quality.find("./Quality_Control_Checks/Quality_Inspections")
        ET.SubElement(inspections, "quality_check", {"checkType": "SENSOR_QUALITY"}).text = "PASSED"
        ET.SubElement(inspections, "quality_check", {"checkType": "FORMAT_CORRECTNESS"}).text = "FAILED"
        ET.SubElement(inspections, "quality_check", {"checkType": "MULTI_ATTRIBUTE", "unit": "test"}).text = "PASSED"
        ET.SubElement(info, "ATTRIBUTED_FIELD", {"unit": "m"}).text = "19"
        content = ET.SubElement(quality, "Image_Content_QI")
        ET.SubElement(content, "CONTENT_FIELD").text = "5"
        ET.SubElement(content, "ATTRIBUTED_CONTENT_FIELD", {"unit": "m"}).text = "20"
        source.write(xml)
        with cugeo.raster.open(path) as catalog:
            name = catalog.subdatasets[0]
        tags = gdal.Open(name).GetMetadata()
        self.assertEqual(tags["SENSOR_QUALITY"], "PASSED")
        self.assertEqual(tags["FORMAT_CORRECTNESS"], "FAILED")
        self.assertEqual(tags["CONTENT_FIELD"], "5")
        self.assertNotIn("ATTRIBUTED_FIELD", tags)
        self.assertNotIn("ATTRIBUTED_CONTENT_FIELD", tags)
        self.assertNotIn("MULTI_ATTRIBUTE", tags)
        with cugeo.raster.open(name) as group:
            self.assertEqual(group.tags(), tags)
        with cugeo.raster.open(fixture / "L2A.SAFE") as catalog:
            with self.assertRaises(cugeo.raster.UnsupportedError) as unsupported:
                catalog.tags(ns="SUBDATASETS")
            self.assertEqual(unsupported.exception.code, 2)

    def test_numeric_subdataset_copies_gdal_source_text(self):
        fixture = FIXTURES / "SUBDATASETS"
        path = self.directory / "tag-text.SAFE"
        shutil.copytree(fixture / "L1C.SAFE", path)
        xml = path / "MTD_MSIL1C.xml"
        source = xml.read_bytes()
        fields = (
            b"<PAD_ASCII>  x y  </PAD_ASCII>"
            b"<PAD_NBSP>\xc2\xa0x y\xc2\xa0</PAD_NBSP>"
            b"<PAD_ENTITY>&#32;x y&#32;</PAD_ENTITY>"
            b"<MIX_TEXT_FIRST>  first <INNER/>second</MIX_TEXT_FIRST>"
            b"<MIX_ELEMENT_FIRST><INNER/>second</MIX_ELEMENT_FIRST>"
            b"<MIX_COMMENTS> left <!-- note --> right </MIX_COMMENTS>"
            b"<COMMENT_LEADS><!-- note -->right</COMMENT_LEADS>"
            b"<CDATA_LEADS> \n<![CDATA[  text  ]]></CDATA_LEADS>"
            b"<CDATA_AFTER_TEXT> a <![CDATA[  text  ]]>end</CDATA_AFTER_TEXT>"
            b"<PAD_CRLF>\r\nleft\r\nright\r\n</PAD_CRLF>"
            b"<CR_ENTITY>x\ry&amp;\r\n</CR_ENTITY>"
            b"<ENTITY_ONLY>&#32;</ENTITY_ONLY>"
            b"<EMPTY_CDATA><![CDATA[]]>after</EMPTY_CDATA>"
        )
        closing = b"</Product_Info>"
        self.assertEqual(source.count(closing), 1)
        source = source.replace(closing, fields + closing)
        inspections = b"<Quality_Inspections />"
        self.assertEqual(source.count(inspections), 1)
        source = source.replace(inspections, (
            b'<Quality_Inspections><quality_check checkType="MIXED_QUALITY">'
            b" PASSED <!-- note --></quality_check></Quality_Inspections>"
        ))
        offset = b'<RADIO_ADD_OFFSET band_id="3">'
        self.assertEqual(source.count(offset), 1)
        start = source.index(offset) + len(offset)
        end = source.index(b"</RADIO_ADD_OFFSET>", start)
        source = source[:start] + b"  -1110  " + source[end:]
        irradiance = b'>1000</SOLAR_IRRADIANCE>'
        self.assertEqual(source.count(irradiance), 1)
        source = source.replace(irradiance, b'>  1000  </SOLAR_IRRADIANCE>')
        baseline = b"<PROCESSING_BASELINE>05.13</PROCESSING_BASELINE>"
        self.assertEqual(source.count(baseline), 1)
        xml.write_bytes(source.replace(
            baseline, b"<PROCESSING_BASELINE>05.<![CDATA[13]]></PROCESSING_BASELINE>",
        ))

        with cugeo.raster.open(path) as catalog:
            name = catalog.subdatasets[0]
            self.assertEqual(catalog.processing_baseline, "05.13")
            self.assertEqual(catalog.tags()["EMPTY_CDATA"], "")
            with catalog.open_band("B04", resolution_metres=10) as red:
                self.assertEqual(red.radiometry.source_offset.value, -1110.0)
                self.assertEqual(red.radiometry.baseline, "05.13")
                self.assertEqual(red.tags()["EMPTY_CDATA"], "")
        reference = gdal.Open(name)
        expected = reference.GetMetadata()
        self.assertEqual(expected["PAD_ASCII"], "x y  ")
        self.assertEqual(expected["PROCESSING_BASELINE"], "05.")
        self.assertEqual(expected["PAD_ENTITY"], " x y ")
        self.assertEqual(expected["MIX_TEXT_FIRST"], "first ")
        self.assertEqual(expected["MIXED_QUALITY"], "PASSED ")
        self.assertEqual(expected["CDATA_LEADS"], "  text  ")
        self.assertEqual(expected["PAD_CRLF"], "left\r\nright\r\n")
        self.assertEqual(expected["CR_ENTITY"], "x\ry&\r\n")
        self.assertEqual(expected["EMPTY_CDATA"], "")
        self.assertNotIn("MIX_ELEMENT_FIRST", expected)
        expected_red = reference.GetRasterBand(1).GetMetadata()
        self.assertEqual(expected_red["RADIO_ADD_OFFSET"], "-1110  ")
        with cugeo.raster.open(name) as group:
            self.assertEqual(group.tags(), expected)
            self.assertEqual(group.tags(1), expected_red)
            expected_blue = reference.GetRasterBand(3).GetMetadata()
            self.assertEqual(expected_blue["SOLAR_IRRADIANCE"], "1000  ")
            self.assertEqual(group.tags(3), expected_blue)
            with self.subTest(metadata="group"):
                self.assertEqual(group.processing_baseline, "05.13")
            with self.subTest(metadata="selected reader"), group._select((1,)) as reader:
                self.assertEqual(reader.bands[0].baseline, "05.13")

    def test_numeric_subdataset_single_text_fields_match_gdal(self):
        fixture = FIXTURES / "SUBDATASETS" / "L1C.SAFE"
        path = self.directory / "single-text.SAFE"
        shutil.copytree(fixture, path)
        xml = path / "MTD_MSIL1C.xml"
        base = xml.read_bytes()
        cases = (
            (b"0</Cloud_Coverage_Assessment>", b"0<!-- note --></Cloud_Coverage_Assessment>",
             0, "CLOUD_COVERAGE_ASSESSMENT", None),
            (b"0</Cloud_Coverage_Assessment>", b"<![CDATA[0]]>  \r\n</Cloud_Coverage_Assessment>",
             0, "CLOUD_COVERAGE_ASSESSMENT", "0"),
            (b'-1000</RADIO_ADD_OFFSET>', b'-10<![CDATA[00]]></RADIO_ADD_OFFSET>',
             1, "RADIO_ADD_OFFSET", None),
            (b">1000</SOLAR_IRRADIANCE>", b">1000<?source test?></SOLAR_IRRADIANCE>",
             3, "SOLAR_IRRADIANCE", None),
            (b">1000</SOLAR_IRRADIANCE>", b"><![CDATA[]]></SOLAR_IRRADIANCE>",
             3, "SOLAR_IRRADIANCE", ""),
        )
        red_offset = b'<RADIO_ADD_OFFSET band_id="3">'
        for before, after, bidx, key, value in cases:
            with self.subTest(xml=after):
                old, new = ((red_offset + before, red_offset + after) if bidx == 1 else (before, after))
                self.assertEqual(base.count(old), 1)
                xml.write_bytes(base.replace(old, new))
                with cugeo.raster.open(path) as catalog:
                    name = catalog.subdatasets[0]
                    with catalog.open_band("B04", resolution_metres=10) as red:
                        self.assertEqual(red.radiometry.source_offset.value, -1000.0)
                reference = gdal.Open(name)
                source = reference if bidx == 0 else reference.GetRasterBand(bidx)
                expected = source.GetMetadata()
                if value is None:
                    self.assertNotIn(key, expected)
                else:
                    self.assertEqual(expected[key], value)
                with cugeo.raster.open(name) as group:
                    self.assertEqual(group.tags(bidx), expected)

    def test_unrecognized_sentinel2_prefix_opens_an_ordinary_tiff(self):
        path = self.directory / "SENTINEL2_NOTES:v2.tif"
        shutil.copyfile(FIXTURES.parent / "sentinel2_bgr_10m_1001x1001.tif", path)
        with cugeo.raster.open(path) as reader:
            self.assertEqual(reader.shape, (1001, 1001))

    @unittest.skipUnless(
        os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
        "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build",
    )
    def test_subdataset_reopens_selected_sources_for_each_read(self):
        import cupy as cp
        from cugeo.raster.windows import Window

        for level in ("L1C", "L2A"):
            with self.subTest(level=level):
                path = self.directory / f"{level}-replacement.SAFE"
                shutil.copytree(FIXTURES / "SUBDATASETS" / f"{level}.SAFE", path)
                with cugeo.raster.open(path) as catalog:
                    name = next(name for name in catalog.subdatasets if ":10m:" in name)
                    sources = {band.name: path / band.path for band in catalog.bands
                               if band.resolution_metres == 10}
                coords = (2, 4, 7, 3)
                window = Window(*coords)
                reference = gdal.Open(name)
                red, green, blue = reference.ReadAsArray(*coords)[:3]
                reference = None
                self.assertFalse(np.array_equal(red, blue))
                expected = np.stack((red, green, red))
                with cp.cuda.Stream(non_blocking=True) as stream, cugeo.raster.open(name) as group:
                    first, opened = group.read_many(
                        (window,), indexes=(1, 2, 1), stream=stream, return_receipt=True,
                    )
                    repeated, reopened = group.read_many(
                        (window,), indexes=(1, 2, 1), stream=stream, return_receipt=True,
                    )
                    np.testing.assert_array_equal(first.get()[0], expected, strict=True)
                    np.testing.assert_array_equal(repeated.get()[0], expected, strict=True)
                    self.assertGreater(opened.storage_read_bytes, 0)
                    self.assertEqual(reopened.storage_read_bytes, opened.storage_read_bytes)

                    sources["B04"].unlink()
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as missing:
                        group.read_many((window,), indexes=1, stream=stream)
                    self.assertEqual(missing.exception.code, 4)
                    np.testing.assert_array_equal(group.read(2, window, stream=stream).get(), green, strict=True)

                    shutil.copyfile(sources["B02"], sources["B04"])
                    np.testing.assert_array_equal(group.read(1, window, stream=stream).get(), blue, strict=True)
                self.assertTrue(group.closed)

    @unittest.skipUnless(
        os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
        "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build",
    )
    def test_subdatasets_read_full_indexed_and_windowed_gdal_pixels(self):
        import json
        import cupy as cp
        from cugeo.raster.windows import Window

        fixture = FIXTURES / "SUBDATASETS"
        packet = json.loads((fixture / "ORACLE.json").read_text())
        l1c = next(product for product in packet["products"] if product["level"] == "1C")
        with cugeo.raster.open(fixture / "L1C.SAFE") as catalog:
            names = catalog.subdatasets
        self.assertEqual(len(names), 4)
        cases = [(name, group, "L1C") for name, group in zip(names, l1c["groups"], strict=True)]
        l2a = next(product for product in packet["products"] if product["level"] == "2A")
        with cugeo.raster.open(fixture / "L2A.SAFE") as catalog:
            cases.extend((name, group, "L2A") for name, group in zip(catalog.subdatasets, l2a["groups"], strict=True))
        for name, group, level in cases:
            width, height = group["size"]
            full = np.fromfile(
                fixture / group["samples"]["full"]["path"], dtype=np.dtype(group["dtypes"][0]).newbyteorder("<"),
            ).reshape(len(group["indexes"]), height, width)
            self.assertFalse(np.array_equal(full[0], full[-1]))
            band_names = tuple(tags.get("BANDNAME") for tags in group["band_tags"])
            if "SCL" in band_names:
                scl = band_names.index("SCL") + 1
                indexes = (scl, 1, scl, len(full))
            else:
                indexes = (len(full), 1, len(full))
            selected = np.array(indexes) - 1
            regions = (Window(2, 4, 7, 3), Window(13, 2, 7, 3))
            expect = np.stack([
                full[selected, y:y + h, x:x + w]
                for x, y, w, h in (window.flatten() for window in regions)
            ])
            with self.subTest(group=group["selector"]), cp.cuda.Stream(non_blocking=True) as stream:
                with cugeo.raster.open(name) as reader:
                    all_bands = reader.read(stream=stream)
                    whole = reader.read(indexes, stream=stream)
                    scalar = cp.empty((3, 7), dtype=full.dtype)
                    result = reader.read(indexes[0], regions[0], out=scalar, stream=stream)
                    self.assertIs(result, scalar)
                    windows, receipt = reader.read_many(
                        regions, indexes=indexes, stream=stream, return_receipt=True,
                    )
                    self.assertEqual(receipt.requested_bytes, expect.nbytes)
                    if group["selector"] == "TCI":
                        wrong_type = cp.empty(expect.shape, dtype=cp.uint16)
                        interleaved = cp.empty((2, 3, 7, 3), dtype=cp.uint8).transpose(0, 3, 1, 2)
                        for output in (wrong_type, interleaved):
                            with self.assertRaises(cugeo.raster.UnsupportedError) as error:
                                reader.read_many(regions, indexes=indexes, out=output, stream=stream)
                            self.assertEqual(error.exception.code, 2)
                if group["selector"] == "TCI":
                    with cugeo.raster.open(fixture / f"{level}.SAFE") as catalog:
                        asset_reader = catalog.open_asset("TCI", resolution_metres=10)
                    with asset_reader:
                        standalone = asset_reader.read(stream=stream)
                        window = asset_reader.read(indexes, regions[0], stream=stream)
                    np.testing.assert_array_equal(standalone.get(), full, strict=True)
                    np.testing.assert_array_equal(window.get(), expect[0], strict=True)
                np.testing.assert_array_equal(all_bands.get(), full, strict=True)
                np.testing.assert_array_equal(whole.get(), full[selected], strict=True)
                np.testing.assert_array_equal(scalar.get(), expect[0, 0], strict=True)
                np.testing.assert_array_equal(windows.get(), expect, strict=True)

        path = self.directory / "partial.SAFE"
        shutil.copytree(fixture / "L1C.SAFE", path)
        with cugeo.raster.open(path) as catalog:
            name = catalog.subdatasets[0]
            blue = next(band for band in catalog.bands if band.name == "B02")
        (path / blue.path).unlink()
        record = l1c["path_probes"]["missing_blue_source"]["missing_unselected"]
        with cugeo.raster.open(name) as reader:
            pixels = reader.read(record["index"]).get()
        self.assertEqual(hashlib.sha256(pixels.astype("<u2", copy=False).tobytes()).hexdigest(),
                         record["samples_sha256"])

    def test_native_catalog_retains_source_text_provenance_after_close(self):
        root = _write_safe(self.directory / "catalog.SAFE", "L1C", {"T_B02": "band_10m_plain.jp2"})
        with cugeo.raster.open(root) as product:
            catalog = product.metadata_catalog
            source = dict(product.source_metadata)
        domain = catalog.domain(0, "")
        self.assertEqual(domain.origin, "safe-product")
        self.assertEqual({item.key: item.value for item in domain.items}, source)
        self.assertEqual(source["PROCESSING_BASELINE"], "05.10")
        self.assertIs(catalog.discovery, cugeo.raster.io.MetadataStatus.UNAVAILABLE)
        with self.assertRaises(cugeo.raster.UnsupportedError) as raised:
            catalog.domain(0, "uninspected-domain")
        self.assertEqual(raised.exception.code, 2)

    def _assert_error_record(self, error, code):
        self.assertEqual(error.code, code)
        if code:
            self.assertTrue(error.message)
            self.assertNotIn(b"\xff", error.message)
        else:
            self.assertEqual(error.message, b"")

    def test_modern_optional_metadata_matches_pinned_jp2_grids(self):
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        for level in ("L1C", "L2A"):
            images = ({"G_B02": "band_10m.jp2", "G_B05": "band_20m.jp2",
                       "G_B01": "band_60m.jp2"} if level == "L1C" else
                      {f"R{r}m/G_B02_{r}m": f"band_{r}m.jp2" for r in (10, 20, 60)})
            root = _write_safe(self.directory / f"{level}.SAFE", level, images)
            for entry in (root, root / f"MTD_MSI{level}.xml"):
                with self.subTest(level=level, entry=entry), cugeo.raster.open(entry) as product:
                    self.assertEqual(product.crs.to_epsg(), 32619)
                    for name, resolution in (("B02", 10), ("B05", 20), ("B01", 60)):
                        selected = name if level == "L1C" else "B02"
                        oracle = gdal.Open(str(FIXTURES / f"band_{resolution}m.jp2"))
                        with product.open_band(selected, resolution_metres=resolution) as reader:
                            for refresh in (False, True):
                                if refresh:
                                    reader.refresh()
                                self.assertEqual(reader.crs.to_epsg(),
                                                 int(oracle.GetSpatialRef().GetAuthorityCode(None)))
                                self.assertEqual(reader.transform.to_gdal(), oracle.GetGeoTransform())
                                self.assertEqual(reader.radiometry.transform.to_gdal(), oracle.GetGeoTransform())
                                self.assertEqual(reader.radiometry.quantification, 10000.0)
                                self.assertEqual((reader.width, reader.height),
                                                 (oracle.RasterXSize, oracle.RasterYSize))
                                self.assertEqual(reader.tags(1)["QUANTIFICATION_VALUE"], "10000")
                        oracle = None

    def test_optional_record_projection_preserves_none_and_defaults(self):
        # Record states have no admitted absent-product input. Use real native
        # JP2 owners to exercise projection without changing admission.
        root = _write_safe(self.directory / "projection.SAFE", "L1C", {"G_B02": "band_10m.jp2"})
        with cugeo.raster.open(root) as product, product.open_band("B02") as band:
            present = band.radiometry
        oracle = gdal.Open(str(FIXTURES / "band_10m.jp2"))
        source_tags = oracle.GetRasterBand(1).GetMetadata()
        oracle = None
        for bits in range(8):
            with self.subTest(presence=bits):
                facts = dataclasses.replace(
                    present,
                    _crs=present._crs if bits & 1 else None,
                    transform=present.transform if bits & 2 else None,
                    quantification=present.quantification if bits & 4 else None,
                    conversion=present.conversion if bits & 4 else None,
                )
                source = Jpeg2000Source(FIXTURES / "band_10m.jp2")
                with cugeo.raster.io.DatasetReader._adopt_source(source, sentinel2._product_metadata(source, facts), radiometry=facts) as reader:
                    for refresh in (False, True):
                        if refresh:
                            reader.refresh()
                        self.assertEqual(reader.crs, facts.crs)
                        self.assertEqual(reader.metadata.georeference.transform, facts.transform)
                        self.assertEqual(reader.transform, facts.transform if facts.transform is not None
                                         else cugeo.raster.Affine.identity())
                        self.assertEqual(reader.radiometry.quantification, facts.quantification)
                        self.assertEqual(reader.tags(1), source_tags)
                        if facts.quantification is None:
                            self.assertEqual((reader.scales, reader.offsets), ((1.0,), (0.0,)))
                            metadata = reader.metadata.images[0].band_info[0]
                            self.assertEqual((metadata.scale, metadata.offset), (None, None))
                        else:
                            self.assertEqual((reader.scales, reader.offsets), ((0.0001,), (-0.1,)))
                        self.assertEqual(reader.radiometry.source_offset, present.source_offset)
                        self.assertEqual((reader.width, reader.height), (12, 6))

    def test_c_presence_projection_ignores_unavailable_payloads(self):
        # The C presence contract permits arbitrary payloads under absent flags.
        transform = (300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0)
        oracle = gdal.Open(str(FIXTURES / "band_10m.jp2"))
        source_tags = oracle.GetRasterBand(1).GetMetadata()
        oracle = None
        for bits in range(8):
            with self.subTest(presence=bits):
                info = sentinel2._InfoV1()
                info.has_epsg = int(bool(bits & 1))
                info.epsg = 32619 if bits & 1 else ct.c_uint32(-1).value
                catalog_crs = sentinel2._catalog_crs(info)
                if bits & 1:
                    self.assertEqual(catalog_crs.to_epsg(), 32619)
                else:
                    self.assertIsNone(catalog_crs)
                metadata = sentinel2._BandMetadataV1()
                metadata.name, metadata.resolution_metres = b"B02", 10
                metadata.has_epsg, metadata.epsg = info.has_epsg, info.epsg
                metadata.has_transform = int(bool(bits & 2))
                metadata.transform[:] = transform if bits & 2 else (float("nan"),) * 6
                metadata.has_quantification = metadata.has_conversion = int(bool(bits & 4))
                metadata.quantification = 10000.0 if bits & 4 else float("nan")
                metadata.scale = 0.0001 if bits & 4 else float("nan")
                metadata.offset = -0.1 if bits & 4 else float("nan")
                metadata.source_offset_state, metadata.source_offset_value = 1, -1000.0
                metadata.nodata = metadata.saturated = float("nan")
                facts = sentinel2._band_radiometry(metadata, "L1C", "05.12")
                self.assertEqual(facts.crs, catalog_crs)
                self.assertEqual(facts.transform.to_gdal() if facts.transform is not None else None, transform if bits & 2 else None)
                self.assertEqual(facts.quantification, 10000.0 if bits & 4 else None)
                self.assertEqual(facts.conversion,
                                 Sentinel2Conversion(0.0001, -0.1) if bits & 4 else None)
                self.assertEqual(facts.source_offset,
                                 Sentinel2SourceOffset(
                                     Sentinel2SourceOffsetState.NUMERIC, -1000.0))
                self.assertEqual((facts.nodata, facts.saturated), (None, None))
                source = Jpeg2000Source(FIXTURES / "band_10m.jp2")
                with cugeo.raster.io.DatasetReader._adopt_source(source, sentinel2._product_metadata(source, facts), radiometry=facts) as reader:
                    for refreshed in (False, True):
                        if refreshed:
                            reader.refresh()
                        self.assertEqual(reader.crs, catalog_crs)
                        self.assertEqual(reader.metadata.georeference.transform, facts.transform)
                        self.assertEqual(reader.transform, facts.transform if facts.transform is not None
                                         else cugeo.raster.Affine.identity())
                        self.assertEqual(reader.scales, (0.0001,) if bits & 4 else (1.0,))
                        self.assertEqual(reader.offsets, (-0.1,) if bits & 4 else (0.0,))
                        self.assertEqual(reader.tags(1), source_tags)

    def test_native_presence_and_size_guards(self):
        for level in ("L1C", "L2A"):
            stem = "G_B02" if level == "L1C" else "R10m/G_B02_10m"
            root = _write_safe(self.directory / f"{level}.SAFE", level, {stem: "band_10m.jp2"})
            with cugeo.raster.open(root) as product:
                library = sentinel2._library()
                for record_type, obsolete_size in ((sentinel2._InfoV1, 40),
                                                    (sentinel2._BandMetadataV1, 152)):
                    for size in (0, obsolete_size, ct.sizeof(record_type) - 1,
                                 ct.sizeof(record_type) + 1, ct.sizeof(record_type)):
                        with self.subTest(level=level, record=record_type.__name__, size=size):
                            record = record_type()
                            ct.memset(ct.byref(record), 0xa5, ct.sizeof(record))
                            record.abi_size, record.flags = size, 0
                            before = bytes(record)
                            handle = ct.c_void_p()
                            error = _dirty_error()
                            if record_type is sentinel2._InfoV1:
                                status = library.cugeo_raster_sentinel2_product_info_v1(
                                    product._product, ct.byref(record), ct.byref(error))
                            else:
                                status = library.cugeo_raster_sentinel2_product_open_band_v1(
                                    product._product, b"B02", 10, ct.byref(record),
                                    ct.byref(handle), ct.byref(error))
                            self._assert_error_record(error, status)
                            if size != ct.sizeof(record_type):
                                self.assertEqual(status, 1)
                                self.assertEqual(bytes(record), before)
                                self.assertFalse(handle)
                                continue
                            self.assertEqual(status, 0)
                            try:
                                self.assertEqual(record.has_epsg, 1)
                                self.assertEqual(record.epsg, 32619)
                                if record_type is sentinel2._BandMetadataV1:
                                    self.assertEqual(record.has_transform, 1)
                                    self.assertEqual(tuple(record.transform),
                                                     (300000, 10, 0, 4700040, 0, -10))
                                    self.assertEqual(record.has_quantification, 1)
                                    self.assertEqual(record.quantification, 10000)
                            finally:
                                if handle:
                                    Jpeg2000Source._adopt(handle, "band").close()

    def test_source_states_conversion_refresh_and_catalog_lifetime(self):
        # The accepted SAFE contract defines the model from supplied A and Q.
        states = Sentinel2SourceOffsetState
        cases = [
            ("-1000", "10000", states.NUMERIC, -1000.0, (0.0001, -0.1)),
            ("0", "10000", states.NUMERIC, 0.0, (0.0001, 0.0)),
            ("-1234.5678901234567", "12345.6789", states.NUMERIC,
             -1234.5678901234567, (1 / 12345.6789, -1234.5678901234567 / 12345.6789)),
            (None, "10000", states.ABSENT, None, None),
            ("Not applicable", "10000", states.NOT_APPLICABLE, None, None),
            ("1e308", "0.1", states.NUMERIC, 1e308, None),
            ("0", "1e-309", states.NUMERIC, 0.0, None),
            ("-1000", "1e308", states.NUMERIC, -1000.0, (1 / 1e308, -1000 / 1e308)),
        ]
        for level in ("L1C", "L2A"):
            key = "RADIO_ADD_OFFSET" if level == "L1C" else "BOA_ADD_OFFSET"
            qkey = "QUANTIFICATION_VALUE" if level == "L1C" else "BOA_QUANTIFICATION_VALUE"
            stems = {name: (f"T_{name}" if level == "L1C" else f"R10m/G_{name}_10m")
                     for name in ("B02", "B03")}
            for case, (lexical, q, state, value, pair) in enumerate(cases):
                with self.subTest(level=level, lexical=lexical, q=q):
                    root = _write_safe(self.directory / f"{level}-{case}.SAFE", level,
                                       {stem: "band_10m.jp2" for stem in stems.values()})
                    xml = root / f"MTD_MSI{level}.xml"
                    entry = f'<{key} band_id="1">-1000</{key}>'
                    replacement = "" if lexical is None else f'<{key} band_id="1">{lexical}</{key}>'
                    xml.write_text(xml.read_text().replace(entry, replacement).replace(
                        f"<{qkey}>10000<", f"<{qkey}>{q}<"))
                    with cugeo.raster.open(root) as product:
                        with product.open_band("B03") as unrelated:
                            self.assertEqual(unrelated.radiometry.source_offset.value, -1000)
                            self.assertEqual(unrelated.metadata.images[0].width, 12)
                        reader = product.open_band("B02")
                    with reader:
                        fact = reader.radiometry
                        self.assertIsInstance(fact, Sentinel2Radiometry)
                        self.assertEqual(fact.source_offset,
                                         Sentinel2SourceOffset(state, value))
                        self.assertEqual(fact.quantification, float(q))
                        expected = None if pair is None else Sentinel2Conversion(*pair)
                        self.assertEqual(fact.conversion, expected)
                        for target, field, changed in (
                            (fact, "conversion", None), (fact.source_offset, "value", 0),
                        ) + (() if expected is None else ((expected, "scale", 1),)):
                            with self.assertRaises(dataclasses.FrozenInstanceError):
                                setattr(target, field, changed)
                        with self.assertRaises(AttributeError):
                            reader.radiometry = None
                        for refresh in (False, True):
                            if refresh:
                                reader.refresh()
                            self.assertEqual(reader.radiometry, fact)
                            self.assertEqual((reader.scales, reader.offsets),
                                             ((1.0,), (0.0,)) if pair is None else ((pair[0],), (pair[1],)))
                            band = reader.metadata.images[0].band_info[0]
                            status = cugeo.raster.io.MetadataStatus
                            self.assertEqual((band.scale, band.offset),
                                             (None, None) if pair is None else pair)
                            self.assertEqual((band.scale_status, band.offset_status),
                                             (status.ABSENT, status.ABSENT) if pair is None
                                             else (status.PRESENT, status.PRESENT))
                            tags = reader.tags(1)
                            self.assertEqual(float(tags["QUANTIFICATION_VALUE"]), float(q))
                            if state is states.ABSENT:
                                self.assertNotIn(key, tags)
                            elif state is states.NOT_APPLICABLE:
                                self.assertEqual(tags[key], "Not applicable")
                            else:
                                self.assertEqual(float(tags[key]), value)
                            self.assertEqual(reader.metadata.images[0].width, 12)

    def test_invalid_source_offsets_and_quantification(self):
        for level in ("L1C", "L2A"):
            stem = "T_B02" if level == "L1C" else "R10m/G_B02_10m"
            root = _write_safe(self.directory / f"{level}.SAFE", level, {stem: "band_10m.jp2"})
            xml = root / f"MTD_MSI{level}.xml"
            original = xml.read_text()
            key = "RADIO_ADD_OFFSET" if level == "L1C" else "BOA_ADD_OFFSET"
            entry = f'<{key} band_id="1">-1000</{key}>'
            invalid = [f'<{key} band_id="1">{value}</{key}>' for value in
                       ("NaN", "inf", "-inf", "1e309", "", "bad", "Not Applicable",
                        "1<x/>", "1<!--c-->e309", "\u00a01\u00a0")]
            invalid += [entry.replace('"1"', f'"{value}"') for value in ("13", "-1", "1.0", "x")]
            literal = f'<{key} band_id="1">Not applicable</{key}>'
            invalid += [literal * 2, entry * 2, literal + entry, entry + literal]
            qkey = "QUANTIFICATION_VALUE" if level == "L1C" else "BOA_QUANTIFICATION_VALUE"
            controls = [original.replace(entry, replacement) for replacement in invalid]
            controls += [original.replace(f"<{qkey}>10000<", f"<{qkey}>{value}<")
                         for value in ("0", "-1", "NaN", "inf", "1e309")]
            controls.append(original.replace(f"<{qkey}>10000</{qkey}>", ""))
            for control in controls:
                with self.subTest(level=level, control=control):
                    xml.write_text(control)
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        cugeo.raster.open(root)
                    self.assertEqual(caught.exception.code, 1)

    def test_missing_modern_map_geometry_is_invalid(self):
        for level in ("L1C", "L2A"):
            stem = "G_B02" if level == "L1C" else "R10m/G_B02_10m"
            root = _write_safe(self.directory / f"{level}.SAFE", level, {stem: "band_10m.jp2"})
            tile = root / "GRANULE/G/MTD_TL.xml"
            original = tile.read_text()
            for record in ("HORIZONTAL_CS_CODE", "Geoposition"):
                with self.subTest(level=level, missing=record):
                    tile.write_text(re.sub(rf"<{record}\b[^>]*>.*?</{record}>", "", original))
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        cugeo.raster.open(root)
                    self.assertEqual(caught.exception.code, 1)

    def test_absent_and_empty_offset_lists_preserve_unknown_conversion(self):
        for level in ("L1C", "L2A"):
            stem = "T_B02" if level == "L1C" else "R10m/G_B02_10m"
            root = _write_safe(self.directory / f"{level}-list.SAFE", level, {stem: "band_10m.jp2"})
            xml = root / f"MTD_MSI{level}.xml"
            original = xml.read_text()
            name = "Radiometric_Offset_List" if level == "L1C" else "BOA_ADD_OFFSET_VALUES_LIST"
            start = original.index(f"<{name}>")
            end = original.index(f"</{name}>") + len(f"</{name}>")
            for replacement in ("", f"<{name}/> "):
                with self.subTest(level=level, replacement=replacement):
                    xml.write_text(original[:start] + replacement + original[end:])
                    with cugeo.raster.open(root) as product, product.open_band("B02") as reader:
                        self.assertEqual(reader.radiometry.source_offset.state,
                                         Sentinel2SourceOffsetState.ABSENT)
                        self.assertIsNone(reader.radiometry.conversion)
                        self.assertEqual((reader.scales, reader.offsets), ((1.0,), (0.0,)))

    def test_historical_gate_precedes_radiometry(self):
        for level in ("L1C", "L2A"):
            stem = "T_B02" if level == "L1C" else "R10m/G_B02_10m"
            root = _write_safe(self.directory / f"{level}-old.SAFE", level, {stem: "band_10m.jp2"})
            xml = root / f"MTD_MSI{level}.xml"
            original = xml.read_text()
            for baseline in ("02.08", "02.12", "03.99"):
                for offset in ("Not applicable", "NaN"):
                    xml.write_text(original.replace("05.10", baseline).replace(">-1000<", f">{offset}<"))
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        cugeo.raster.open(root)
                    self.assertEqual(caught.exception.code, 2)

    def test_non_utf8_root_is_rejected_without_leaking_catalog(self):
        library = sentinel2._library()
        for level in ("L1C", "L2A"):
            stem = "T_B02" if level == "L1C" else "R10m/T_B02_10m"
            alias = _write_safe(self.directory / f"{level}.SAFE", level,
                                {stem: "band_10m.jp2"})
            raw = os.fsencode(self.directory) + b"/raw-\xff-" + level.encode() + b".SAFE"
            os.rename(alias, raw)
            alias.symlink_to(os.fsdecode(raw), target_is_directory=True)
            for entry in (alias, alias / f"MTD_MSI{level}.xml"):
                with self.subTest(level=level, entry=entry):
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        cugeo.raster.open(entry)
                    self.assertEqual(caught.exception.code, 1)
                    product = Sentinel2Product.__new__(Sentinel2Product)
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        product.__init__(entry)
                    self.assertEqual(caught.exception.code, 1)
                    self.assertTrue(product.closed)
                    handle = ct.c_void_p()
                    error = _dirty_error()
                    self.assertEqual(library.cugeo_raster_sentinel2_product_open_v1(
                        os.fsencode(entry), ct.byref(handle), ct.byref(error)), 0)
                    try:
                        self._assert_error_record(error, 0)
                        for has_buffer in (False, True):
                            buffer = ct.create_string_buffer(b"dirty") if has_buffer else None
                            required = ct.c_size_t(999)
                            error = _dirty_error()
                            self.assertEqual(library.cugeo_raster_sentinel2_product_get_root_v1(
                                handle, buffer, len(buffer) if buffer is not None else 0,
                                ct.byref(required), ct.byref(error)), 1)
                            self.assertEqual(required.value, 0)
                            if buffer is not None:
                                self.assertEqual(buffer.value, b"")
                            self._assert_error_record(error, 1)
                    finally:
                        sentinel2._core._check(library.cugeo_raster_sentinel2_product_close_v1(
                            ct.byref(handle), ct.byref(error)), error)
                    self.assertFalse(handle.value)

    def test_contained_metadata_symlinks_keep_native_root_and_reader_lifetime(self):
        for level in ("L1C", "L2A"):
            stem = "T_B02" if level == "L1C" else "R10m/T_B02_10m"
            for absolute in (False, True):
                safe = _write_safe(
                    self.directory / f"{level}-{absolute}-é.SAFE", level,
                    {stem: "band_10m.jp2"},
                )
                xml = safe / f"MTD_MSI{level}.xml"
                target = safe / "metadata/product.xml"
                target.parent.mkdir()
                xml.rename(target)
                xml.symlink_to(target if absolute else target.relative_to(safe))
                alias = self.directory / f"{level}-{absolute}-alias.SAFE"
                alias.symlink_to(safe, target_is_directory=True)
                for entry in (safe, xml, alias, alias / xml.name):
                    with self.subTest(level=level, absolute=absolute, entry=entry):
                        with cugeo.raster.open(entry) as product:
                            self.assertEqual(product.path, str(safe.resolve()))
                            self.assertEqual(product.level, level)
                            self.assertEqual(product.processing_baseline, "05.10")
                            self.assertEqual(product.crs.to_epsg(), 32619)
                            self.assertEqual(
                                product.bands,
                                (Sentinel2Band(
                                    "B02", 10, f"GRANULE/G/IMG_DATA/{stem}.jp2", True,
                                ),),
                            )
                            self.assertEqual(product.missing_spectral_assets, ())
                            reader = product.open_band("B02")
                        with reader:
                            self.assertEqual((reader.width, reader.height, reader.count), (12, 6, 1))
                            self.assertEqual(reader.crs.to_epsg(), 32619)
                            self.assertEqual(reader.transform.to_gdal(),
                                             (300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0))
                            self.assertEqual((reader.nodata, reader.scales, reader.offsets),
                                             (0.0, (0.0001,), (-0.1,)))
                            self.assertEqual(reader.tags()["PROCESSING_BASELINE"], "05.10")
                            self.assertEqual(reader.metadata.images[0].width, 12)

    def test_metadata_containment_missing_and_size_errors(self):
        for level in ("L1C", "L2A"):
            stem = "T_B02" if level == "L1C" else "R10m/T_B02_10m"
            for control in ("escape", "missing", "size", "asset_escape", "asset_missing"):
                safe = _write_safe(self.directory / f"{level}-{control}.SAFE", level,
                                   {stem: "band_10m.jp2"})
                xml = safe / f"MTD_MSI{level}.xml"
                if control == "escape":
                    target = self.directory / f"{level}-outside.xml"
                    xml.rename(target)
                    xml.symlink_to(target)
                    code = 1
                elif control == "missing":
                    (safe / "GRANULE/G/MTD_TL.xml").unlink()
                    code = 4
                elif control == "size":
                    with xml.open("ab") as stream:
                        stream.truncate((16 << 20) + 1)
                    code = 2
                elif control == "asset_missing":
                    (safe / f"GRANULE/G/IMG_DATA/{stem}.jp2").unlink()
                    code = 4
                else:
                    asset = safe / f"GRANULE/G/IMG_DATA/{stem}.jp2"
                    target = self.directory / f"{level}-outside.jp2"
                    asset.rename(target)
                    asset.symlink_to(target)
                    code = 1
                for entry in (safe, xml):
                    with self.subTest(level=level, control=control, entry=entry):
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                            if control == "asset_missing":
                                with cugeo.raster.open(entry) as product:
                                    self.assertFalse(product.bands[0].present)
                                    product.open_band("B02")
                            else:
                                cugeo.raster.open(entry)
                        self.assertEqual(caught.exception.code, code)

    def _open_in(self, directory, entry):
        prior = os.getcwd()
        os.chdir(directory)
        try:
            return cugeo.raster.open(entry)
        finally:
            os.chdir(prior)

    def test_bare_metadata_filenames_open_from_the_product_directory(self):
        for level, other in (("L1C", "L2A"), ("L2A", "L1C")):
            stem = "T_B02" if level == "L1C" else "R10m/T_B02_10m"
            safe = _write_safe(self.directory / f"{level}-bare.SAFE", level, {stem: "band_10m.jp2"})
            expected_root = os.path.realpath(safe)
            name = f"MTD_MSI{level}.xml"
            catalogs = {}
            for entry in (name, f"./{name}", "."):
                with self.subTest(level=level, entry=entry):
                    with self._open_in(safe, entry) as product:
                        self.assertEqual(product.path, expected_root)
                        self.assertEqual(product.level, level)
                        self.assertEqual(
                            product.bands,
                            (Sentinel2Band(
                                "B02", 10, f"GRANULE/G/IMG_DATA/{stem}.jp2", True,
                            ),),
                        )
                        reader = product.open_band("B02")
                        catalogs[entry] = (product.path, product.level, product.crs.to_epsg(),
                                           product.bands, product.missing_spectral_assets)
                    with reader:
                        self.assertEqual((reader.width, reader.height, reader.count), (12, 6, 1))
                        self.assertEqual(reader.transform.to_gdal(),
                                         (300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0))
                        catalogs[entry] += (reader.crs.to_epsg(), reader.nodata, reader.scales,
                                            reader.offsets, reader.tags())
            self.assertEqual(catalogs[name], catalogs["."])
            self.assertEqual(catalogs[f"./{name}"], catalogs["."])

            with self.subTest(level=level, control="missing"):
                with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                    self._open_in(safe, f"MTD_MSI{other}.xml")
                self.assertEqual(caught.exception.code, 4)

            for control, code in (("asset_escape", 1), ("escape", 1)):
                if control == "asset_escape":
                    link = safe / f"GRANULE/G/IMG_DATA/{stem}.jp2"
                else:
                    link = safe / name
                target = self.directory / f"{level}-{control}-outside{link.suffix}"
                link.rename(target)
                link.symlink_to(target)
                with self.subTest(level=level, control=control):
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        self._open_in(safe, name)
                    self.assertEqual(caught.exception.code, code)
                link.unlink()
                target.rename(link)

    def test_native_root_buffer_contract(self):
        safe = _write_safe(self.directory / "buffer-é.SAFE", "L1C", {"T_B02": "band_10m.jp2"})
        expected = os.fsencode(safe.resolve()) + b"\0"
        with cugeo.raster.open(safe) as product:
            query = sentinel2._library().cugeo_raster_sentinel2_product_get_root_v1
            required = ct.c_size_t(999)
            error = _dirty_error()
            self.assertEqual(query(product._product, None, 0, ct.byref(required), ct.byref(error)), 0)
            self._assert_error_record(error, 0)
            self.assertEqual(required.value, len(expected))
            for capacity in (0, 1, len(expected) - 1, len(expected), len(expected) + 1):
                with self.subTest(capacity=capacity):
                    buffer = ct.create_string_buffer(b"x" * (len(expected) + 1))
                    error = _dirty_error()
                    status = query(product._product, buffer, capacity,
                                   ct.byref(required), ct.byref(error))
                    self.assertEqual(status, 3 if capacity < len(expected) else 0)
                    self._assert_error_record(error, status)
                    self.assertEqual(required.value, len(expected))
                    if capacity >= len(expected):
                        self.assertEqual(buffer.raw[:len(expected)], expected)
                        self.assertEqual(buffer.raw[len(expected):len(expected) + 1], b"x")
                    elif capacity:
                        self.assertEqual(buffer.raw[:2], b"\0x")
                    else:
                        self.assertEqual(buffer.raw[:1], b"x")
            error = _dirty_error()
            self.assertEqual(query(product._product, None, 1, ct.byref(required), ct.byref(error)), 1)
            self._assert_error_record(error, 1)
            self.assertEqual(required.value, len(expected))
            buffer = ct.create_string_buffer(b"dirty")
            error = _dirty_error()
            self.assertEqual(query(product._product, buffer, len(buffer), None, ct.byref(error)), 1)
            self._assert_error_record(error, 1)
            self.assertEqual(buffer.value, b"")
            required.value = 999
            buffer.value = b"dirty"
            error = _dirty_error()
            self.assertEqual(query(None, buffer, len(buffer), ct.byref(required), ct.byref(error)), 1)
            self._assert_error_record(error, 1)
            self.assertEqual((required.value, buffer.value), (0, b""))
            copied = ct.create_string_buffer(len(expected))
            error = _dirty_error()
            self.assertEqual(query(product._product, copied, 1, ct.byref(required), ct.byref(error)), 3)
            self._assert_error_record(error, 3)
            self.assertEqual(query(product._product, copied, len(copied),
                                   ct.byref(required), ct.byref(error)), 0)
            self._assert_error_record(error, 0)
            self.assertEqual(query(product._product, copied, len(copied),
                                   ct.byref(required), None), 0)
        self.assertEqual(copied.raw, expected)

    def test_unresolved_jp2_safe_crs_keeps_raw_codes_and_pixel_metadata(self):
        safe = _write_safe(self.directory / "UNRESOLVED.SAFE", "L1C", {"T_B02": "band_10m.jp2"})
        jp2 = safe / "GRANULE/G/IMG_DATA/T_B02.jp2"
        expected = gdal.Open(str(jp2)).ReadAsArray()
        data = bytearray(jp2.read_bytes())
        base = data.index(bytes.fromhex("b14bf8bd083d4b43a5ae8cd7d5a6ce03")) + 16
        self.assertEqual(data[base:base+2], b"II")
        ifd = base + struct.unpack_from("<I", data, base+4)[0]
        changed = False
        for index in range(struct.unpack_from("<H", data, ifd)[0]):
            entry = ifd + 2 + index * 12
            tag, kind, count, offset = struct.unpack_from("<HHII", data, entry)
            if tag != 34735:
                continue
            self.assertEqual(kind, 3)
            for key in range(4, count, 4):
                position = base + offset + key * 2
                ident, location, length, value = struct.unpack_from("<HHHH", data, position)
                if ident == 3072:
                    self.assertEqual((location, length, value), (0, 1, 32619))
                    struct.pack_into("<H", data, position+6, 65530)
                    changed = True
        self.assertTrue(changed)
        jp2.write_bytes(data)
        tile = safe / "GRANULE/G/MTD_TL.xml"
        tile.write_text(tile.read_text().replace("EPSG:32619", "EPSG:65530"))
        np.testing.assert_array_equal(gdal.Open(str(jp2)).ReadAsArray(), expected)
        with Jpeg2000Source(jp2) as source:
            native = cugeo.raster._core._Jpeg2000GeoreferenceV1()
            native.abi_size = ct.sizeof(native)
            error = cugeo.raster._core._error()
            self.assertEqual(cugeo.raster._core._lib().cugeo_raster_jpeg2000_source_georeference_v1(
                source._source, ct.byref(native), ct.byref(error)), 0)
            self.assertEqual((native.has_epsg, native.epsg), (1, 65530))
            with self.assertRaises(cugeo.raster.UnsupportedError) as failure:
                _ = source.georeference.crs
            self.assertEqual(failure.exception.code, 2)
        with cugeo.raster.open(safe) as product:
            with self.assertRaises(cugeo.raster.UnsupportedError) as failure:
                _ = product.crs
            self.assertEqual(failure.exception.code, 2)
            with product.open_band("B02") as reader:
                self.assertEqual((reader.width, reader.height, reader.count), (12, 6, 1))
                with self.assertRaises(cugeo.raster.UnsupportedError) as failure:
                    _ = reader.crs
                self.assertEqual(failure.exception.code, 2)
                self.assertIsNotNone(reader.metadata)

    def test_database_unavailable_defers_crs_errors_for_jp2_and_safe(self):
        safe = _write_safe(self.directory / "CRS.SAFE", "L1C", {"T_B02": "band_10m.jp2"})
        jp2 = safe / "GRANULE/G/IMG_DATA/T_B02.jp2"
        expected = gdal.Open(str(jp2)).ReadAsArray()
        self.assertEqual(expected.shape, (6, 12))
        empty = self.directory / "empty-proj"
        empty.mkdir()
        program = """
import sys
import cugeo.raster as raster
from cugeo.raster.io.sentinel2 import Sentinel2Band, Sentinel2Conversion, Sentinel2Product, Sentinel2Radiometry, Sentinel2SourceOffset, Sentinel2SourceOffsetState
from cugeo.raster.io.jpeg2000 import Jpeg2000Source
from cugeo.raster.io import sentinel2
import ctypes as ct

def unavailable(get):
    for _ in range(3):
        try: get()
        except raster.CugeoRasterError as error:
            assert error.code == 4, (type(error), error.code)
        else: raise AssertionError('missing database was admitted')

with Jpeg2000Source(sys.argv[1]) as source:
    assert (source.info.width, source.info.height) == (12, 6)
    unavailable(lambda: source.georeference.crs)
with raster.open(sys.argv[2]) as product:
    unavailable(lambda: product.crs)
    native = sentinel2._InfoV1()
    native.abi_size = ct.sizeof(native)
    error = sentinel2._core._error()
    assert sentinel2._core._lib().cugeo_raster_sentinel2_product_info_v1(product._product, ct.byref(native), ct.byref(error)) == 0
    assert native.has_epsg and native.epsg == 32619
    with product.open_band('B02') as reader:
        assert (reader.width, reader.height, reader.count) == (12, 6, 1)
        assert reader.transform.to_gdal() == (300000., 10., 0., 4700040., 0., -10.)
        unavailable(lambda: reader.crs)
        unavailable(lambda: reader.radiometry.crs)
        assert reader.metadata is not None
"""
        environment = dict(os.environ, PROJ_DATA=str(empty), PROJ_LIB=str(empty))
        result = subprocess.run([sys.executable, "-c", program, str(jp2), str(safe)],
                                env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_l1c_catalog_opens_bands_as_ordinary_readers(self):
        safe = _write_safe(
            self.directory / "S2A_TEST.SAFE",
            "L1C",
            {"T_B01": "band_60m.jp2", "T_B02": "band_10m.jp2", "T_B03": None, "T_TCI": None},
        )
        for path in (safe, safe / "MTD_MSIL1C.xml"):
            with self.subTest(path=path.name), cugeo.raster.open(path) as product:
                self.assertIsInstance(product, Sentinel2Product)
                self.assertFalse(hasattr(product, "read"))
                self.assertEqual(
                    (product.level, product.processing_baseline, product.crs.to_epsg()),
                    ("L1C", "05.10", 32619),
                )
                self.assertEqual(product.path, str(safe.resolve()))
                self.assertEqual(
                    [(band.name, band.resolution_metres, band.present) for band in product.bands],
                    [("B01", 60, True), ("B02", 10, True), ("B03", 10, False)],
                )
                self.assertEqual(product.bands[1].path, "GRANULE/G/IMG_DATA/T_B02.jp2")
                self.assertEqual([b.name for b in product.missing_spectral_assets], ["B03"])

        product = cugeo.raster.open(safe)
        reader = product.open_band("B02")
        product.close()
        with self.assertRaisesRegex(ValueError, "closed"):
            product.open_band("B01")
        for resolution in (20.9, "20"):
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                product.open_band("B02", resolution_metres=resolution)
        with reader:
            self.assertIsInstance(reader, cugeo.raster.io.DatasetReader)
            self.assertEqual((reader.width, reader.height, reader.count), (12, 6, 1))
            self.assertEqual(reader.crs.to_epsg(), 32619)
            self.assertEqual(reader.transform.to_gdal(), (300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0))
            self.assertEqual((reader.nodata, reader.scales, reader.offsets), (0.0, (0.0001,), (-0.1,)))
            self.assertEqual(reader.tags()["PROCESSING_BASELINE"], "05.10")
            self.assertEqual(reader.tags(1)["RADIO_ADD_OFFSET"], "-1000")
            self.assertEqual(reader.metadata.images[0].band_info[0].nodata, 0.0)

    def test_l2a_band_selection_requires_a_resolution_when_ambiguous(self):
        safe = _write_safe(
            self.directory / "S2B_TEST.SAFE",
            "L2A",
            {
                "R10m/T_B02_10m": "band_10m.jp2",
                "R20m/T_B02_20m": "band_20m.jp2",
                "R20m/T_SCL_20m": None,
            },
        )
        with cugeo.raster.open(safe) as product:
            with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "10 m, 20 m; select a resolution"):
                product.open_band("B02")
            with product.open_band("B02", resolution_metres=20) as reader:
                self.assertEqual((reader.width, reader.height), (6, 3))
                self.assertEqual(reader.tags(1)["BOA_ADD_OFFSET"], "-1000")
            with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "not referenced at 60 m"):
                product.open_band("B02", resolution_metres=60)

    def _special_product(self, level, records):
        images = ({"G_B02": "band_10m.jp2"} if level == "L1C" else
                  {"R10m/G_B02_10m": "band_10m.jp2"})
        case = pathlib.Path(tempfile.mkdtemp(dir=self.directory))
        safe = _write_safe(case / f"{level}.SAFE", level, images)
        metadata = safe / f"MTD_MSI{level}.xml"
        xml = re.sub(r"<Special_Values>.*?</Special_Values>", "", metadata.read_text())
        special = "".join(
            f"<Special_Values><SPECIAL_VALUE_TEXT>{label}</SPECIAL_VALUE_TEXT>"
            f"<SPECIAL_VALUE_INDEX>{value}</SPECIAL_VALUE_INDEX></Special_Values>"
            for label, value in records
        )
        xml = xml.replace(
            "<Product_Organisation>",
            f"<PRODUCT_URI>S2A_MSI{level}_SYNTHETIC.SAFE</PRODUCT_URI>"
            "<Query_Options><PRODUCT_FORMAT>SAFE_COMPACT</PRODUCT_FORMAT>"
            "<Band_List><BAND_NAME>B2</BAND_NAME></Band_List></Query_Options>"
            "<Product_Organisation>",
        )
        metadata.write_text(xml.replace("<Product_Image_Characteristics>",
                                        "<Product_Image_Characteristics>" + special))
        return safe

    def test_special_values_follow_xsd_int_and_pinned_gdal_source_metadata(self):
        from osgeo import gdal

        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        # PSD 14.9/15.0/15.1/15.2 EUP dimap.xsd A_SPECIAL_VALUES: xs:int.
        for level in ("L1C", "L2A"):
            for lexical, expected in (("0", 0), ("+00017", 17), ("-0000", 0),
                                      (" \t-23\n", -23), ("&#13;-23&#13;", -23), ("65535", 65535),
                                      ("-2147483648", -2147483648),
                                      ("2147483647", 2147483647),
                                      ("0" * 40 + "17", 17)):
                with self.subTest(level=level, lexical=lexical):
                    records = [("NODATA", lexical), ("SATURATED", lexical)]
                    safe = self._special_product(level, records)
                    oracle = gdal.Open(f"SENTINEL2_{level}:{safe}/MTD_MSI{level}.xml:10m:EPSG_32619")
                    self.assertIsNotNone(oracle)
                    source_tags = oracle.GetMetadata()
                    with cugeo.raster.open(safe) as product:
                        with product.open_band("B02") as reader:
                            limits = np.iinfo(np.uint16)
                            ordinary = expected if limits.min <= expected <= limits.max else None
                            self.assertEqual(reader.nodata, ordinary)
                            self.assertEqual(reader.nodatavals, (ordinary,))
                            self.assertEqual(reader.radiometry.nodata, expected)
                            self.assertEqual(reader.radiometry.saturated, expected)
                            self.assertEqual(reader.metadata.images[0].band_info[0].nodata, expected)
                            for label, _ in records:
                                key = f"SPECIAL_VALUE_{label}"
                                self.assertEqual(int(source_tags[key]), expected)
                                self.assertEqual(reader.tags(1)[key], str(expected))
                    oracle = None
                    shutil.rmtree(safe)

    def test_special_scalar_character_data_matches_xsd(self):
        # XSD scalar content concatenates text across comments and PIs.
        for level in ("L1C", "L2A"):
            for lexical, expected in (("12<!--c-->3", 123), ("1<?pi?>7", 17),
                                      ("<!--c-->17", 17), ("17<!--c-->", 17),
                                      ("<![CDATA[1]]>7", 17)):
                for label in ("NODATA", "SATURATED"):
                    with self.subTest(level=level, lexical=lexical, label=label):
                        safe = self._special_product(level, [(label, lexical)])
                        with cugeo.raster.open(safe) as product:
                            with product.open_band("B02") as reader:
                                self.assertEqual(reader.tags(1)[f"SPECIAL_VALUE_{label}"], str(expected))
                                nodata = expected if label == "NODATA" else None
                                self.assertEqual(reader.nodata, nodata)
                                self.assertEqual(reader.metadata.images[0].band_info[0].nodata, nodata)
                        shutil.rmtree(safe)

    def test_missing_special_values_are_independently_unknown(self):
        from osgeo import gdal

        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        for level in ("L1C", "L2A"):
            for nodata, saturated in ((None, None), (0, None), (None, 65535), (0, 65535)):
                with self.subTest(level=level, nodata=nodata, saturated=saturated):
                    records = [(label, str(value)) for label, value in
                               (("NODATA", nodata), ("SATURATED", saturated))
                               if value is not None]
                    safe = self._special_product(level, records)
                    oracle = gdal.Open(f"SENTINEL2_{level}:{safe}/MTD_MSI{level}.xml:10m:EPSG_32619")
                    self.assertIsNotNone(oracle)
                    source_tags = oracle.GetMetadata()
                    with cugeo.raster.open(safe) as product:
                        reader = product.open_band("B02")
                    with reader:
                        self.assertEqual((reader.width, reader.height), (12, 6))
                        self.assertEqual(reader.nodata, nodata)
                        self.assertEqual(reader.metadata.images[0].band_info[0].nodata, nodata)
                        for label, value in (("NODATA", nodata), ("SATURATED", saturated)):
                            key = f"SPECIAL_VALUE_{label}"
                            if value is None:
                                self.assertNotIn(key, source_tags)
                                self.assertNotIn(key, reader.tags(1))
                            else:
                                self.assertEqual(int(source_tags[key]), value)
                                self.assertEqual(reader.tags(1)[key], str(value))
                    oracle = None
                    shutil.rmtree(safe)

    def test_invalid_special_values_return_code_one(self):
        invalid = ("0<!--c-->.5", "0<?pi?>.5", "214748364<!--c-->8",
                   "-214748364<?pi?>9", "17<x/>", "<x>17</x>", "0.5", "1.0", "1e2", "NaN", "INF", "-inf", "", " ",
                   "1 2", "+", "--1", "1_0", "0x10", "１２", "\u00a01\u00a0",
                   "2147483648", "-2147483649")
        for level in ("L1C", "L2A"):
            for label in ("NODATA", "SATURATED"):
                cases = [[(label, value)] for value in invalid]
                cases += [[(label, "0"), (label, "0")], [(label, "0"), (label, "1")]]
                for records in cases:
                    with self.subTest(level=level, records=records):
                        safe = self._special_product(level, records)
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as error:
                            cugeo.raster.open(safe)
                        self.assertEqual(error.exception.code, 1)
                        shutil.rmtree(safe)

    def test_missing_and_escaping_assets_are_reported(self):
        safe = _write_safe(self.directory / "S2A_MISSING.SAFE", "L1C", {"T_B02": None})
        with cugeo.raster.open(safe) as product:
            with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "not present"):
                product.open_band("B02")
            with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "does not reference band"):
                product.open_band("B04")

        outside = self.directory / "outside.jp2"
        shutil.copyfile(FIXTURES / "band_10m.jp2", outside)
        safe = _write_safe(self.directory / "S2A_ESCAPE.SAFE", "L1C", {"T_B02": None})
        (safe / "GRANULE/G/IMG_DATA").mkdir(parents=True)
        (safe / "GRANULE/G/IMG_DATA/T_B02.jp2").symlink_to(outside)
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "outside the product"):
            cugeo.raster.open(safe)

    def test_non_product_directories_are_rejected(self):
        with self.assertRaisesRegex(cugeo.raster.UnsupportedError, "neither MTD_MSIL1C.xml"):
            cugeo.raster.open(self.directory)

    def test_l2a_resolution_requires_an_integer_index_in_uint32_range(self):
        safe = _write_safe(
            self.directory / "S2B_TEST.SAFE",
            "L2A",
            {
                "R10m/T_B02_10m": "band_10m.jp2",
                "R20m/T_B02_20m": "band_20m.jp2",
            },
        )

        class IndexResolution:
            def __index__(self):
                return 20

        class IntOnlyResolution:
            def __int__(self):
                return 20

        with cugeo.raster.open(safe) as product:
            for resolution in (20, np.int64(20), IndexResolution()):
                with self.subTest(resolution=resolution), product.open_band(
                    "B02", resolution_metres=resolution
                ) as reader:
                    self.assertEqual((reader.width, reader.height), (6, 3))
                    self.assertEqual(reader.tags(1)["RESOLUTION_METRES"], "20")

            for resolution in (20.9, 20.0, "20", IntOnlyResolution()):
                with self.subTest(resolution=resolution), self.assertRaises(TypeError):
                    product.open_band("B02", resolution_metres=resolution)

            for resolution in (0, -1, 4294967296, 4294967316):
                with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                    product.open_band("B02", resolution_metres=resolution)

    def test_l2a_in_range_unreferenced_resolutions_use_native_error(self):
        safe = _write_safe(
            self.directory / "S2B_TEST.SAFE",
            "L2A",
            {"R20m/T_B02_20m": "band_20m.jp2"},
        )
        with cugeo.raster.open(safe) as product:
            with product.open_band("B02", resolution_metres=None) as reader:
                self.assertEqual(reader.tags(1)["RESOLUTION_METRES"], "20")
            for resolution in (1, 4294967295):
                with self.subTest(resolution=resolution), self.assertRaises(
                    cugeo.raster.CugeoRasterError
                ) as failure:
                    product.open_band("B02", resolution_metres=resolution)
                self.assertEqual(failure.exception.code, 1)

    def test_external_pinned_l1c(self):
        configured = os.environ.get("CUGEO_RASTER_L1C_SAFE_DIRECTORY")
        if not configured:
            self.skipTest("set CUGEO_RASTER_L1C_SAFE_DIRECTORY for the external L1C product")
        with cugeo.raster.open(configured) as product:
            self.assertEqual((product.level, product.processing_baseline), ("L1C", "05.12"))
            self.assertEqual(product.crs.to_epsg(), 32619)
            self.assertEqual(len(product.bands), 13)
            b02 = next(band for band in product.bands if band.name == "B02")
            hasher = hashlib.sha256()
            with open(os.path.join(product.path, b02.path), "rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    hasher.update(block)
            self.assertEqual(
                hasher.hexdigest(),
                "20cc8b4a5a81f91f83fdf2e1ed2acec1e27b18401bb38229c244ad3c71304ac0",
            )
            for name, resolution, size in (
                ("B02", 10, 10980), ("B05", 20, 5490), ("B8A", 20, 5490),
                ("B01", 60, 1830), ("B10", 60, 1830),
            ):
                with self.subTest(band=name), product.open_band(name) as reader:
                    self.assertEqual((reader.width, reader.height), (size, size))
                    self.assertEqual(reader.metadata.images[0].band_info[0].bits_per_sample, 15)
                    self.assertEqual(
                        reader.transform.to_gdal(),
                        (300000.0, resolution, 0.0, 4700040.0, 0.0, -resolution),
                    )
                    self.assertEqual((reader.nodata, reader.scales, reader.offsets), (0.0, (0.0001,), (-0.1,)))
                    self.assertEqual(reader.tags(1)["SPECIAL_VALUE_SATURATED"], "65535")

    def test_external_partial_l1c_extraction(self):
        configured = os.environ.get("CUGEO_RASTER_L1C_PARTIAL_SAFE_DIRECTORY")
        if not configured:
            self.skipTest("set CUGEO_RASTER_L1C_PARTIAL_SAFE_DIRECTORY for the partial L1C extraction")
        with cugeo.raster.open(configured) as product:
            self.assertEqual(len(product.bands), 13)
            self.assertEqual(len(product.missing_spectral_assets), 12)
            with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "not present"):
                product.open_band("B03")
            with product.open_band("B02") as reader:
                self.assertEqual((reader.width, reader.height), (10980, 10980))


if __name__ == "__main__":
    unittest.main()
