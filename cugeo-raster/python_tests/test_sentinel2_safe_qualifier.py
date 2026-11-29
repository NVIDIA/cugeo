# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from dataclasses import replace
import io
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from types import MappingProxyType
from unittest import mock
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from osgeo import gdal

import numpy as np

import cugeo.raster
from cugeo.raster.io.sentinel2 import Sentinel2SourceOffsetState
from python_tests.test_sentinel2_safe import _write_safe
from python_tests.test_sentinel2_l1b import copy_granule, DIMENSIONS, FIXTURES


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sentinel2_qualifier", ROOT / "tools/qualify-sentinel2-safe.py"
)
qualifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualifier)


class Override:
    def __init__(self, original, **facts):
        self.original, self.facts = original, facts

    def __getattr__(self, name):
        return self.facts[name] if name in self.facts else getattr(self.original, name)


class SafeGroupQualificationTests(unittest.TestCase):
    def test_qualification_input_state_detects_replaced_components_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = pathlib.Path(directory)
            product = parent / "product.SAFE"
            product.mkdir()
            xml = product / "MTD_MSIL2A.xml"
            xml.write_bytes(b"product metadata")
            image = product / "GRANULE" / "tile" / "IMG_DATA" / "B02.jp2"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"band")
            manifest = parent / "manifest.json"
            manifest.write_bytes(b"inventory")
            initial = qualifier.qualification_input_state(xml, manifest)
            self.assertEqual(initial, qualifier.qualification_input_state(product, manifest))
            image.write_bytes(b"data")
            later = initial[image][3] + 1_000_000_000
            os.utime(image, ns=(later, later))
            rewritten = qualifier.qualification_input_state(xml, manifest)
            self.assertNotEqual(initial, rewritten)
            replacement = parent / "replacement"
            replacement.write_bytes(image.read_bytes())
            replacement.replace(image)
            replaced = qualifier.qualification_input_state(xml, manifest)
            self.assertNotEqual(rewritten, replaced)
            manifest.write_bytes(b"different")
            later = replaced[manifest][3] + 1_000_000_000
            os.utime(manifest, ns=(later, later))
            self.assertNotEqual(replaced, qualifier.qualification_input_state(xml, manifest))

    def test_missing_manifest_is_rejected_before_opening_the_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            missing = root / "absent.json"
            output = root / "result.json"
            with mock.patch.object(qualifier.cugeo.raster, "open") as opened, redirect_stderr(io.StringIO()):
                status = qualifier.main([str(root), "--corpus-manifest", str(missing), "--output", str(output)])
            opened.assert_not_called()
            self.assertEqual(status, 77)
            self.assertEqual(json.loads(output.read_text())["status"], "skipped")


    def test_rejects_float32_comparison_budget_outside_positive_uint64(self):
        for budget in (0, -1, 1 << 64):
            with self.subTest(budget=budget), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as failure:
                    qualifier.main(["unused.SAFE", "--conversion-memory-budget-bytes", str(budget)])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("positive uint64", stderr.getvalue())

    def test_group_discovery_rejects_a_permuted_native_directory(self):
        prefix = "SENTINEL2_L2A:/origin/MTD_MSIL2A.xml"
        names = [f"{prefix}:{selector}:EPSG_32619" for selector in ("10m", "20m", "60m", "TCI")]
        product = mock.Mock(level="L2A", path="/origin", subdatasets=names)
        rasterio = mock.MagicMock()
        rasterio.open.return_value.__enter__.return_value.subdatasets = names
        self.assertEqual(qualifier.group_names(product, rasterio), names)
        product.subdatasets = [names[1], names[0], *names[2:]]
        with self.assertRaisesRegex(qualifier.QualificationError, "native group discovery"):
            qualifier.group_names(product, rasterio)

    def test_typed_group_identity_rejects_mismatched_reference_fields(self):
        fixture = ROOT / "tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE"
        with cugeo.raster.open(fixture) as product:
            names = product.subdatasets
            identifiers = qualifier.native_group_ids(product, names)
            self.assertEqual([value.selector for value, _ in identifiers], [1, 2, 3, 4])
            for label, first in (
                ("selector", names[1]),
                ("level", names[0].replace("SENTINEL2_L2A:", "SENTINEL2_L1C:", 1)),
                ("path", names[0].replace("/MTD_MSIL2A.xml:", "/wrong.xml:", 1)),
                ("CRS", names[0].replace(":EPSG_32619", ":EPSG_32618", 1)),
            ):
                with self.subTest(field=label):
                    self.assertNotEqual(first, names[0])
                    with self.assertRaisesRegex(qualifier.QualificationError, "native typed discovery differs"):
                        qualifier.native_group_ids(product, [first, *names[1:]])

    def test_typed_groups_open_after_the_catalog_closes(self):
        from cugeo.raster.io._safe_subdataset import SafeSubdataset

        fixture = ROOT / "tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE"
        with cugeo.raster.open(fixture) as product:
            names = product.subdatasets
            identifiers = qualifier.native_group_ids(product, names)
        for name, native_id, count in zip(names, identifiers, (4, 11, 7, 3), strict=True):
            with self.subTest(name=name), SafeSubdataset._open_typed(name, *native_id) as reader:
                self.assertEqual(reader.count, count)
                self.assertEqual(reader.name, name)
                self.assertEqual(reader.crs.to_epsg(), 32619)
        identifier, path = identifiers[0]
        identifier.selector = 2**32 - 1
        with self.assertRaises(cugeo.raster.UnsupportedError) as raised:
            with SafeSubdataset._open_typed(names[0], identifier, path):
                self.fail("invalid native selector opened")
        self.assertEqual(raised.exception.code, 2)

    def test_group_qualification_requires_manifest_before_discovery(self):
        fixture = ROOT / "tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE"
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "result.json"
            with (mock.patch.object(qualifier, "group_reference", return_value=object()),
                  mock.patch.object(qualifier, "group_names", side_effect=AssertionError(
                      "group discovery ran before corpus authentication",
                  )) as discovery,
                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                status = qualifier.main([str(fixture), "--subdatasets", "--output", str(output)])
            self.assertEqual(status, 1)
            discovery.assert_not_called()
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("requires --corpus-manifest", report["error"])

    def test_group_metadata_comparison_rejects_permuted_band_descriptions(self):
        reference = mock.Mock()
        reference.descriptions = ("red", "green", "blue")
        reader = Override(reference, descriptions=("blue", "green", "red"))
        with self.assertRaisesRegex(qualifier.QualificationError, "descriptions differs"):
            qualifier.compare_group_metadata(reader, reference)


class SafeAssetQualificationTests(unittest.TestCase):
    def test_l1c_auxiliary_inventory_rejects_duplicate_tci(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ROOT / "tests/data/sentinel2_safe/SUBDATASETS/L1C.SAFE"
            root = pathlib.Path(directory) / fixture.name
            shutil.copytree(fixture, root)
            xml = root / "MTD_MSIL1C.xml"
            (tile_xml,) = root.glob("GRANULE/*/MTD_TL.xml")
            document = ET.parse(xml)
            (granule,) = document.findall(".//Granule")
            (tci,) = [image.text for image in granule.findall("IMAGE_FILE") if image.text.endswith("_TCI")]
            authentication = {"materialized_product": {"required_members": [{"path": str(root / f"{tci}.jp2")}]}}
            with cugeo.raster.open(root) as product:
                references, *_ = qualifier.asset_reference_inventory(product, tile_xml, authentication)
                self.assertEqual(references, {("TCI", 10): f"{tci}.jp2"})
                duplicate = ET.Element("IMAGE_FILE")
                duplicate.text = f"alternate/{tci}"
                granule.insert(0, duplicate)
                document.write(xml)
                with self.assertRaisesRegex(qualifier.QualificationError, "duplicate auxiliary inventory"):
                    qualifier.asset_reference_inventory(product, tile_xml, authentication)

    def test_auxiliary_inventory_rejects_missing_or_redirected_sources(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        fixture = ROOT / "tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE"
        root = pathlib.Path(directory.name) / fixture.name
        shutil.copytree(fixture, root)
        product_xml = root / "MTD_MSIL2A.xml"
        document = ET.parse(product_xml)
        (granule,) = document.findall(".//Granule")
        (tci,) = [image.text for image in granule.findall("IMAGE_FILE") if image.text.endswith("_TCI_10m")]
        for resolution in (20, 60):
            path = tci.replace("10m", f"{resolution}m")
            ET.SubElement(granule, "IMAGE_FILE").text = path
            shutil.copyfile(root / f"{tci}.jp2", root / f"{path}.jp2")
        document.write(product_xml)
        (tile_xml,) = root.glob("GRANULE/*/MTD_TL.xml")
        inventory = [{"path": str(p)} for p in root.rglob("*.jp2")]
        with cugeo.raster.open(root) as product:
            materialized = {"required_members": inventory}
            authentication = {"materialized_product": materialized}
            references, *_ = qualifier.asset_reference_inventory(product, tile_xml, authentication)
            self.assertEqual(len(references), 13)
            original_xml = product_xml.read_bytes()
            try:
                for kind, value_text, unit in (
                    ("AOT", None, "none"),
                    ("WVP", None, "cm"),
                    ("WVP", "nan", "cm"),
                    ("WVP", "inf", "cm"),
                    ("WVP", "0", "cm"),
                    ("WVP", "-1", "cm"),
                    ("WVP", "1000", None),
                ):
                    with self.subTest(kind=kind, value=value_text, unit=unit):
                        edited = ET.fromstring(original_xml)
                        tag = f"{kind}_QUANTIFICATION_VALUE"
                        parent = edited.find(f".//{tag}/..")
                        value = parent.find(tag)
                        if value_text is None:
                            parent.remove(value)
                        else:
                            value.text = value_text
                            if unit is None:
                                del value.attrib["unit"]
                            else:
                                value.set("unit", unit)
                        ET.ElementTree(edited).write(product_xml)
                        with self.assertRaisesRegex(qualifier.QualificationError, f"{kind} quantification"):
                            qualifier.asset_reference_inventory(product, tile_xml, authentication)
            finally:
                product_xml.write_bytes(original_xml)
            path = references[("CLD", 20)]
            with self.subTest(duplicate="product"):
                duplicate = ET.Element("IMAGE_FILE")
                duplicate.text = f"alternate/{tci}"
                granule.insert(0, duplicate)
                try:
                    document.write(product_xml)
                    with self.assertRaisesRegex(qualifier.QualificationError, "duplicate auxiliary inventory"):
                        qualifier.asset_reference_inventory(product, tile_xml, authentication)
                finally:
                    product_xml.write_bytes(original_xml)
            with self.subTest(duplicate="tile"):
                tile = ET.parse(tile_xml)
                parent = tile.find(".//MASK_FILENAME/..")
                duplicate = ET.Element("MASK_FILENAME", type="MSK_CLDPRB")
                duplicate.text = f"alternate/{path}"
                parent.insert(0, duplicate)
                changed = root / "duplicate-tile.xml"
                tile.write(changed)
                with self.assertRaisesRegex(qualifier.QualificationError, "duplicate auxiliary inventory"):
                    qualifier.asset_reference_inventory(product, changed, authentication)
            materialized["required_members"] = [entry for entry in inventory if entry["path"] != str(root / path)]
            with self.assertRaisesRegex(qualifier.QualificationError, "outside the authenticated inventory"):
                qualifier.asset_reference_inventory(product, tile_xml, authentication)
            materialized["required_members"] = inventory
            assets = [replace(asset, path="different.jp2") if asset.path == path else asset
                      for asset in product.assets]
            with self.assertRaisesRegex(qualifier.QualificationError, "native auxiliary inventory differs"):
                qualifier.asset_reference_inventory(Override(product, assets=assets), tile_xml, authentication)
            present = next(asset for asset in product.assets if asset.path == path)
            with self.assertRaisesRegex(qualifier.QualificationError, "native auxiliary inventory differs"):
                duplicate_assets = (*product.assets, present)
                qualifier.asset_reference_inventory(Override(product, assets=duplicate_assets), tile_xml, authentication)
            tile = ET.parse(tile_xml)
            for parent in tile.iter():
                for member in parent.findall("MASK_FILENAME"):
                    if member.text == path:
                        parent.remove(member)
            with tempfile.TemporaryDirectory() as directory:
                changed = pathlib.Path(directory) / "MTD_TL.xml"
                tile.write(changed)
                with self.assertRaisesRegex(qualifier.QualificationError, "incomplete auxiliary inventory"):
                    qualifier.asset_reference_inventory(product, changed, authentication)

    def test_auxiliary_qualification_reports_class_labels_and_requires_fractional_refusal(self):
        class DeviceArray(np.ndarray):
            def get(self):
                return np.asarray(self)

        expected = np.arange(61 * 79, dtype=np.uint16).reshape(61, 79)
        reference = mock.Mock(width=160, height=160, indexes=(1,))
        reference.read.return_value = expected
        classes = {0: "SC_NODATA", 6: "SC_WATER"}
        asset = mock.Mock(resolution_metres=20, classes=MappingProxyType(classes), nodata=0,
                          quantification=None, units=None)
        asset.kind.value = "SCL"
        asset.transform.to_gdal.return_value = (0, 20, 0, 0, 0, -20)
        asset.crs.to_epsg.return_value = 32619
        reader = mock.Mock(sentinel2_asset=asset, shape=expected.shape, dtypes=("uint16",))
        failure = None
        storage = None

        def allocate(*args, **kwargs):
            nonlocal storage
            storage = np.full(*args, **kwargs).view(DeviceArray)
            return storage

        def read(indexes, *, window=None, out=None, **options):
            if out is None:
                full = expected[None].copy().view(DeviceArray)
                if failure == "pixel":
                    full[0, 0, 0] ^= 1
                return full
            if window.col_off != int(window.col_off) and failure != "accepted":
                if failure == "write":
                    out[0, 0] ^= 1
                raise cugeo.raster.UnsupportedError("fractional test window", code=3 if failure == "code" else 2)
            out[...] = expected
            if failure == "padding":
                storage[..., -1] = 0
            return out

        reader.read.side_effect = read
        cupy = mock.Mock(full=allocate)
        reference_windows = mock.Mock(Window=cugeo.raster.windows.Window)
        with mock.patch.dict(sys.modules, {"cupy": cupy, "rasterio.windows": reference_windows}):
            report = qualifier.qualify_asset(reader, reference, nullcontext(), None)
            encoded = json.loads(json.dumps(report, default=list))
            self.assertEqual(encoded["classes"], {"0": "SC_NODATA", "6": "SC_WATER"})
            self.assertEqual(encoded["fractional_window"], {"code": 2, "output_unchanged": True})
            for failure, message in (
                ("accepted", "fractional native window was accepted"),
                ("padding", "row padding changed"),
                ("code", "incorrect refusal class"),
                ("write", "rejected operation output: samples differ"),
                ("pixel", "component 1: samples differ"),
            ):
                with self.subTest(failure=failure):
                    with self.assertRaisesRegex(qualifier.QualificationError, message):
                        qualifier.qualify_asset(reader, reference, nullcontext(), None)

    def test_changed_scene_class_fails_metadata_comparison(self):
        grid = (300000.0, 20.0, 0.0, 4800000.0, 0.0, -20.0)
        classes = {0: "SC_NODATA", 6: "SC_WATER"}
        asset = mock.Mock(resolution_metres=20, classes=classes, nodata=0,
                          quantification=None, units=None)
        asset.kind.value = "SCL"
        asset.transform.to_gdal.return_value = grid
        asset.crs.to_epsg.return_value = 32619
        reader = mock.Mock(sentinel2_asset=asset, shape=(12, 16), dtypes=("uint8",))
        reference = mock.Mock(shape=(12, 16), dtypes=("uint8",), count=1)
        qualifier.verify_asset_metadata(reader, reference, "SCL", 20, grid, 32619, classes, {})
        asset.classes = {0: "SC_NODATA", 6: "SC_VEGETATION"}
        with self.assertRaisesRegex(qualifier.QualificationError, "incorrect scene classes"):
            qualifier.verify_asset_metadata(reader, reference, "SCL", 20, grid, 32619, classes, {})
        asset.classes = classes
        for properties, target in (
            ({"shape": (12, 15)}, "incorrect native type or shape"),
            ({"dtypes": ("uint16",)}, "incorrect native type or shape"),
            ({"count": 3}, "incorrect reference component count"),
        ):
            with self.subTest(properties=properties):
                with self.assertRaisesRegex(qualifier.QualificationError, target):
                    qualifier.verify_asset_metadata(
                        reader, Override(reference, **properties), "SCL", 20, grid, 32619, classes, {},
                    )
        for expected_grid, expected_epsg in (((300020.0, *grid[1:]), 32619), (grid, 32618)):
            with self.subTest(grid=expected_grid, epsg=expected_epsg):
                with self.assertRaisesRegex(qualifier.QualificationError, "incorrect native grid"):
                    qualifier.verify_asset_metadata(reader, reference, "SCL", 20, expected_grid, expected_epsg, classes, {})
        asset.nodata = 1
        with self.assertRaisesRegex(qualifier.QualificationError, "incorrect nodata"):
            qualifier.verify_asset_metadata(reader, reference, "SCL", 20, grid, 32619, classes, {})
        asset.kind.value, asset.classes, asset.nodata, asset.units = "CLD", {}, None, "%"
        qualifier.verify_asset_metadata(reader, reference, "CLD", 20, grid, 32619, {}, {})
        asset.units = "cm"
        with self.assertRaisesRegex(qualifier.QualificationError, "incorrect source quantification or units"):
            qualifier.verify_asset_metadata(reader, reference, "CLD", 20, grid, 32619, {}, {})


class Sentinel2QualifierMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
            raise RuntimeError("Sentinel-2 metadata comparisons require GDAL 3.8.4")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = pathlib.Path(directory.name)

    def product(
        self,
        level,
        expected_quantification="10000",
        case="valid",
        gdal_quantification_key="BOA_QUANTIFICATION_VALUE",
        images=None,
    ):
        images = images if images is not None else (
            {"T_B02": "band_10m.jp2"}
            if level == "L1C"
            else {"R10m/G_B02_10m": "band_10m.jp2"}
        )
        path = _write_safe(self.directory / f"{level}-{case}.SAFE", level, images)
        metadata = path / f"MTD_MSI{level}.xml"
        xml = metadata.read_text(encoding="utf-8").replace(
            "<Product_Organisation>",
            f"<PRODUCT_URI>S2A_MSI{level}_SYNTHETIC.SAFE</PRODUCT_URI>"
            "<Query_Options><PRODUCT_FORMAT>SAFE_COMPACT</PRODUCT_FORMAT>"
            "<Band_List><BAND_NAME>B2</BAND_NAME></Band_List></Query_Options>"
            "<Product_Organisation>",
        )
        xml = xml.replace(
            "</Special_Values>",
            "</Special_Values><Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT>"
            "<SPECIAL_VALUE_INDEX>65535</SPECIAL_VALUE_INDEX></Special_Values>",
            1,
        )
        if level == "L2A" and (
            expected_quantification != "10000"
            or gdal_quantification_key != "BOA_QUANTIFICATION_VALUE"
        ):
            quantification = (
                f"<{gdal_quantification_key}>{expected_quantification}</{gdal_quantification_key}>"
                if expected_quantification is not None
                else ""
            )
            xml = xml.replace(
                "<QUANTIFICATION_VALUES_LIST>",
                f"<Quantification_Values_List>{quantification}</Quantification_Values_List>"
                "<QUANTIFICATION_VALUES_LIST>",
            )
        offset_key = "RADIO_ADD_OFFSET" if level == "L1C" else "BOA_ADD_OFFSET"
        xml = xml.replace(f'<{offset_key} band_id="0">-1000', f'<{offset_key} band_id="0">-500')
        namespace = f"https://psd-15.sentinel2.eo.esa.int/PSD/User_Product_Level-{level[1:]}.xsd"
        xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml.replace("https://example.invalid/psd", namespace, 1)
        metadata.write_text(xml, encoding="utf-8")
        return path

    def compare(self, path):
        with cugeo.raster.open(path) as product:
            band = next(
                item for item in product.bands
                if (item.name, item.resolution_metres) == ("B02", 10)
            )
            with product.open_band("B02", resolution_metres=10) as reader:
                dataset, index = qualifier.gdal_band(product, "B02", 10)
                self.assertGreater(dataset.GetRasterBand(index).ReadAsArray(0, 0, 1, 1).item(), 0)
                dataset = None
                return qualifier.compare_metadata(product, reader, band)

    def test_modern_l1c_and_l2a_match_pinned_gdal(self):
        fixtures = FIXTURES / "SCHEMA_VALID"
        for version in ("14.9", "15.0", "15.1", "15.2"):
            for level in ("L1C", "L2A"):
                with self.subTest(version=version, level=level):
                    facts = self.compare(fixtures / version / f"{level}-full.SAFE")
                    self.assertEqual(facts["quantification"], 10000.0)
                    self.assertEqual(facts["add_offset"], -1000.0)
                    self.assertEqual(facts["size"], [12, 6])
                    self.assertEqual(facts["epsg"], 32619)
                    self.assertEqual(facts["nodata"], 0.0)
                    self.assertEqual(facts["saturated"], "65535")
                    evidence = facts["surfaces"]["radiometry"]["applicability"]
                    self.assertEqual(evidence["band_id"], 1)
                    self.assertEqual(evidence["add_offset"], -1000)

    def test_explicit_pairs_keep_order_oracle_paths_and_report_identity(self):
        path = self.product("L2A", images={
            "R10m/G_B02_10m": "band_10m.jp2",
            "R20m/G_B02_20m": "band_20m.jp2",
        })
        requests = [qualifier.parse_band(value) for value in ("B02:20", "B02:10", "B02:20")]
        with cugeo.raster.open(path) as product:
            bands = qualifier.select_bands(product, requests)
            records = []
            for band, resolution in zip(bands, (20, 10, 20), strict=True):
                with qualifier.open_selected_band(product, band) as reader:
                    facts = qualifier.compare_metadata(product, reader, band)
                    record = qualifier.source_record(product, band)
                    records.append((record["band"], record["resolution_metres"]))
                    expected_path = path / f"GRANULE/G/IMG_DATA/R{resolution}m/G_B02_{resolution}m.jp2"
                    self.assertEqual(pathlib.Path(record["jp2"]["path"]), expected_path)
                    self.assertEqual(record["jp2"]["sha256"], hashlib.sha256(expected_path.read_bytes()).hexdigest())
                    jp2 = qualifier.component_reference(expected_path)
                    self.assertIsNotNone(jp2)
                    self.assertEqual(facts["size"], [jp2.RasterXSize, jp2.RasterYSize])
                    expected = np.fromfile(ROOT / f"tests/data/sentinel2_safe/band_{resolution}m.u16", dtype="<u2")
                    np.testing.assert_array_equal(jp2.ReadAsArray().ravel(), expected)
                    expected = expected.reshape(jp2.RasterYSize, jp2.RasterXSize)
                    np.testing.assert_array_equal(
                        jp2.GetRasterBand(1).ReadAsArray(0, 0, 2, 1), expected[:1, :2],
                    )
                    self.assertEqual(facts["status"], "checked")
                    self.assertEqual(facts["requested"], {"band": "B02", "resolution_metres": resolution})
                    self.assertEqual(facts["surfaces"]["component"]["path"], str(expected_path))
                    self.assertEqual(facts["surfaces"]["geometry"]["source"], str(expected_path))
                    self.assertEqual(facts["surfaces"]["radiometry"]["reference_pair"],
                                     {"band": "B02", "resolution_metres": 10})
                    self.assertEqual(reader.tags(1)["RESOLUTION_METRES"], str(resolution))
                    jp2 = None
            self.assertEqual(records, [("B02", 20), ("B02", 10), ("B02", 20)])
            with qualifier.retain_bands_and_close_catalog(product, [bands[0]]) as retained:
                self.assertTrue(product.closed)
                late, oracle_path = retained[0]
                self.assertEqual(late.tags(1)["RESOLUTION_METRES"], "20")
                jp2 = qualifier.component_reference(oracle_path)
                self.assertEqual((late.width, late.height), (jp2.RasterXSize, jp2.RasterYSize))
                self.assertEqual(late.transform.to_gdal(), jp2.GetGeoTransform())
                self.assertEqual(oracle_path, path / "GRANULE/G/IMG_DATA/R20m/G_B02_20m.jp2")
                jp2 = None

    @staticmethod
    def write_plain_component(path, resolution):
        source = gdal.Open(str(FIXTURES / f"band_{resolution}m.jp2"))
        plain = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(
            str(path), source, options=["REVERSIBLE=YES", "GEOJP2=NO", "GMLJP2=NO"],
        )
        plain = source = None

    def plain_multi_product(self, case="valid"):
        path = self.product("L2A", case=case, images={
            "R10m/G_B02_10m": "band_10m.jp2",
            "R20m/G_B02_20m": "band_20m.jp2",
        })
        self.write_plain_component(path / "GRANULE/G/IMG_DATA/R20m/G_B02_20m.jp2", 20)
        return path

    def test_geometry_without_component_georeference_uses_selected_safe_grid(self):
        path = self.plain_multi_product()
        with cugeo.raster.open(path) as product:
            band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
            with qualifier.open_selected_band(product, band) as reader:
                facts = qualifier.compare_metadata(product, reader, band)
                self.assertEqual(facts["status"], "checked")
                self.assertEqual(facts["geotransform"], [300000, 20, 0, 4700040, 0, -20])
                self.assertEqual(facts["surfaces"]["geometry"]["source"],
                                 f"SENTINEL2_L2A:{path}/MTD_MSIL2A.xml:20m:EPSG_32619")
                self.assertEqual(facts["surfaces"]["geometry"]["tile_metadata"]["resolution_metres"], 20)

    def test_native_crs_cannot_redirect_gdal_reference_selection(self):
        wrong_crs = cugeo.raster.crs.CRS.from_epsg(32618)
        l1c = self.product("L1C")
        self.write_plain_component(l1c / "GRANULE/G/IMG_DATA/T_B02.jp2", 10)
        for level, path, resolution in (
            ("L1C", l1c, 10),
            ("L2A", self.plain_multi_product(), 20),
        ):
            with self.subTest(level=level, resolution=resolution):
                xml = path / f"MTD_MSI{level}.xml"
                selected = f"SENTINEL2_{level}:{xml}:{resolution}m:EPSG_32619"
                with cugeo.raster.open(path) as product:
                    band = qualifier.select_bands(product, [qualifier.parse_band(f"B02:{resolution}")])[0]
                    misleading = Override(product, crs=wrong_crs)
                    with qualifier.open_selected_band(product, band) as reader:
                        control = qualifier.compare_metadata(product, reader, band)
                        self.assertEqual(control["status"], "checked")
                        self.assertEqual(control["epsg"], 32619)
                        self.assertEqual(control["surfaces"]["geometry"]["source"], selected)
                        with self.assertRaises(qualifier.QualificationError) as raised:
                            qualifier.compare_metadata(misleading, Override(reader, crs=wrong_crs), band)
                    report = raised.exception.report
                    self.assertEqual(report["status"], "failed")
                    self.assertEqual(report["epsg"], 32619)
                    geometry = report["surfaces"]["geometry"]
                    self.assertEqual(geometry["status"], "failed")
                    self.assertEqual(geometry["source"], selected)

    def test_absent_or_ambiguous_gdal_grid_is_unavailable(self):
        path = self.plain_multi_product()
        xml = path / "MTD_MSIL2A.xml"
        opener = gdal.Open
        catalog = opener(str(xml))
        listed = catalog.GetSubDatasets()
        selection = f"SENTINEL2_L2A:{xml}:20m"
        (selected,) = [name for name, _ in listed if name.rsplit(":", 1)[0] == selection]
        with cugeo.raster.open(path) as product:
            band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
            with qualifier.open_selected_band(product, band) as reader:
                for references in (
                    [item for item in listed if item[0] != selected],
                    [*listed, (f"{selection}:EPSG_32618", "second grid")],
                ):
                    with self.subTest(listed=len(references)):
                        modified = Override(catalog, GetSubDatasets=lambda: references)
                        with mock.patch.object(
                            gdal, "Open", side_effect=lambda name: modified if name == str(xml) else opener(name)
                        ):
                            with self.assertRaises(qualifier.UnavailableReference) as raised:
                                qualifier.compare_metadata(product, reader, band)
                        report = raised.exception.report
                        self.assertEqual(report["status"], "unavailable")
                        geometry = report["surfaces"]["geometry"]
                        self.assertEqual(geometry["status"], "unavailable")
                        self.assertEqual(geometry["source"], str(xml))
                        self.assertEqual(geometry["tile_metadata"]["resolution_metres"], 20)

    def test_absent_native_radiometry_grid_reports_catalog_source(self):
        path = self.plain_multi_product()
        xml = path / "MTD_MSIL2A.xml"
        opener = gdal.Open
        catalog = opener(str(xml))
        native_selection = f"SENTINEL2_L2A:{xml}:10m:EPSG_32619"
        listed = catalog.GetSubDatasets()
        self.assertIn(native_selection, [name for name, _ in listed])
        native_missing = [item for item in listed if item[0] != native_selection]
        modified = Override(catalog, GetSubDatasets=lambda: native_missing)
        with cugeo.raster.open(path) as product:
            band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
            with qualifier.open_selected_band(product, band) as reader, mock.patch.object(
                gdal, "Open", side_effect=lambda name: modified if name == str(xml) else opener(name)
            ):
                with self.assertRaises(qualifier.UnavailableReference) as raised:
                    qualifier.compare_metadata(product, reader, band)
        report = raised.exception.report
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["surfaces"]["geometry"]["status"], "checked")
        radiometry = report["surfaces"]["radiometry"]
        self.assertEqual(radiometry["status"], "unavailable")
        self.assertEqual(radiometry["source"], str(xml))

    def test_reader_identity_must_match_descriptor(self):
        path = self.product("L2A", images={
            "R10m/G_B02_10m": "band_10m.jp2", "R10m/G_B03_10m": "band_10m.jp2",
            "R20m/G_B02_20m": "band_20m.jp2",
        })
        with cugeo.raster.open(path) as product:
            descriptor = qualifier.select_bands(product, [qualifier.parse_band("B02:10")])[0]
            for request in ("B03:10", "B02:20"):
                with self.subTest(request=request):
                    band = qualifier.select_bands(product, [qualifier.parse_band(request)])[0]
                    with qualifier.open_selected_band(product, band) as reader:
                        with self.assertRaises(qualifier.QualificationError) as raised:
                            qualifier.compare_metadata(product, reader, descriptor)
                        self.assertEqual(raised.exception.report["surfaces"]["identity"]["status"], "failed")

    def test_missing_reader_tags_are_failed_not_unavailable(self):
        path = self.product("L2A")
        with cugeo.raster.open(path) as product:
            band = product.bands[0]
            with cugeo.raster.open(path / band.path) as reader:
                with self.assertRaises(qualifier.QualificationError) as raised:
                    qualifier.compare_metadata(product, reader, band)
                self.assertEqual(raised.exception.report["status"], "failed")
                self.assertEqual(raised.exception.report["surfaces"]["identity"]["status"], "failed")

    def test_empty_source_reference_values_are_unavailable(self):
        for field in ("BOA_QUANTIFICATION_VALUE", "BOA_ADD_OFFSET"):
            with self.subTest(field=field):
                path = self.product("L2A", case=field)
                with cugeo.raster.open(path) as product:
                    band = product.bands[0]
                    with qualifier.open_selected_band(product, band) as reader:
                        metadata = path / "MTD_MSIL2A.xml"
                        tree = ET.parse(metadata)
                        for element in tree.iter(field):
                            element.text = None
                        tree.write(metadata)
                        with self.assertRaises(qualifier.UnavailableReference) as raised:
                            qualifier.compare_metadata(product, reader, band)
                        self.assertEqual(raised.exception.report["surfaces"]["radiometry"]["status"], "unavailable")

    def test_incomplete_tile_grid_is_unavailable_with_selected_source(self):
        for missing in ("Geoposition", "Size", "ULX", "HORIZONTAL_CS_CODE"):
            with self.subTest(missing=missing):
                path = self.plain_multi_product(case=missing)
                with cugeo.raster.open(path) as product:
                    band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
                    with qualifier.open_selected_band(product, band) as reader:
                        tile = path / "GRANULE/G/MTD_TL.xml"
                        tree = ET.parse(tile)
                        geocoding = tree.getroot().find("{*}Geometric_Info/{*}Tile_Geocoding")
                        if missing == "HORIZONTAL_CS_CODE":
                            geocoding.remove(geocoding.find(missing))
                        elif missing == "ULX":
                            position = geocoding.find("Geoposition[@resolution='20']")
                            position.remove(position.find("ULX"))
                        else:
                            geocoding.remove(geocoding.find(f"{missing}[@resolution='20']"))
                        tree.write(tile)
                        with self.assertRaises(qualifier.UnavailableReference) as raised:
                            qualifier.compare_metadata(product, reader, band)
                        geometry = raised.exception.report["surfaces"]["geometry"]
                        self.assertEqual(geometry["status"], "unavailable")
                        self.assertEqual(geometry["source"], str(tile))

    def test_fabricated_default_origin_cannot_qualify(self):
        path = self.plain_multi_product()
        tile = path / "GRANULE/G/MTD_TL.xml"
        tree = ET.parse(tile)
        geocoding = tree.getroot().find("{*}Geometric_Info/{*}Tile_Geocoding")
        position = geocoding.find("Geoposition[@resolution='20']")
        position.find("ULX").text = position.find("ULY").text = "0"
        tree.write(tile)
        with cugeo.raster.open(path) as product:
            band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
            with qualifier.open_selected_band(product, band) as reader:
                geocoding.remove(position)
                tree.write(tile)
                grid = qualifier.gdal_grid(product, 20)
                self.assertEqual(grid.GetGeoTransform(), (0, 20, 0, 0, 0, -20))
                grid = None
                with self.assertRaises(qualifier.UnavailableReference) as raised:
                    qualifier.compare_metadata(product, reader, band)
                self.assertEqual(raised.exception.report["surfaces"]["geometry"]["status"], "unavailable")

    def test_radiometry_requires_selected_asset_reference_evidence(self):
        path = self.product("L2A", images={
            "R10m/G_B02_10m": "band_10m.jp2",
            "R20m/G_B02_20m": "band_20m.jp2",
        })
        with cugeo.raster.open(path) as product:
            band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
            with qualifier.open_selected_band(product, band) as reader:
                metadata = path / "MTD_MSIL2A.xml"
                metadata.write_text(metadata.read_text().replace(
                    "<IMAGE_FILE>GRANULE/G/IMG_DATA/R20m/G_B02_20m</IMAGE_FILE>", "",
                ))
                with self.assertRaises(qualifier.UnavailableReference) as raised:
                    qualifier.compare_metadata(product, reader, band)
                self.assertEqual(raised.exception.report["surfaces"]["radiometry"]["status"], "unavailable")

    def test_missing_reference_evidence_is_unavailable(self):
        for surface in ("geometry", "radiometry"):
            with self.subTest(surface=surface):
                path = self.product("L2A", case=surface, images={
                    "R10m/G_B02_10m": "band_10m_plain.jp2" if surface == "geometry" else "band_10m.jp2",
                })
                with cugeo.raster.open(path) as product:
                    band = product.bands[0]
                    with qualifier.open_selected_band(product, band) as reader:
                        missing = path / ("GRANULE/G/MTD_TL.xml" if surface == "geometry" else "MTD_MSIL2A.xml")
                        missing.unlink()
                        with self.assertRaises(qualifier.UnavailableReference) as raised:
                            qualifier.compare_metadata(product, reader, band)
                        self.assertEqual(raised.exception.report["status"], "unavailable")
                        self.assertEqual(raised.exception.report["surfaces"][surface]["status"], "unavailable")

    def test_wrong_resolution_component_and_wrong_geometry_fail(self):
        for defect in ("resolution", "geometry", "offset"):
            with self.subTest(defect=defect):
                path = self.product("L2A", case=defect, images={
                    "R10m/G_B02_10m": "band_10m.jp2",
                    "R20m/G_B02_20m": "band_20m.jp2",
                })
                with cugeo.raster.open(path) as product:
                    band = qualifier.select_bands(product, [qualifier.parse_band("B02:20")])[0]
                    with qualifier.open_selected_band(product, band) as reader:
                        component = path / band.path
                        if defect == "resolution":
                            shutil.copyfile(ROOT / "tests/data/sentinel2_safe/band_10m.jp2", component)
                        elif defect == "geometry":
                            source = gdal.Open(str(component))
                            memory = gdal.GetDriverByName("MEM").CreateCopy("", source)
                            source = None
                            memory.SetGeoTransform((900000, 20, 0, 4700040, 0, -20))
                            changed = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(
                                str(component), memory, options=["REVERSIBLE=YES"]
                            )
                            changed = memory = None
                        else:
                            metadata = path / "MTD_MSIL2A.xml"
                            metadata.write_text(metadata.read_text().replace(
                                '<BOA_ADD_OFFSET band_id="1">-1000',
                                '<BOA_ADD_OFFSET band_id="1">-2000',
                            ))
                        with self.assertRaises(qualifier.QualificationError) as raised:
                            qualifier.compare_metadata(product, reader, band)
                        self.assertEqual(raised.exception.report["status"], "failed")
                        surface = {"resolution": "component", "geometry": "geometry", "offset": "radiometry"}[defect]
                        self.assertEqual(raised.exception.report["surfaces"][surface]["status"], "failed")

    def test_ambiguous_uncatalogued_and_missing_selections_fail(self):
        path = self.product("L2A", images={
            "R10m/G_B02_10m": "band_10m.jp2",
            "R20m/G_B02_20m": None,
        })
        with cugeo.raster.open(path) as product:
            for request in ("B02", "B02:20", "B02:60", "B03:10", "B02:4294967295"):
                with self.subTest(request=request):
                    with self.assertRaises(qualifier.QualificationError):
                        qualifier.select_bands(product, [qualifier.parse_band(request)])
            with self.assertRaises(qualifier.QualificationError):
                qualifier.select_bands(product, [])
            selected = qualifier.select_bands(product, [qualifier.parse_band("B02:10")])
            with qualifier.open_selected_band(product, selected[0]) as reader:
                self.assertEqual(qualifier.compare_metadata(product, reader, selected[0])["size"], [12, 6])

    def test_unique_name_resolves_to_its_stored_resolution(self):
        with cugeo.raster.open(self.product("L2A")) as product:
            bands = qualifier.select_bands(product, [qualifier.parse_band("B02")])
            with qualifier.open_selected_band(product, bands[0]) as reader:
                self.assertEqual(reader.tags(1)["RESOLUTION_METRES"], "10")

    def test_invalid_selection_syntax_fails_before_native_conversion(self):
        for value in ("B2", "B02:", "B02:0", "B02:-10", "B02:20.5", "B02:4294967296", "B02:10:20"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    qualifier.parse_band(value)

    def test_level_defaults_are_exact_pairs_and_missing_default_fails(self):
        pairs = [("B02", 10), ("B05", 20), ("B8A", 20), ("B01", 60)]
        for level in ("L1C", "L2A"):
            expected = pairs + ([("B10", 60)] if level == "L1C" else [])
            images = {
                (f"T_{name}" if level == "L1C" else f"R{resolution}m/G_{name}_{resolution}m"):
                f"band_{resolution}m.jp2"
                for name, resolution in expected
            }
            if level == "L2A":
                images["R20m/G_B02_20m"] = "band_20m.jp2"
            path = self.product(level, images=images)
            with cugeo.raster.open(path) as product:
                selected = qualifier.select_bands(product)
                self.assertEqual([(band.name, band.resolution_metres) for band in selected], expected)
            missing = path / "GRANULE/G/IMG_DATA" / ("T_B01.jp2" if level == "L1C" else "R60m/G_B01_60m.jp2")
            missing.unlink()
            with cugeo.raster.open(path) as product:
                with self.assertRaises(qualifier.QualificationError):
                    qualifier.select_bands(product)


    def test_conflicting_source_quantification_is_rejected(self):
        with self.assertRaises(qualifier.QualificationError) as raised:
            self.compare(self.product("L2A", "5000"))
        self.assertEqual(raised.exception.report["surfaces"]["radiometry"]["status"], "failed")

    def test_consistently_changed_quantification_is_rejected(self):
        path = self.product("L2A")
        metadata = path / "MTD_MSIL2A.xml"
        metadata.write_text(metadata.read_text().replace(
            '<BOA_ADD_OFFSET band_id="1">-1000', '<BOA_ADD_OFFSET band_id="1">0',
        ))
        with cugeo.raster.open(path) as product:
            band = product.bands[0]
            with qualifier.open_selected_band(product, band) as reader:
                metadata.write_text(metadata.read_text().replace(
                    "<BOA_QUANTIFICATION_VALUE>10000<", "<BOA_QUANTIFICATION_VALUE>5000<",
                ))
                with self.assertRaises(qualifier.QualificationError) as raised:
                    qualifier.compare_metadata(product, reader, band)
                self.assertEqual(raised.exception.report["surfaces"]["radiometry"]["status"], "failed")
                self.assertEqual(raised.exception.report["quantification"], 5000)

    def test_source_quantification_preserves_binary64_precision(self):
        path = self.product("L2A")
        metadata = path / "MTD_MSIL2A.xml"
        metadata.write_text(metadata.read_text().replace(
            "<BOA_QUANTIFICATION_VALUE>10000<", "<BOA_QUANTIFICATION_VALUE>12345.6789<",
        ))
        with cugeo.raster.open(path) as product:
            band = product.bands[0]
            with qualifier.open_selected_band(product, band) as reader:
                self.assertEqual(reader.scales, (1 / 12345.6789,))
                self.assertEqual(float(reader.tags(1)["QUANTIFICATION_VALUE"]), 12345.6789)
                self.assertEqual(qualifier.compare_metadata(product, reader, band)["status"], "checked")

    def test_changed_source_quantification_rejects_retained_reader(self):
        path = self.product("L2A")
        metadata = path / "MTD_MSIL2A.xml"
        xml = metadata.read_text().replace(
            "<BOA_QUANTIFICATION_VALUE>10000<", "<BOA_QUANTIFICATION_VALUE>10000.01<",
        ).replace('<BOA_ADD_OFFSET band_id="1">-1000', '<BOA_ADD_OFFSET band_id="1">0')
        metadata.write_text(xml)
        with cugeo.raster.open(path) as product:
            band = product.bands[0]
            with qualifier.open_selected_band(product, band) as reader:
                metadata.write_text(xml.replace("10000.01", "10000"))
                self.assertEqual(float(reader.tags(1)["QUANTIFICATION_VALUE"]), 10000.01)
                self.assertNotEqual(reader.scales, (1 / 10000,))
                self.assertEqual(reader.offsets, (0,))
                with self.assertRaises(qualifier.QualificationError) as raised:
                    qualifier.compare_metadata(product, reader, band)
                self.assertEqual(raised.exception.report["surfaces"]["radiometry"]["status"], "failed")

    def test_missing_or_invalid_gdal_l2a_quantification_fails(self):
        for value in (None, "nan", "inf", "0", "-1"):
            with self.subTest(expected=value):
                error = qualifier.UnavailableReference if value is None else qualifier.QualificationError
                with self.assertRaises(error):
                    self.compare(self.product("L2A", value, case=str(value)))

    def test_l2a_wrong_level_gdal_quantification_does_not_substitute(self):
        path = self.product(
            "L2A", case="wrong-level", gdal_quantification_key="QUANTIFICATION_VALUE"
        )
        with cugeo.raster.open(path) as product:
            dataset, _ = qualifier.gdal_band(product, "B02", 10)
            tags = dataset.GetMetadata()
            self.assertEqual(tags["QUANTIFICATION_VALUE"], "10000")
            self.assertNotIn("BOA_QUANTIFICATION_VALUE", tags)
            dataset = None
        with self.assertRaises(qualifier.UnavailableReference):
            self.compare(path)

    def test_source_state_and_optional_conversion_matrix(self):
        for level in ("L1C", "L2A"):
            key = "RADIO_ADD_OFFSET" if level == "L1C" else "BOA_ADD_OFFSET"
            qkey = "QUANTIFICATION_VALUE" if level == "L1C" else "BOA_QUANTIFICATION_VALUE"
            for case, (value, q, state, pair) in enumerate((
                ("-1000", "10000", "NUMERIC", {"scale": 0.0001, "offset": -0.1}),
                ("0", "10000", "NUMERIC", {"scale": 0.0001, "offset": 0.0}),
                ("-1234.5678901234567", "12345.6789", "NUMERIC",
                 {"scale": 1 / 12345.6789, "offset": -1234.5678901234567 / 12345.6789}),
                (None, "10000", "ABSENT", None),
                ("Not applicable", "10000", "NOT_APPLICABLE", None),
                ("1e308", "0.1", "NUMERIC", None),
                ("0", "1e-309", "NUMERIC", None),
            )):
                with self.subTest(level=level, value=value, q=q):
                    path = self.product(level, case=f"state-{case}")
                    metadata = path / f"MTD_MSI{level}.xml"
                    original = metadata.read_text()
                    entry = f'<{key} band_id="1">-1000</{key}>'
                    replacement = "" if value is None else f'<{key} band_id="1">{value}</{key}>'
                    xml = original.replace(entry, replacement).replace(
                        f"<{qkey}>10000<", f"<{qkey}>{q}<")
                    metadata.write_text(xml)
                    with cugeo.raster.open(path) as product:
                        band = product.bands[0]
                        reader = product.open_band("B02")
                    with reader:
                        # A closed catalog retains copied facts; the reference reads the source XML.
                        for refresh in (False, True):
                            if refresh:
                                reader.refresh()
                            facts = qualifier.compare_metadata(product, reader, band)
                            self.assertEqual(facts["status"], "checked")
                            self.assertEqual(facts["source_offset_state"], state)
                            self.assertEqual(facts["conversion"], pair)
                            self.assertEqual(facts["add_offset"], float(value) if state == "NUMERIC" else None)
                        for changed in ("0", "Not applicable", None):
                            if changed == value:
                                continue
                            substitution = "" if changed is None else f'<{key} band_id="1">{changed}</{key}>'
                            metadata.write_text(original.replace(entry, substitution))
                            with self.assertRaises(qualifier.QualificationError) as raised:
                                qualifier.compare_metadata(product, reader, band)
                            self.assertEqual(raised.exception.report["surfaces"]["radiometry"]["status"], "failed")


class Sentinel2L2ACorpusQualifierTests(unittest.TestCase):
    def test_authentication_binds_complete_inventory_and_component(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = pathlib.Path(directory)
            root = _write_safe(parent / "test.SAFE", "L2A",
                               {"R10m/G_B02_10m": "band_10m.jp2"})
            files = [
                {"path": path.relative_to(root).as_posix(), "size": path.stat().st_size,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in sorted(root.rglob("*")) if path.is_file()
            ]
            payload_bytes = sum(record["size"] for record in files)
            manifest = parent / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "products": [{"id": root.name, "file_count": len(files),
                              "size": payload_bytes, "files": files}],
            }))
            contract = qualifier.acquisition.load_contract()
            asset = qualifier.acquisition.datasets_by_id(contract)[qualifier.L2A_INPUT]["assets"][0]
            members = [record["path"] for record in files]
            asset.update(bytes=manifest.stat().st_size,
                         sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                         materialized_product={"id": root.name, "expected_records": len(files),
                                               "expected_payload_bytes": payload_bytes,
                                               "required_members": members.copy()})
            with (mock.patch.object(qualifier.acquisition, "load_contract", return_value=contract),
                  cugeo.raster.open(root) as product):
                receipt = qualifier.authenticate_product(product, manifest)
                band = product.bands[0]
                self.assertEqual(qualifier.component_path(product, band, receipt), root / band.path)
                with self.assertRaisesRegex(qualifier.QualificationError, "outside the authenticated"):
                    qualifier.component_path(product, Override(band, path="other.jp2"), receipt)
                with self.assertRaisesRegex(qualifier.QualificationError, "not the selected product"):
                    qualifier.authenticate_product(Override(product, path=str(parent)), manifest)
                with (mock.patch.object(qualifier.acquisition, "verify_asset",
                                        wraps=qualifier.acquisition.verify_asset) as verify,
                      self.assertRaisesRegex(qualifier.acquisition.ContractError, "size .* !=")):
                    qualifier.authenticate_product(Override(product, level="L1C"), manifest)
                l1c = verify.call_args.args[1]["materialized_product"]
                self.assertEqual(l1c["format"], "esa-safe")
                self.assertIn("T18TWL", l1c["id"])
                omitted = asset["materialized_product"]["required_members"].pop()
                with self.assertRaisesRegex(qualifier.QualificationError, "complete SAFE inventory"):
                    qualifier.authenticate_product(product, manifest)
                asset["materialized_product"]["required_members"].append(omitted)
                (root / band.path).unlink()
                with self.assertRaisesRegex(qualifier.acquisition.ContractError, "cannot open acquired asset"):
                    qualifier.authenticate_product(product, manifest)


class Sentinel2L1BQualifierTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = pathlib.Path(temporary.name)
        self.root = copy_granule(self.directory)
        self.xml = next(self.root.glob("*.xml"))
        identifier = ET.parse(self.xml).findtext("{*}General_Info/{*}GRANULE_ID")
        self.root = self.root.rename(self.directory / identifier)
        self.xml = next(self.root.glob("*.xml"))
        files = [{"path": f.relative_to(self.root).as_posix(), "size": f.stat().st_size,
                  "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                 for f in sorted(self.root.rglob("*")) if f.is_file()]
        packet = {"id": identifier, "files": files, "file_count": len(files),
                  "size": sum(f["size"] for f in files)}
        self.manifest = self.directory / "manifest.json"
        self.manifest.write_text(json.dumps({"schema_version": 1, "products": [packet]}))
        self.contract = qualifier.acquisition.load_contract()
        asset = qualifier.acquisition.datasets_by_id(self.contract)[qualifier.L1B_INPUT]["assets"][0]
        asset.update(bytes=self.manifest.stat().st_size,
                     sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
                     materialized_product={"id": identifier, "expected_records": len(files),
                                           "expected_payload_bytes": packet["size"],
                                           "required_members": [f["path"] for f in files if f["path"] != "manifest.safe"
                                                                or "manifest.safe" in asset["materialized_product"]["required_members"]]})

        with cugeo.raster.open(self.root) as product:
            self.authentication = self.authenticate(product)

    def authenticate(self, product, manifest=None):
        with mock.patch.object(qualifier.acquisition, "load_contract", return_value=self.contract):
            return qualifier.authenticate_product(product, manifest or self.manifest)

    def test_authenticated_packet_binding_and_optional_resource_status(self):
        with cugeo.raster.open(self.root) as product:
            self.authenticate(product)
            with self.assertRaises(qualifier.QualificationError):
                qualifier.authenticate_product(product, None)
            with self.assertRaises(qualifier.OptionalResourceUnavailable):
                self.authenticate(product, self.directory / "missing.json")
            for selected in (Override(product, path=str(self.directory)),
                             Override(product, source_metadata={**product.source_metadata,
                                                                 "GRANULE_ID": "wrong"})):
                with self.assertRaises(qualifier.QualificationError):
                    self.authenticate(selected)
        for manifest, status in ((None, 1), (self.directory / "missing.json", 77)):
            arguments = [str(self.root)]
            if manifest is not None:
                arguments += ["--corpus-manifest", str(manifest)]
            with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
                self.assertEqual(qualifier.main(arguments), status)
            self.assertEqual(json.loads(output.getvalue())["status"],
                             "skipped" if status == 77 else "failed")

    def test_changed_native_manifest_fails_before_device_probe(self):
        native_manifest = self.root / "manifest.safe"
        native_manifest.write_text(native_manifest.read_text() + "\n<!-- changed -->\n")
        with cugeo.raster.open(self.root) as product:
            with self.assertRaises(qualifier.acquisition.ContractError):
                self.authenticate(product)
        with mock.patch.object(qualifier.acquisition, "load_contract", return_value=self.contract):
            with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
                status = qualifier.main([str(self.root), "--corpus-manifest", str(self.manifest)])
        self.assertEqual(status, 1, output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["status"], "failed")

    def test_same_resolution_descriptor_and_handle_swaps_fail(self):
        with cugeo.raster.open(self.root) as product:
            first, second = qualifier.select_bands(product, [("B02", 10), ("B03", 10)])
            for selected in (first, second):
                other = second if selected is first else first
                descriptor = replace(selected, path=other.path)
                for opened in (selected, other):
                    with qualifier.open_selected_band(product, opened) as reader:
                        original_tags = reader.tags
                        def tags(index=None):
                            values = original_tags() if index is None else original_tags(index)
                            if index == 1:
                                values = {**values, "BANDNAME": selected.name}
                            return values
                        with self.assertRaises(qualifier.QualificationError) as caught:
                            qualifier.compare_metadata(product, Override(reader, tags=tags), descriptor, self.authentication)
                        self.assertEqual(caught.exception.report["surfaces"]["component"]["status"], "failed")

    def test_returned_metadata_fabrications_fail_with_unchanged_evidence(self):
        with cugeo.raster.open(self.root) as product:
            band = qualifier.select_bands(product, [("B10", 60)])[0]
            with qualifier.open_selected_band(product, band) as reader:
                qualifier.compare_metadata(product, reader, band, self.authentication)
                info, radiometry = reader.metadata.images[0], reader.radiometry
                cases = [(Override(product, crs=32619), reader)]
                cases += [(product, Override(reader, **facts)) for facts in (
                    {"crs": 32619}, {"transform": (0, 1, 0, 0, 0, -1)},
                    {"scales": (2.0,)}, {"offsets": (1.0,)}, {"nodata": 0},
                    {"metadata": Override(reader.metadata, georeference=Override(
                        reader.metadata.georeference, pixel_interpretation="area"))})]
                cases += [(product, Override(reader, radiometry=Override(radiometry, **facts)))
                          for facts in ({"quantification": 10000}, {"conversion": (1, 0)},
                                        {"saturated": 8191}, {"level": "L1C"},
                                        {"baseline": "00.00"},
                                        {"source_offset": Override(radiometry.source_offset,
                                                                  state=Sentinel2SourceOffsetState.NUMERIC)},
                                        {"source_offset": Override(radiometry.source_offset, value=0)})]
                for facts in ({"bits_per_sample": 12}, {"scale": 1}, {"offset": 0}):
                    changed = Override(info, band_info=(Override(info.band_info[0], **facts),))
                    metadata = Override(reader.metadata, images=(changed, *reader.metadata.images[1:]))
                    cases.append((product, Override(reader, metadata=metadata)))
                for key in product.source_metadata:
                    source = {**product.source_metadata, key: "wrong"}
                    cases += [(Override(product, source_metadata=source), reader),
                              (product, Override(reader, radiometry=Override(radiometry, source_metadata=source))),
                              (product, Override(reader, tags=lambda index=None, source=source:
                                                 reader.tags(index) if index == 1 else source))]
                for key in ("QUANTIFICATION_VALUE", "SPECIAL_VALUE_NODATA", "SPECIAL_VALUE_SATURATED"):
                    cases.append((product, Override(reader, tags=lambda index=None, key=key:
                                                    {**reader.tags(index), key: "1"} if index == 1 else reader.tags())))
                for index, (catalog, returned) in enumerate(cases):
                    with self.subTest(fabrication=index):
                        with self.assertRaises(qualifier.QualificationError) as caught:
                            qualifier.compare_metadata(catalog, returned, band, self.authentication)
                        self.assertEqual(caught.exception.report["status"], "failed")

    def test_missing_gdal_reference_is_unavailable_with_exceptions_enabled(self):
        previous = gdal.GetUseExceptions()
        gdal.UseExceptions()
        self.addCleanup(gdal.UseExceptions if previous else gdal.DontUseExceptions)
        with cugeo.raster.open(self.root) as product:
            missing = self.directory / "absent.jp2"
            with self.assertRaises(qualifier.UnavailableReference):
                qualifier.component_reference(missing)
            with mock.patch.object(qualifier, "gdal_subdataset", return_value=str(missing)):
                with self.assertRaises(qualifier.UnavailableReference):
                    qualifier.gdal_grid(product, 60)

    def test_original_xml_and_directory_all_band_metadata_refresh_and_retention(self):
        for entry in (self.xml, self.root):
            with cugeo.raster.open(entry) as product:
                bands = qualifier.select_bands(product)
                self.assertEqual(
                    [band.name for band in bands], list(qualifier.BAND_NAMES)
                )
                with qualifier.retain_bands_and_close_catalog(
                    product, bands, self.authentication
                ) as retained:
                    self.assertTrue(product.closed)
                    for band, (reader, path) in zip(bands, retained, strict=True):
                        for refresh in (False, True):
                            if refresh:
                                reader.refresh()
                            facts = qualifier.compare_metadata(product, reader, band, self.authentication)
                            self.assertEqual(facts["status"], "checked")
                            self.assertEqual(
                                facts["size"], list(DIMENSIONS[band.resolution_metres])
                            )
                            self.assertEqual(facts["precision"], 13)
                            self.assertIsNone(facts["epsg"])
                            self.assertIsNone(facts["geotransform"])
                            self.assertIsNone(facts["quantification"])
                            self.assertIsNone(facts["conversion"])
                            self.assertEqual(facts["source_offset_state"], "ABSENT")
                            source = facts["surfaces"]["l1b"]
                            self.assertEqual(source["interpretation"], "point")
                            self.assertEqual(source["footprint_gcps"]["count"], 4)
                            self.assertEqual(
                                source["xml"]["sha256"],
                                hashlib.sha256(self.xml.read_bytes()).hexdigest(),
                            )
                            dataset, index = qualifier.gdal_band(
                                product, band.name, band.resolution_metres
                            )
                            expected_name = (
                                band.name
                                if band.name == "B8A"
                                else band.name.replace("B0", "B")
                            )
                            self.assertEqual(
                                dataset.GetRasterBand(index).GetMetadataItem(
                                    "BANDNAME"
                                ),
                                expected_name,
                            )
                            self.assertEqual(
                                path, pathlib.Path(product.path) / band.path
                            )
                            dataset = None

    def test_changed_width_identity_calibration_geometry_and_precision_fail(self):
        original_xml = self.xml.read_text()
        with cugeo.raster.open(self.root) as product:
            band = qualifier.select_bands(product, [qualifier.parse_band("B10")])[0]
            with qualifier.open_selected_band(product, band) as reader:
                component = self.root / band.path
                original_component = component.read_bytes()
                for defect in (
                    "width",
                    "identity",
                    "calibration",
                    "geometry",
                    "precision",
                ):
                    with self.subTest(defect=defect):
                        self.xml.write_text(original_xml)
                        component.write_bytes(original_component)
                        if defect == "width":
                            self.xml.write_text(
                                original_xml.replace(
                                    "<NCOLS>261</NCOLS>", "<NCOLS>262</NCOLS>"
                                )
                            )
                        elif defect == "identity":
                            self.xml.write_text(
                                original_xml.replace(
                                    "2020-01-02T03:00:00.000Z",
                                    "2020-01-03T03:00:00.000Z",
                                )
                            )
                        elif defect == "calibration":
                            self.xml.write_text(
                                original_xml.replace(
                                    "</n1:General_Info>",
                                    "<QUANTIFICATION_VALUE>10000</QUANTIFICATION_VALUE></n1:General_Info>",
                                )
                            )
                        else:
                            source = qualifier.component_reference(component)
                            memory = gdal.GetDriverByName("MEM").CreateCopy("", source)
                            source = None
                            if defect == "geometry":
                                memory.SetGeoTransform((100, 60, 0, 200, 0, -60))
                                memory.SetProjection("EPSG:32619")
                            changed = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(
                                str(component),
                                memory,
                                options=[
                                    "REVERSIBLE=YES",
                                    f"NBITS={16 if defect == 'precision' else 13}",
                                ],
                            )
                            changed = memory = None
                        with self.assertRaises(qualifier.QualificationError) as caught:
                            qualifier.compare_metadata(product, reader, band, self.authentication)
                        self.assertEqual(caught.exception.report["status"], "failed")
                        self.assertEqual(
                            caught.exception.report["surfaces"]["l1b"]["status"],
                            "failed",
                        )

    def test_pixel_comparator_uses_exact_nonempty_shaped_typed_evidence(self):
        component = next((self.root / "IMG_DATA").glob("*_B10.jp2"))
        dataset = qualifier.component_reference(component)
        actual = dataset.ReadAsArray()
        expected = np.fromfile(FIXTURES / "l1b_B10.u16", dtype="<u2").reshape(
            actual.shape
        )
        self.assertEqual(
            qualifier.compare_pixels(actual, expected, "full")["pixels"], expected.size
        )
        wrong = expected.copy()
        wrong.flat[-1] ^= 1
        for reference in (
            wrong,
            expected[:0],
            expected[:-1],
            expected.astype(np.float32),
            None,
        ):
            with self.subTest(reference_shape=getattr(reference, "shape", None)):
                with self.assertRaises(qualifier.QualificationError):
                    qualifier.compare_pixels(actual, reference, "control")
        with self.assertRaises(qualifier.QualificationError):
            qualifier.compare_pixels(actual[:0], expected[:0], "empty")
        dataset = None

    def test_report_requires_complete_nonzero_comparisons(self):
        with self.assertRaises(qualifier.QualificationError):
            qualifier.require_complete_comparisons([], [])
        with cugeo.raster.open(self.root) as product:
            bands = qualifier.select_bands(product, [qualifier.parse_band("B10")])
            comparison = {"comparison": "exact", "pixels": 1}
            record = {
                "band": "B10",
                "resolution_metres": 60,
                "reduction_reference": {"gdal_overviews": 1},
                "reads": {
                    mode: dict(comparison)
                    for mode in ("full", "window", "after_refresh", "clipped_window",
                                 "float32_window", "reduced_level_1")
                },
            }
            qualifier.require_complete_comparisons([record], bands)
            for omitted in ("clipped_window", "float32_window"):
                reads = {mode: values for mode, values in record["reads"].items()
                         if mode != omitted}
                with self.assertRaisesRegex(qualifier.QualificationError, "incomplete read modes"):
                    qualifier.require_complete_comparisons([{**record, "reads": reads}], bands)
            for control in (
                [],
                [{**record, "reads": {}}],
                [{**record, "band": "B01"}],
                [{**record, "reads": {"full": {"comparison": "exact", "pixels": 0}}}],
            ):
                with self.assertRaises(qualifier.QualificationError):
                    qualifier.require_complete_comparisons(control, bands)
            for read in record["reads"].values():
                read["pixels"] = 0
            with self.assertRaises(qualifier.QualificationError):
                qualifier.require_complete_comparisons([record], bands)

    def test_cli_missing_optional_input_skips_but_present_corruption_fails(self):
        for path, status in (
            (self.directory / "absent", 77),
            (self.directory / "bad.xml", 1),
        ):
            if status == 1:
                path.write_text("not a Sentinel granule")
            checked = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/qualify-sentinel2-safe.py"),
                    str(path),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(checked.returncode, status, checked.stderr)
        manifest = self.directory / "manifest.json"
        manifest.write_text('{"schema_version":1,"products":[]}')
        checked = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/qualify-sentinel2-safe.py"),
                str(self.root),
                "--corpus-manifest",
                str(manifest),
            ],
            text=True,
            capture_output=True,
        )
        self.assertEqual(checked.returncode, 1, checked.stderr)
        self.assertEqual(json.loads(checked.stdout)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
