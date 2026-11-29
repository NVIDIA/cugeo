# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier standalone L1B public contracts; no private imagery or CUDA."""

import ctypes as ct
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from osgeo import gdal

import cugeo.raster as raster
from cugeo.raster.io.sentinel2 import Sentinel2SourceOffsetState
from cugeo.raster.io import sentinel2
from scripts.fixture_manifest import verify_manifest
from python_tests.test_sentinel2_safe import _write_safe


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/data/sentinel2_safe"
BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
DIMENSIONS = {10: (1568, 48), 20: (784, 24), 60: (261, 8)}
SOURCE_METADATA = dict(line.split('\t', 1) for line in
                       (FIXTURES / "L1B_SOURCE_METADATA.tsv").read_text().splitlines())


def copy_granule(directory):
    return Path(shutil.copytree(FIXTURES / "L1B_SYNTHETIC", Path(directory) / "granule"))


def assert_raw(test, reader):
    test.assertIsNone(reader.crs)
    test.assertEqual(reader.transform, raster.Affine.identity())
    test.assertIsNone(reader.metadata.georeference.transform)
    test.assertIsNone(reader.radiometry.quantification)
    test.assertIsNone(reader.radiometry.conversion)
    test.assertEqual(reader.radiometry.source_offset.state, Sentinel2SourceOffsetState.ABSENT)
    test.assertIsNone(reader.nodata)
    test.assertIsNone(reader.radiometry.saturated)
    test.assertEqual((reader.scales, reader.offsets), ((1.0,), (0.0,)))
    test.assertEqual(reader.metadata.georeference.pixel_interpretation, "point")
    test.assertEqual(reader.metadata.images[0].band_info[0].bits_per_sample, 13)
    test.assertEqual(reader.tags(1), {"BANDNAME": reader.radiometry.name,
                                  "RESOLUTION_METRES": str(reader.radiometry.resolution_metres)})


class Sentinel2L1BTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = copy_granule(temporary.name)
        self.xml = next(self.root.glob("*.xml"))

    def test_entry_points_raw_facts_identity_refresh_and_lifetime(self):
        for entry in (self.root, self.xml):
            with raster.open(entry) as product:
                self.assertEqual((product.level, product.path, product.crs),
                                 ("L1B", str(self.root.resolve()), None))
                self.assertEqual(product.processing_baseline, "02.01")
                self.assertEqual([b.name for b in product.bands], list(BANDS))
                self.assertFalse(product.missing_spectral_assets)
                metadata = product.source_metadata
                self.assertEqual(metadata, SOURCE_METADATA)
                readers = [product.open_band(b.name) for b in product.bands]
            try:
                for reader in readers:
                    for refresh in (False, True):
                        if refresh:
                            reader.refresh()
                        assert_raw(self, reader)
                        with self.assertRaises(TypeError):
                            reader.radiometry.source_metadata["DETECTOR_ID"] = "02"
                        resolution = reader.radiometry.resolution_metres
                        self.assertEqual((reader.width, reader.height), DIMENSIONS[resolution])
                        self.assertEqual(reader.tags(), {"PRODUCT_LEVEL": "L1B", **SOURCE_METADATA})
                        self.assertEqual(reader.radiometry.source_metadata, metadata)
            finally:
                for reader in readers:
                    reader.close()

    def test_oracle_manifest_schema_provenance_and_exact_pixels(self):
        verify_manifest(FIXTURES / "SOURCE_MANIFEST.json", repository_root=ROOT)
        evidence = json.loads((FIXTURES / "L1B_SCHEMA_VALIDATION.json").read_text())
        self.assertEqual(hashlib.sha256((FIXTURES / evidence["xml"]).read_bytes()).hexdigest(),
                         evidence["xml_sha256"])
        self.assertEqual({v["xml"] for v in evidence["variants"]},
                         {"l1b_class_TEST.xml", "l1b_class_T3ST.xml"})
        for variant in evidence["variants"]:
            self.assertEqual(hashlib.sha256((FIXTURES / variant["xml"]).read_bytes()).hexdigest(),
                             variant["xml_sha256"])
        self.assertEqual([c["psd"] for c in evidence["checks"]], ["15.2", "15.1"])
        self.assertTrue(all(c["valid"] and c["schemas"] for c in evidence["checks"]))
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        for name in BANDS:
            asset = next((FIXTURES / "L1B_SYNTHETIC/IMG_DATA").glob(f"*_{name}.jp2"))
            dataset = gdal.Open(str(asset))
            self.assertIsNone(dataset.GetSpatialRef())
            self.assertIsNone(dataset.GetGeoTransform(can_return_null=True))
            self.assertEqual(dataset.GetGCPCount(), 0)
            self.assertEqual(dataset.GetRasterBand(1).GetMetadataItem("NBITS", "IMAGE_STRUCTURE"), "13")
            for discard in (0, 1, 2):
                band = dataset.GetRasterBand(1)
                band = band.GetOverview(discard - 1) if discard else band
                suffix = f".discard{discard}" if discard else ""
                expected = np.fromfile(FIXTURES / f"l1b_{name}{suffix}.u16", dtype="<u2")
                np.testing.assert_array_equal(band.ReadAsArray().ravel(), expected)
            self.assertEqual(list(dataset.ReadAsArray()[0, :4]), [0, 4096, 7001, 8191])

    def test_missing_selected_and_unrelated_assets(self):
        next((self.root / "IMG_DATA").glob("*_B03.jp2")).unlink()
        with raster.open(self.xml) as product:
            self.assertEqual([b.name for b in product.missing_spectral_assets], ["B03"])
            with product.open_band("B02") as reader:
                assert_raw(self, reader)
            with self.assertRaises(raster.CugeoRasterError) as caught:
                product.open_band("B03")
            self.assertEqual(caught.exception.code, 4)
            next((self.root / "IMG_DATA").glob("*_B02.jp2")).unlink()
            with self.assertRaises(raster.CugeoRasterError) as caught:
                product.open_band("B02")
            self.assertEqual(caught.exception.code, 4)

    def test_preview_qa_and_auxiliary_manifest_references_are_excluded(self):
        manifest = self.root / "manifest.safe"
        extra = ''.join(f'<dataObject><byteStream><fileLocation locatorType="URL" href="{path}"/>'
                        '</byteStream></dataObject>' for path in (
                            './IMG_DATA/S2A_OPER_PVI_L1B_GR_TEST_B02.jpg',
                            './IMG_DATA/S2A_OPER_MSK_QUALIT_TEST_B02.jp2', './AUX_DATA/data.bin'))
        manifest.write_text(manifest.read_text().replace('</dataObjectSection>', extra + '</dataObjectSection>'))
        with raster.open(self.root) as product:
            self.assertEqual([b.name for b in product.bands], list(BANDS))

    def test_invalid_metadata_references_and_dimensions(self):
        original = self.xml.read_text()
        for before, after in (("<NCOLS>261</NCOLS>", "<NCOLS>262</NCOLS>"),
                              ("<NROWS>8</NROWS>", "<NROWS>0</NROWS>"),
                              ("<DETECTOR_ID>01", "<DETECTOR_ID>02"),
                              ("<PIXEL_ORIGIN>1", "<PIXEL_ORIGIN>0"),
                              ('unit="deg"', 'unit="rad"'),
                              ("<RASTER_CS_TYPE>POINT", "<RASTER_CS_TYPE>AREA")):
            with self.subTest(after=after):
                self.xml.write_text(original.replace(before, after))
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    with raster.open(self.root) as product:
                        product.open_band("B10")
                self.assertEqual(caught.exception.code, 1)
        self.xml.write_text(original)
        manifest = self.root / "manifest.safe"
        original = manifest.read_text()
        for reference in ("../IMG_DATA/", "/IMG_DATA/", "https://example.invalid/IMG_DATA/"):
            manifest.write_text(original.replace("./IMG_DATA/", reference))
            with self.assertRaises(raster.CugeoRasterError) as caught:
                raster.open(self.root)
            self.assertEqual(caught.exception.code, 1)

    def test_absolute_uri_is_invalid_even_for_an_auxiliary_reference(self):
        manifest = self.root / "manifest.safe"
        extra = ('<dataObject><byteStream><fileLocation locatorType="URL" '
                 'href="https://example.invalid/auxiliary"/></byteStream></dataObject>')
        manifest.write_text(manifest.read_text().replace('</dataObjectSection>', extra + '</dataObjectSection>'))
        with self.assertRaises(raster.CugeoRasterError) as caught:
            raster.open(self.root)
        self.assertEqual(caught.exception.code, 1)

    def test_selected_asset_and_metadata_containment(self):
        asset = next((self.root / "IMG_DATA").glob("*_B02.jp2"))
        with raster.open(self.root) as product:
            asset.unlink()
            asset.symlink_to(FIXTURES / "l1b_B02.jp2")
            with self.assertRaises(raster.CugeoRasterError) as caught:
                product.open_band("B02")
            self.assertEqual(caught.exception.code, 1)
        with self.assertRaises(raster.CugeoRasterError) as caught:
            raster.open(self.root)
        self.assertEqual(caught.exception.code, 1)
        asset.unlink()
        shutil.copyfile(FIXTURES / "l1b_B02.jp2", asset)
        target = self.root / "metadata.xml"
        self.xml.rename(target)
        self.xml.symlink_to(target.name)
        with raster.open(self.xml) as product:
            self.assertEqual(product.path, str(self.root.resolve()))
        target.unlink()
        target.symlink_to(next((FIXTURES / "L1B_SYNTHETIC").glob("*.xml")))
        with self.assertRaises(raster.CugeoRasterError) as caught:
            raster.open(self.xml)
        self.assertEqual(caught.exception.code, 1)

    def test_unsupported_profile_is_separate_from_invalid(self):
        self.xml.write_text(self.xml.read_text().replace("psd-15.sentinel2", "psd-14.sentinel2"))
        with self.assertRaises(raster.UnsupportedError) as caught:
            raster.open(self.root)
        self.assertEqual(caught.exception.code, 2)

    def test_selected_precision_and_dimensions_must_agree(self):
        asset = next((self.root / "IMG_DATA").glob("*_B10.jp2"))
        for fixture in ("l1b_B10_12bit.jp2", "l1b_B10_16bit.jp2", "l1b_B02.jp2"):
            shutil.copyfile(FIXTURES / fixture, asset)
            oracle = gdal.Open(str(asset))
            if "B10_" in fixture:
                self.assertEqual((oracle.RasterXSize, oracle.RasterYSize), (261, 8))
                self.assertIsNone(oracle.GetGeoTransform(can_return_null=True))
                self.assertIsNone(oracle.GetSpatialRef())
                self.assertEqual(oracle.GetRasterBand(1).DataType, gdal.GDT_UInt16)
                self.assertEqual(oracle.GetRasterBand(1).GetMetadataItem("NBITS", "IMAGE_STRUCTURE") or "16",
                                 fixture.rsplit('_', 1)[1].removesuffix('bit.jp2'))
            oracle = None
            with raster.open(self.root) as product:
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    product.open_band("B10")
                self.assertEqual(caught.exception.code, 1)

    def test_file_class_uses_psd_grammar_through_both_entry_points(self):
        for file_class in ("TEST", "T3ST", "test", "T_ST"):
            with self.subTest(file_class=file_class), tempfile.TemporaryDirectory() as directory:
                root = copy_granule(directory)
                for path in [*root.glob("*.xml"), root / "manifest.safe"]:
                    path.write_text(path.read_text().replace("_OPER_", f"_{file_class}_"))
                for path in root.rglob("*"):
                    if "_OPER_" in path.name:
                        path.rename(path.with_name(path.name.replace("_OPER_", f"_{file_class}_")))
                xml = next(root.glob("*.xml"))
                for entry in (root, xml):
                    if file_class in ("TEST", "T3ST"):
                        self.assertEqual(xml.read_bytes(), (FIXTURES / f"l1b_class_{file_class}.xml").read_bytes())
                        with raster.open(entry) as product, product.open_band("B10") as reader:
                            self.assertEqual(product.source_metadata, {k: v.replace("_OPER_", f"_{file_class}_")
                                                                      for k, v in SOURCE_METADATA.items()})
                            assert_raw(self, reader)
                    else:
                        with self.assertRaises(raster.CugeoRasterError) as caught:
                            raster.open(entry)
                        self.assertEqual(caught.exception.code, 1)

    def test_radiometry_hashability_and_source_tags_survive_refresh_and_closure(self):
        for level in ("L1B", "L1C", "L2A"):
            root = self.root if level == "L1B" else _write_safe(
                self.root.parent / f"{level}.SAFE", level,
                {"T_B02" if level == "L1C" else "R10m/T_B02_10m": "band_10m.jp2"})
            with raster.open(root) as product:
                reader = product.open_band("B02")
                tags, facts = reader.tags(), reader.radiometry
                equal = dataclasses.replace(facts)
                self.assertEqual(hash(facts), hash(equal))
                values = {facts}
            with reader:
                reader.refresh()
                self.assertIn(reader.radiometry, values)
                self.assertIn(equal, values)
                self.assertEqual(reader.tags(), tags)
                self.assertEqual(reader.radiometry.source_metadata, facts.source_metadata)
                with self.assertRaises(TypeError):
                    reader.radiometry.source_metadata["PROCESSING_BASELINE"] = "99.99"

    def test_ignored_auxiliary_references_do_not_resolve_filesystem_paths(self):
        outside = self.root.parent / "external.xsd"
        outside.write_text("not needed by raw reads")
        (self.root / "rep_info").mkdir()
        (self.root / "rep_info/external.xsd").symlink_to(outside)
        manifest = self.root / "manifest.safe"
        original = manifest.read_text()
        for reference in ("./rep_info/external.xsd", "./QI_DATA/unavailable.jp2"):
            if reference.startswith("./QI_DATA"):
                (self.root / "QI_DATA").symlink_to("QI_DATA")
            extra = ('<dataObject><byteStream><fileLocation locatorType="URL" '
                     f'href="{reference}"/></byteStream></dataObject>')
            manifest.write_text(original.replace('</dataObjectSection>', extra + '</dataObjectSection>'))
            with self.subTest(reference=reference), raster.open(self.root) as product, product.open_band("B02") as reader:
                assert_raw(self, reader)

    def test_identity_fields_are_not_sample_whitelists(self):
        substitutions = (("S2A", "S2C"), ("TEST", "AB12"), ("20200102", "20210203"),
                         ("_D01", "_D12"), (">01<", ">12<"), ("02.01", "01.23"))
        for path in [self.xml, self.root / "manifest.safe"]:
            content = path.read_text()
            for before, after in substitutions:
                content = content.replace(before, after)
            path.write_text(content)
        for path in sorted(self.root.rglob("*"), reverse=True):
            if path.name.startswith("S2A"):
                name = path.name
                for before, after in substitutions:
                    name = name.replace(before, after)
                path.rename(path.with_name(name))
        with raster.open(self.root) as product, product.open_band("B8A") as reader:
            self.assertEqual(product.processing_baseline, "01.23")
            self.assertEqual(reader.tags()["DETECTOR_ID"], "12")
            assert_raw(self, reader)

    def test_c_source_text_caller_buffers(self):
        with raster.open(self.root) as product:
            query = sentinel2._library().cugeo_raster_sentinel2_product_get_source_text_v1
            required, error = ct.c_size_t(999), sentinel2._core._error()
            self.assertEqual(query(product._product, b"DETECTOR_ID", None, 0,
                                   ct.byref(required), ct.byref(error)), 0)
            buffer = ct.create_string_buffer(required.value)
            self.assertEqual(query(product._product, b"DETECTOR_ID", buffer, 1,
                                   ct.byref(required), ct.byref(error)), 3)
            self.assertEqual(buffer.value, b"")
            self.assertEqual(query(product._product, b"DETECTOR_ID", buffer, len(buffer),
                                   ct.byref(required), ct.byref(error)), 0)
            self.assertEqual(buffer.value, b"01")
            self.assertEqual(query(product._product, None, buffer, len(buffer),
                                   ct.byref(required), ct.byref(error)), 1)
            self.assertEqual((buffer.value, required.value), (b"", 0))


if __name__ == "__main__":
    unittest.main()
