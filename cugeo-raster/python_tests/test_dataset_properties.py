# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier ordinary metadata checks against pinned independent observations."""

import copy
import ctypes as ct
import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest

import numpy as np

import cugeo.raster as raster
from cugeo.raster.io import _values
from scripts import generate_dataset_properties_reference as reference

ROOT = Path(__file__).resolve().parents[1]


class DatasetPropertiesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = json.loads(reference.PATH.read_text())
        if not cls.oracle["cases"] or cls.oracle["inputs"] != reference.cases():
            raise AssertionError("missing or incomplete independent dataset properties")

    def assert_observation(self, actual, expected):
        actual, expected = copy.deepcopy(actual), copy.deepcopy(expected)
        for field in ("bounds", "res"):
            np.testing.assert_allclose(actual.pop(field), expected.pop(field), rtol=1e-12, atol=1e-12)
        self.assertEqual(actual, expected)

    def assert_reader_mode(self, dataset):
        self.assertFalse(dataset.closed)
        self.assertEqual(dataset.mode, "r")
        with self.assertRaises(AttributeError):
            dataset.mode = "w"
        dataset.close()
        self.assertTrue(dataset.closed)
        self.assertEqual(dataset.mode, "r")
        with self.assertRaises(AttributeError):
            dataset.mode = "w"

    def test_reader_mode_survives_close(self):
        # Rasterio 1.4.4 defines mode as the immutable opening mode.
        for name in ("absent.tif", "jp2_single_large.jp2"):
            with self.subTest(name=name), raster.open(reference.DATA / name) as dataset:
                self.assert_reader_mode(dataset)

    def test_safe_band_reader_mode_survives_close(self):
        from python_tests.test_sentinel2_safe import _write_safe

        with tempfile.TemporaryDirectory() as directory:
            root = _write_safe(Path(directory) / "sample.SAFE", "L1C",
                               {"G_B02": "band_10m.jp2"})
            with raster.open(root) as product:
                reader = product.open_band("B02")
            with reader:
                self.assert_reader_mode(reader)

    def test_independent_properties_and_native_snapshots(self):
        self.assertEqual(self.oracle["producer"]["gdal"], "3.8.4")
        self.assertEqual(self.oracle["reference"]["rasterio"], "1.4.4")
        self.assertEqual(self.oracle["reference"]["linked_gdal"], "3.10.3")
        self.assertEqual(
            self.oracle["generator_sha256"],
            hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest(),
        )
        for case in self.oracle["cases"]:
            path = ROOT / case["path"]
            with self.subTest(path=case["path"]):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), case["sha256"])
                expected = copy.deepcopy(case["expected"])
                if path.suffix in (".jp2", ".j2k"):
                    for mapping in (expected, expected["meta"], expected["profile"]):
                        mapping["driver"] = "nvJPEG2000"
                with raster.open(path) as dataset:
                    declaration = next((value for value in self.oracle["inputs"]
                                        if value["name"] == path.stem), {})
                    domains = not declaration.get("discovery_unavailable", False)
                    if not domains:
                        expected["namespaces"] = []
                        expected["tags"] = []
                        for call in (dataset.tag_namespaces, lambda: dataset.tags(ns="missing")):
                            with self.assertRaises(raster.UnsupportedError) as caught:
                                call()
                            self.assertEqual(caught.exception.code, 2)
                    self.assert_observation(reference.observe(dataset, metadata_domains=domains), expected)
                    if path.name in self.oracle["producer"]["embedded_nodata"]:
                        self.assertEqual(dataset.metadata.georeference.nodata,
                                         self.oracle["producer"]["embedded_nodata"][path.name])
                    if "nodata_range_divergence" in case:
                        self.assertEqual(dataset.metadata.georeference.nodata,
                                         case["nodata_range_divergence"]["stored"])
                    self.assertTrue(all(type(value) is str for value in dataset.dtypes))
                    self.assertTrue(all(isinstance(value, raster.ColorInterp) for value in dataset.colorinterp))
                    self.assertIsInstance(dataset.profile, raster.Profile)
                    self.assertIsInstance(dataset.bounds, raster.BoundingBox)
                    self.assertTrue(all(isinstance(band.dtype, raster.DType)
                                        for band in dataset.metadata.images[0].band_info))
                    if path.name == "absent.tif":
                        self.assertIsNone(dataset.metadata.georeference.transform)
                        self.assertEqual(dataset.transform, raster.Affine.identity())
                    if path.name == "identity.tif":
                        self.assertEqual(dataset.metadata.georeference.transform, raster.Affine.identity())

    def test_native_block_shape_query_preserves_physical_facts(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        compared = False
        for case in self.oracle["cases"]:
            path = ROOT / case["path"]
            if path.suffix not in (".jp2", ".j2k"):
                continue
            with self.subTest(path=case["path"]), Jpeg2000Source(path) as source:
                physical = source.info
                declaration = next((value for value in self.oracle["inputs"]
                                    if value["name"] == path.stem), None)
                if declaration and "BLOCKSIZE_STRICT=YES" in declaration.get("options", []):
                    options = dict(value.split("=", 1) for value in declaration["options"])
                    self.assertEqual((physical.tile_height, physical.tile_width),
                                     (int(options["BLOCKYSIZE"]), int(options["BLOCKXSIZE"])))
                    self.assertEqual((physical.height, physical.width),
                                     (declaration["height"], declaration["width"]))
                expected = tuple(case["expected"]["block_shapes"][0])
                self.assertEqual(source.block_shape, expected)
                self.assertEqual(source.info, physical)
                self.assertEqual(source.block_shape, expected)
                compared = True
            with self.assertRaises(ValueError):
                source.block_shape
        self.assertTrue(compared)

    def test_native_block_shape_query_clears_errors_and_rejects_inherited_source(self):
        from cugeo.raster import _core
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        query = _core._lib().cugeo_raster_jpeg2000_source_get_block_shape
        with Jpeg2000Source(reference.DATA / "jp2_single_large.jp2") as source:
            for handle, has_height, has_width in ((None, True, True),
                                                  (source._source, False, True),
                                                  (source._source, True, False)):
                height, width = ct.c_uint64(999), ct.c_uint64(999)
                error = _core._error()
                status = query(handle, ct.byref(height) if has_height else None,
                               ct.byref(width) if has_width else None, ct.byref(error))
                self.assertEqual((status, error.code), (1, 1))
                if has_height:
                    self.assertEqual(height.value, 0)
                if has_width:
                    self.assertEqual(width.value, 0)
            child = os.fork()
            if child == 0:
                height, width = ct.c_uint64(999), ct.c_uint64(999)
                error = _core._error()
                status = query(source._source, ct.byref(height), ct.byref(width), ct.byref(error))
                os._exit(0 if (status, error.code, height.value, width.value) == (1, 1, 0, 0) else 1)
            _, status = os.waitpid(child, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
            case = next(case for case in self.oracle["cases"]
                        if case["path"] == "tests/data/dataset_properties/jp2_single_large.jp2")
            self.assertEqual(source.block_shape, tuple(case["expected"]["block_shapes"][0]))

    def test_native_jp2_colors_match_independent_reference(self):
        compared = False
        for case in self.oracle["cases"]:
            path = ROOT / case["path"]
            if path.suffix not in (".jp2", ".j2k"):
                continue
            with self.subTest(path=case["path"]), raster.open(path) as dataset:
                self.assertEqual([value.name for value in dataset.colorinterp],
                                 case["expected"]["colorinterp"])
                self.assertEqual([band.color_interpretation for band in dataset.metadata.images[0].band_info],
                                 case["expected"]["colorinterp"])
                self.assertTrue(all(band.tiff_extra_sample is None
                                    for band in dataset.metadata.images[0].band_info))
                compared = True
        self.assertTrue(compared)

    def test_physical_jp2_extra_samples_are_absent(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        with Jpeg2000Source(reference.DATA / "jp2_rgb_four.jp2") as source:
            self.assertTrue(source.band_metadata)
            self.assertTrue(all(band.extra_sample is None for band in source.band_metadata))

    def test_owned_extra_samples_preserve_explicit_zero_and_absence(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        root = ROOT / "tests/data/jpeg2000_masks"
        cases = json.loads((root / "oracles.json").read_text())
        compared = False
        for case in cases.values():
            if "owned_extra_samples" not in case:
                continue
            with Jpeg2000Source(root / case["path"]) as source:
                values = source.band_metadata
                self.assertEqual([band.extra_sample for band in values], case["owned_extra_samples"])
            self.assertEqual([band.extra_sample for band in values], case["owned_extra_samples"])
            compared = True
        self.assertTrue(compared)

    def test_native_extra_sample_query_clears_error_outputs(self):
        from cugeo.raster import _core
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        query = _core._lib().cugeo_raster_jpeg2000_source_get_band_extra_sample
        with Jpeg2000Source(reference.DATA / "jp2_rgb_four.jp2") as source:
            for handle, index, has_status, has_value in (
                (None, 0, True, True), (source._source, 4, True, True),
                (source._source, 0, False, True), (source._source, 0, True, False),
            ):
                status, value = ct.c_uint32(999), ct.c_uint32(999)
                error = _core._error()
                code = query(handle, index, ct.byref(status) if has_status else None,
                             ct.byref(value) if has_value else None, ct.byref(error))
                self.assertEqual((code, error.code), (1, 1))
                if has_status:
                    self.assertEqual(status.value, 0)
                if has_value:
                    self.assertEqual(value.value, 0)
            child = os.fork()
            if child == 0:
                status, value = ct.c_uint32(999), ct.c_uint32(999)
                error = _core._error()
                code = query(source._source, 0, ct.byref(status), ct.byref(value), ct.byref(error))
                os._exit(0 if (code, error.code, status.value, value.value) == (1, 1, 0, 0) else 1)
            _, status = os.waitpid(child, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)

    def test_jp2_embedded_and_pam_nodata_keep_separate_authorities(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        root = ROOT / "tests/data/jpeg2000_masks"
        cases = json.loads((root / "oracles.json").read_text())
        self.assertTrue(cases)
        compared = False
        for name, case in cases.items():
            if case.get("product") or name == "alpha":
                continue
            path = root / case["path"]
            with self.subTest(name=name), Jpeg2000Source(path) as source, raster.open(path) as dataset:
                expected = case["physical_nodata"]
                self.assertEqual(list(dataset.nodatavals), expected)
                self.assertEqual([value.name for value in dataset.colorinterp], case["colorinterp"])
                if source.band_metadata is not None:
                    self.assertEqual([band.nodata for band in source.band_metadata], expected)
                    self.assertEqual([band.color_interpretation for band in source.band_metadata], case["colorinterp"])
                if "embedded_geotiff_nodata" in case:
                    self.assertEqual(source.georeference.nodata, case["embedded_geotiff_nodata"])
                    self.assertEqual(dataset.metadata.georeference.nodata, case["embedded_geotiff_nodata"])
                compared = True
        self.assertTrue(compared)

    def test_detached_values_refresh_and_source_close(self):
        path = reference.DATA / "rotated_rgb.tif"
        with raster.open(path) as dataset:
            expected = reference.observe(dataset)
            profile, meta = dataset.profile, dataset.meta
            tags, names = dataset.tags(), dataset.tag_namespaces()
            blocks = dataset.block_shapes
            bounds, colors = dataset.bounds, dataset.colorinterp
            profile["width"] = -1
            meta.clear()
            tags["title"] = "caller"
            names.clear()
            blocks.clear()
            dataset.refresh()
            self.assert_observation(reference.observe(dataset), expected)
            self.assertEqual(profile["width"], -1)
            self.assertEqual(tags["title"], "caller")
        self.assertEqual(list(bounds), expected["bounds"])
        self.assertEqual([value.name for value in colors], expected["colorinterp"])
        self.assertEqual(profile["width"], -1)
        self.assertEqual(meta, {})
        for operation in (lambda: dataset.profile, lambda: dataset.meta, dataset.tags,
                          dataset.tag_namespaces, lambda: dataset.bounds, dataset.refresh):
            with self.assertRaises(ValueError):
                operation()

    def test_flipped_bounds_and_string_dtypes_against_reference(self):
        compared = False
        for case in self.oracle["cases"]:
            expected = case["expected"]
            if expected["bounds"][0] <= expected["bounds"][2]:
                continue
            with self.subTest(path=case["path"]), raster.open(ROOT / case["path"]) as dataset:
                np.testing.assert_allclose(dataset.bounds, expected["bounds"], rtol=1e-12, atol=1e-12)
                self.assertEqual(list(dataset.dtypes), expected["dtypes"])
                self.assertTrue(all(type(value) is str for value in dataset.dtypes))
                compared = True
        self.assertTrue(compared)

    def test_explicit_infinite_nodata_raw_and_ordinary(self):
        compared = False
        inputs = {case["name"] for case in self.oracle["inputs"]
                  if case.get("nodata") in ("inf", "-inf")}
        for case in self.oracle["cases"]:
            if Path(case["path"]).stem not in inputs:
                continue
            with self.subTest(path=case["path"]), raster.open(ROOT / case["path"]) as dataset:
                self.assertEqual(reference.encode(dataset.nodatavals), case["expected"]["nodatavals"])
                self.assertEqual(reference.encode(dataset.metadata.georeference.nodata),
                                 case["expected"]["nodata"])
                compared = True
        self.assertTrue(compared)

    def test_unknown_native_facts_remain_capability_failures(self):
        fixtures = ROOT / "tests/data/dataset_metadata"
        checks = [
            ("unsupported_sample.tif", lambda dataset: dataset.scales),
            ("unsupported_sample.tif", lambda dataset: dataset.descriptions),
            ("unsupported_sample.tif", lambda dataset: dataset.colorinterp),
            ("nbits24.tif", lambda dataset: dataset.dtypes),
            ("nbits24.tif", lambda dataset: dataset.nodatavals),
            ("jpeg.tif", lambda dataset: dataset.profile),
            ("xmp_latin1.tif", lambda dataset: dataset.tags(ns="xml:XMP")),
            ("jp2_unknown_uuid.jp2", lambda dataset: dataset.tags(ns="missing")),
            ("jp2_unknown_uuid.jp2", lambda dataset: dataset.tag_namespaces()),
        ]
        for name, operation in checks:
            with self.subTest(path=name), raster.open(fixtures / name) as dataset:
                self.assertGreater(dataset.width, 0)
                with self.assertRaises(raster.UnsupportedError) as caught:
                    operation(dataset)
                self.assertEqual(caught.exception.code, 2)

    def test_namespace_input_errors(self):
        with raster.open(reference.DATA / "rotated_rgb.tif") as dataset:
            for index in (-1, dataset.count + 1):
                for method in (dataset.tags, dataset.tag_namespaces):
                    with self.assertRaises(ValueError):
                        method(index)
            with self.assertRaises(TypeError):
                dataset.tags(ns=3)
            self.assertEqual(dataset.tags(ns=None), dataset.tags(ns=""))

    def test_raw_xml_reference_defect_uses_plain_key_value_model(self):
        case = next(case for case in self.oracle["cases"]
                    if case["path"] == "tests/data/dataset_properties/rotated_rgb.tif")
        raw = case["expected"]["tags"][0]["xml:document"]["xml:document"]
        key, separator, value = raw.partition("=")
        expected = {key: value} if separator else {}
        with raster.open(reference.DATA / "rotated_rgb.tif") as dataset:
            self.assertEqual(dataset.tags(ns="XML:document"), expected)
            self.assertEqual(dataset.tags(ns="xml:document"),
                             {"xml:document": raw})

    def test_safe_native_catalog_provenance_format_and_lifetime(self):
        from python_tests.test_sentinel2_safe import _write_safe

        for case in self.oracle["reference"]["safe_numbers"]:
            with self.subTest(number=case["input"]), tempfile.TemporaryDirectory() as directory:
                root = _write_safe(Path(directory) / "sample.SAFE", "L1C",
                                   {"G_B02": "band_10m.jp2"})
                metadata = root / "MTD_MSIL1C.xml"
                metadata.write_text(metadata.read_text().replace(
                    '<RADIO_ADD_OFFSET band_id="1">-1000</RADIO_ADD_OFFSET>',
                    f'<RADIO_ADD_OFFSET band_id="1">{case["input"]}</RADIO_ADD_OFFSET>',
                ))
                with raster.open(root) as product:
                    reader = product.open_band("B02")
                with reader:
                    tags = reader.tags(1)
                    self.assertEqual(tags["RADIO_ADD_OFFSET"], case["expected"])
                    self.assertEqual(tags, reader.radiometry.tags())
                    detached = reader.radiometry.tags()
                    detached["caller"] = "mutation"
                    self.assertEqual(reader.radiometry.tags(), tags)
                    catalog = reader.metadata.images[0].catalog
                    for scope in (0, 1):
                        domain = catalog.domain(scope, "")
                        self.assertEqual(domain.origin, "safe-product")
                        self.assertEqual(reader.tags(scope),
                                         {item.key: item.value for item in domain.items})
                    physical = [domain for domain in catalog.domains if domain.name]
                    self.assertTrue(physical)
                    self.assertTrue(all(domain.origin != "safe-product" for domain in physical))
                    reader.refresh()
                    self.assertEqual(reader.tags(1), tags)
                    radiometry = reader.radiometry
                self.assertEqual(radiometry.tags(), tags)

    def test_safe_defaults_replace_physical_defaults_and_preserve_named_domains(self):
        from python_tests.test_sentinel2_safe import _write_safe
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        case = next(case for case in self.oracle["cases"]
                    if case["path"] == "tests/data/dataset_properties/safe_physical.jp2")
        path = ROOT / case["path"]
        expected = case["expected"]
        with raster.open(path) as physical, Jpeg2000Source(path) as source:
            physical_info = source.info
            for scope in (0, 1):
                self.assertEqual(physical.tags(scope), expected["tags"][scope][""])
            catalog = physical.metadata.images[0].catalog
        with tempfile.TemporaryDirectory() as directory:
            root = _write_safe(Path(directory) / "sample.SAFE", "L1C",
                               {"G_B02": "band_10m.jp2"})
            band_path = root / "GRANULE/G/IMG_DATA/G_B02.jp2"
            shutil.copyfile(path, band_path)
            with raster.open(root) as product:
                reader = product.open_band("B02")
            with reader, Jpeg2000Source(band_path) as source:
                self.assertEqual(source.info, physical_info)
                for refreshed in (False, True):
                    if refreshed:
                        reader.refresh()
                    self.assertEqual(reader.tags()["PRODUCT_LEVEL"], "L1C")
                    self.assertEqual(reader.tags(1)["BANDNAME"], "B02")
                    self.assertNotIn("PHYSICAL_ONLY", reader.tags())
                    for scope in (0, 1):
                        self.assertEqual(reader.tag_namespaces(scope), expected["namespaces"][scope])
                        for namespace in expected["namespaces"][scope]:
                            self.assertEqual(reader.tags(scope, ns=namespace),
                                             expected["tags"][scope][namespace])
                    associated = reader.metadata.images[0].catalog
                    self.assertEqual(associated.discovery, catalog.discovery)
                    for scope in (0, 1):
                        self.assertEqual(associated.domain(scope, "").origin, "safe-product")
                    self.assertEqual(catalog.domain(0, "").origin, "embedded")
                    radiometry = reader.radiometry
                    tags = reader.tags(1)
                    for scope in (0, 1):
                        self.assertEqual(source.metadata_catalog.domain(scope, ""),
                                         catalog.domain(scope, ""))
            self.assertEqual(radiometry.tags(), tags)
        for scope in (0, 1):
            domain = catalog.domain(scope, "")
            self.assertEqual({item.key: item.value for item in domain.items} if domain else {},
                             expected["tags"][scope][""])

    def test_missing_affine_dem_is_not_admitted_by_identity_presentation(self):
        from python_tests.test_orthorect import geotiff_strip, identity_rpc_values

        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "rpc.tif"
            image.write_bytes(geotiff_strip(3, 2, 8, 1, bytes(range(6)), rpc=identity_rpc_values()))
            with raster.open(reference.DATA / "crs_only.tif") as dem:
                self.assertIsNone(dem.metadata.georeference.transform)
                self.assertIsNotNone(dem.crs)
                self.assertEqual(dem.transform, raster.Affine.identity())
                output = np.full((2, 3), 91, dtype=np.uint8)
                with self.assertRaises(raster.UnsupportedError) as caught:
                    raster.orthorectify(image, dem, out=output,
                                       destination_transform=raster.Affine.identity(),
                                       destination_crs=4326,
                                       terrain_vertical_reference="wgs84_ellipsoid")
                self.assertEqual(caught.exception.code, 2)
                np.testing.assert_array_equal(output, 91)

    def test_public_value_definitions_have_one_owner(self):
        for name in ("Profile", "BoundingBox", "ColorInterp"):
            self.assertIs(getattr(raster, name), getattr(_values, name))
            self.assertIs(getattr(raster.io, name), getattr(_values, name))


if __name__ == "__main__":
    unittest.main()
