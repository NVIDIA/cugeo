# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native mask warning counts, filters, admission and output safety."""

import gc
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import warnings
import weakref

import numpy as np

import cugeo.raster as cr
from cugeo.raster import errors
from python_tests.nodata_shadow_support import INDEXES, fixtures, selected


class NodataShadow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.cases = fixtures(cls.temporary.name)

    def test_complete_masks_pixels_and_dataset_flag_scan(self):
        # python-errors-contract.md requires a dataset-band scan, independently
        # of selection, and dataset-mask-contract.md keeps pixels independent.
        for name, case in self.cases.items():
            with self.subTest(source=name), cr.open(case["path"]) as dataset:
                self.assertEqual([sum(map(int, f)) for f in dataset.mask_flag_enums], case["flags"])
                indexes_list = INDEXES if dataset.count == 4 else (None,)
                for indexes in indexes_list:
                    expected = selected(case["masks"], indexes)
                    backing = np.full(tuple(2 * n for n in expected.shape), 73, "uint8")
                    slices = tuple(slice(None, None, 2) for _ in expected.shape)
                    output = backing[slices]
                    for _ in range(2):
                        with warnings.catch_warnings(record=True) as seen:
                            warnings.simplefilter("always")
                            self.assertIs(dataset.read_masks(indexes, out=output), output)
                        np.testing.assert_array_equal(output, expected)
                        want = np.full(backing.shape, 73, "uint8")
                        want[slices] = expected
                        np.testing.assert_array_equal(backing, want)
                        self.assertEqual([w.category for w in seen],
                                         [errors.NodataShadowWarning] * (4 if name == "shadow" else 0))
                    data = np.empty_like(selected(case["pixels"], indexes))
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        dataset.read(indexes, out=data)
                    self.assertEqual(seen, [])
                    np.testing.assert_array_equal(data, selected(case["pixels"], indexes))
                output = np.empty(case["masks"].shape[1:], "uint8")
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    self.assertIs(dataset.dataset_mask(out=output), output)
                expected = (case["masks"][0] if name in ("explicit", "internal") else case["pixels"][3]
                            if name == "alpha" else case["masks"][3]
                            if dataset.count == 4 else np.any(case["masks"], axis=0).astype("uint8") * 255)
                np.testing.assert_array_equal(output, expected)
                self.assertEqual([w.category for w in seen],
                                 [errors.NodataShadowWarning] * (4 if name == "shadow" else 0))

    def test_standard_filters_and_caller_location(self):
        with cr.open(self.cases["shadow"]["path"]) as dataset:
            output = np.empty((19, 33), "uint8")
            for action, count in (("always", 8), ("default", 1), ("once", 1), ("ignore", 0)):
                with self.subTest(filter=action), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter(action)
                    for _ in range(2):
                        line = inspect.currentframe().f_lineno + 1
                        dataset.read_masks(1, out=output)
                self.assertEqual([w.category for w in seen], [errors.NodataShadowWarning] * count)
                for warning in seen:
                    self.assertEqual(Path(warning.filename), Path(__file__))
                    self.assertEqual(warning.lineno, line)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                line = inspect.currentframe().f_lineno + 1
                dataset.dataset_mask(out=output)
            self.assertEqual(len(seen), 4)
            self.assertTrue(all(w.lineno == line and Path(w.filename) == Path(__file__) for w in seen))

    def test_promoted_warning_preserves_full_backing_and_metadata(self):
        with cr.open(self.cases["shadow"]["path"]) as dataset:
            for indexes in INDEXES:
                shape = selected(self.cases["shadow"]["masks"], indexes).shape
                backing = np.full(tuple(2 * n for n in shape), 79, "uint8")
                output = backing[tuple(slice(None, None, 2) for _ in shape)]
                self.assert_warning_canary(lambda: dataset.read_masks(indexes, out=output), output, backing)
            backing = np.full((38, 66), 79, "uint8")
            output = backing[::2, ::2]
            self.assert_warning_canary(lambda: dataset.dataset_mask(out=output), output, backing)

    def assert_warning_canary(self, call, output, backing):
        before = (backing.tobytes(), output.shape, output.strides, output.dtype, output.ctypes.data)
        with warnings.catch_warnings():
            warnings.simplefilter("error", errors.NodataShadowWarning)
            with self.assertRaises(errors.NodataShadowWarning) as caught:
                call()
        self.assertFalse(hasattr(caught.exception, "code"))
        self.assertEqual((backing.tobytes(), output.shape, output.strides, output.dtype, output.ctypes.data), before)

    def test_argument_source_and_route_refusals_precede_warning(self):
        from cugeo.raster.enums import Resampling
        case = self.cases["shadow"]
        with cr.open(case["path"]) as dataset, warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error", errors.NodataShadowWarning)
            output = np.full((19, 33), 79, "uint8")
            for kwargs, category, code in ((dict(indexes=0), IndexError, None),
                    (dict(indexes=1, out=np.empty((1, 19, 33), "uint8")), ValueError, None),
                    (dict(indexes=1, resampling=Resampling.bilinear), errors.UnsupportedError, 2),
                    (dict(indexes=1, memory_budget_bytes=1), errors.ResourceLimitError, 8),
                    (dict(indexes=1, context=1), ValueError, None)):
                with self.subTest(kwargs=tuple(kwargs)), self.assertRaises(category) as caught:
                    dataset.read_masks(**{**dict(out=output), **kwargs})
                if code is not None:
                    self.assertEqual(caught.exception.code, code)
                np.testing.assert_array_equal(output, 79)
            with self.assertRaises(errors.UnsupportedError) as caught:
                dataset.read(1, out=output, masked=True)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(seen, [])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anything.tif"
            shutil.copyfile(case["path"], path)
            Path(str(path) + ".msk").write_bytes(b"corrupt")
            with cr.open(path) as dataset, warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("error", errors.NodataShadowWarning)
                with self.assertRaises(errors.RasterIOError) as caught:
                    dataset.read_masks(1, out=output)
                self.assertEqual(caught.exception.code, 4)
                self.assertEqual(seen, [])
                np.testing.assert_array_equal(output, 79)
            Path(str(path) + ".msk").unlink()
            Path(str(path) + ".aux.xml").write_text(
                '<PAMDataset><Metadata><MDI key="NODATA_VALUES">0 0 0 0</MDI></Metadata></PAMDataset>')
            with cr.open(path) as dataset, warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("error", errors.NodataShadowWarning)
                with self.assertRaises(errors.UnsupportedError) as caught:
                    dataset.read_masks(1, out=output)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(seen, [])
                np.testing.assert_array_equal(output, 79)

    def test_native_host_codec_admission_precedes_warning(self):
        from python_tests.test_dataset_masks_host import set_last_directory_tag
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.tif"
            shutil.copyfile(self.cases["shadow"]["path"], path)
            set_last_directory_tag(path, 274, 3, 2)
            output = np.full((19, 33), 79, "uint8")
            with cr.open(path) as dataset, warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("error", errors.NodataShadowWarning)
                with self.assertRaises(errors.UnsupportedError) as caught:
                    dataset.read_masks(1, out=output)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(seen, [])
                np.testing.assert_array_equal(output, 79)

    def test_host_warning_never_decodes_corrupt_pixel_payload(self):
        from osgeo import gdal
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt-payload.tif"
            reference = gdal.GetDriverByName("GTiff").CreateCopy(
                str(path), gdal.Open(str(self.cases["shadow"]["path"])),
                options=["COMPRESS=DEFLATE"])
            band = reference.GetRasterBand(1)
            offset = int(band.GetMetadataItem("BLOCK_OFFSET_0_0", "TIFF"))
            length = int(band.GetMetadataItem("BLOCK_SIZE_0_0", "TIFF"))
            band = reference = None
            content = bytearray(path.read_bytes())
            content[offset:offset+length] = bytes(length)
            path.write_bytes(content)
            with cr.open(path) as dataset:
                output = np.full((19, 33), 79, "uint8")
                self.assert_warning_canary(lambda: dataset.read_masks(1, out=output), output, output)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", errors.NodataShadowWarning)
                    with self.assertRaises(errors.RasterIOError) as caught:
                        dataset.read_masks(1, out=output)
                self.assertEqual(caught.exception.code, 4)
                np.testing.assert_array_equal(output, 79)

    def test_open_metadata_unmasked_and_refusal_do_not_warn(self):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with cr.open(self.cases["shadow"]["path"]) as dataset:
                for _ in range(2):
                    self.assertEqual(dataset.count, 4)
                    self.assertEqual(len(dataset.colorinterp), 4)
                    self.assertEqual(len(dataset.mask_flag_enums), 4)
                    data = np.empty((4, 19, 33), "uint8")
                    dataset.read(out=data)
                    dataset.read(out=data)
                    with self.assertRaises(errors.UnsupportedError):
                        dataset.read(out=data, masked=True)
            self.assertEqual(seen, [])

    def test_context_cleanup_preserves_warning_and_releases_source(self):
        from cugeo.raster import _core
        original = _core.RasterSource.close
        secondary = RuntimeError("injected source close failure")
        owners = []
        def close(source):
            original(source)
            owners.append(weakref.ref(source))
            raise secondary
        with mock.patch.object(_core.RasterSource, "close", close), warnings.catch_warnings():
            warnings.simplefilter("error", errors.NodataShadowWarning)
            with self.assertRaises(errors.NodataShadowWarning) as caught:
                with cr.open(self.cases["shadow"]["path"]) as dataset:
                    dataset.read_masks(1, out=np.empty((19, 33), "uint8"))
            self.assertIs(caught.exception.cleanup_error, secondary)
            self.assertFalse(dataset._source._source)
        del dataset, caught
        secondary.__traceback__ = None
        gc.collect()
        self.assertTrue(owners)
        self.assertTrue(all(owner() is None for owner in owners))

    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_ERROR_REFERENCE_PYTHON"),
                         "independent Rasterio 1.4.4/GDAL 3.8.4 interpreter not selected")
    def test_independent_reference_complete_arrays_counts_and_filters(self):
        reference = Path(self.temporary.name) / "reference.json"
        subprocess.run([os.environ["CUGEO_RASTER_ERROR_REFERENCE_PYTHON"],
            str(Path(__file__).resolve().parents[1] / "scripts/probe_nodata_shadow.py"),
            self.temporary.name, "--output", str(reference)], check=True)
        result = json.loads(reference.read_text())
        by_path = {case["path"].name: (name, case) for name, case in self.cases.items()}
        self.assertTrue(result["empty_observations"])
        for row in result["empty_observations"]:
            self.assertEqual(row["shape"], [0, 0])
            self.assertEqual(row["bytes"], "")
            self.assertEqual(row["categories"], ["NodataShadowWarning"] *
                             (4 if by_path[row["source"]][0] == "shadow" else 0))
        for row in result["observations"]:
            name, case = by_path[row["source"]]
            with self.subTest(source=name, method=row.get("method")):
                if "filters" in row:
                    self.assertEqual(row["filters"], dict(always=4, default=1, once=1, ignore=0, error="NodataShadowWarning")
                                     if name == "shadow" else dict.fromkeys(("always", "default", "once", "ignore", "error"), 0))
                    self.assertEqual(row["pixels"], case["pixels"].tobytes().hex())
                    self.assertEqual([sum(flags) for flags in row["flags"]], case["flags"])
                    continue
                output = np.empty(row["shape"], "uint8")
                with cr.open(case["path"]) as dataset, warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    if row["method"] == "read_masks":
                        dataset.read_masks(row["indexes"], out=output)
                    else:
                        dataset.dataset_mask(out=output)
                self.assertEqual(output.tobytes().hex(), row["bytes"])
                self.assertEqual(output.dtype.str, row["dtype"])
                self.assertEqual([warning.category.__name__ for warning in seen], row["categories"])
        evidence = os.environ.get("CUGEO_RASTER_WARNING_EVIDENCE")
        if evidence:
            shutil.copyfile(reference, evidence)


if __name__ == "__main__":
    unittest.main()
