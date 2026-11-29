# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier ordinary allocation against complete independent GDAL grids/pixels."""

import ctypes
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cugeo.raster import Affine, CugeoRasterError, UnsupportedError, lowlevel
from cugeo.raster.enums import Resampling
from cugeo.raster.warp import reproject, WarpResult


FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/allocating_reproject.json"


def cases():
    packet = json.loads(FIXTURE.read_text())
    if packet["reference"]["gdal"] != "3.8.4" or not packet["cases"]:
        raise AssertionError("missing pinned independent allocation oracle")
    payload = FIXTURE.with_suffix(".npz")
    if hashlib.sha256(payload.read_bytes()).hexdigest() != packet["payload_sha256"]:
        raise AssertionError("allocation payload provenance mismatch")
    result = []
    with np.load(payload, allow_pickle=False) as data:
        for record in packet["cases"]:
            arrays = {kind: data[key] for kind, key in record["arrays"].items()}
            for kind, value in arrays.items():
                if hashlib.sha256(value.tobytes()).hexdigest() != record["array_sha256"][kind]:
                    raise AssertionError("independent array hash mismatch: " + record["name"] + "/" + kind)
            if not arrays["pixels"].size or arrays["pixels"].shape != tuple(record["expected_shape"]):
                raise AssertionError("empty or misshaped pixel oracle")
            result.append(dict(record, **arrays))
    return result


def declaration(value):
    return float("nan") if value == "nan" else value


def compare_pixels(actual, expected):
    if actual.dtype == np.float32:
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6, equal_nan=True)
    else:
        np.testing.assert_array_equal(actual, expected)


def compare_grid(test, actual, case):
    height, width = case["expected_shape"][-2:]
    reference = Affine.from_gdal(*case["expected_transform"])
    test.assertIs(type(actual), Affine)
    for a, b in zip(actual.to_gdal(), reference.to_gdal()):
        test.assertLessEqual(abs(a - b), case["atol"] + 1e-12 * abs(b))
    count = 6
    for offset, rows, cols in ((0, height + 1, width + 1), (.5, height, width)):
        x = (np.arange(cols, dtype=np.float64) + offset)[None, :]
        for start in range(0, rows, 64):
            y = (np.arange(start, min(start + 64, rows), dtype=np.float64) + offset)[:, None]
            for a, b in (((actual.a, actual.b, actual.c), (reference.a, reference.b, reference.c)),
                         ((actual.d, actual.e, actual.f), (reference.d, reference.e, reference.f))):
                found, expected = a[0] * x + a[1] * y + a[2], b[0] * x + b[1] * y + b[2]
                test.assertTrue(np.all(np.abs(found - expected) <= case["atol"] + 1e-12 * np.abs(expected)))
                count += found.size
    return count


class AllocatingReproject(unittest.TestCase):
    def test_missing_empty_and_missing_payload_oracles_fail_closed(self):
        module = sys.modules[__name__]
        packet = json.loads(FIXTURE.read_text())
        with tempfile.TemporaryDirectory(prefix="cugeo-allocation-oracle-control-") as directory:
            missing = Path(directory) / "missing.json"
            with patch.object(module, "FIXTURE", missing), self.assertRaises(FileNotFoundError):
                cases()
            missing.write_text(json.dumps(dict(packet, cases=[])))
            with patch.object(module, "FIXTURE", missing), self.assertRaises(AssertionError):
                cases()
            missing.write_text(json.dumps(packet))
            with patch.object(module, "FIXTURE", missing), self.assertRaises(FileNotFoundError):
                cases()

    def test_independent_complete_workflows(self):
        pixels = worlds = workflows = 0
        for case in cases():
            source = np.array(case["source"], dtype=case["dtype"]).reshape(case["source_shape"])
            expected = np.array(case["pixels"], dtype=case["dtype"]).reshape(case["expected_shape"])
            hw = expected.shape[-2:]
            status = np.array(case["status"], np.uint8).reshape(hw)
            valid = np.array(case["validity"], bool).reshape(hw)
            for rank in case.get("ranks", ("HW", "1HW", "CHW")):
                values = source[0] if rank == "HW" else source[:1] if rank == "1HW" else source
                bands = 1 if rank != "CHW" else source.shape[0]
                supplied = case["dimensions"] is not None
                for explicit in ((False, True) if supplied else (False,)):
                    for initialize in case.get("initialization", (False, True)):
                        with self.subTest(case=case["name"], rank=rank, explicit=explicit, initialize=initialize):
                            backing = np.full((bands, hw[0] + 2, hw[1] * 2 + 2), 241, values.dtype)
                            out = backing[:, 1:-1, 1:-1:2]
                            if rank == "HW":
                                out = out[0]
                            result = reproject(values, out if supplied else None,
                                src_transform=Affine.from_gdal(*case["source_transform"]),
                                src_crs=case["source_crs"], dst_crs=case["target_crs"],
                                dst_transform=Affine.from_gdal(*case["expected_transform"]) if explicit else None,
                                dst_resolution=object() if explicit else case["resolution"],
                                src_nodata=declaration(case.get("nodata")),
                                dst_nodata=declaration(case["fill"]), init_dest_nodata=initialize,
                                resampling=Resampling[case["method"]], return_status=True, return_receipt=True)
                            self.assertIsInstance(result, WarpResult)
                            self.assertIs(type(result.data), np.ndarray)
                            if supplied:
                                self.assertIs(result.data, out)
                                self.assertEqual(result.data.strides, out.strides)
                            self.assertEqual(result.data.shape, out.shape if supplied else (bands, *hw))
                            self.assertEqual(result.data.dtype, values.dtype)
                            worlds += compare_grid(self, result.transform, case)
                            np.testing.assert_array_equal(result.status, status)
                            np.testing.assert_array_equal(result.validity, valid)
                            actual = result.data.reshape((bands, *hw))
                            reference = expected[:bands].copy()
                            defined = np.ones(hw, bool) if initialize or supplied else valid
                            if not initialize and supplied:
                                reference[:, ~valid] = 241
                            compare_pixels(actual[:, defined], reference[:, defined])
                            np.testing.assert_array_equal(backing[:, :, ::2], 241)
                            self.assertEqual(result.receipt.retained_source_bytes, source.nbytes)
                            self.assertEqual(result.receipt.retained_destination_bytes,
                                backing.nbytes if supplied else result.data.nbytes)
                            self.assertGreaterEqual(result.receipt.allocated_bytes,
                                result.receipt.scratch_bytes + (0 if supplied else result.data.nbytes))
                            workflows += 1
                            pixels += int(np.count_nonzero(defined)) * bands
        self.assertGreater(pixels, 0)
        self.assertGreater(worlds, 0)
        print(f"Allocation comparisons: {workflows} workflows, {pixels} defined pixels, {worlds} coefficient/world ordinates")

    def test_ordinary_tuple_flags_and_resolution_omission(self):
        case = cases()[0]
        values = np.array(case["source"], np.uint16).reshape(case["source_shape"])[0]
        args = dict(src_transform=Affine.from_gdal(*case["source_transform"]),
                    src_crs=case["source_crs"], dst_crs=case["target_crs"], dst_nodata=65535)
        for resolution in (None, 0, 0.0, [], ()):
            data, grid = reproject(values, **args, dst_resolution=resolution)
            self.assertEqual(data.shape, (1, *case["expected_shape"][-2:]))
            compare_grid(self, grid, case)
            np.testing.assert_array_equal(data, np.array(case["pixels"], np.uint16).reshape(case["expected_shape"])[:1])
            out = np.empty((1, 4, 9), values.dtype)
            returned, _ = reproject(values, out, **args, dst_resolution=resolution)
            self.assertIs(returned, out)
        for status, receipt in ((False, True), (True, False), (True, True)):
            result = reproject(values, **args, return_status=status, return_receipt=receipt)
            self.assertIsInstance(result, WarpResult)
            self.assertEqual(result.status is not None, status)
            self.assertEqual(result.validity is not None, status)
            self.assertEqual(result.receipt is not None, receipt)

    def test_invalid_forms_and_resolution(self):
        source = np.ones((3, 4), np.uint16)
        args = dict(src_transform=Affine(10, 0, 500000, 0, -10, 70), src_crs=32631, dst_crs=32631)
        for override in (dict(dst_transform=Affine.identity()), dict(src_crs=None),
                         dict(dst_crs=None), dict(src_transform=None)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                reproject(source, **(args | override))
        for resolution in (-1, float("inf"), float("nan"), [0], [-1], [1, 0], [1, float("nan")]):
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                reproject(source, **args, dst_resolution=resolution)
        for resolution in (1, [1], [1, 2]):
            out = np.full_like(source, 241)
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                reproject(source, out, **args, dst_resolution=resolution)
            np.testing.assert_array_equal(out, 241)
        for transform in (Affine(0, 0, 0, 0, 0, 0), Affine(float("nan"), 0, 0, 0, -1, 0)):
            with self.assertRaises(CugeoRasterError) as caught:
                reproject(source, **(args | dict(src_transform=transform)))
            self.assertEqual(caught.exception.code, 1)

    def test_unsupported_forms_remain_typed(self):
        for source_crs, target_crs in ((4326, 3035), (4269, 4269), (3395, 3395), (4087, 4087)):
            with self.subTest(source=source_crs, target=target_crs), self.assertRaises(UnsupportedError) as caught:
                reproject(np.ones((3, 4), np.uint16), src_transform=Affine(1, 0, 0, 0, -1, 40),
                          src_crs=source_crs, dst_crs=target_crs)
            self.assertEqual(caught.exception.code, 2)

    def test_plan_rejects_logical_output_byte_overflow(self):
        bits = ctypes.sizeof(ctypes.c_size_t) * 8
        width, height = 1 << (bits // 2), 1 << (bits // 2 - 1)
        with self.assertRaises(CugeoRasterError) as caught:
            lowlevel.Reproject(
                (1, 1), (height, width), np.uint16,
                Affine.identity(), Affine.identity(), source_crs=32631, destination_crs=32631,
            )
        self.assertEqual(caught.exception.code, 8)

    def test_host_allocation_imports_no_cuda_or_reference_engine(self):
        script = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('cupy', 'cuda', 'rasterio', 'osgeo', 'pyproj'):
            raise AssertionError('host workflow imported '+name)
sys.meta_path.insert(0, Block())
import numpy as np
from cugeo.raster import Affine
from cugeo.raster.warp import reproject
s=np.arange(6,dtype=np.uint16).reshape(2,3)
r,t=reproject(s,src_transform=Affine(10,0,0,0,-10,20),src_crs=32631,dst_crs=32631)
assert r.shape == (1,2,3)
np.testing.assert_array_equal(r[0],s)
"""
        subprocess.run([sys.executable, "-c", script], check=True)


if __name__ == "__main__":
    unittest.main()
