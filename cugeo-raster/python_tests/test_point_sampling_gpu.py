# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real-codec point sampling; tools/test-point-sampling.sh owns admission."""

import gc
import ctypes as ct
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import weakref

import numpy as np
import cugeo.raster as raster


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_POINT_SAMPLING_GPU") == "1", "on-demand CUDA point sampling")
class _PointSamplingFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cls.root = Path(os.environ["CUGEO_RASTER_POINT_REFERENCE_DIR"])
        cls.manifest = json.loads((cls.root / "manifest.json").read_text())
        if not cls.manifest["cases"]:
            raise AssertionError("point sample reference is empty")


class PointSamplingGpu(_PointSamplingFixtures):
    def test_managed_cross_reader_and_thread_progress(self):
        for kind in ("tiff", "jpeg2000"):
            with self.subTest(kind=kind):
                subprocess.run([sys.executable, "-m", "python_tests.point_sampling_progress",
                                str(self.root), kind], check=True, timeout=60)

    def test_codec_matrix_points_bands_strides_and_lifetimes(self):
        cp = self.cp
        for case in self.manifest["cases"]:
            for inputs in case["inputs"]:
                points = np.load(self.root / (inputs["prefix"] + "-xy.npy"), allow_pickle=False)
                expected = np.load(self.root / (inputs["prefix"] + "-expected.npy"), allow_pickle=False)
                for explicit in (False, True, "handle"):
                    with self.subTest(case=case["name"], prefix=inputs["prefix"], explicit=explicit):
                        stream = cp.cuda.Stream(non_blocking=True)
                        with stream:
                            backing = cp.empty((len(points), 4), dtype=points.dtype)
                            coordinates = backing[:, ::2]
                            coordinates[:] = cp.asarray(points)
                            source = raster.open(self.root / case["path"])
                            selected_stream = stream.ptr if explicit == "handle" else stream if explicit else None
                            output = source.sample(coordinates, case["indexes"], stream=selected_stream)
                            consumed = output + cp.asarray(0, dtype=output.dtype)
                        del coordinates, backing
                        source.close()
                        stream.synchronize()
                        self.assertIsInstance(output, cp.ndarray)
                        self.assertEqual(output.shape, expected.shape)
                        self.assertEqual(output.dtype, expected.dtype)
                        np.testing.assert_array_equal(cp.asnumpy(consumed), expected)
                        np.testing.assert_array_equal(cp.asnumpy(output), expected)

    def test_empty_scalar_default_stream_and_retained_output(self):
        cp = self.cp
        case = self.manifest["cases"][0]
        points = np.load(self.root / (case["inputs"][0]["prefix"] + "-xy.npy"), allow_pickle=False)
        expected = np.load(self.root / (case["inputs"][0]["prefix"] + "-expected.npy"), allow_pickle=False)
        with cp.cuda.Stream.null:
            source = raster.open(self.root / case["path"])
            empty = source.sample(cp.empty((0, 2), dtype="float32"), indexes=1)
            self.assertEqual(empty.shape, (0, 1))
            xy = cp.asarray(points)
            output = source.sample(xy, indexes=1)
            del xy
            cp.cuda.Stream.null.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(output), expected[:, 1:2])
            source.close()
            np.testing.assert_array_equal(cp.asnumpy(output), expected[:, 1:2])

    def test_selected_default_streams_and_protocol_override(self):
        from python_tests.test_stream_arguments import Protocol

        class Coordinates:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = dict(owner.__cuda_array_interface__)

        cp = self.cp
        cases = (self.manifest["cases"][0],
                 next(case for case in self.manifest["cases"] if case["name"] == "jp2_byte"))
        for case in cases:
            inputs = case["inputs"][0]
            points = np.load(self.root / (inputs["prefix"] + "-xy.npy"), allow_pickle=False)[:32]
            expected = np.load(self.root / (inputs["prefix"] + "-expected.npy"), allow_pickle=False)[:32]
            for selected in (cp.cuda.Stream.null, cp.cuda.ExternalStream(1), cp.cuda.Stream.ptds):
                for explicit in (False, True):
                    with self.subTest(case=case["name"], stream=selected.ptr, explicit=explicit):
                        with selected:
                            coordinates = Coordinates(cp.asarray(points))
                        with (cp.cuda.Stream(non_blocking=True) if explicit else selected):
                            with raster.open(self.root / case["path"]) as source:
                                output = source.sample(coordinates, case["indexes"],
                                    stream=Protocol((0, selected.ptr)) if explicit else None)
                        with selected:
                            consumed = output.copy()
                            done = cp.cuda.Event()
                            done.record()
                        del coordinates
                        done.synchronize()
                        np.testing.assert_array_equal(consumed.get(stream=selected), expected)

    def test_default_and_scalar_band_shapes(self):
        cp = self.cp
        for case in self.manifest["cases"]:
            prefix = case["inputs"][0]["prefix"]
            points = np.load(self.root / (prefix + "-xy.npy"), allow_pickle=False)[:32]
            expected = np.load(self.root / (prefix + "-all.npy"), allow_pickle=False)[:32]
            with self.subTest(case=case["name"]), raster.open(self.root / case["path"]) as source:
                with cp.cuda.Stream(non_blocking=True) as stream:
                    coordinates = cp.asarray(points)
                    all_bands = source.sample(coordinates)
                    scalar = 2 if case["bands"] > 1 else 1
                    one_band = source.sample(coordinates, indexes=scalar)
                    stream.synchronize()
                    self.assertEqual(all_bands.shape, expected.shape)
                    self.assertEqual(one_band.shape, (len(points), 1))
                    np.testing.assert_array_equal(cp.asnumpy(all_bands), expected)
                    np.testing.assert_array_equal(cp.asnumpy(one_band), expected[:, scalar-1:scalar])

    def test_fresh_process_empty_first_call(self):
        for case in (self.manifest["cases"][0],
                     next(c for c in self.manifest["cases"] if c["name"] == "jp2_byte")):
            with self.subTest(case=case["name"]):
                subprocess.run([sys.executable, "-c", """
import sys
import cupy as cp
import cugeo.raster as raster
with raster.open(sys.argv[1]) as source:
    output = source.sample(cp.empty((0, 2), dtype=cp.float32), indexes=1)
    assert isinstance(output, cp.ndarray)
    assert output.shape == (0, 1)
    assert output.dtype == source.dtypes[0]
""", str(self.root / case["path"])], check=True)

    def test_tiff_single_slot_capacity_and_bounded_allocator(self):
        subprocess.run([sys.executable, "-c", """
import sys
import json
from pathlib import Path
import numpy as np
import cupy as cp
import cugeo.raster as raster
from cugeo.raster.cuda import MemoryResource
from cugeo.raster.io import nvtiff
from cugeo.raster.io.jpeg2000 import _current_cuda_context
from python_tests.point_sampling_pending import check_pending_capacity
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
initialization = cp.empty(1, dtype=cp.uint8)
context = _current_cuda_context()
resources = [MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=cp.cuda.runtime.getDevice(),
    capacity_bytes=64 << 20, record_capacity=128, residency=residency)
    for residency in ("cuda-device", "pinned-host")]
nvtiff.configure_default_pool(device_resource=resources[0], pinned_resource=resources[1], slots=1)
try:
    for name in ("strips", "tiles"):
        case = next(case for case in manifest["cases"] if case["name"] == name)
        prefix = case["inputs"][1]["prefix"]
        points = np.load(root / (prefix + "-xy.npy"), allow_pickle=False)
        expected = np.load(root / (prefix + "-expected.npy"), allow_pickle=False)
        with raster.open(root / case["path"]) as source, cp.cuda.Stream(non_blocking=True) as stream:
            coordinates = cp.asarray(points)
            output = source.sample(coordinates, indexes=case["indexes"])
            stream.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(output), expected)
        with raster.open(root / case["path"]) as source, cp.cuda.Stream(non_blocking=True) as stream:
            coordinates = cp.asarray(points[:1])
            check_pending_capacity(source, coordinates, case["indexes"], expected[:1], stream, 1)
finally:
    nvtiff.shutdown_default_pool()
    for resource in resources:
        resource.close()
""", str(self.root)], check=True, timeout=60)

    def test_jpeg2000_pending_capacity_is_retryable(self):
        subprocess.run([sys.executable, "-c", """
import sys
import json
from pathlib import Path
import numpy as np
import cupy as cp
import cugeo.raster as raster
from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
from cugeo.raster.io.jpeg2000 import _current_cuda_context
from python_tests.point_sampling_pending import check_pending_capacity
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
case = next(case for case in manifest["cases"] if case["name"] == "jp2_short")
prefix = case["inputs"][1]["prefix"]
points = np.load(root / (prefix + "-xy.npy"), allow_pickle=False)[:1]
expected = np.load(root / (prefix + "-expected.npy"), allow_pickle=False)[:1]
initialization = cp.empty(1, dtype=cp.uint8)
context = _current_cuda_context()
resources = [MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=cp.cuda.runtime.getDevice(),
    capacity_bytes=capacity, record_capacity=256, residency=residency)
    for residency, capacity in (("cuda-device", 512 << 20), ("pinned-host", 64 << 20))]
Jpeg2000Pool.configure_default(context=context, device_resource=resources[0], pinned_resource=resources[1],
    decoder_lanes=1)
try:
    with raster.open(root / case["path"]) as source, cp.cuda.Stream(non_blocking=True) as stream:
        coordinates = cp.asarray(points)
        # The native pool has two banks with one configured lane each.
        check_pending_capacity(source, coordinates, case["indexes"], expected, stream, 2)
finally:
    Jpeg2000Pool.shutdown_default()
    for resource in resources:
        resource.close()
""", str(self.root)], check=True, timeout=60)

    def test_admission_empty_masked_missing_affine_and_closed(self):
        cp = self.cp
        case = self.manifest["cases"][0]
        with raster.open(self.root / case["path"]) as source:
            empty = cp.empty((0, 2), dtype="float64")
            for indexes, error in (([], ValueError), (0, IndexError), ([99], IndexError), ([1.5], TypeError)):
                with self.assertRaises(error):
                    source.sample(empty, indexes=indexes)
            with self.assertRaises(raster.UnsupportedError) as failure:
                source.sample(empty, masked=True)
            self.assertEqual(failure.exception.code, 2)
        with self.assertRaises(ValueError):
            source.sample(empty)
        from scripts.generate_dataset_metadata import tiff
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing-affine.tif"
            path.write_bytes(tiff([{"bands": 1}]))
            with raster.open(path) as source, self.assertRaises(raster.UnsupportedError) as failure:
                source.sample(empty)
            self.assertEqual(failure.exception.code, 2)

    def test_missing_codec_and_unsupported_profile(self):
        cp = self.cp
        case = self.manifest["cases"][0]
        missing = os.environ["CUGEO_RASTER_POINT_NO_CODEC_LIBRARY"]
        subprocess.run([sys.executable, "-c", """
import cupy as cp
import cugeo.raster as raster
import sys
with raster.open(sys.argv[1]) as source:
    try:
        source.sample(cp.empty((0, 2), dtype=cp.float64))
    except raster.UnsupportedError as error:
        assert error.code == 2
    else:
        raise AssertionError("missing codec returned an array")
""", str(self.root / case["path"])],
            env=os.environ | {"CUGEO_RASTER_LIBRARY": missing}, check=True)
        from osgeo import gdal
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "float.tif"
            image = gdal.GetDriverByName("GTiff").Create(str(path), 16, 16, 1, gdal.GDT_Float32)
            image.SetGeoTransform([0, 1, 0, 0, 0, 1])
            image.GetRasterBand(1).WriteRaster(0, 0, 16, 16,
                np.ones((16, 16), dtype="float32").tobytes(), buf_type=gdal.GDT_Float32)
            image = None
            with raster.open(path) as source, self.assertRaises(raster.UnsupportedError) as failure:
                source.sample(cp.empty((0, 2), dtype="float64"))
            self.assertEqual(failure.exception.code, 2)

    def test_native_foreign_context_rejects_before_output_mutation(self):
        from cugeo.raster import _core
        from cugeo.raster.io._point_sampling import _coordinates, _library
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        cp = self.cp
        case = self.manifest["cases"][0]
        driver = ct.CDLL("libcuda.so.1")
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxCreate_v2.restype = ct.c_int
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.restype = ct.c_int
        driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        driver.cuCtxSetCurrent.restype = ct.c_int
        with raster.open(self.root / case["path"]) as source, cp.cuda.Stream(non_blocking=True) as stream:
            xy = cp.asarray([[1., 1.]])
            output = cp.full((1, case["bands"]), 197, dtype=case["dtype"])
            stream.synchronize()
            io, _ = _coordinates(xy)
            io.output, io.output_extent_bytes, io.stream = output.data.ptr, output.nbytes, 0
            original = _current_cuda_context()
            foreign, execution, error = ct.c_void_p(), ct.c_void_p(), _core._error()
            self.assertEqual(driver.cuCtxCreate_v2(ct.byref(foreign), 0, cp.cuda.runtime.getDevice()), 0)
            try:
                code = _library().cugeo_raster_point_sample_enqueue_v1(source._source._source,
                    None, ct.byref(io), None, 0, ct.byref(execution), ct.byref(error))
                self.assertEqual(code, 1)
                self.assertIsNone(execution.value)
            finally:
                self.assertEqual(driver.cuCtxDestroy_v2(foreign), 0)
                self.assertEqual(driver.cuCtxSetCurrent(original), 0)
            np.testing.assert_array_equal(cp.asnumpy(output), np.full(output.shape, 197, dtype=case["dtype"]))

    def test_partial_decode_failure_drains_then_retries(self):
        control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_decode_failure_after.restype = None
        control.cugeo_test_successful_decodes.argtypes = []
        control.cugeo_test_successful_decodes.restype = ct.c_uint
        case = next(c for c in self.manifest["cases"] if c["name"] == "jp2_short")
        prefix = case["inputs"][1]["prefix"]
        points = np.load(self.root / (prefix + "-xy.npy"), allow_pickle=False)[[0, 3]]
        expected = np.load(self.root / (prefix + "-expected.npy"), allow_pickle=False)[[0, 3]]
        cp = self.cp
        with raster.open(self.root / case["path"]) as source, cp.cuda.Stream(non_blocking=True) as stream:
            coordinates = cp.asarray(points)
            control.cugeo_test_decode_failure_after(2)
            try:
                with self.assertRaises(raster.CugeoRasterError) as failure:
                    source.sample(coordinates, indexes=case["indexes"])
                self.assertEqual(failure.exception.code, 4)
                self.assertGreater(control.cugeo_test_successful_decodes(), 0)
            finally:
                control.cugeo_test_decode_failure_after(0)
            output = source.sample(coordinates, indexes=case["indexes"])
            stream.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(output), expected)

    def test_native_receipts_bounded_work_and_reuse(self):
        from cugeo.raster.io._point_sampling import _submit
        cp = self.cp
        case = next(c for c in self.manifest["cases"] if c["name"] == "tiles")
        with raster.open(self.root / case["path"]) as source, cp.cuda.Stream(non_blocking=True) as stream:
            points = np.load(self.root / (case["inputs"][0]["prefix"] + "-xy.npy"), allow_pickle=False)
            coordinates = cp.asarray(points)
            output, pending = _submit(source, coordinates, [1, 1], False, stream)
            try:
                pending.wait()
                facts = pending.receipt()
                # The documented bound is 4096 points and 8 physical units per wave.
                self.assertGreater(facts["point_batches"], 1)
                self.assertLess(facts["decode_units"], len(points))
                self.assertLessEqual(facts["scratch_bytes"], 64 * 1024 * 1024 + 4096 * 32 + 8)
                self.assertEqual(output.shape, (len(points), 2))
            finally:
                pending.close()

    def test_native_source_close_before_pending_wait(self):
        from cugeo.raster.io._point_sampling import _submit
        cp = self.cp
        for case in self.manifest["cases"]:
            prefix = case["inputs"][1]["prefix"]
            points = np.load(self.root / (prefix + "-xy.npy"), allow_pickle=False)
            expected = np.load(self.root / (prefix + "-expected.npy"), allow_pickle=False)
            with self.subTest(case=case["name"]), cp.cuda.Stream(non_blocking=True) as stream:
                coordinates = cp.asarray(points)
                source = raster.open(self.root / case["path"])
                output, pending = _submit(source, coordinates, case["indexes"], False, stream)
                source.close()
                del coordinates, source
                try:
                    pending.wait()
                    np.testing.assert_array_equal(cp.asnumpy(output), expected)
                finally:
                    pending.close()


class PointSamplingNormalGpu(_PointSamplingFixtures):
    """Owner collection and process visibility without launch instrumentation."""

    def test_coordinates_are_released_after_completion(self):
        cp = self.cp
        case = self.manifest["cases"][0]
        prefix = case["inputs"][0]["prefix"]
        points = np.load(self.root / (prefix + "-xy.npy"), allow_pickle=False)
        expected = np.load(self.root / (prefix + "-expected.npy"), allow_pickle=False)

        class Coordinates:
            def __init__(self, values):
                self.values = values

            @property
            def __cuda_array_interface__(self):
                return self.values.__cuda_array_interface__

        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped), cp.cuda.Stream.null:
                source = raster.open(self.root / case["path"])
                xy = cp.asarray(points)
                if wrapped:
                    xy = Coordinates(xy)
                reference = weakref.ref(xy)
                output = source.sample(xy, indexes=1)
                del xy
                cp.cuda.Stream.null.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(output), expected[:, 1:2])
                retirements = tuple(source._read_retirements)
                source.close()
                for retirement in retirements:
                    retirement.join()
                gc.collect()
                self.assertIsNone(reference())

    def test_missing_device_has_capability_class(self):
        case = self.manifest["cases"][0]
        subprocess.run([sys.executable, "-c", """
import cupy as cp
import cugeo.raster as raster
import sys
try:
    count = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError as error:
    if error.status != 100:
        raise
else:
    assert count == 0, "device-visibility precondition failed"
class EmptyPoints:
    __cuda_array_interface__ = {"version": 3, "shape": (0, 2), "typestr": "<f8",
                                "data": (0, True), "strides": None}
with raster.open(sys.argv[1]) as source:
    try:
        source.sample(EmptyPoints())
    except raster.UnsupportedError as error:
        assert error.code == 2
    else:
        raise AssertionError("missing GPU returned a sample result")
""", str(self.root / case["path"])], env=os.environ | {"CUDA_VISIBLE_DEVICES": "-1"}, check=True)
