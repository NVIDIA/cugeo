# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from affine import Affine

import ctypes as ct
import ctypes.util
import gc
import pathlib
import struct
import tempfile
import types
import unittest
import weakref
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster import _core, _facade
from cugeo.raster._ffi.structures import _OrthorectCudaFileArenaV1


class _CudaRuntime:
    """Minimal CUDA Runtime binding used to test CAI without a Python GPU stack."""

    def __init__(self):
        library = ctypes.util.find_library("cudart")
        if library is None:
            for candidate in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
                try:
                    self.lib = ct.CDLL(candidate)
                    break
                except OSError:
                    continue
            else:
                raise unittest.SkipTest("CUDA Runtime is unavailable")
        else:
            self.lib = ct.CDLL(library)
        self.lib.cudaSetDevice.argtypes = [ct.c_int]
        self.lib.cudaSetDevice.restype = ct.c_int
        self.lib.cudaStreamCreateWithFlags.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_uint,
        ]
        self.lib.cudaStreamCreateWithFlags.restype = ct.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ct.c_int
        self.lib.cudaStreamDestroy.argtypes = [ct.c_void_p]
        self.lib.cudaStreamDestroy.restype = ct.c_int
        self.lib.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        self.lib.cudaMalloc.restype = ct.c_int
        self.lib.cudaFree.argtypes = [ct.c_void_p]
        self.lib.cudaFree.restype = ct.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
            ct.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ct.c_int
        self.lib.cudaMemcpy.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
        ]
        self.lib.cudaMemcpy.restype = ct.c_int
        self._check(self.lib.cudaSetDevice(0), "cudaSetDevice")
        stream = ct.c_void_p()
        self._check(
            self.lib.cudaStreamCreateWithFlags(ct.byref(stream), 1),
            "cudaStreamCreateWithFlags",
        )
        self.ptr = int(stream.value)

    @staticmethod
    def _check(code, operation):
        if code != 0:
            raise RuntimeError(f"{operation} failed with CUDA Runtime status {code}")

    def synchronize(self):
        self._check(
            self.lib.cudaStreamSynchronize(ct.c_void_p(self.ptr)),
            "cudaStreamSynchronize",
        )

    def close(self):
        if self.ptr:
            self._check(
                self.lib.cudaStreamDestroy(ct.c_void_p(self.ptr)),
                "cudaStreamDestroy",
            )
            self.ptr = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class _CudaArray:
    """Small owning CUDA allocation exposing only CUDA Array Interface."""

    def __init__(self, runtime, shape, dtype, source=None):
        self.runtime = runtime
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        pointer = ct.c_void_p()
        runtime._check(
            runtime.lib.cudaMalloc(ct.byref(pointer), self.nbytes), "cudaMalloc"
        )
        self.ptr = int(pointer.value)
        if source is not None:
            source = np.ascontiguousarray(source, dtype=self.dtype).reshape(self.shape)
            runtime._check(
                runtime.lib.cudaMemcpyAsync(
                    ct.c_void_p(self.ptr),
                    ct.c_void_p(int(source.ctypes.data)),
                    self.nbytes,
                    1,
                    ct.c_void_p(runtime.ptr),
                ),
                "cudaMemcpyAsync(host-to-device)",
            )

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.ptr, False),
            "strides": None,
            "version": 3,
            "stream": self.runtime.ptr,
        }

    def get(self):
        result = np.empty(self.shape, dtype=self.dtype)
        self.runtime._check(
            self.runtime.lib.cudaMemcpy(
                ct.c_void_p(int(result.ctypes.data)),
                ct.c_void_p(self.ptr),
                self.nbytes,
                2,
            ),
            "cudaMemcpy(device-to-host)",
        )
        return result

    def close(self):
        if self.ptr:
            self.runtime._check(
                self.runtime.lib.cudaFree(ct.c_void_p(self.ptr)), "cudaFree"
            )
            self.ptr = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class _PitchedCudaArray:
    """Owning two-dimensional CAI allocation with explicit row padding."""

    def __init__(self, runtime, shape, dtype, row_padding):
        self.runtime = runtime
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.row_stride = self.shape[1] * self.dtype.itemsize + row_padding
        self.extent = (
            (self.shape[0] - 1) * self.row_stride
            + self.shape[1] * self.dtype.itemsize
        )
        self.raw = _CudaArray(runtime, (self.extent,), np.uint8)
        self.ptr = self.raw.ptr

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.ptr, False),
            "strides": (self.row_stride, self.dtype.itemsize),
            "version": 3,
            "stream": self.runtime.ptr,
        }

    def get(self):
        result = np.empty(self.shape, dtype=self.dtype)
        row_bytes = self.shape[1] * self.dtype.itemsize
        for row in range(self.shape[0]):
            self.runtime._check(
                self.runtime.lib.cudaMemcpy(
                    ct.c_void_p(int(result.ctypes.data) + row * row_bytes),
                    ct.c_void_p(self.ptr + row * self.row_stride),
                    row_bytes,
                    2,
                ),
                "cudaMemcpy(device-to-host)",
            )
        return result

    def close(self):
        self.raw.close()
        self.ptr = 0


def identity_rpc_values():
    values = np.zeros(92, dtype=np.float64)
    values[2] = -0.5
    values[3] = -0.5
    values[7:12] = 1.0
    values[14] = 1.0
    values[32] = 1.0
    values[53] = 1.0
    values[72] = 1.0
    return values


def host_plan(terrain_crs="EPSG:4326", destination_crs=4326):
    rpc = cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values())
    terrain = cugeo.raster.lowlevel.Terrain.raster(
        shape=(2, 3),
        transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
        crs=terrain_crs,
        dtype=np.int16,
        resampling=cugeo.raster.enums.Resampling.nearest,
        units="metre",
        vertical_reference="wgs84_ellipsoid",
    )
    plan = cugeo.raster.lowlevel.Orthorectify(
        rpc,
        terrain,
        source_shape=(2, 3),
        destination_shape=(2, 3),
        dtype=np.uint8,
        destination_transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
        destination_crs=destination_crs,
        resampling=cugeo.raster.enums.Resampling.nearest,
        output_fill=255,
    )
    return rpc, terrain, plan


class _RefusingLibrary:
    """The native library with one file-execution entry replaced.

    The entry fails with `code` before making an execution handle, which a
    test cannot provoke from a build that has the capability.
    """

    def __init__(self, library, entry, code):
        self._library = library
        self._entry = entry
        self._code = code

    def __getattr__(self, name):
        if name != self._entry:
            return getattr(self._library, name)

        def refuse(*arguments):
            error = arguments[-1]._obj
            error.code = self._code
            error.message = b"refused before execution"
            return self._code

        return refuse


def _identity_file_plan(plan, root, compute):
    """Return a file plan of `host_plan()`'s 3 x 2 image on the `compute` backend."""
    image_path = root / "image.tif"
    dem_path = root / "dem.tif"
    image_path.write_bytes(geotiff_strip(3, 2, 8, 1, bytes(range(6))))
    dem_path.write_bytes(geotiff_strip(3, 2, 16, 2, struct.pack("<6h", *([0] * 6))))
    return plan.file_plan(
        image_path,
        dem_path,
        budget_bytes=1 << 20,
        backend_policy={
            "dem_decoder": "native-tiff",
            "image_decoder": "native-tiff",
            "geometry": compute,
            "sampler": compute,
        },
        preferred_shape=(2, 3),
        minimum_shape=(1, 1),
    )


def _assert_refusals_before_execution(test, entry, execute):
    """Native refusals preserve their code, classification and supplied receipt."""
    from cugeo.raster._operations import ortho_file

    library = ortho_file._lib()
    for code, expected in (
        (2, cugeo.raster.UnsupportedError),
        (5, cugeo.raster.UnsupportedError),
        (3, _core.OrthorectifyFileError),
        (8, cugeo.raster.errors.ResourceLimitError),
    ):
        with test.subTest(code=code):
            refusing = _RefusingLibrary(library, entry, code)
            with mock.patch.object(ortho_file, "_lib", return_value=refusing):
                with test.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                    execute()
            test.assertIsInstance(caught.exception, expected)
            test.assertIsInstance(caught.exception, _core.OrthorectifyFileError)
            for classification in (cugeo.raster.UnsupportedError,
                                   cugeo.raster.errors.ResourceLimitError):
                test.assertEqual(isinstance(caught.exception, classification),
                                 issubclass(expected, classification))
            test.assertEqual(caught.exception.code, code)
            test.assertEqual(str(caught.exception), "refused before execution")
            test.assertEqual(caught.exception.receipt, {})


def geotiff_strip(width, height, bits, sample_format, pixels, *, rpc=None):
    """Small synthetic uncompressed GeoTIFF with an identity EPSG:4326 grid."""

    def entry(tag, field_type, count, value):
        return struct.pack("<HHI", tag, field_type, count) + value

    def short(tag, value):
        return entry(tag, 3, 1, struct.pack("<H", value) + b"\0\0")

    def long(tag, value):
        return entry(tag, 4, 1, struct.pack("<I", value))

    entry_count = 13 + (rpc is not None)
    values_offset = 8 + 2 + entry_count * 12 + 4
    matrix_offset = values_offset
    keys_offset = matrix_offset + 16 * 8
    rpc_offset = keys_offset + 8 * 2
    pixel_offset = rpc_offset + (0 if rpc is None else 92 * 8)
    entries = [
        long(256, width),
        long(257, height),
        short(258, bits),
        short(259, 1),
        short(262, 1),
        long(273, pixel_offset),
        short(277, 1),
        long(278, height),
        long(279, len(pixels)),
        short(284, 1),
        short(339, sample_format),
        entry(34264, 12, 16, struct.pack("<I", matrix_offset)),
        entry(34735, 3, 8, struct.pack("<I", keys_offset)),
    ]
    if rpc is not None:
        entries.append(entry(50844, 12, 92, struct.pack("<I", rpc_offset)))
    matrix = [0.0] * 16
    matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1.0
    keys = (1, 1, 0, 1, 2048, 0, 1, 4326)
    return (
        b"II"
        + struct.pack("<HIH", 42, 8, entry_count)
        + b"".join(entries)
        + struct.pack("<I16d8H", 0, *matrix, *keys)
        + (b"" if rpc is None else struct.pack("<92d", *rpc))
        + pixels
    )


class OrthorectAbiTests(unittest.TestCase):
    def test_python_descriptors_and_statuses_match_the_frozen_c_abi(self):
        self.assertEqual(ct.sizeof(_core._TerrainOptionsV1), 168)
        self.assertEqual(ct.sizeof(_core._OrthorectOptionsV1), 176)
        self.assertEqual(ct.sizeof(_core._TerrainIoV1), 128)
        self.assertEqual(ct.sizeof(_core._OrthorectTileV1), 72)
        self.assertEqual(ct.sizeof(_core._GeometryResultV1), 200)
        self.assertEqual(ct.sizeof(_core._OrthorectResultV1), 208)
        self.assertEqual(ct.sizeof(_core._OrthorectIoV1), 256)
        self.assertEqual(ct.sizeof(_core._OrthorectFileOptionsV1), 128)
        self.assertEqual(ct.sizeof(_core._OrthorectFileOutputV1), 144)
        self.assertEqual(ct.sizeof(_OrthorectCudaFileArenaV1), 144)
        self.assertEqual([status.value for status in cugeo.raster.diagnostics.PixelStatus], list(range(6)))

    def test_device_payload_capacities_are_hard_bounded_without_full_rasters(self):
        terrain, image = _facade._bounded_device_payload_capacities(
            4_000, 6_000, 100, 4, 2
        )
        self.assertEqual(terrain + image, 100)
        self.assertGreaterEqual(terrain, 16)
        self.assertGreaterEqual(image, 8)
        self.assertLess(terrain, 4_000)
        self.assertLess(image, 6_000)
        self.assertEqual(
            _facade._bounded_device_payload_capacities(16, 8, 100, 4, 2),
            (16, 8),
        )
        with self.assertRaisesRegex(ValueError, "minimum terrain and image"):
            _facade._bounded_device_payload_capacities(4_000, 6_000, 23, 4, 2)

    def test_cuda_budget_uses_padded_output_tile_addressed_span(self):
        output = types.SimpleNamespace(
            __cuda_array_interface__={
                "shape": (3, 4),
                "typestr": np.dtype(np.uint16).str,
                "data": (0x1000, False),
                "strides": (16, 2),
                "version": 3,
            }
        )
        raster, _ = _core._cuda_interface(output, writable=True)
        self.assertEqual(
            _facade._addressed_output_tile_bytes(raster, (2, 3), 2), 22
        )
        self.assertGreater(
            _facade._addressed_output_tile_bytes(raster, (2, 3), 2),
            2 * 3 * 2,
        )

    def test_feature_off_python_surface_is_explicit(self):
        if cugeo.raster.diagnostics.capabilities().get("orthorect_host"):
            self.skipTest("orthorect host feature is enabled")
        rpc = cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values())
        terrain = cugeo.raster.lowlevel.Terrain.raster(
            shape=(2, 3),
            transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
            crs=4326,
            dtype=np.int16,
        )
        try:
            with self.assertRaises(cugeo.raster.UnsupportedError):
                cugeo.raster.lowlevel.Orthorectify(
                    rpc,
                    terrain,
                    source_shape=(2, 3),
                    destination_shape=(2, 3),
                    dtype=np.uint8,
                    destination_transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
                    destination_crs=4326,
                )
        finally:
            terrain.close()
            rpc.close()

    def test_failed_cuda_execution_close_is_retryable_and_retains_owners(self):
        class Library:
            attempts = 0
            waits = 0

            def cugeo_raster_orthorect_execution_compute_receipt_v1(
                self, _execution, receipt, _error
            ):
                receipt._obj.source_layout = 7
                receipt._obj.destination_layout = 7
                receipt._obj.route = 1
                receipt._obj.backend = 2
                receipt._obj.timing_boundary = 2
                receipt._obj.device_to_host_transfer_bytes = 0
                return 0

            def cugeo_raster_orthorect_execution_wait(self, _execution, _error):
                self.waits += 1
                return 0

            def cugeo_raster_orthorect_execution_close_v1(self, execution, error):
                self.attempts += 1
                if self.attempts == 1:
                    error._obj.message = b"synthetic drain failure"
                    return 6
                execution._obj.value = None
                return 0

        library = Library()
        geometry = object()
        owner = object()
        execution = _core.CudaOrthorectifyExecution.__new__(
            _core.CudaOrthorectifyExecution
        )
        execution._execution = ct.c_void_p(7)
        execution._geometry = geometry
        execution.destination = object()
        execution.destination_validity = object()
        execution.status = object()
        execution._receipt = None
        execution._owners = (owner,)
        with mock.patch.object(_core, "_lib", return_value=library):
            self.assertEqual(execution.compute_receipt.device_to_host_transfer_bytes, 0)
            with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "drain failure"):
                execution.close()
            self.assertEqual(execution._execution.value, 7)
            self.assertIs(execution._geometry, geometry)
            self.assertEqual(execution._owners, (owner,))
            execution.close()
        self.assertEqual(library.waits, 0)
        self.assertFalse(execution._execution)
        self.assertIsNone(execution._geometry)
        self.assertEqual(execution._owners, ())


@unittest.skipUnless(
    cugeo.raster.diagnostics.capabilities().get("orthorect_host"),
    "native library was built without host orthorectification",
)
class OrthorectHostTests(unittest.TestCase):
    def test_projected_destination_over_geographic_orthometric_terrain(self):
        from python_tests.test_full_crs_operations import full_crs_vertical_plan, check_pixels

        with tempfile.TemporaryDirectory() as directory:
            rpc, terrain, plan, values, expected = full_crs_vertical_plan(directory, projected_destination=True)
            try:
                terrain_shape = terrain.shape
                terrain.close()
                rpc.close()
                result = plan.warp(values, np.full(terrain_shape, 100, dtype=np.int16), return_status=True)
                check_pixels(result.data, expected, result.status, result.validity)
            finally:
                plan.close()
                terrain.close()
                rpc.close()

    def test_orthometric_angular_units_and_prime_meridian_are_unsupported(self):
        import re
        from python_tests.test_full_crs_operations import full_crs_vertical_plan, reference_crs

        with tempfile.TemporaryDirectory() as directory:
            rpc, terrain, baseline, values, expected = full_crs_vertical_plan(directory)
            transform = terrain.transform
            baseline.close()
            terrain.close()
            compound = reference_crs("EPSG:6318+5703").ExportToWkt(["FORMAT=WKT2_2019"])
            compound = re.sub(r',\s*ID\["EPSG",\d+\]', '', compound)
            cases = (
                compound.replace('ANGLEUNIT["degree",0.0174532925199433]', 'ANGLEUNIT["grad",0.015707963267949]'),
                compound.replace('PRIMEM["Greenwich",0', 'PRIMEM["Paris",2.33722917'),
            )
            try:
                for definition in cases:
                    with self.subTest(definition=definition):
                        crs = cugeo.raster.CRS.from_wkt(definition)
                        self.assertTrue(crs.is_geographic)
                        with cugeo.raster.lowlevel.Terrain.raster(shape=(6, 8), transform=transform,
                                crs=crs, dtype=np.int16, vertical_reference="orthometric") as terrain:
                            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                                cugeo.raster.lowlevel.Orthorectify(rpc, terrain, source_shape=values.shape,
                                    destination_shape=expected.shape, dtype=values.dtype,
                                    destination_transform=transform, destination_crs=crs.sub_crs_list[0],
                                    terrain_vertical_crs=crs, terrain_grid_directory=directory,
                                    terrain_coordinate_epoch=2010)
                            self.assertEqual(caught.exception.code, 2)
            finally:
                rpc.close()

    def test_compound_terrain_units_kind_and_components_are_preserved(self):
        from python_tests.test_full_crs_operations import full_crs_vertical_plan, reference_crs

        with tempfile.TemporaryDirectory() as directory:
            rpc, terrain, baseline, values, expected = full_crs_vertical_plan(directory)
            transform = terrain.transform
            baseline.close()
            terrain.close()
            try:
                for definition in ("EPSG:6318+6360", "EPSG:32631+5703", "EPSG:4979"):
                    with self.subTest(definition=definition):
                        wkt = reference_crs(definition).ExportToWkt(["FORMAT=WKT2_2019"])
                        with cugeo.raster.lowlevel.Terrain.raster(shape=(6, 8), transform=transform,
                                crs=wkt, dtype=np.int16, vertical_reference="orthometric") as terrain:
                            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                                cugeo.raster.lowlevel.Orthorectify(rpc, terrain, source_shape=values.shape,
                                    destination_shape=expected.shape, dtype=values.dtype,
                                    destination_transform=transform, destination_crs=6318,
                                    terrain_vertical_crs=wkt, terrain_grid_directory=directory,
                                    terrain_coordinate_epoch=2010)
                            self.assertEqual(caught.exception.code, 2)
            finally:
                rpc.close()

    def test_full_compound_wkt_epoch_and_grid_match_independent_proj(self):
        from python_tests.test_full_crs_operations import full_crs_vertical_plan, check_pixels, reference_crs
        from osgeo import gdal

        with tempfile.TemporaryDirectory() as directory:
            rpc, terrain, plan, values, expected = full_crs_vertical_plan(directory)
            try:
                result = plan.warp(values, np.full((6, 8), 100, dtype=np.int16), return_status=True)
                check_pixels(result.data, expected, result.status, result.validity)
                root = pathlib.Path(directory)
                image_path, dem_path = root / "image.tif", root / "dem.tif"
                image = gdal.GetDriverByName("GTiff").Create(str(image_path), 64, 6, 3, gdal.GDT_UInt16)
                image.WriteArray(values)
                image = None
                dem = gdal.GetDriverByName("GTiff").Create(str(dem_path), 8, 6, 1, gdal.GDT_Int16)
                dem.SetGeoTransform(terrain.transform.to_gdal())
                dem.SetProjection(reference_crs("EPSG:6318").ExportToWkt(["FORMAT=WKT2_2019"]))
                dem.GetRasterBand(1).WriteArray(np.full((6, 8), 100, dtype=np.int16))
                dem = None
                with plan.file_plan(image_path, dem_path, budget_bytes=1 << 20,
                        preferred_shape=(6, 8), minimum_shape=(1, 1),
                        backend_policy={"dem_decoder": "native-tiff", "image_decoder": "native-tiff",
                                        "geometry": "host", "sampler": "host"}) as file_plan:
                    with file_plan.execute() as execution:
                        np.testing.assert_array_equal(execution.data, expected)
                        np.testing.assert_array_equal(execution.status, 0)
                        np.testing.assert_array_equal(
                            np.unpackbits(execution.validity, bitorder="little")[:48], 1)
            finally:
                plan.close()
                terrain.close()
                rpc.close()

    def test_custom_foot_crs_pixels_match_gdal(self):
        from python_tests.test_full_crs_operations import full_crs_ortho_plan, check_pixels

        rpc, terrain, plan, values, expected = full_crs_ortho_plan()
        try:
            result = plan.warp(values, np.zeros((6, 8), dtype=np.int16), return_status=True)
            check_pixels(result.data, expected, result.status, result.validity)
        finally:
            plan.close()
            terrain.close()
            rpc.close()

    def test_full_wkt_protocol_values_are_owned_after_creation(self):
        class Foreign:
            calls = 0

            def to_wkt(self):
                self.calls += 1
                return cugeo.raster.CRS.from_user_input("OGC:CRS84").to_wkt("WKT2_2019")

        source, destination = Foreign(), Foreign()
        source_ref, destination_ref = weakref.ref(source), weakref.ref(destination)
        rpc, terrain, plan = host_plan(source, destination)
        try:
            self.assertEqual((source.calls, destination.calls), (1, 1))
            del source, destination
            gc.collect()
            self.assertIsNone(source_ref())
            self.assertIsNone(destination_ref())
            expected = np.arange(6, dtype=np.uint8).reshape(2, 3)
            result = plan.warp(expected, np.zeros((2, 3), dtype=np.int16), return_status=True)
            np.testing.assert_array_equal(result.data, expected)
            np.testing.assert_array_equal(result.validity, True)
            np.testing.assert_array_equal(result.status, 0)
            self.assertEqual(terrain.crs, cugeo.raster.CRS.from_user_input("OGC:CRS84"))
            self.assertNotEqual(terrain.crs, cugeo.raster.CRS.from_epsg(4326))
        finally:
            plan.close()
            terrain.close()
            rpc.close()

    def test_one_shot_file_facade_reuses_caller_numpy_output_and_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            image_path = root / "rpc-image.tif"
            dem_path = root / "dem.tif"
            source = np.arange(6, dtype=np.uint8).reshape(2, 3)
            image_path.write_bytes(
                geotiff_strip(
                    3,
                    2,
                    8,
                    1,
                    source.tobytes(),
                    rpc=identity_rpc_values(),
                )
            )
            dem_path.write_bytes(
                geotiff_strip(3, 2, 16, 2, np.zeros((2, 3), np.int16).tobytes())
            )
            out = np.full_like(source, 255)
            result = cugeo.raster.orthorectify(
                image_path,
                dem_path,
                out=out,
                destination_transform=cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
                destination_crs=cugeo.raster.CRS.from_epsg(4326),
                terrain_vertical_reference="wgs84_ellipsoid",
                resampling=cugeo.raster.enums.Resampling.nearest,
                terrain_resampling=cugeo.raster.enums.Resampling.nearest,
                output_fill=255,
                preferred_shape=(1, 2),
                minimum_shape=(1, 1),
                return_status=True,
                return_receipt=True,
            )
            self.assertIs(result.data, out)
            np.testing.assert_array_equal(out, source)
            np.testing.assert_array_equal(result.validity, True)
            np.testing.assert_array_equal(result.status, 0)
            self.assertEqual(result.receipt.route, "native-tiff-host-orthorectify")
            self.assertFalse(result.receipt.fallback)
            self.assertEqual(result.receipt.host_to_device_bytes, 0)
            self.assertEqual(result.receipt.foreign_device_capacity_bytes, 0)
            self.assertEqual(
                result.receipt.foreign_device_workspace_upper_bound_bytes, 0
            )
            self.assertIsNone(result.receipt.retained_host_bytes)
            self.assertIsNone(result.receipt.operation_allocation_count)
            self.assertEqual(result.receipt.native_details["completion"], "complete")
            self.assertTrue(all(tile["image_read"] for tile in result.receipt.native_details["tiles"]))

    def test_one_shot_file_facade_rejects_missing_rpc_before_output_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            image_path = root / "image.tif"
            dem_path = root / "dem.tif"
            image_path.write_bytes(geotiff_strip(3, 2, 8, 1, bytes(range(6))))
            dem_path.write_bytes(
                geotiff_strip(3, 2, 16, 2, np.zeros((2, 3), np.int16).tobytes())
            )
            out = np.full((2, 3), 91, dtype=np.uint8)
            with self.assertRaisesRegex(cugeo.raster.UnsupportedError, "RPC00B"):
                cugeo.raster.orthorectify(
                    image_path,
                    dem_path,
                    out=out,
                    destination_transform=cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
                    destination_crs=4326,
                    terrain_vertical_reference="wgs84_ellipsoid",
                    resampling=cugeo.raster.enums.Resampling.nearest,
                )
            np.testing.assert_array_equal(out, 91)

    def test_full_and_two_phase_paths_match_without_source_or_dem_coercion(self):
        rpc, terrain, plan = host_plan()
        source_storage = np.full((2, 3, 2), 200, dtype=np.uint8)
        source = source_storage[:, :, 0]
        source[...] = np.arange(6, dtype=np.uint8).reshape(2, 3)
        dem_storage = np.full((2, 6), -9, dtype=np.int16)
        dem = dem_storage[:, ::2]
        dem[...] = 0
        try:
            full = plan.warp(
                source,
                dem,
                return_status=True,
                return_provenance=True,
            )
            np.testing.assert_array_equal(full.data, source)
            np.testing.assert_array_equal(full.validity, True)
            np.testing.assert_array_equal(full.status, cugeo.raster.diagnostics.PixelStatus.VALID)
            self.assertEqual(full.receipt["valid_pixels"], 6)

            with plan.plan_geometry(dem) as geometry:
                self.assertEqual(geometry.source_window, (0, 0, 3, 2))
                tiled = geometry.sample(source, source_origin=(0, 0))
            np.testing.assert_array_equal(tiled.data, full.data)
            np.testing.assert_array_equal(tiled.status, full.status)
            self.assertEqual(tiled.receipt["failures"], full.receipt["failures"])
            np.testing.assert_array_equal(source_storage[:, :, 1], 200)
            np.testing.assert_array_equal(dem_storage[:, 1::2], -9)
        finally:
            plan.close()
            terrain.close()
            rpc.close()

    def test_geometry_retains_plan_terrain_dem_and_scratch_owners(self):
        rpc, terrain, plan = host_plan()
        source = np.arange(6, dtype=np.uint8).reshape(2, 3)
        dem = np.zeros((2, 3), dtype=np.int16)
        geometry = plan.plan_geometry(dem)
        plan_ref = weakref.ref(plan)
        terrain_ref = weakref.ref(terrain)
        rpc_ref = weakref.ref(rpc)
        dem_ref = weakref.ref(dem)
        del plan, terrain, rpc, dem
        gc.collect()
        self.assertIsNotNone(plan_ref())
        self.assertIsNotNone(terrain_ref())
        self.assertIsNotNone(rpc_ref())
        self.assertIsNotNone(dem_ref())
        result = geometry.sample(source, source_origin=(0, 0))
        np.testing.assert_array_equal(result.data, source)
        geometry.close()

    def test_extent_and_dtype_failures_leave_outputs_unchanged(self):
        rpc, terrain, plan = host_plan()
        source = np.arange(6, dtype=np.uint8).reshape(2, 3)
        dem = np.zeros((2, 3), dtype=np.int16)
        destination = np.full((2, 3), 42, dtype=np.uint8)
        geometry = plan.plan_geometry(dem)
        try:
            with self.assertRaises(ValueError):
                geometry.sample(
                    source,
                    destination,
                    source_origin=(0, 0),
                    status=np.empty(5, dtype=np.uint8),
                )
            np.testing.assert_array_equal(destination, 42)
            with self.assertRaises((ValueError, cugeo.raster.UnsupportedError)):
                plan.warp(source, dem.astype(np.float32))
        finally:
            geometry.close()
            plan.close()
            terrain.close()
            rpc.close()

    def test_host_file_execution_classifies_refusals_before_execution(self):
        rpc, terrain, plan = host_plan()
        with tempfile.TemporaryDirectory() as directory:
            file_plan = _identity_file_plan(plan, pathlib.Path(directory), "host")
            try:
                _assert_refusals_before_execution(
                    self, "cugeo_raster_orthorect_file_execute_host", file_plan.execute
                )
            finally:
                file_plan.close()
                plan.close()
                terrain.close()
                rpc.close()

    def test_bounded_file_plan_reuses_buffers_and_reports_cancellation(self):
        rpc, terrain, plan = host_plan()
        backend_policy = {
            "dem_decoder": "native-tiff",
            "image_decoder": "native-tiff",
            "geometry": "host",
            "sampler": "host",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            image_path = root / "image.tif"
            dem_path = root / "dem.tif"
            image_values = bytes(range(6))
            dem_values = struct.pack("<6h", *([0] * 6))
            image_path.write_bytes(geotiff_strip(3, 2, 8, 1, image_values))
            dem_path.write_bytes(geotiff_strip(3, 2, 16, 2, dem_values))
            try:
                file_plan = plan.file_plan(
                    image_path,
                    dem_path,
                    budget_bytes=1 << 20,
                    backend_policy=backend_policy,
                    preferred_shape=(2, 3),
                    minimum_shape=(1, 1),
                    buffer_policy="caller-reusable",
                )
                buffers = cugeo.raster.lowlevel.OrthorectifyHostBuffers()
                creation = file_plan.explain()["controller_creation"]
                self.assertGreater(creation["retained_bytes"], 0)
                execution = file_plan.execute(buffers=buffers)
                np.testing.assert_array_equal(
                    execution.data, np.arange(6, dtype=np.uint8).reshape(2, 3)
                )
                self.assertEqual(int(execution.validity[0]) & 0x3F, 0x3F)
                self.assertEqual(execution.receipt["completion"], "complete")
                self.assertIsNone(execution.receipt["fallback"])
                self.assertLessEqual(execution.receipt["peak_live_bytes"], 1 << 20)
                self.assertEqual(execution.receipt["controller_creation"], creation)
                sources = file_plan.explain()["source_creation"]
                self.assertEqual(execution.receipt["source_creation"], sources)
                self.assertEqual(sources[1]["retained_input_bytes"], sources[0]["retained_bytes"])
                self.assertGreater(execution.receipt["diagnostics"]["retained_bytes"], 0)
                self.assertGreaterEqual(execution.receipt["peak_live_bytes"], creation["known_peak_bytes"])
                # docs/api-contract.md: retained controller storage overlaps each execution wave.
                self.assertGreaterEqual(execution.receipt["peak_live_bytes"], creation["retained_bytes"] + max(
                    tile["memory"]["peak_live_bytes"] + tile["diagnostic_retained_bytes"] for tile in execution.receipt["tiles"]) + sum(source["retained_bytes"] for source in sources))
                self.assertGreater(buffers.retained_bytes, 0)
                execution.close()
                buffers.close()
                file_plan.close()

                cancellable = plan.file_plan(
                    image_path,
                    dem_path,
                    budget_bytes=1 << 20,
                    backend_policy=backend_policy,
                    preferred_shape=(2, 3),
                    minimum_shape=(1, 1),
                )
                cancellation = cugeo.raster.lowlevel.OrthorectifyCancellation()
                cancellation.cancel()
                cancelled = cancellable.execute(cancellation=cancellation)
                self.assertEqual(cancelled.receipt["completion"], "cancelled")
                self.assertEqual(cancelled.receipt["controller_creation"], cancellable.explain()["controller_creation"])
                self.assertGreaterEqual(cancelled.receipt["peak_live_bytes"], cancelled.receipt["controller_creation"]["known_peak_bytes"])
                cancelled.close()
                cancellation.close()
                cancellable.close()
            finally:
                plan.close()
                terrain.close()
                rpc.close()


@unittest.skipUnless(
    cugeo.raster.diagnostics.capabilities().get("orthorect_cuda"),
    "native library was built without CUDA orthorectification",
)
class OrthorectCudaTests(unittest.TestCase):
    def test_ordinary_file_facade_uses_bounded_caller_device_arena(self):
        width = 4
        height = 2
        stream = _CudaRuntime()
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            image_path = root / "rpc-image-u16.tif"
            dem_path = root / "dem-f32.tif"
            expected = np.array(
                [[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.uint16
            )
            image_path.write_bytes(
                geotiff_strip(
                    width,
                    height,
                    16,
                    1,
                    expected.tobytes(),
                    rpc=identity_rpc_values(),
                )
            )
            dem_path.write_bytes(
                geotiff_strip(
                    width,
                    height,
                    32,
                    3,
                    np.zeros((height, width), dtype=np.float32).tobytes(),
                )
            )
            output = _PitchedCudaArray(
                stream, (height, width), np.uint16, row_padding=4
            )

            result = cugeo.raster.orthorectify(
                image_path,
                dem_path,
                out=output,
                destination_transform=cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
                destination_crs=4326,
                terrain_vertical_reference="wgs84_ellipsoid",
                resampling=cugeo.raster.enums.Resampling.nearest,
                terrain_resampling=cugeo.raster.enums.Resampling.nearest,
                preferred_shape=(2, 2),
                minimum_shape=(1, 1),
                memory_budget_bytes=1 << 20,
                stream=stream,
                return_status=True,
                return_receipt=True,
            )
            self.assertIs(result.data, output)
            np.testing.assert_array_equal(output.get(), expected)
            np.testing.assert_array_equal(result.validity, True)
            np.testing.assert_array_equal(result.status, 0)
            self.assertLessEqual(result.receipt.device_arena_capacity_bytes, 1 << 20)
            addressed_tile_bytes = (2 - 1) * output.row_stride + 2 * output.dtype.itemsize
            self.assertLessEqual(
                result.receipt.device_arena_capacity_bytes
                + addressed_tile_bytes
                + result.receipt.foreign_device_workspace_upper_bound_bytes,
                1 << 20,
            )
            self.assertEqual(result.receipt.caller_device_allocation_calls, 5)
            self.assertIsNone(result.receipt.foreign_device_capacity_bytes)
            self.assertEqual(
                result.receipt.foreign_device_workspace_upper_bound_bytes, 0
            )
            self.assertIsNone(result.receipt.operation_allocation_count)
        output.close()
        stream.close()

    def test_cuda_file_execution_classifies_refusals_before_execution(self):
        rpc, terrain, plan = host_plan()
        stream = _CudaRuntime()
        with tempfile.TemporaryDirectory() as directory:
            file_plan = _identity_file_plan(plan, pathlib.Path(directory), "cuda")
            try:
                destination = _CudaArray(stream, (2, 3), np.uint8)
                arena = {
                    name: _CudaArray(stream, (64,), np.uint8)
                    for name in ("terrain", "scratch", "image", "status", "validity")
                }
                _assert_refusals_before_execution(
                    self,
                    "cugeo_raster_orthorect_file_execute_cuda",
                    lambda: file_plan.execute_cuda(
                        destination, stream=stream, maximum_pixels=6, arena=arena
                    ),
                )
            finally:
                file_plan.close()
                plan.close()
                terrain.close()
                rpc.close()
                stream.close()

    def test_native_file_execution_uses_caller_cai_output_and_retains_owners(self):
        width = 4
        stream = _CudaRuntime()
        rpc = cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values())
        terrain = cugeo.raster.lowlevel.Terrain.raster(
            shape=(1, width),
            transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
            crs=4326,
            dtype=np.float32,
            resampling=cugeo.raster.enums.Resampling.nearest,
            units="metre",
            vertical_reference="wgs84_ellipsoid",
        )
        plan = cugeo.raster.lowlevel.Orthorectify(
            rpc,
            terrain,
            source_shape=(1, width),
            destination_shape=(1, width),
            dtype=np.uint16,
            destination_transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
            destination_crs=4326,
            resampling=cugeo.raster.enums.Resampling.nearest,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            image_path = root / "rpc-image-u16.tif"
            dem_path = root / "dem-f32.tif"
            expected = np.array([[10, 20, 30, 40]], dtype=np.uint16)
            image_path.write_bytes(
                geotiff_strip(
                    width,
                    1,
                    16,
                    1,
                    expected.tobytes(),
                    rpc=identity_rpc_values(),
                )
            )
            dem_path.write_bytes(
                geotiff_strip(
                    width,
                    1,
                    32,
                    3,
                    np.zeros((1, width), dtype=np.float32).tobytes(),
                )
            )
            file_plan = plan.file_plan(
                image_path,
                dem_path,
                budget_bytes=1 << 20,
                backend_policy={
                    "dem_decoder": "native-tiff",
                    "image_decoder": "native-tiff",
                    "geometry": "cuda",
                    "sampler": "cuda",
                },
                preferred_shape=(1, 2),
                minimum_shape=(1, 1),
            )
            with plan.prepare_cuda(maximum_pixels=2) as prepared:
                scratch_bytes = prepared.scratch_layout((0, 0, 2, 1))["bytes"]
                context = prepared.context
            out = _CudaArray(stream, (1, width), np.uint16)
            arena = {
                "terrain": _CudaArray(stream, (width * 4,), np.uint8),
                "scratch": _CudaArray(stream, (scratch_bytes,), np.uint8),
                "image": _CudaArray(stream, (width * 2,), np.uint8),
                "status": _CudaArray(stream, (2,), np.uint8),
                "validity": _CudaArray(stream, (1,), np.uint8),
            }
            execution = file_plan.execute_cuda(
                out,
                stream=stream,
                context=context,
                maximum_pixels=2,
                arena=arena,
            )
            out_ref = weakref.ref(out)
            stream_ref = weakref.ref(stream)
            arena_refs = [weakref.ref(value) for value in arena.values()]
            del out, arena, stream
            gc.collect()
            self.assertIsNotNone(out_ref())
            self.assertIsNotNone(stream_ref())
            self.assertTrue(all(reference() is not None for reference in arena_refs))
            np.testing.assert_array_equal(out_ref().get(), expected)
            self.assertEqual(execution.receipt["route"], "native-tiff-host-staged")
            creation = file_plan.explain()["controller_creation"]
            self.assertEqual(execution.receipt["controller_creation"], creation)
            self.assertGreaterEqual(execution.receipt["peak_live_bytes"], creation["known_peak_bytes"])
            sources = file_plan.explain()["source_creation"]
            self.assertEqual(execution.receipt["source_creation"], sources)
            self.assertGreater(execution.receipt["diagnostics"]["retained_bytes"], 0)
            # docs/api-contract.md: retained sources, controller and returned
            # diagnostics overlap each execution wave.
            self.assertGreaterEqual(execution.receipt["peak_live_bytes"], creation["retained_bytes"] + max(
                tile["peak_live_bytes"] + tile["diagnostic_retained_bytes"]
                for tile in execution.receipt["tiles"]) + sum(source["retained_bytes"] for source in sources))
            self.assertEqual(execution.receipt["host_to_device_bytes"], width * 6)
            self.assertTrue(execution.receipt["synchronized"])
            self.assertEqual(execution.receipt["wait_count"], 4)
            execution.close()
            file_plan.close()
        plan.close()
        terrain.close()
        rpc.close()
        stream_ref().close()

    def test_execution_retains_device_arrays_stream_geometry_and_prepared(self):
        rpc, terrain, plan = host_plan()
        stream = _CudaRuntime()
        prepared = plan.prepare_cuda(maximum_pixels=6)
        self.assertEqual(prepared.result_transfer_bytes(), 64)
        layout = prepared.scratch_layout((0, 0, 3, 2))
        dem = _CudaArray(stream, (2, 3), np.int16, np.zeros((2, 3), np.int16))
        scratch = _CudaArray(stream, (layout["bytes"],), np.uint8)
        status = _CudaArray(stream, (6,), np.uint8)
        geometry = prepared.plan_geometry(
            dem,
            tile=(0, 0, 3, 2),
            scratch=scratch,
            status=status,
            stream=stream,
        ).wait()
        self.assertEqual(geometry.source_window, (0, 0, 3, 2))
        source = _CudaArray(
            stream, (2, 3), np.uint8, np.arange(6, dtype=np.uint8).reshape(2, 3)
        )
        destination = _CudaArray(stream, (2, 3), np.uint8)
        # docs/pixel-contract.md: unused high destination bitmap bits are preserved.
        initial_validity = np.array([0x80], dtype=np.uint8)
        validity = _CudaArray(stream, (1,), np.uint8, initial_validity)
        execution = prepared.sample(
            geometry,
            source,
            destination,
            source_origin=(0, 0),
            destination_validity=validity,
            stream=stream,
        )
        destination_ref = weakref.ref(destination)
        geometry_ref = weakref.ref(geometry)
        prepared_ref = weakref.ref(prepared)
        stream_ref = weakref.ref(stream)
        del destination, geometry, prepared, source, dem, scratch, status, validity, stream
        gc.collect()
        self.assertIsNotNone(destination_ref())
        self.assertIsNotNone(geometry_ref())
        self.assertIsNotNone(prepared_ref())
        self.assertIsNotNone(stream_ref())
        result = execution.wait()
        np.testing.assert_array_equal(result.data.get(), np.arange(6).reshape(2, 3))
        self.assertEqual(int(result.validity.get()[0]) & 0x3F, 0x3F)
        self.assertEqual(int(result.validity.get()[0]) & 0xC0, 0x80)
        np.testing.assert_array_equal(result.status.get(), 0)
        self.assertEqual(result.receipt["valid_pixels"], 6)
        self.assertEqual(result.receipt["failures"]["source_nodata"], 0)
        execution.close()
        stream_ref().synchronize()
        stream_ref().close()
        plan.close()
        terrain.close()
        rpc.close()


if __name__ == "__main__":
    unittest.main()
