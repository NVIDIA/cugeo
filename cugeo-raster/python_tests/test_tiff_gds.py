# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import pathlib
import struct
import tempfile
import unittest
from unittest import mock

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster.io import gds


def _short(tag, value):
    return struct.pack("<HHIH", tag, 3, 1, value) + b"\0\0"


def _long(tag, value):
    return struct.pack("<HHII", tag, 4, 1, value)


def _long_array(tag, values, offset):
    return struct.pack("<HHII", tag, 4, len(values), offset)


def aligned_tiled_tiff():
    width = height = 128
    tile_width = tile_height = 64
    offsets = (4096, 8192, 12288, 16384)
    counts = (4096,) * 4
    entry_count = 11
    arrays_offset = 8 + 2 + entry_count * 12 + 4
    entries = [
        _long(256, width),
        _long(257, height),
        _short(258, 8),
        _short(259, 1),
        _short(262, 1),
        _short(277, 1),
        _short(284, 1),
        _long(322, tile_width),
        _long(323, tile_height),
        _long_array(324, offsets, arrays_offset),
        _long_array(325, counts, arrays_offset + 16),
    ]
    header = (
        b"II"
        + struct.pack("<HIH", 42, 8, entry_count)
        + b"".join(entries)
        + struct.pack("<I", 0)
        + struct.pack("<4I", *offsets)
        + struct.pack("<4I", *counts)
    )
    return header + bytes(offsets[0] - len(header)) + bytes(4 * 4096)


class FakeDeviceArray:
    __cuda_array_interface__ = {
        "version": 3,
        "shape": (64, 64),
        "typestr": "|u1",
        "data": (0x10000, False),
        "strides": None,
    }


class StreamDeviceArray:
    __cuda_array_interface__ = {
        **FakeDeviceArray.__cuda_array_interface__,
        "stream": 17,
    }


class NativeRead:
    def __init__(self, result=0, message=""):
        self.result = result
        self.message = message
        self.calls = []

    def __call__(self, source, image, block_x, block_y, raster, receipt, error):
        self.calls.append((source, image, block_x, block_y, raster._obj))
        if self.result:
            error._obj.code = self.result
            error._obj.message = self.message.encode()
            return self.result
        value = receipt._obj
        value.backend = 1
        value.dtype = 1
        value.image_index = image
        value.chunk_index = block_y * 2 + block_x
        value.block_x = block_x
        value.block_y = block_y
        value.file_offset = 4096 * (value.chunk_index + 1)
        value.storage_read_bytes = 4096
        value.logical_output_bytes = 4096
        value.caller_output_capacity_bytes = 4096
        value.width = 64
        value.height = 64
        value.bands = 1
        value.cufile_driver_major = 2
        value.cufile_driver_minor = 17
        value.cufile_driver_control_flags = 0x11
        value.device_complete = 1
        value.host_blocking_waits = 1
        value.fallback = 0
        value.source_open_flags = 0o40000
        value.source_device = 2049
        value.source_inode = 9876
        value.cufile_allow_compat_mode = 0
        value.cufile_force_compat_mode = 0
        value.cufile_prefer_io_uring = 0
        value.destination_buffer_registered = 1
        value.cufile_driver_shared = 0
        value.destination_device = 2
        value.context_switched = 1
        value.destination_context = 0xABC000
        value.route_total_reads_delta = 1
        value.route_read_bytes_delta = 4096
        value.route_nvfs_reads_delta = 1
        value.route_p2p_reads_delta = 0
        value.route_posix_reads_delta = 0
        value.route_error_reads_delta = 0
        value.route_unaligned_reads_delta = 0
        value.route_dynamic_reads_delta = 0
        value.route_sparse_regions_delta = 0
        value.route_inline_regions_delta = 0
        value.global_read_ok_delta = 1
        value.global_read_error_delta = 0
        value.global_read_bytes_delta = 4096
        value.destination_gpu_uuid[:] = bytes.fromhex("00112233445566778899aabbccddeeff")
        return 0


class TestTiffGds(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.directory.name) / "aligned.tif"
        self.path.write_bytes(aligned_tiled_tiff())

    def tearDown(self):
        self.directory.cleanup()

    def test_calls_bounded_native_tile_entry_and_returns_typed_proof(self):
        native = NativeRead()
        destination = FakeDeviceArray()
        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=native
        ):
            result = gds.read_tile_into(dataset, destination, window=cugeo.raster.windows.Window(64, 0, 64, 64))

        self.assertIs(result.output, destination)
        self.assertEqual(len(native.calls), 1)
        _, image, block_x, block_y, raster = native.calls[0]
        self.assertEqual((image, block_x, block_y), (0, 1, 0))
        self.assertEqual((raster.width, raster.height, raster.bands), (64, 64, 1))
        receipt = result.receipt
        self.assertEqual(receipt.backend, "direct-cufile-gds")
        self.assertEqual(receipt.storage, "parser-retained-o-direct-file-descriptor")
        self.assertEqual(receipt.operation, "cuFileRead")
        self.assertEqual(receipt.cufile_driver_version, (2, 17))
        self.assertEqual(receipt.cufile_driver_control_flags, 0x11)
        self.assertEqual(receipt.descriptor_identity, (2049, 9876))
        self.assertTrue(receipt.source_o_direct)
        self.assertEqual(receipt.source_open_flags & 0o40000, 0o40000)
        self.assertEqual(receipt.host_blocking_waits, 1)
        self.assertTrue(receipt.destination_buffer_registered)
        self.assertEqual(receipt.destination_device, 2)
        self.assertEqual(receipt.destination_context, 0xABC000)
        self.assertTrue(receipt.context_switched)
        self.assertIsNone(receipt.cuda_array_interface_stream)
        self.assertEqual(receipt.route, "nvfs")
        self.assertEqual(receipt.route_total_reads_delta, 1)
        self.assertEqual(receipt.route_read_bytes_delta, 4096)
        self.assertEqual(receipt.route_posix_reads_delta, 0)
        self.assertEqual(receipt.route_error_reads_delta, 0)
        self.assertEqual(receipt.route_unaligned_reads_delta, 0)
        self.assertEqual(receipt.route_dynamic_reads_delta, 0)
        self.assertEqual(receipt.destination_gpu_uuid, "00112233445566778899aabbccddeeff")
        self.assertEqual(receipt.cufile_driver_lifetime, "cugeo-raster-open-process-lifetime")
        self.assertEqual(
            receipt.fork_policy,
            "reject-cugeo-raster-prefork-state;caller-excludes-external-prefork-cufile",
        )
        self.assertFalse(receipt.fallback)
        self.assertEqual(receipt.host_to_device_bytes, 0)
        self.assertIsNone(receipt.foreign_device_memory_bytes)

    def test_preflight_rejects_non_tile_windows_and_invalid_images(self):
        native = NativeRead()
        cases = (
            ((1, 0, 64, 64), "tile boundary"),
            ((0, 0, 32, 64), "exactly one complete tile"),
        )
        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=native
        ):
            for window, message in cases:
                destination = FakeDeviceArray()
                destination.payload = b"unchanged"
                with self.subTest(window=window), self.assertRaisesRegex(
                    _core.UnsupportedError, message
                ):
                    gds.read_tile_into(dataset, destination, window=cugeo.raster.windows.Window(*window))
                self.assertEqual(destination.payload, b"unchanged")
            for image in (-1, len(dataset.metadata.images)):
                with self.subTest(image=image), self.assertRaises(ValueError):
                    gds.read_tile_into(
                        dataset, destination, window=cugeo.raster.windows.Window(0, 0, 64, 64), image=image
                    )
                self.assertEqual(destination.payload, b"unchanged")
        self.assertEqual(native.calls, [])

    def test_rejects_non_null_cai_producer_stream_before_native_call(self):
        native = NativeRead()
        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=native
        ), self.assertRaisesRegex(_core.UnsupportedError, "null CUDA Array Interface stream"):
            gds.read_tile_into(dataset, StreamDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))
        self.assertEqual(native.calls, [])

    def test_rejects_cai_stream_zero_as_invalid_before_native_call(self):
        native = NativeRead()
        destination = FakeDeviceArray()
        destination.__cuda_array_interface__ = {
            **FakeDeviceArray.__cuda_array_interface__,
            "stream": 0,
        }
        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=native
        ), self.assertRaisesRegex(ValueError, "stream 0"):
            gds.read_tile_into(dataset, destination, window=cugeo.raster.windows.Window(0, 0, 64, 64))
        self.assertEqual(native.calls, [])

    def test_native_unavailable_is_not_recast_as_success(self):
        native = NativeRead(2, "direct cuFile TIFF reads require the gds feature")
        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=native
        ), self.assertRaisesRegex(_core.UnsupportedError, "require the gds feature"):
            gds.read_tile_into(dataset, FakeDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))

    def test_receipt_requires_direct_operation_proof(self):
        native = NativeRead()

        def missing_proof(*args):
            result = native(*args)
            args[-2]._obj.host_blocking_waits = 0
            return result

        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=missing_proof
        ), self.assertRaisesRegex(_core.CugeoRasterError, "synchronous host wait"):
            gds.read_tile_into(dataset, FakeDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))

        def missing_o_direct(*args):
            result = native(*args)
            args[-2]._obj.source_open_flags = 0
            return result

        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=missing_o_direct
        ), self.assertRaisesRegex(_core.CugeoRasterError, "O_DIRECT source"):
            gds.read_tile_into(dataset, FakeDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))

        def compatibility_enabled(*args):
            result = native(*args)
            args[-2]._obj.cufile_driver_control_flags |= 1 << 1
            return result

        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=compatibility_enabled
        ), self.assertRaisesRegex(_core.CugeoRasterError, "compatibility mode enabled"):
            gds.read_tile_into(dataset, FakeDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))

        def forced_compatibility(*args):
            result = native(*args)
            args[-2]._obj.cufile_force_compat_mode = 1
            return result

        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=forced_compatibility
        ), self.assertRaisesRegex(_core.CugeoRasterError, "POSIX routing enabled"):
            gds.read_tile_into(dataset, FakeDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))

        def ambiguous_stats(*args):
            result = native(*args)
            args[-2]._obj.route_total_reads_delta = 2
            return result

        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=ambiguous_stats
        ), self.assertRaisesRegex(_core.CugeoRasterError, "direct-route proof"):
            gds.read_tile_into(dataset, FakeDeviceArray(), window=cugeo.raster.windows.Window(0, 0, 64, 64))

    def test_post_submission_proof_error_invalidates_modified_destination(self):
        native = NativeRead()
        destination = FakeDeviceArray()
        destination.payload = b"initial"

        def post_submission_proof_error(*args):
            result = native(*args)
            destination.payload = b"partially-or-completely-modified"
            args[-2]._obj.route_total_reads_delta = 2
            return result

        with cugeo.raster.open(self.path) as dataset, mock.patch.object(
            gds, "_native_function", return_value=post_submission_proof_error
        ), self.assertRaisesRegex(
            _core.CugeoRasterError,
            "destination may be partially or completely modified; discard or reinitialize it",
        ):
            gds.read_tile_into(dataset, destination, window=cugeo.raster.windows.Window(0, 0, 64, 64))
        self.assertEqual(destination.payload, b"partially-or-completely-modified")

    def test_native_adapter_contract_restores_context_and_preserves_errno(self):
        source = (
            pathlib.Path(__file__).resolve().parent.parent / "kernels/io/cufile.cpp"
        ).read_text()
        self.assertIn("cuFileBufRegister(destination, bytes, CU_FILE_RDMA_REGISTER)", source)
        self.assertIn("cuFileBufDeregister(destination)", source)
        self.assertLess(
            source.index("status = cuFileHandleRegister"),
            source.index("handle_registered = true"),
        )
        self.assertLess(
            source.index("handle_registered = true"),
            source.index("CUfileStatsLevel3_t before"),
        )
        self.assertIn("cuCtxSetCurrent(destination_context)", source)
        self.assertIn("cuCtxSetCurrent(previous_context)", source)
        self.assertIn("const int read_errno = errno", source)
        self.assertIn("bool submitted = false", source)
        self.assertIn("submitted = true", source)
        self.assertIn("destination may be partially or completely modified", source)
        self.assertIn("errno=%d (%s)", source)
        self.assertIn("CUFILE_PARAM_FORCE_COMPAT_MODE", source)
        self.assertIn("CUFILE_PARAM_PREFER_IO_URING", source)
        self.assertIn("route statistics do not uniquely prove one direct read", source)
        self.assertIn("cuFileGetStatsLevel(&stats_level)", source)
        self.assertIn("cuFileGetStatsLevel(&stats_level_after)", source)
        self.assertIn("cuDeviceGetUuid", source)
        self.assertIn("uuid_index(after, before_gpu.uuid)", source)
        self.assertIn("before_global.read_ops.ok", source)
        self.assertIn("target->dynamic_route == 0", source)
        self.assertIn("target->sparse == 0", source)
        self.assertIn("::getpid() != driver_state().process", source)
        self.assertIn(
            "cugeo-raster cuFile driver state was initialized before fork", source
        )
        self.assertNotIn("cuFileDriverClose", source)
        self.assertNotIn("cuFileStatsStart", source)
        self.assertNotIn("cuFileStatsStop", source)
        self.assertNotIn("cuFileStatsReset", source)
        cleanup = (
            pathlib.Path(__file__).resolve().parent.parent
            / "kernels/io/cufile_cleanup.hpp"
        ).read_text()
        self.assertIn("if (!deregister_handle()) std::abort()", cleanup)
        self.assertIn("if (!deregister_buffer()) std::abort()", cleanup)
        self.assertIn(
            "if (context_switched && !restore_context()) std::abort()", cleanup
        )

    def test_packaging_contract_uses_real_native_feature_without_python_extra(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        pyproject = (root / "pyproject.toml").read_text()
        contract = (root / "config/production-build.txt").read_text()
        self.assertNotIn("kvikio", pyproject.lower())
        self.assertIn("feature.gds.requires=cuda;libcufile.so", contract)
        self.assertIn("gds@CUGEO_RASTER_BUILD_GDS", contract)
        self.assertTrue((root / "kernels/io/cufile.cpp").is_file())


if __name__ == "__main__":
    unittest.main()
