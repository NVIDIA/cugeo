# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import ctypes as ct
import gc
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
import weakref
from unittest import mock

import numpy as np

import cugeo.raster
import cugeo.raster.cuda
from cugeo.raster.io.nvcomp import (
    DeflateTiffIntegrityError,
    DeflateTiffReader,
    DeflateTiffRequest,
    DeflateTiffStatus,
)
from cugeo.raster import _core
from cugeo.raster._ffi.errors import ErrorCode
from cugeo.raster.lowlevel import RasterSource

from python_tests.cuda_stream_gate import StreamGate
from python_tests.test_device_read_gpu import _Stream
from python_tests.test_nvtiff_c1_gpu import DATA, ORACLE, _C1DeviceArray, _digest, _GpuTestCase


RUN_GPU = os.environ.get("CUGEO_RASTER_RUN_NVCOMP_GPU") == "1"


def _second_tile(data):
    ifd = struct.unpack_from("<I", data, 4)[0]
    tags = {}
    for index in range(struct.unpack_from("<H", data, ifd)[0]):
        tag, kind, count, value = struct.unpack_from("<HHII", data, ifd + 2 + 12 * index)
        tags[tag] = (kind, value)

    def second(tag):
        kind, array = tags[tag]
        fmt, size = ("<I", 4) if kind == 4 else ("<H", 2)
        return struct.unpack_from(fmt, data, array + size)[0], array + size, fmt

    offset, _, _ = second(324)
    length, length_at, length_fmt = second(325)
    return offset, length, length_at, length_fmt


def _write_deflate_tiff(path, pixels, tile=None, level=6):
    """Write 2-D uint16 `pixels` as Deflate tiles, predictor 1.

    `tile` is the square tile side and must divide both dimensions; `None`
    writes the image as one tile.
    """
    height, width = pixels.shape
    tile_width, tile_height = (width, height) if tile is None else (tile, tile)
    if width % tile_width or height % tile_height:
        raise ValueError("tile must divide the image")
    tiles = (
        pixels.astype("<u2")
        .reshape(height // tile_height, tile_height, width // tile_width, tile_width)
        .swapaxes(1, 2)
    )
    streams = [zlib.compress(tile.tobytes(), level) for row in tiles for tile in row]
    data = b"".join(streams)
    data += bytes(-len(data) % 4)
    offsets, position = [], 8
    for stream in streams:
        offsets.append(position)
        position += len(stream)
    count = len(streams)
    if count == 1:
        arrays, offsets_value, counts_value = b"", offsets[0], len(streams[0])
    else:
        offsets_value = 8 + len(data)
        counts_value = offsets_value + 4 * count
        arrays = struct.pack(f"<{count}I", *offsets) + struct.pack(
            f"<{count}I", *(len(stream) for stream in streams)
        )
    entries = (
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, 16),
        (259, 3, 1, 8),
        (262, 3, 1, 1),
        (277, 3, 1, 1),
        (284, 3, 1, 1),
        (317, 3, 1, 1),
        (322, 4, 1, tile_width),
        (323, 4, 1, tile_height),
        (324, 4, count, offsets_value),
        (325, 4, count, counts_value),
        (339, 3, 1, 1),
    )
    ifd = struct.pack("<H", len(entries))
    for tag, kind, values, value in entries:
        ifd += struct.pack("<HHI", tag, kind, values)
        ifd += struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)
    ifd += struct.pack("<I", 0)
    ifd_offset = 8 + len(data) + len(arrays)
    path.write_bytes(b"II" + struct.pack("<HI", 42, ifd_offset) + data + arrays + ifd)


def _pattern(side):
    rows, columns = np.indices((side, side))
    return ((rows * 31 + columns * 17) % 65521).astype("<u2")


def _lifetime_child(mode):
    """Read through a reader whose only references to its memory resources
    are the reader and its pending batch, then let collection close them."""
    cuda = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", "libcudart.so"))
    driver = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDA_DRIVER", "libcuda.so.1"))
    for name, argtypes in {
        "cudaSetDevice": [ct.c_int],
        "cudaStreamCreateWithFlags": [ct.POINTER(ct.c_void_p), ct.c_uint],
        "cudaStreamDestroy": [ct.c_void_p],
        "cudaMalloc": [ct.POINTER(ct.c_void_p), ct.c_size_t],
        "cudaMemset": [ct.c_void_p, ct.c_int, ct.c_size_t],
        "cudaMemcpy": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int],
        "cudaFree": [ct.c_void_p],
        "cudaDeviceSynchronize": [],
    }.items():
        getattr(cuda, name).argtypes = argtypes
        getattr(cuda, name).restype = ct.c_int
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    driver.cuCtxGetCurrent.restype = ct.c_int
    if cuda.cudaSetDevice(0) != 0:
        raise RuntimeError("cudaSetDevice failed")
    context = ct.c_void_p()
    if driver.cuCtxGetCurrent(ct.byref(context)) != 0 or not context.value:
        raise RuntimeError("no current CUDA context")
    stream = _Stream(cuda)
    output = _C1DeviceArray(cuda, stream, 300, 280)
    source = RasterSource(str(DATA / "deflate_tile256_p2.tif"))
    expected = np.fromfile(DATA / "deflate_tile256_p2.u16", dtype="<u2").reshape(280, 300)

    def resource(residency):
        return cugeo.raster.cuda.MemoryResource.cuda_async_pool(
            cuda_context=context.value,
            device_ordinal=0,
            capacity_bytes=64 << 20,
            record_capacity=64,
            residency=residency,
        )

    def build():
        device = resource("cuda-device")
        pinned = resource("pinned-host")
        return DeflateTiffReader(stream=stream, device_resource=device, pinned_resource=pinned)

    if mode == "scope":
        reader = build()
    else:
        reader = DeflateTiffReader(
            stream=stream,
            device_resource=resource("cuda-device"),
            pinned_resource=resource("pinned-host"),
        )
    gc.collect()
    pending = reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 300, 280), output)])
    if mode == "pending":
        reader.close()
        del reader
        gc.collect()
    receipt = pending.complete()
    if receipt.device_resource is None or receipt.pinned_resource is None:
        raise AssertionError("the batch did not allocate from the resources")
    pending.close()
    del pending
    if mode != "pending":
        reader.close()
        del reader
    gc.collect()
    np.testing.assert_array_equal(output.pixels(), expected)
    output.close()
    source.close()
    stream.close()
    print("lifetime-ok", mode)


def _corruptions():
    data = (DATA / "deflate_tile16_p2.tif").read_bytes()
    offset, length, length_at, length_fmt = _second_tile(data)

    def zeroed(d):
        d[offset : offset + length] = bytes(length)

    def flip8(d):
        for index in range(8):
            d[offset + length // 2 + index] ^= 0xFF

    def truncated(d):
        struct.pack_into(length_fmt, d, length_at, length // 2)

    def flip1(d):
        d[offset + length // 2] ^= 0x01

    def header_flip(d):
        d[offset + 1] ^= 0x01

    def oversized(d):
        stream = zlib.compress(bytes(range(256)) * 8)
        d[offset : offset + len(stream)] = stream
        struct.pack_into(length_fmt, d, length_at, len(stream))

    for name, mutate, expected in (
        ("zeroed", zeroed, DeflateTiffStatus.ZLIB_HEADER_INVALID),
        ("flip8", flip8, DeflateTiffStatus.SIZE_MISMATCH),
        ("truncated", truncated, DeflateTiffStatus.DECOMPRESS_FAILED),
        ("flip1", flip1, DeflateTiffStatus.CHECKSUM_MISMATCH),
        ("header_flip", header_flip, DeflateTiffStatus.ZLIB_HEADER_INVALID),
        ("oversized", oversized, DeflateTiffStatus.DECOMPRESS_FAILED),
    ):
        corrupted = bytearray(data)
        mutate(corrupted)
        yield name, bytes(corrupted), expected


class _DeflateGpuTestCase(_GpuTestCase):
    def _reader(self, stream, **options):
        return self._own(DeflateTiffReader(stream=stream, **options))

    def _source(self, path):
        return self._own(RasterSource(str(path)))

    def _resource(self, stream, capacity, residency, alignment=256):
        return self._own(
            cugeo.raster.cuda.MemoryResource.cuda_async_pool(
                cuda_context=self.context,
                device_ordinal=0,
                capacity_bytes=capacity,
                record_capacity=64,
                residency=residency,
                alignment_bytes=alignment,
            )
        )

    def _write(self, pixels, tile=None, level=6):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = pathlib.Path(directory.name) / "image.tif"
        _write_deflate_tiff(path, pixels, tile, level)
        return path

    def _submit(self, reader, requests):
        return self._own(
            reader.submit_many_into(
                [DeflateTiffRequest(source, cugeo.raster.windows.Window(*window), out) for source, window, out in requests]
            )
        )

    def _synchronize(self, stream):
        self.cuda.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        self.cuda.cudaStreamSynchronize.restype = ct.c_int
        self.assertEqual(self.cuda.cudaStreamSynchronize(ct.c_void_p(stream.ptr)), 0)


@unittest.skipUnless(RUN_GPU, "set CUGEO_RASTER_RUN_NVCOMP_GPU=1 with a visible GPU/nvcomp build")
class NvcompDeflateTiffGpuTests(_DeflateGpuTestCase):
    def test_converted_batches_pending_strides_and_chip_backings(self):
        import cupy as cp
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        pixels = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        windows = (_WindowValue(0, 0, 16, 16), _WindowValue(15, 14, 16, 16), _WindowValue(0, 0, 16, 16))
        raw = np.stack([pixels[w.row_off:w.row_off + w.height, w.col_off:w.col_off + w.width][None] for w in windows])
        for dtype in TYPES:
            expected = np.array([converted(float(v), dtype) for v in raw.ravel()], dtype=dtype).reshape(raw.shape)
            with self.subTest(dtype=dtype), cp.cuda.Stream(non_blocking=True) as stream:
                with stream:
                    reader = cugeo.raster.open(DATA / "deflate_tile16_p2.tif")
                    actual, receipt = reader.read_many(windows, backend="nvcomp", out_dtype=dtype,
                        stream=stream, return_receipt=True)
                    np.testing.assert_array_equal(cp.asnumpy(actual), expected, strict=True)
                    self.assertEqual(receipt.output_bytes, expected.nbytes)
                    self.assertEqual(receipt.conversion_bytes, 0 if dtype == "uint16" else expected.nbytes)
                    backing = cp.full((3, 1, 16, 34), 93, dtype=dtype)
                    output = backing[:, :, :, 1:33:2]
                    pending = reader.submit_many(windows, out=output, out_dtype="float16", stream=stream)
                    reader.close()
                    try:
                        result, _ = pending.complete()
                        self.assertIs(result, output)
                        np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)
                    finally:
                        pending.close()
                    canary = cp.asnumpy(backing)
                    canary[:, :, :, 1:33:2] = 93
                    np.testing.assert_array_equal(canary, 93)
                    with cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as reader:
                        iterator = reader.iter_chips(16, batch_size=3, decode_tiles=8, out_dtype=dtype, stream=stream)
                        first = next(iterator)
                        saved = cp.asnumpy(first.data)
                        self.assertGreaterEqual(first.receipt.iterator_output_retained_bytes, first.data.data.mem.size)
                        for batch in (first, *tuple(iterator)):
                            for index, window in enumerate(batch.windows):
                                x, y, w, h = window.flatten()
                                chip = pixels[y:y+h, x:x+w]
                                want = np.array([converted(float(v), dtype) for v in chip.ravel()], dtype=dtype).reshape(chip.shape)
                                np.testing.assert_array_equal(cp.asnumpy(batch.data[index, 0]), want, strict=True)
                        np.testing.assert_array_equal(cp.asnumpy(first.data), saved, strict=True)

        with cp.cuda.Stream(non_blocking=True) as stream, stream, \
             RasterSource(DATA / "deflate_tile16_p2.tif") as source, \
             DeflateTiffReader(stream=stream) as reader:
            outputs = [cp.empty((16, 16), dtype=dtype) for dtype in TYPES]
            requests = [DeflateTiffRequest(source, windows[0], output) for output in outputs]
            with reader.submit_many_into(requests) as pending:
                receipt = pending.complete()
            self.assertEqual(receipt.output_bytes, sum(output.nbytes for output in outputs))
            for output, dtype in zip(outputs, TYPES, strict=True):
                want = np.array([converted(float(v), dtype) for v in pixels[:16, :16].ravel()],
                    dtype=dtype).reshape(16, 16)
                np.testing.assert_array_equal(cp.asnumpy(output), want, strict=True)

    def test_growth_within_an_exact_budget_reuses_scratch_released_behind_pending_work(self):
        stream = self._stream()
        path = DATA / "deflate_tile256_p2.tif"
        expected = np.fromfile(DATA / "deflate_tile256_p2.u16", dtype="<u2").reshape(280, 300)
        # Distinct sources are decoded separately, so this batch needs more
        # device scratch than one source does.
        large = [self._source(path) for _ in range(24)]
        other = self._source(path)
        full = (0, 0, 300, 280)

        def outputs(count):
            # Destination setup synchronizes the device, so every destination
            # exists before the stream is gated.
            return [self._array(stream, 300, 280) for _ in range(count)]

        def submit(reader, sources, destinations):
            return self._submit(
                reader, [(source, full, out) for source, out in zip(sources, destinations)]
            )

        def bank_bytes(sources):
            pending = submit(self._reader(stream), sources, outputs(len(sources)))
            capacity = pending.complete().device_capacity_bytes
            pending.close()
            return capacity

        large_bank = bank_bytes(large)
        self.assertGreater(large_bank, bank_bytes(large[:1]))
        budget = large_bank + bank_bytes([other])
        device = self._resource(stream, budget, "cuda-device")
        reader = self._reader(stream, device_resource=device)
        small_outputs, busy_outputs, grown_outputs = outputs(1), outputs(1), outputs(24)
        # The open small batch keeps its bank, so the busy batch takes the
        # other one; the small batch is ahead of the gate and completes.
        small = submit(reader, large[:1], small_outputs)
        # The small bank grows while the other bank's batch waits behind the
        # gate. Its released scratch leaves the exact budget only once the
        # stream passes the gate, which opens only once that free is pending:
        # the growth must wait for it rather than allocate first.
        with StreamGate(
            self.cuda,
            self.driver,
            stream,
            context=self.context,
            timeout=30.0,
            open_when=lambda: device.info().pending_free_count > 0,
        ) as gate:
            busy = submit(reader, [other], busy_outputs)
            small_bank = small.complete().bank_index
            small.close()
            grown = submit(reader, large, grown_outputs)
            self.assertEqual(gate.opened_by, "condition")
            grown_receipt = grown.complete()
            self.assertEqual(grown_receipt.bank_index, small_bank)
            self.assertEqual(grown_receipt.device_resource.current_bytes, budget)
            busy.complete()
            for output in small_outputs + busy_outputs + grown_outputs:
                np.testing.assert_array_equal(output.pixels(), expected)

    def test_every_oracle_window_is_exact_in_one_multi_source_batch(self):
        stream = self._stream()
        reader = self._reader(stream, host_threads=3)
        requests, checks = [], []
        for name, fixture in ORACLE["fixtures"].items():
            source = self._source(DATA / name)
            for index, (label, expected) in enumerate(fixture["windows"].items()):
                window = tuple(expected["window"])
                pitch = window[2] * 2 + (32 if index % 2 else 0)
                out = self._array(stream, window[2], window[3], pitch)
                requests.append(DeflateTiffRequest(source, cugeo.raster.windows.Window(*window), out))
                checks.append((name, label, out, expected["sha256"]))
        with reader.submit_many_into(requests) as pending:
            receipt = pending.complete()
        self.assertEqual(receipt.failed_request_count, 0)
        self.assertEqual(receipt.request_count, len(requests))
        for name, label, out, digest in checks:
            with self.subTest(fixture=name, window=label):
                self.assertEqual(_digest(out.pixels()), digest)

    def test_predictor_one_and_bigtiff_match_the_native_oracle(self):
        stream = self._stream()
        reader = self._reader(stream)
        for stem, width, height in (
            ("deflate_tile16_p1", 83, 71),
            ("deflate_bigtiff_tile64x32_p2", 300, 280),
        ):
            with self.subTest(fixture=stem):
                expected = np.fromfile(DATA / f"{stem}.u16", dtype="<u2").reshape(height, width)
                out = self._array(stream, width, height, width * 2 + 8)
                with reader.submit_many_into(
                    [
                        DeflateTiffRequest(
                            self._source(DATA / f"{stem}.tif"), _WindowValue(0, 0, width, height), out
                        )
                    ]
                ) as pending:
                    pending.complete()
                np.testing.assert_array_equal(out.pixels(), expected)

    def test_overlapping_windows_decode_each_tile_once_and_repeat_exactly(self):
        stream = self._stream()
        reader = self._reader(stream)
        source = self._source(DATA / "deflate_tile256_p2.tif")
        expected = np.fromfile(DATA / "deflate_tile256_p2.u16", dtype="<u2").reshape(280, 300)
        windows = [(0, 0, 300, 280), (250, 250, 50, 30), (250, 250, 50, 30)]
        capacities = None
        for _ in range(3):
            outs = [self._array(stream, w, h) for _, _, w, h in windows]
            with reader.submit_many_into(
                [DeflateTiffRequest(source, cugeo.raster.windows.Window(*window), out) for window, out in zip(windows, outs)]
            ) as pending:
                receipt = pending.complete()
            self.assertEqual(receipt.tile_count, 4)
            for (x, y, w, h), out in zip(windows, outs):
                np.testing.assert_array_equal(out.pixels(), expected[y : y + h, x : x + w])
            current = (receipt.pinned_capacity_bytes, receipt.device_capacity_bytes)
            if capacities is not None:
                self.assertEqual(current, capacities)
            capacities = current

    def test_every_corruption_fails_closed_without_writing_its_destination(self):
        stream = self._stream()
        reader = self._reader(stream)
        clean = self._source(DATA / "deflate_tile16_p2.tif")
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        with tempfile.TemporaryDirectory() as directory:
            for name, data, status in _corruptions():
                with self.subTest(corruption=name):
                    path = pathlib.Path(directory) / f"{name}.tif"
                    path.write_bytes(data)
                    corrupt = self._source(path)
                    failed = self._array(stream, 83, 71, 83 * 2 + 16)
                    unaffected = self._array(stream, 16, 16)
                    good = self._array(stream, 83, 71)
                    with self.assertRaises(DeflateTiffIntegrityError) as raised:
                        with reader.submit_many_into(
                            [
                                DeflateTiffRequest(corrupt, _WindowValue(0, 0, 83, 71), failed),
                                DeflateTiffRequest(corrupt, _WindowValue(48, 32, 16, 16), unaffected),
                                DeflateTiffRequest(clean, _WindowValue(0, 0, 83, 71), good),
                            ]
                        ) as pending:
                            pending.complete()
                    results = raised.exception.receipt.results
                    self.assertEqual(results[0].status, status)
                    self.assertEqual(results[0].first_failed_tile, 1)
                    self.assertEqual(
                        results[0].nvcomp_status is not None,
                        status == DeflateTiffStatus.DECOMPRESS_FAILED,
                    )
                    self.assertTrue(failed.untouched())
                    self.assertEqual(results[1].status, DeflateTiffStatus.COMPLETED)
                    np.testing.assert_array_equal(unaffected.pixels(), expected[32:48, 48:64])
                    self.assertEqual(results[2].status, DeflateTiffStatus.COMPLETED)
                    np.testing.assert_array_equal(good.pixels(), expected)

    def test_preflight_rejections_leave_every_destination_untouched(self):
        stream = self._stream()
        reader = self._reader(stream)
        good = self._source(DATA / "deflate_tile16_p2.tif")
        cases = {
            "lzw": (self._source(DATA / "lzw_tile16_p2.tif"), (0, 0, 83, 71), "Deflate"),
            "miniswhite": (
                self._source(DATA / "deflate_tile16_p2_miniswhite.tif"),
                (0, 0, 83, 71),
                "BlackIsZero",
            ),
            "bounds": (good, (80, 0, 4, 1), "exceeds"),
        }
        for label, (source, window, message) in cases.items():
            with self.subTest(case=label):
                first = self._array(stream, 83, 71)
                second = self._array(stream, window[2], window[3])
                with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, message):
                    with reader.submit_many_into(
                        [
                            DeflateTiffRequest(good, _WindowValue(0, 0, 83, 71), first),
                            DeflateTiffRequest(source, cugeo.raster.windows.Window(*window), second),
                        ]
                    ) as pending:
                        pending.complete()
                self.assertTrue(first.untouched())
                self.assertTrue(second.untouched())

        first = self._array(stream, 83, 71)
        limited = self._reader(stream, max_device_bytes=1)
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "device scratch bytes"):
            with limited.submit_many_into([DeflateTiffRequest(good, _WindowValue(0, 0, 83, 71), first)]) as pending:
                pending.complete()
        self.assertTrue(first.untouched())

    def test_two_pending_batches_busy_rejection_out_of_order_and_warm_reuse(self):
        stream = self._stream()
        reader = self._reader(stream)
        source = self._source(DATA / "deflate_tile16_p2.tif")
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        outputs = [self._array(stream, 83, 71) for _ in range(3)]
        first = self._own(reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), outputs[0])]))
        second = self._own(reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), outputs[1])]))
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "two pending"):
            reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), outputs[2])])
        self.assertTrue(outputs[2].untouched())
        receipt_second = second.complete()
        self.assertTrue(second.query())
        receipt_first = first.complete()
        self.assertNotEqual(receipt_first.bank_index, receipt_second.bank_index)
        first.close()
        second.close()
        with reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), outputs[2])]) as pending:
            warm = pending.complete()
        self.assertTrue(warm.bank_reused)
        self.assertEqual(warm.device_allocation_calls, receipt_first.device_allocation_calls)
        self.assertEqual(warm.pinned_allocation_calls, receipt_first.pinned_allocation_calls)
        self.assertEqual(first.complete(), receipt_first)
        for output in outputs:
            np.testing.assert_array_equal(output.pixels(), expected)

    def test_pending_retains_resources_after_reader_and_source_close(self):
        stream = self._stream()
        reader = self._reader(stream)
        source = self._source(DATA / "deflate_tile16_p2.tif")
        output = self._array(stream, 83, 71, 83 * 2 + 16)
        pending = self._own(reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), output)]))
        source.close()
        reader.close()
        receipt = pending.complete()
        self.assertEqual(receipt.failed_request_count, 0)
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        np.testing.assert_array_equal(output.pixels(), expected)
        pending.close()
        pending.close()

    def test_aggregate_capacity_rejects_without_mutation(self):
        stream = self._stream()
        source = self._source(DATA / "deflate_tile16_p2.tif")
        output = self._array(stream, 83, 71)
        reader = self._reader(stream)
        pending = self._own(reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), output)]))
        receipt = pending.complete()
        pending.close()
        limited = self._reader(stream, max_device_bytes=receipt.device_capacity_bytes)
        first = self._own(limited.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), output)]))
        untouched = self._array(stream, 83, 71)
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "device scratch bytes"):
            limited.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), untouched)])
        self.assertTrue(untouched.untouched())
        first.close()
        with limited.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), untouched)]) as pending:
            pending.complete()

    def test_async_corrupt_batch_preserves_failed_destination(self):
        stream = self._stream()
        source = self._source(DATA / "deflate_tile16_p2_corrupt.tif")
        output = self._array(stream, 83, 71)
        pending = self._own(self._reader(stream).submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), output)]))
        with self.assertRaises(DeflateTiffIntegrityError):
            pending.complete()
        self.assertTrue(output.untouched())
        pending.close()

    def test_ordinary_cuda_batch_uses_device_scratch_bytes(self):
        import cupy as cp

        requests = (_WindowValue(0, 0, 16, 16),)
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)[:16, :16]
        output = cp.full((1, 1, 16, 16), 0xA5A5, dtype=cp.uint16)

        def reject_allocation(_):
            self.fail("a rejected batch must leave output unallocated")

        with cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as dataset:
            with cp.cuda.using_allocator(reject_allocation):
                with self.assertRaisesRegex(ValueError, "device_scratch_bytes"):
                    dataset.read_many(requests, backend="nvcomp", memory_budget_bytes=8 << 20)
            with self.assertRaisesRegex(ValueError, "device_scratch_bytes"):
                dataset.read_many(requests, out=output, memory_budget_bytes=8 << 20)
            np.testing.assert_array_equal(output.get(), 0xA5A5)
            result = dataset.read_many(requests, out=output, device_scratch_bytes=8 << 20)
            self.assertIs(result, output)
            np.testing.assert_array_equal(result.get()[0, 0], expected)

    def test_ordinary_device_batches_and_prefetched_chips_preserve_outputs(self):
        import cupy as cp
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        with cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as dataset:
            windows = [(0, 0, 16, 16), (15, 14, 16, 16)]
            output, receipt = dataset.read_many(tuple(_WindowValue(*fields) for fields in windows), backend="nvcomp", return_receipt=True)
            self.assertEqual(output.shape, (2, 1, 16, 16))
            for index, (x, y, w, h) in enumerate(windows):
                np.testing.assert_array_equal(cp.asnumpy(output[index, 0]), expected[y:y+h, x:x+w])
            with cp.cuda.Stream(non_blocking=True) as stream:
                pitched = cp.full((2, 16, 24, 1), 0xA5A5, dtype=cp.uint16)
                destination = pitched[:, :, :16, :].transpose(0, 3, 1, 2)
                self.assertIs(dataset.read_many(tuple(_WindowValue(*fields) for fields in windows), out=destination, stream=stream), destination)
                np.testing.assert_array_equal(cp.asnumpy(pitched[:, :, 16:, :]), 0xA5A5)
            iterator = dataset.iter_chips(16, batch_size=3, decode_tiles=8)
            first = next(iterator)
            saved = cp.asnumpy(first.data)
            remaining = list(iterator)
            np.testing.assert_array_equal(cp.asnumpy(first.data), saved)
            seen = set()
            wave_receipts = {}
            for batch in [first, *remaining]:
                self.assertLessEqual(len(batch.windows), 3)
                wave_receipts[id(batch.receipt)] = batch.receipt
                for index, window in enumerate(batch.windows):
                    x, y, w, h = window.flatten()
                    self.assertNotIn(window.flatten(), seen)
                    seen.add(window.flatten())
                    np.testing.assert_array_equal(cp.asnumpy(batch.data[index, 0]), expected[y:y+h, x:x+w])
            self.assertEqual(sum(r.tile_count for r in wave_receipts.values()), 30)
            self.assertTrue(any(r.bank_index == 1 for r in wave_receipts.values()))
            iterator = dataset.iter_chips(16, batch_size=3, decode_tiles=8)
            next(iterator)
            iterator.close()
            dataset.read_many(tuple(_WindowValue(*fields) for fields in windows), backend="nvcomp")

    def test_iterator_envelopes_full_wave_views_and_retained_gdal_pixels(self):
        import cupy as cp
        from cugeo.raster._layout_cuda import CudaLayoutCopy

        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        allocate = CudaLayoutCopy.allocate_bip
        for budget in (8 << 20, 32 << 20):
            with self.subTest(budget=budget), cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as dataset:
                dataset.read_many((_WindowValue(0, 0, 83, 71),), backend="nvcomp")
                owners, receipts, windows = [], [], []
                live_totals = []
                foreign_reader, foreign_bytes = None, 0
                interleaved = False
                def capture(plan, **options):
                    live = sum(ref().info.requested_bytes for ref in owners if ref() is not None)
                    session = getattr(dataset, "_tiff_batch_session", None)
                    native = 0 if session is None else session[0][2]
                    if session is not None and session[1] is foreign_reader:
                        native = foreign_bytes
                    self.assertLessEqual(native + live + options["capacity_bytes"], budget)
                    owner = allocate(plan, **options)
                    owners.append(weakref.ref(owner))
                    live_totals.append(sum(ref().info.requested_bytes for ref in owners if ref() is not None))
                    return owner
                with mock.patch.object(CudaLayoutCopy, "allocate_bip", capture), cp.cuda.Stream(non_blocking=True):
                    iterator = dataset.iter_chips(16, batch_size=3, decode_tiles=8, memory_budget_bytes=budget)
                    while True:
                        try:
                            batch = next(iterator)
                        except StopIteration:
                            break
                        receipt = batch.receipt
                        receipts.append(receipt)
                        live = sum(ref().info.requested_bytes for ref in owners if ref() is not None)
                        self.assertEqual(live, receipt.iterator_output_retained_bytes)
                        self.assertEqual(receipt.iterator_output_peak_bytes, max(live_totals))
                        self.assertLessEqual(live, receipt.iterator_output_peak_bytes)
                        self.assertLessEqual(live, receipt.iterator_output_capacity_bytes)
                        self.assertLessEqual(receipt.iterator_output_capacity_bytes + receipt.iterator_native_capacity_bytes, budget)
                        self.assertLessEqual(receipt.device_capacity_bytes, receipt.iterator_native_capacity_bytes)
                        for chip, (x,y,w,h) in zip(cp.asnumpy(batch.data), map(_WindowValue.flatten, batch.windows), strict=True):
                            np.testing.assert_array_equal(chip[0], expected[y:y+h,x:x+w])
                            windows.append((x,y,w,h))
                        del batch
                        if budget == 8 << 20 and not interleaved and receipt.iterator_output_capacity_bytes < receipts[0].iterator_output_capacity_bytes:
                            with cp.cuda.Stream(non_blocking=True) as direct_stream:
                                outputs = [cp.empty((1,1,16,16), dtype=cp.uint16) for _ in range(2)]
                                pending = []
                                try:
                                    for output in outputs:
                                        pending.append(dataset.submit_many((_WindowValue(0, 0, 16, 16),), out=output, stream=direct_stream))
                                    for owner in pending:
                                        _, direct_receipt = owner.complete()
                                    foreign_reader = dataset._tiff_batch_session[1]
                                    foreign_bytes = direct_receipt.device_capacity_bytes
                                finally:
                                    for owner in pending:
                                        owner.close()
                                self.assertGreater(foreign_bytes, budget)
                                for output in outputs:
                                    np.testing.assert_array_equal(cp.asnumpy(output[0,0]), expected[:16,:16])
                            interleaved = True
                    self.assertFalse(any(ref() is not None for ref in owners))
                if budget == 8 << 20:
                    self.assertTrue(interleaved)
                    print("TIFF interleaved direct-read native retained bytes:", foreign_bytes)
                self.assertEqual(set(windows), {(x,y,16,16) for y in (0,16,32,48,55) for x in (0,16,32,48,64,67)})
                self.assertEqual(len(windows), len(set(windows)))
                print("TIFF B/O/N/output-peak/native-completion-max:", budget,
                      receipts[-1].iterator_output_capacity_bytes, receipts[-1].iterator_native_capacity_bytes,
                      max(r.iterator_output_peak_bytes for r in receipts), max(r.device_capacity_bytes for r in receipts))
                iterator = dataset.iter_chips(16, batch_size=3, decode_tiles=8, memory_budget_bytes=budget)
                held = next(iterator)
                snapshot = cp.asnumpy(held.data)
                for batch in iterator:
                    del batch
                dataset.close()
                iterator.close()
                np.testing.assert_array_equal(cp.asnumpy(held.data), snapshot)
                del held

    def test_iterator_typed_minimum_and_terminal_exception_cleanup(self):
        from cugeo.raster._layout_cuda import CudaLayoutCopy
        owners = []
        allocate = CudaLayoutCopy.allocate_bip
        def capture(plan, **options):
            owner = allocate(plan, **options)
            owners.append(weakref.ref(owner))
            return owner
        library = _core._lib()
        submit = library.cugeo_raster_deflate_tiff_reader_submit_many_v1
        calls = []
        def fail_second(*args):
            calls.append(None)
            if len(calls) == 2:
                args[-1]._obj.message = b"controlled terminal TIFF failure"
                return 6
            return submit(*args)
        with cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as dataset:
            for budget in (1, 1024):
                with self.assertRaises(_core.CugeoRasterError) as error:
                    next(dataset.iter_chips(16, memory_budget_bytes=budget))
                self.assertEqual(error.exception.code, 8)
            with mock.patch.object(CudaLayoutCopy, "allocate_bip", capture), mock.patch.object(
                    library, "cugeo_raster_deflate_tiff_reader_submit_many_v1", fail_second):
                held = []
                iterator = dataset.iter_chips(16, batch_size=3, decode_tiles=8, memory_budget_bytes=32 << 20)
                try:
                    next(iterator)
                except _core.CugeoRasterError as error:
                    held.append(error)
                iterator.close()
                self.assertEqual(held[0].code, 6)
                retained = sum(ref().info.requested_bytes for ref in owners if ref() is not None)
                print("TIFF terminal held-exception retained output bytes:", retained)
                self.assertEqual(retained, 0)
            dataset.read_many((_WindowValue(0, 0, 16, 16),), backend="nvcomp")
        with cugeo.raster.open(DATA / "deflate_tile16_p2_corrupt.tif") as dataset, mock.patch.object(
                CudaLayoutCopy, "allocate_bip", capture):
            held = []
            iterator = dataset.iter_chips(16, batch_size=3, decode_tiles=8)
            try:
                next(iterator)
            except DeflateTiffIntegrityError as error:
                held.append(error)
            iterator.close()
            self.assertTrue(held)
            self.assertGreater(held[0].receipt.failed_request_count, 0)
            self.assertFalse(any(ref() is not None for ref in owners))

    def test_ordinary_pending_completes_after_dataset_close(self):
        import cupy as cp
        dataset = cugeo.raster.open(DATA / "deflate_tile16_p2.tif")
        pending = dataset.submit_many([_WindowValue(0, 0, 16, 16)])
        self.addCleanup(pending.close)
        dataset.close()
        output, receipt = pending.complete()
        self.assertEqual(receipt.failed_request_count, 0)
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        np.testing.assert_array_equal(cp.asnumpy(output[0, 0]), expected[:16, :16])

    def test_shared_stream_representations_and_invalid_handles(self):
        from python_tests.test_stream_arguments import Protocol

        for stream in (0, 1, 2, ct.c_void_p(0), Protocol((0, 2))):
            with self.subTest(stream=stream):
                reader = self._own(DeflateTiffReader(stream=stream))
                reader.close()
                self.assertTrue(reader.closed)
        with self.assertRaises(TypeError):
            DeflateTiffReader(stream=False)
        with self.assertRaises(ValueError):
            DeflateTiffReader(stream=type("S", (), {"ptr": -1})())

    def test_pending_operations_restore_detached_context_and_close_drains(self):
        stream = self._stream()
        reader = self._reader(stream)
        source = self._source(DATA / "deflate_tile16_p2.tif")
        first = self._array(stream, 16, 16)
        second = self._array(stream, 16, 16)
        pending = self._own(reader.submit_many_into([
            DeflateTiffRequest(source, _WindowValue(0, 0, 16, 16), first)
        ]))
        try:
            self.assertEqual(self.driver.cuCtxSetCurrent(None), 0)
            pending.query()
            next_batch = self._own(reader.submit_many_into([
                DeflateTiffRequest(source, _WindowValue(16, 0, 16, 16), second)
            ]))
            next_batch.close()
            pending.complete()
            pending.close()
            reader.close()
            current = ct.c_void_p()
            self.assertEqual(self.driver.cuCtxGetCurrent(ct.byref(current)), 0)
            self.assertIsNone(current.value)
        finally:
            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p(self.context)), 0)
        expected = np.fromfile(DATA / "deflate_tile16_p2.u16", dtype="<u2").reshape(71, 83)
        np.testing.assert_array_equal(first.pixels(), expected[:16, :16])
        np.testing.assert_array_equal(second.pixels(), expected[:16, 16:32])

    def test_missing_nvcomp_fails_reader_creation_only(self):
        script = (
            "import os, pathlib, tempfile\n"
            "from types import SimpleNamespace\n"
            "from unittest.mock import patch\n"
            "import cupy, cugeo.raster, cugeo.raster.io.nvcomp as n\n"
            "from cugeo.raster import diagnostics\n"
            "os.environ.pop('CUGEO_RASTER_NVCOMP_LIBRARY', None)\n"
            "directory = tempfile.TemporaryDirectory()\n"
            "root = pathlib.Path(directory.name)\n"
            "(root / 'lib64').mkdir()\n"
            "(root / 'lib64' / 'libnvcomp.so.6').touch()\n"
            "package = SimpleNamespace(submodule_search_locations=[str(root)])\n"
            "with patch('cugeo.raster._ffi.library.importlib.util.find_spec', return_value=package):\n"
            "    diagnostics.capabilities()\n"
            "os.environ['CUGEO_RASTER_NVCOMP_LIBRARY'] = '/nonexistent/libnvcomp.so.6'\n"
            "stream = cupy.cuda.Stream(non_blocking=True)\n"
            "try:\n"
            "    n.DeflateTiffReader(stream=stream)\n"
            "except cugeo.raster.UnsupportedError as error:\n"
            "    print(error)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("libnvcomp.so.6", completed.stdout)


@unittest.skipUnless(RUN_GPU, "set CUGEO_RASTER_RUN_NVCOMP_GPU=1 with a visible GPU/nvcomp build")
class NvcompDeflatePinnedResourceGpuTests(_DeflateGpuTestCase):
    """Tests that create a pinned-host memory resource."""

    def test_caller_resources_hold_all_scratch_and_return_to_baseline_on_close(self):
        stream = self._stream()
        device = self._resource(stream, 64 << 20, "cuda-device")
        pinned = self._resource(stream, 16 << 20, "pinned-host")
        reader = self._reader(stream, device_resource=device, pinned_resource=pinned)
        source = self._source(DATA / "deflate_tile256_p2.tif")
        expected = np.fromfile(DATA / "deflate_tile256_p2.u16", dtype="<u2").reshape(280, 300)
        windows = [_WindowValue(0, 0, 300, 280), _WindowValue(250, 250, 50, 30)]
        outputs = [self._array(stream, window.width, window.height) for window in windows]
        pending = [
            self._own(reader.submit_many_into([DeflateTiffRequest(source, window, output)]))
            for window, output in zip(windows, outputs)
        ]
        for batch in pending:
            receipt = batch.complete()
            # Every retained byte of both banks comes from the caller resources.
            self.assertEqual(receipt.device_resource.current_bytes, receipt.device_capacity_bytes)
            self.assertEqual(receipt.pinned_resource.current_bytes, receipt.pinned_capacity_bytes)
            self.assertEqual(receipt.device_resource.residency, "cuda-device")
            self.assertEqual(receipt.pinned_resource.residency, "pinned-host")
        self.assertNotEqual(pending[0].complete().bank_index, pending[1].complete().bank_index)
        for window, output in zip(windows, outputs):
            x, y, w, h = window.flatten()
            np.testing.assert_array_equal(output.pixels(), expected[y : y + h, x : x + w])

        for batch in pending:
            batch.close()
        reader.close()
        self._synchronize(stream)
        for resource in (device, pinned):
            info = resource.info()
            self.assertEqual((info.current_bytes, info.live_allocation_count), (0, 0))
            resource.close()

        with self._reader(stream).submit_many_into(
            [DeflateTiffRequest(source, windows[1], self._array(stream, 50, 30))]
        ) as pending:
            plain = pending.complete()
        self.assertIsNone(plain.device_resource)
        self.assertIsNone(plain.pinned_resource)

    def test_pinned_growth_within_an_exact_budget_waits_for_frees_behind_pending_work(self):
        stream = self._stream()
        # Batch "first" sizes every bank buffer beyond what batch "grown"
        # needs except the pinned results, which only "grown"'s 90,000 tiles
        # push past one allocation granule. Its device scratch therefore does
        # not grow, and nothing but the reader drains the stream.
        many = _pattern(3968)
        stored = np.random.default_rng(387).integers(0, 1 << 16, (4096, 4096)).astype("<u2")
        more = _pattern(4800)
        expected = np.fromfile(DATA / "deflate_tile256_p2.u16", dtype="<u2").reshape(280, 300)
        many_source = self._source(self._write(many, tile=16, level=1))
        stored_source = self._source(self._write(stored, level=0))
        more_source = self._source(self._write(more, tile=16, level=1))
        other = self._source(DATA / "deflate_tile256_p2.tif")

        def first(outputs):
            return [
                (many_source, (0, 0, 3968, 3968), outputs[0]),
                (stored_source, (0, 0, 4096, 4096), outputs[1]),
            ]

        def grown(output):
            return [(more_source, (0, 0, 4800, 4800), output)]

        def busy(output):
            return [(other, (0, 0, 300, 280), output)]

        # Destination setup synchronizes the device, so every destination
        # exists before the stream is gated.
        first_outputs = [self._array(stream, 3968, 3968), self._array(stream, 4096, 4096)]
        grown_output = self._array(stream, 4800, 4800)
        busy_output = self._array(stream, 300, 280)

        plain = self._reader(stream)
        pending = self._submit(plain, first(first_outputs))
        before = pending.complete()
        pending.close()
        pending = self._submit(plain, grown(grown_output))
        after = pending.complete()
        pending.close()
        self.assertEqual((before.bank_index, after.bank_index), (0, 0))
        self.assertEqual(after.device_capacity_bytes, before.device_capacity_bytes)
        self.assertGreater(after.pinned_capacity_bytes, before.pinned_capacity_bytes)
        pending = self._submit(self._reader(stream), busy(busy_output))
        budget = after.pinned_capacity_bytes + pending.complete().pinned_capacity_bytes
        pending.close()

        pinned = self._resource(stream, budget, "pinned-host")
        reader = self._reader(stream, pinned_resource=pinned)
        # A pinned resource allocation drains the stream, so bank 1 is sized
        # for the busy batch before the gate. The open first batch keeps bank
        # 0, so the gated busy batch reuses bank 1 without allocating.
        first_batch = self._submit(reader, first(first_outputs))
        warm = self._submit(reader, busy(busy_output))
        self.assertEqual((first_batch.complete().bank_index, warm.complete().bank_index), (0, 1))
        warm.close()
        # As in the device-scratch test, the gate opens only once bank 0's
        # pinned results free is pending behind it.
        with StreamGate(
            self.cuda,
            self.driver,
            stream,
            context=self.context,
            timeout=30.0,
            open_when=lambda: pinned.info().pending_free_count > 0,
        ) as gate:
            busy_batch = self._submit(reader, busy(busy_output))
            first_batch.close()
            grown_batch = self._submit(reader, grown(grown_output))
            self.assertEqual(gate.opened_by, "condition")
            receipt = grown_batch.complete()
            self.assertEqual(receipt.bank_index, 0)
            self.assertEqual(receipt.pinned_resource.current_bytes, budget)
            busy_batch.complete()
            np.testing.assert_array_equal(first_outputs[0].pixels(), many)
            np.testing.assert_array_equal(first_outputs[1].pixels(), stored)
            np.testing.assert_array_equal(grown_output.pixels(), more)
            np.testing.assert_array_equal(busy_output.pixels(), expected)

    def test_submission_does_not_wait_for_the_device_with_any_allocator(self):
        stream = self._stream()
        source = self._source(DATA / "deflate_tile256_p2.tif")
        expected = np.fromfile(DATA / "deflate_tile256_p2.u16", dtype="<u2").reshape(280, 300)
        window = (0, 0, 300, 280)
        for name in ("driver", "device_resource", "pinned_resource"):
            with self.subTest(allocator=name):
                options = {}
                if name == "device_resource":
                    options[name] = self._resource(stream, 64 << 20, "cuda-device")
                elif name == "pinned_resource":
                    options[name] = self._resource(stream, 64 << 20, "pinned-host")
                reader = self._reader(stream, **options)
                outputs = [self._array(stream, 300, 280) for _ in range(3)]
                for output in outputs[:2]:
                    self._submit(reader, [(source, window, output)]).close()
                with StreamGate(
                    self.cuda, self.driver, stream, context=self.context, timeout=30.0
                ) as gate:
                    gated = self._submit(reader, [(source, window, outputs[2])])
                    self.assertTrue(gate.claim(), "submission waited for the gated stream")
                    self.assertFalse(gated.query(), "the batch completed behind a closed gate")
                    gate.open()
                    receipt = gated.complete()
                    self.assertTrue(receipt.bank_reused)
                    np.testing.assert_array_equal(outputs[2].pixels(), expected)
                    gated.close()
                    reader.close()

    def test_collected_resource_objects_outlive_the_reader_and_its_batches(self):
        root = pathlib.Path(__file__).parents[1]
        environment = os.environ | {
            "PYTHONPATH": os.pathsep.join(
                filter(None, (os.environ.get("PYTHONPATH"), str(root)))
            )
        }
        for mode in ("inline", "scope", "pending"):
            with self.subTest(mode=mode):
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from python_tests.test_nvcomp_deflate_gpu import _lifetime_child; "
                        f"_lifetime_child({mode!r})",
                    ],
                    env=environment,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn(f"lifetime-ok {mode}", completed.stdout)

    def test_exhausted_caller_resource_refuses_as_a_resource_limit(self):
        stream = self._stream()
        source = self._source(DATA / "deflate_tile16_p2.tif")
        for residency, name in (("cuda-device", "device_resource"), ("pinned-host", "pinned_resource")):
            with self.subTest(residency=residency):
                # One allocation granule; each bank needs at least two per residency.
                limited = self._resource(stream, 2 << 20, residency)
                reader = self._reader(stream, **{name: limited})
                output = self._array(stream, 83, 71)
                with self.assertRaises(cugeo.raster.CugeoRasterError) as raised:
                    with reader.submit_many_into([DeflateTiffRequest(source, _WindowValue(0, 0, 83, 71), output)]) as pending:
                        pending.complete()
                self.assertEqual(raised.exception.code, ErrorCode.RESOURCE_LIMIT)
                self.assertTrue(output.untouched())
                info = limited.info()
                self.assertNotEqual(info.capacity_failures, 0)
                self.assertLessEqual(info.peak_bytes, info.hard_capacity_bytes)
                reader.close()
                self._synchronize(stream)
                self.assertEqual(limited.info().current_bytes, 0)

    def test_reader_rejects_a_resource_it_cannot_allocate_from(self):
        stream = self._stream()
        device = self._resource(stream, 16 << 20, "cuda-device")
        pinned = self._resource(stream, 16 << 20, "pinned-host")
        cases = {
            "pinned as device": {"device_resource": pinned},
            "device as pinned": {"pinned_resource": device},
            "weak device alignment": {
                "device_resource": self._resource(stream, 16 << 20, "cuda-device", alignment=128)
            },
            "weak pinned alignment": {
                "pinned_resource": self._resource(stream, 16 << 20, "pinned-host", alignment=32)
            },
        }
        for label, options in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(cugeo.raster.CugeoRasterError) as raised:
                    DeflateTiffReader(stream=stream, **options)
                self.assertEqual(raised.exception.code, ErrorCode.INVALID_ARGUMENT)
        with self.assertRaises(TypeError):
            DeflateTiffReader(stream=stream, device_resource=object())
        closed = self._resource(stream, 16 << 20, "cuda-device")
        closed.close()
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            DeflateTiffReader(stream=stream, device_resource=closed)


if __name__ == "__main__":
    unittest.main()
