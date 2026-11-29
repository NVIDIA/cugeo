# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import contextlib
import os
import pathlib
import types
import unittest
import weakref
from unittest import mock

import numpy as np

import cugeo.raster


RUN_GPU = os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1"
FIXTURE = pathlib.Path("tests/data/jpeg2000/raw_u8_c4_tiled.j2k")


def oracle(window):
    x0, y0, width, height = window
    y, x = np.mgrid[y0:y0 + height, x0:x0 + width]
    bands = np.stack([
        (x * (11 + band * 2) + y * (17 + band * 3) + band * 41 + (x * y) % 29) & 255
        for band in range(4)
    ]).astype(np.uint8)
    return bands


def transaction_failure_case(kind="gather", unsafe_cleanup=False, synchronize=False, configured=False, dtype="uint8"):
    import contextlib
    import ctypes as ct
    import threading
    import cupy as cp
    from cugeo.raster import _core
    from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
    from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
    control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
    control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
    control.cugeo_test_decode_failure_after.restype = None
    control.cugeo_test_gather_failure.argtypes = [ct.c_uint, ct.c_size_t]
    control.cugeo_test_gather_failure.restype = None
    control.cugeo_test_release_gather_gate.argtypes = []
    control.cugeo_test_release_gather_gate.restype = None
    control.cugeo_test_retained_events.argtypes = []
    control.cugeo_test_retained_events.restype = ct.c_size_t
    pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
    # Nine codec tiles cross a wave at the default eight-lane bank ceiling.
    windows = ((0, 0, 4, 4), (64, 48, 4, 4)) if configured else tuple(
        (x, y, 2, 2) for y in (0, 48, 96) for x in (0, 64, 128))
    expected = np.stack([pixels[y:y+h, x:x+w] for x, y, w, h in windows]).transpose(0, 3, 1, 2)
    with contextlib.ExitStack() as owners, cp.cuda.Stream(non_blocking=True) as stream:
        source = owners.enter_context(Jpeg2000Source(FIXTURE))
        context = _current_cuda_context()
        pool = None
        if configured:
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context,
                device_resource=device, pinned_resource=pinned, decoder_lanes=1))
        arguments = dict(context=context, stream=stream, max_compressed_bytes=1 << 20,
                         pool=pool)
        warm = cp.empty(expected[:1].shape, dtype=dtype)
        source.read_many_device_into(warm, tuple(cugeo.raster.windows.Window(*fields) for fields in windows[:1]), **arguments)
        np.testing.assert_array_equal(warm.get(), expected[:1])
        out = cp.full(expected.shape, 0xa5, dtype=dtype)
        library = _core._lib()
        symbol = ("cugeo_raster_jpeg2000_pool_submit_many_device_v1" if configured else
                  "cugeo_raster_jpeg2000_source_submit_many_device_v1")
        submit = getattr(library, symbol)
        pending_index = 6 if configured else 7
        returned = []
        def observe(*args):
            ct.cast(args[pending_index], ct.POINTER(ct.c_void_p))[0] = 1
            result = submit(*args)
            returned.append((result, ct.cast(args[pending_index], ct.POINTER(ct.c_void_p))[0]))
            return result
        controller = None
        if kind == "gather":
            control.cugeo_test_gather_failure(2 if unsafe_cleanup else 3 if synchronize else 1, stream.ptr)
            controller = threading.Thread(target=control.cugeo_test_release_gather_gate)
            controller.start()
        else:
            control.cugeo_test_decode_failure_after(len(windows))
        try:
            with mock.patch.object(library, symbol, observe):
                try:
                    source.submit_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments)
                except cugeo.raster.CugeoRasterError as error:
                    assert error.code == (6 if kind == "gather" else 4), f"primary {kind} error changed: {error.code}"
                else:
                    raise AssertionError("controlled partial submission returned success")
            assert returned == [(6 if kind == "gather" else 4, None)], returned
        finally:
            control.cugeo_test_decode_failure_after(0)
            control.cugeo_test_gather_failure(0, 0)
            if controller is not None:
                controller.join()
        np.testing.assert_array_equal(out.get()[0], expected[0])
        source.read_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments)
        np.testing.assert_array_equal(out.get(), expected)
    assert control.cugeo_test_retained_events() == 0, "provisional submission lost its gather event owner"


@unittest.skipUnless(RUN_GPU, "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build")
class Jpeg2000BatchGpuTests(unittest.TestCase):
    def test_ordinary_jpeg2000_reads_select_native_components(self):
        from cugeo.raster import OverviewPolicy

        cp = self.cp
        window = _WindowValue(3, 4, 12, 10)
        bands = (4, 2, 4)
        pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
        selected = pixels[4:14, 3:15, np.asarray(bands) - 1].transpose(2, 0, 1)
        with (self.native_pool(lanes=2, capacity=64 << 20) as pool,
              cp.cuda.Stream(non_blocking=True) as stream, cugeo.raster.open(FIXTURE) as reader):
            options = dict(window=window, stream=stream, jpeg2000_pool=pool,
                           overview_policy=OverviewPolicy.BASE)
            scalar, receipt = reader.read(bands[1], return_receipt=True, **options)
            self.assertEqual(scalar.shape, (10, 12))
            self.assertEqual(receipt.source_bands, (bands[1],))
            np.testing.assert_array_equal(scalar.get(), selected[1], strict=True)
            singleton = reader.read((bands[1],), **options)
            np.testing.assert_array_equal(singleton.get(), selected[1:2], strict=True)
            backing = cp.full((3, 10, 17), 131, dtype=cp.uint8)
            output = backing[:, :, :12]
            self.assertIs(reader.read(bands, out=output, **options), output)
            np.testing.assert_array_equal(output.get(), selected, strict=True)
            np.testing.assert_array_equal(backing[:, :, 12:].get(), 131)
            output[0, 0, 0] = (int(selected[0, 0, 0]) + 1) % 256
            self.assertEqual(output[2, 0, 0].get(), selected[2, 0, 0])
            rows = np.floor((np.arange(3) + 0.5) * 10 / 3).astype(int)
            cols = np.floor((np.arange(5) + 0.5) * 12 / 5).astype(int)
            sampled = reader.read(bands, out_shape=(3, 3, 5), **options)
            np.testing.assert_array_equal(sampled.get(), selected[:, rows[:, None], cols[None, :]], strict=True)

    def test_ordinary_jpeg2000_batches_and_chips_keep_ordered_indexes(self):
        cp = self.cp
        bands = (4, 2, 4)
        windows = (_WindowValue(0, 0, 3, 3), _WindowValue(3, 1, 3, 3))
        indexes = np.asarray(bands) - 1
        pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)

        def expected(window):
            x, y, width, height = window.flatten()
            return pixels[y:y+height, x:x+width, indexes].transpose(2, 0, 1)

        with (self.native_pool(lanes=2, capacity=64 << 20) as pool,
              cp.cuda.Stream(non_blocking=True) as stream):
            options = dict(indexes=bands, stream=stream, jpeg2000_pool=pool)
            expected_batch = np.stack([expected(window) for window in windows])
            with cugeo.raster.open(FIXTURE) as reader:
                allocated = reader.read_many(windows, **options)
                np.testing.assert_array_equal(allocated.get(), expected_batch, strict=True)
                backing = cp.full((2, 3, 6, 3), 131, dtype=cp.uint8)
                output = backing[:, :, :3].transpose(0, 3, 1, 2)
                pending = reader.submit_many(windows, out=output, **options)
                self.assertIsNotNone(pending)
            with pending:
                actual, _ = pending.complete()
                self.assertIs(actual, output)
                np.testing.assert_array_equal(actual.get(), expected_batch, strict=True)
                np.testing.assert_array_equal(backing[:, :, 3:].get(), 131)
            with cugeo.raster.open(FIXTURE) as reader:
                chips = reader.iter_chips(16, batch_size=3, **options)
                first = next(chips)
                first_pixels = first.data.get()
                for batch in (first, *chips):
                    self.assertLessEqual(len(batch.windows), 3)
                    np.testing.assert_array_equal(batch.data.get(),
                        np.stack([expected(window) for window in batch.windows]), strict=True)
                np.testing.assert_array_equal(first.data.get(), first_pixels, strict=True)

    def test_selected_affine_and_base_partitions_match_gdal_components(self):
        import ctypes as ct

        from affine import Affine
        from cugeo.raster import _core, _read_geometry
        from cugeo.raster.enums import Resampling
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source
        from python_tests.image_storage import bip_chw_empty

        cp = self.cp
        indexes = (4, 1, 2, 4)
        height, width = 19, 23
        for discard, shape, suffix in (
            (0, (98, 130), ".oracle.bip"),
            (1, (49, 65), ".resolution_discard1.oracle.bip"),
        ):
            original = np.fromfile(FIXTURE.with_suffix(suffix), dtype=np.uint8).reshape(*shape, 4)
            x = np.floor((3 + 1.25 * (np.arange(width) + 0.5)) / (2 ** discard)).astype(int)
            y = np.floor((5 + 1.50 * (np.arange(height) + 0.5)) / (2 ** discard)).astype(int)
            expected = original[y[:, None], x[None, :]][:, :, np.asarray(indexes) - 1].transpose(2, 0, 1)
            transform = Affine(1.25, 0, 3, 0, 1.50, 5)
            with (self.subTest(discard=discard), self.native_pool(lanes=2, capacity=64 << 20) as pool,
                  cp.cuda.Stream(non_blocking=True) as stream, Jpeg2000Source(FIXTURE) as source):
                context = cp.cuda.driver.ctxGetCurrent()
                maximum = FIXTURE.stat().st_size
                backing = cp.full((len(indexes), height, width + 5), 131, dtype=cp.uint8)
                out = backing[:, :, :width]
                options = dict(destination_shape=(height, width), destination_to_source=transform,
                               context=context, max_compressed_bytes=maximum, pool=pool,
                               indexes=indexes, discard_levels=discard, resampling=Resampling.nearest)
                with source.prepare_affine_device(stream=stream, **options) as prepared:
                    decode = bip_chw_empty(prepared.scratch_shape, cp.uint8)
                    status = cp.full((height, width), 131, dtype=cp.uint8)
                    size = prepared.explain()["sampled_scratch_required_bytes"]
                    self.assertEqual(size, height * width * 4)
                    scratch = cp.empty(size, dtype=cp.uint8)
                    with self.assertRaises(ValueError):
                        prepared.enqueue(decode_scratch=decode, sampled_scratch=scratch[:-1],
                                         destination=out, status=status)

                    library = _core._lib()
                    symbol = "cugeo_raster_jpeg2000_affine_prepared_enqueue_v1"
                    native_enqueue = getattr(library, symbol)

                    def enqueue_short_scratch(*args):
                        native_io = ct.cast(args[2], ct.POINTER(_core._DecodeSamplingIo)).contents
                        native_io.sampled_scratch_bytes = size - 1
                        return native_enqueue(*args)

                    with mock.patch.object(library, symbol, enqueue_short_scratch):
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as refused:
                            prepared.enqueue(decode_scratch=decode, sampled_scratch=scratch,
                                             destination=out, status=status)
                    self.assertEqual(refused.exception.code, 3)
                    np.testing.assert_array_equal(backing.get(), 131)
                    np.testing.assert_array_equal(status.get(), 131)
                    with prepared.enqueue(decode_scratch=decode, sampled_scratch=scratch,
                                          destination=out, status=status, wait_for_slot=True) as pending:
                        pending.wait()
                        facts = pending.explain()
                        self.assertEqual(facts["sampled_scratch_capacity_bytes"], size)
                        self.assertEqual(facts["logical_output_bytes"], expected.nbytes)
                    np.testing.assert_array_equal(out.get(), expected, strict=True)
                    np.testing.assert_array_equal(status.get(), 0)
                    np.testing.assert_array_equal(backing[:, :, width:].get(), 131)
                if discard == 0:
                    part_height, part_width = shape[0] // 2, shape[1] // 2
                    bip = cp.full((part_height, part_width + 5, len(indexes)), 131, dtype=cp.uint8)
                    out = bip[:, :part_width].transpose(2, 0, 1)
                    expected = original[1::2, 1::2, np.asarray(indexes) - 1].transpose(2, 0, 1)
                    options.update(destination_shape=(part_height, part_width),
                                   destination_to_source=Affine.scale(2))
                    facts = source.read_partitioned_affine_device_into(
                        out, producer_stream=stream.ptr, partitions=2,
                        device_scratch_bytes=None, pinned_scratch_bytes=None, **options)
                    self.assertEqual(facts["partition_count"], 2)
                    np.testing.assert_array_equal(out.get(), expected, strict=True)
                    np.testing.assert_array_equal(bip[:, part_width:].get(), 131)

                    window = _WindowValue(0, 0, shape[1], shape[0])
                    part_shape = (part_height, part_width)
                    geometry = _read_geometry.request(
                        window, source.info, part_shape, boundless=False, fill_value=None,
                    )
                    with source._prepare_window_device(
                        geometry=geometry, destination_shape=part_shape, context=context,
                        stream=stream, max_compressed_bytes=maximum, pool=pool, indexes=(2,),
                        discard_levels=0, resampling=Resampling.nearest, source_nodata=None,
                    ) as prepared:
                        output = cp.empty((1, *part_shape), dtype=cp.uint8)
                        decode = bip_chw_empty(prepared.scratch_shape, cp.uint8)
                        sampled = cp.empty(prepared.explain()["sampled_scratch_required_bytes"], dtype=cp.uint8)
                        status = cp.full(part_shape, 131, dtype=cp.uint8)
                        with prepared.enqueue(decode_scratch=decode, sampled_scratch=sampled,
                                              destination=output, status=status) as pending:
                            pending.wait()
                        np.testing.assert_array_equal(output.get(), original[None, 1::2, 1::2, 1], strict=True)
                        np.testing.assert_array_equal(status.get(), 0)

    def test_selected_u16_bilinear_keeps_unselected_band_nodata(self):
        from affine import Affine
        from cugeo.raster.enums import Resampling
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source
        from python_tests.image_storage import bip_chw_empty

        cp = self.cp
        path = pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2")
        pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype="<u2").reshape(28, 40, 3)
        indexes = (3, 1, 3)
        selected = np.asarray(indexes) - 1
        nodata = int(pixels[2, 2, 1])
        fill = 913
        self.assertFalse(np.any(pixels[2, 2, selected] == nodata))
        contributors = pixels[2:4, 3:5]
        self.assertFalse(np.any(contributors == nodata))
        weights = np.array([[9, 3], [3, 1]])
        valid = np.rint(np.einsum("yx,yxc->c", weights, contributors) / 16).astype(np.uint16)
        expected = np.stack((np.full(3, fill, dtype=np.uint16), valid[selected]), axis=1)

        with (cp.cuda.Stream(non_blocking=True) as stream, self.native_pool() as pool,
              Jpeg2000Source(path) as source):
            with source.prepare_affine_device(
                destination_shape=(1, 2), destination_to_source=Affine.translation(2.25, 2.25),
                context=cp.cuda.driver.ctxGetCurrent(), stream=stream, pool=pool,
                max_compressed_bytes=path.stat().st_size, resampling=Resampling.bilinear,
                source_nodata=nodata, output_fill=fill, indexes=indexes,
            ) as prepared:
                decode = bip_chw_empty(prepared.scratch_shape, cp.uint16)
                scratch = cp.empty(prepared.explain()["sampled_scratch_required_bytes"], dtype=cp.uint8)
                backing = cp.full((3, 1, 4), 127, dtype=cp.uint16)
                status = cp.empty((1, 2), dtype=cp.uint8)
                validity = cp.zeros(1, dtype=cp.uint8)
                with prepared.enqueue(decode_scratch=decode, sampled_scratch=scratch,
                                      destination=backing[:, :, :2], status=status,
                                      destination_validity=validity) as pending:
                    pending.wait()
                np.testing.assert_array_equal(backing[:, 0, :2].get(), expected, strict=True)
                np.testing.assert_array_equal(backing[:, :, 2:].get(), 127)
                np.testing.assert_array_equal(status.get(), [[2, 0]])
                np.testing.assert_array_equal(validity.get(), [0b10])

    def test_prepared_scalar_selection_and_partitioning_match_gdal_components(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        cp = self.cp
        indexes = (4, 1, 4, 2, 1)
        for discard, full_shape, suffix, window in (
            (0, (98, 130, 4), ".oracle.bip", None),
            (1, (49, 65, 4), ".resolution_discard1.oracle.bip", None),
            (0, (98, 130, 4), ".oracle.bip", _WindowValue(60, 2, 7, 3)),
        ):
            original = np.fromfile(FIXTURE.with_suffix(suffix), dtype=np.uint8).reshape(full_shape)
            if window is not None:
                x, y, w, h = window.flatten()
                original = original[y:y + h, x:x + w]
            height, width = original.shape[:2]
            expected = original[:, :, np.asarray(indexes) - 1].transpose(2, 0, 1)
            with self.subTest(discard=discard, window=window), self.native_pool(lanes=2, capacity=64 << 20) as pool:
                with cp.cuda.Stream(non_blocking=True) as stream:
                    context = cp.cuda.driver.ctxGetCurrent()
                    maximum = FIXTURE.stat().st_size
                    backing = cp.full((len(indexes), height, width + 3), 131, dtype=cp.uint8)
                    out = backing[:, :, :width]
                    with Jpeg2000Source(FIXTURE) as source:
                        with source.prepare_device(context=context, stream=stream, pool=pool,
                                                   indexes=indexes, max_compressed_bytes=maximum) as prepared:
                            pending = prepared.read_device_into(
                                out, window=window, discard_levels=discard, stream=stream, wait_for_slot=True,
                            )
                    with pending:
                        pending.wait()
                        receipt = pending.explain()
                        self.assertEqual(receipt["logical_output_bytes"], expected.nbytes)
                        self.assertEqual(receipt["intermediate_bytes"], original.nbytes)
                        self.assertEqual(receipt["band_map_upload_bytes"], 4 * len(indexes))
                    np.testing.assert_array_equal(out.get(), expected, strict=True)
                    np.testing.assert_array_equal(backing[:, :, width:].get(), 131)
                    out[0, 0, 0] = (int(expected[0, 0, 0]) + 1) % 256
                    self.assertEqual(out[2, 0, 0].get(), expected[2, 0, 0])
                    if discard == 0 and window is None:
                        with Jpeg2000Source(FIXTURE) as source:
                            for order in (indexes, (1, 4, 2, 4, 1)):
                                facts = source.read_partitioned_device_into(
                                    out, context=context, producer_stream=stream.ptr, partitions=2,
                                    max_compressed_bytes=maximum, device_scratch_bytes=None,
                                    pinned_scratch_bytes=None, indexes=order, pool=pool,
                                )
                                self.assertEqual(facts["partition_count"], 2)
                                self.assertEqual(facts["intermediate_bytes"], original.nbytes)
                                selected = original[:, :, np.asarray(order) - 1].transpose(2, 0, 1)
                                np.testing.assert_array_equal(out.get(), selected, strict=True)

    def test_ordinary_partitioned_read_preserves_full_count_permutation(self):
        from cugeo.raster import OverviewPolicy

        cp = self.cp
        original = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
        indexes = (4, 1, 3, 2)
        expected = original[:, :, np.asarray(indexes) - 1].transpose(2, 0, 1)
        self.assertFalse(np.array_equal(original.transpose(2, 0, 1), expected))
        with (self.native_pool(lanes=2, capacity=64 << 20) as pool,
              cp.cuda.Stream(non_blocking=True) as stream, cugeo.raster.open(FIXTURE) as reader):
            actual, receipt = reader.read(indexes=indexes, backend="nvjpeg2k", stream=stream,
                                          decoder_partitions=2, jpeg2000_pool=pool, return_receipt=True)
            self.assertEqual(receipt.route, "direct-nvjpeg2000-partitioned-synchronous")
            self.assertEqual(receipt.decoder_partitions_effective, 2)
            np.testing.assert_array_equal(actual.get(), expected, strict=True)
            reduced, receipt = reader.read(
                indexes=indexes, out_shape=(4, 49, 65), overview_policy=OverviewPolicy.BASE,
                decoder_partitions=2, jpeg2000_pool=pool, stream=stream, return_receipt=True,
            )
            self.assertEqual(receipt.route, "direct-nvjpeg2000+cugeo-raster-cuda-affine-partitioned-synchronous")
            self.assertEqual(receipt.decoder_partitions_effective, 2)
            np.testing.assert_array_equal(reduced.get(), expected[:, 1::2, 1::2], strict=True)

    def test_native_u16_selected_reads_preserve_bip_and_bsq_padding(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        cp = self.cp
        path = pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2")
        pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype="<u2").reshape(28, 40, 3)
        indexes = (3, 1, 3, 2)
        map_bytes = 4 * len(indexes)
        expected = pixels[:, :, np.asarray(indexes) - 1].transpose(2, 0, 1)
        with (cp.cuda.Stream(non_blocking=True) as stream, self.native_pool() as pool,
              Jpeg2000Source(path) as source):
            bip = cp.full((28, 43, 4), 883, dtype=cp.uint16)
            bsq = cp.full((4, 28, 43), 883, dtype=cp.uint16)
            with source.prepare_device(context=cp.cuda.driver.ctxGetCurrent(), stream=stream, pool=pool,
                                       indexes=indexes, max_compressed_bytes=path.stat().st_size) as prepared:
                layouts = ((bip[:, :40, :].transpose(2, 0, 1), bip[:, 40:, :]),
                           (bsq[:, :, :40], bsq[:, :, 40:]))
                for use, (output, padding) in enumerate(layouts):
                    with prepared.read_device_into(output, stream=stream, wait_for_slot=True) as pending:
                        pending.wait()
                        facts = pending.explain()
                        self.assertEqual(facts["band_map_upload_bytes"], 0 if use else map_bytes)
                        self.assertEqual(facts["output_layout"], "bsq" if use else "pitched-bip")
                        self.assertEqual(facts["layout"], facts["output_layout"])
                    np.testing.assert_array_equal(output.get(), expected, strict=True)
                    np.testing.assert_array_equal(padding.get(), 883)
                retained_bytes = pool.info().device_resource.current_bytes
            self.assertEqual(retained_bytes - pool.info().device_resource.current_bytes, map_bytes)

    def test_explicit_comparator_selected_roi_matches_gdal_components(self):
        from cugeo.raster import _core
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        if not _core.capabilities()["nvimagecodec"]:
            self.skipTest("nvImageCodec comparator SDK is unavailable")
        cp = self.cp
        path = pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2")
        pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype="<u2").reshape(28, 40, 3)
        indexes = (3, 1, 3, 2)
        expected = pixels[2:5, 4:11, np.asarray(indexes) - 1].transpose(2, 0, 1)
        with cp.cuda.Stream(non_blocking=True) as stream:
            storage = cp.full((4, 3, 9), 883, dtype=cp.uint16)
            with Jpeg2000Source(path) as source:
                pending = source.read_device_into_nvimagecodec(
                    storage[:, :, :7], window=_WindowValue(4, 2, 7, 3), stream=stream, indexes=indexes,
                )
            with pending:
                pending.wait()
                receipt = pending.explain()
                self.assertEqual(receipt["intermediate_bytes"], 3 * 3 * 7 * 2)
                self.assertEqual(receipt["band_map_upload_bytes"], 4 * len(indexes))
            np.testing.assert_array_equal(storage[:, :, :7].get(), expected, strict=True)
            np.testing.assert_array_equal(storage[:, :, 7:].get(), 883)
            permutation = (3, 1, 2)
            expected = pixels[2:5, 4:11, np.asarray(permutation) - 1].transpose(2, 0, 1)
            with cugeo.raster.open(path) as reader:
                actual, receipt = reader.read(indexes=permutation, window=_WindowValue(4, 2, 7, 3),
                                              backend="nvimagecodec", stream=stream, return_receipt=True)
                converted = cp.full((len(indexes), 3, 9), -1, dtype=cp.float32)
                destination = converted[:, :, :7]
                self.assertIs(reader.read(
                    indexes=indexes, window=_WindowValue(4, 2, 7, 3), out=destination,
                    backend="nvimagecodec", stream=stream,
                ), destination)
            self.assertEqual(receipt.codec, "nvimagecodec/nvjpeg2000")
            np.testing.assert_array_equal(actual.get(), expected, strict=True)
            converted_expected = pixels[2:5, 4:11, np.asarray(indexes) - 1].transpose(2, 0, 1).astype(np.float32)
            np.testing.assert_array_equal(destination.get(), converted_expected, strict=True)
            np.testing.assert_array_equal(converted[:, :, 7:].get(), -1)

    @classmethod
    def setUpClass(cls):
        import cupy
        cls.cp = cupy

    def test_converted_allocated_supplied_pending_and_retained_chips(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        cp = self.cp
        windows = (_WindowValue(0, 0, 4, 4), _WindowValue(2, 3, 4, 4), _WindowValue(0, 0, 4, 4))
        source = np.stack([oracle(window.flatten()) for window in windows])
        for dtype in TYPES:
            expected = np.array([converted(float(v), dtype) for v in source.ravel()], dtype=dtype).reshape(source.shape)
            with self.subTest(dtype=dtype), self.native_pool() as pool, cp.cuda.Stream(non_blocking=True) as stream:
                with stream:
                    reader = cugeo.raster.open(FIXTURE)
                    allocated, receipt = reader.read_many(windows, out_dtype=dtype, stream=stream,
                        jpeg2000_pool=pool, return_receipt=True)
                    np.testing.assert_array_equal(cp.asnumpy(allocated), expected, strict=True)
                    self.assertEqual(receipt.output_bytes, expected.nbytes)
                    self.assertEqual(receipt.conversion_bytes, 0 if dtype == "uint8" else expected.nbytes)
                    backing = cp.full((4, *expected.shape[1:]), 93, dtype=dtype)
                    output = backing[:3]
                    pending = reader.submit_many(windows, out=output, out_dtype="float16", stream=stream,
                        jpeg2000_pool=pool)
                    self.assertIsNotNone(pending)
                    reader.close()
                    try:
                        actual, _ = pending.complete()
                        self.assertIs(actual, output)
                        np.testing.assert_array_equal(cp.asnumpy(actual), expected, strict=True)
                        np.testing.assert_array_equal(cp.asnumpy(backing[3]), 93)
                    finally:
                        pending.close()
                    with cugeo.raster.open(FIXTURE) as chips:
                        iterator = chips.iter_chips(16, batch_size=3, out_dtype=dtype,
                            stream=stream, jpeg2000_pool=pool)
                        first = next(iterator)
                        retained = cp.asnumpy(first.data)
                        self.assertGreaterEqual(first.receipt.iterator_output_retained_bytes, first.data.data.mem.size)
                        for batch in (first, *tuple(iterator)):
                            for index, window in enumerate(batch.windows):
                                raw = oracle(window.flatten())
                                expected_chip = np.array([converted(float(v), dtype) for v in raw.ravel()],
                                    dtype=dtype).reshape(raw.shape)
                                np.testing.assert_array_equal(cp.asnumpy(batch.data[index]), expected_chip, strict=True)
                        np.testing.assert_array_equal(cp.asnumpy(first.data), retained, strict=True)

    def test_queued_conversion_finishes_after_reader_and_catalog_close(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES
        from python_tests.test_jpeg2000_masks_cuda import FACTS, reference
        from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader

        cp = self.cp
        for name in ("raw_u8_c1", "safe_zero"):
            fact = FACTS[name]
            pixels = reference(fact, 0)[0][0]
            for dtype in TYPES:
                expected = np.array([converted(float(v), dtype) for v in pixels.ravel()], dtype=dtype).reshape(pixels.shape)
                step = 1 if dtype == fact["dtype"] else 2
                with self.subTest(source=name, dtype=dtype), self.native_pool() as pool, cp.cuda.Stream(non_blocking=True) as stream:
                    with stream:
                        backing = cp.full((pixels.shape[0], pixels.shape[1] * step + 2), 93, dtype=dtype)
                        output = backing[:, 1:1 + pixels.shape[1] * step:step]
                        reader = open_reader(fact)
                        pending = reader.submit(out=output, out_dtype="float16", stream=stream,
                            decoder_slots=1, jpeg2000_pool=pool)
                        self.assertIsNotNone(pending)
                        reader.close()
                    try:
                        actual, receipt = pending.complete()
                        self.assertIs(actual, output)
                        self.assertTrue(pending.query())
                        np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)
                        self.assertEqual(receipt.output_bytes, expected.nbytes)
                        self.assertEqual(receipt.hidden_copy_bytes, 0 if step == 1 else expected.nbytes)
                    finally:
                        pending.close()
                    canary = cp.asnumpy(backing)
                    canary[:, 1:1 + pixels.shape[1] * step:step] = 93
                    np.testing.assert_array_equal(canary, 93)

    def test_queued_completion_waits_for_conversion_and_retains_scratch(self):
        import ctypes as ct
        import gc
        import threading
        from cugeo.raster.io import _masks_cuda as bridge
        from python_tests.cuda_stream_gate import StreamGate

        cp = self.cp
        pixels = np.fromfile(FIXTURE.parent / "raw_u8_c1.oracle.bip", dtype="uint8").reshape(24, 32)
        with self.native_pool() as pool, cp.cuda.Stream(non_blocking=True) as stream:
            with stream:
                reader = cugeo.raster.open(FIXTURE.parent / "raw_u8_c1.j2k")
                output = cp.full(pixels.shape, 93, dtype="float64")
                spare = cp.full(pixels.shape, 93, dtype="float64")
            with reader.submit(out=output, stream=stream, decoder_slots=1, jpeg2000_pool=pool) as warm:
                warm.complete()
            entered = threading.Event()
            completed = threading.Event()
            gates, sources = [], []
            finish = bridge.finish_pixels
            def gated(sampled, *args, **options):
                gates.append(StreamGate(ct.CDLL("libcudart.so.13"), bridge.cuda_driver.driver(),
                    options["stream"], context=options["context"], timeout=20))
                sources.append(weakref.ref(sampled.owner))
                execution = finish(sampled, *args, **options)
                entered.set()
                return execution
            pending = None
            observer = None
            observed = []
            try:
                with mock.patch.object(bridge, "finish_pixels", gated):
                    pending = reader.submit(out=output, stream=stream, decoder_slots=1, jpeg2000_pool=pool)
                    self.assertTrue(entered.wait(10), "conversion was not submitted")
                    self.assertFalse(pending.query(), "pending completed ahead of conversion")
                    def observe():
                        try:
                            observed.append(pending.complete()[0])
                        finally:
                            completed.set()
                    observer = threading.Thread(target=observe)
                    observer.start()
                    self.assertFalse(completed.wait(.1), "complete returned ahead of conversion")
                    self.assertIsNone(reader.submit(out=spare, stream=stream, decoder_slots=1,
                        jpeg2000_pool=pool))
                    gc.collect()
                    self.assertTrue(all(source() is not None for source in sources))
                    self.assertTrue(gates[0].claim(), "conversion gate timed out")
                    gates[0].open()
                    reader.close()
                    actual, receipt = pending.complete()
                    self.assertIs(actual, output)
                    self.assertGreaterEqual(receipt.intermediate_device_capacity_bytes, pixels.nbytes)
                    self.assertGreaterEqual(receipt.intermediate_device_allocation_count, 1)
                    self.assertGreaterEqual(receipt.wait_count, 2)
                    self.assertEqual(receipt.hidden_copy_bytes, output.nbytes)
                    np.testing.assert_array_equal(cp.asnumpy(output), pixels)
                    np.testing.assert_array_equal(cp.asnumpy(spare), 93)
            finally:
                for gate in gates:
                    gate.open()
                for gate in gates:
                    gate.close()
                if observer is not None:
                    observer.join(10)
                    self.assertFalse(observer.is_alive())
                if pending is not None:
                    pending.close()
                reader.close()
            self.assertEqual(len(observed), 1)
            self.assertIs(observed[0], output)

    def test_public_compressed_snapshot_limit_keeps_generic_buffer_error(self):
        from cugeo.raster import errors
        cp = self.cp
        with self.native_pool() as pool, cp.cuda.Stream(non_blocking=True) as stream:
            output = cp.full((1, 4, 4, 4), 93, dtype=cp.uint8)
            with cugeo.raster.open(FIXTURE) as dataset:
                with self.assertRaises(errors.CugeoRasterError) as caught:
                    dataset.read_many((cugeo.raster.windows.Window(0, 0, 4, 4),), out=output,
                                      stream=stream, jpeg2000_pool=pool, max_compressed_bytes=1)
            self.assertIs(type(caught.exception), errors.CugeoRasterError)
            self.assertEqual(caught.exception.code, 3)
            self.assertEqual(caught.exception.context["operation"], "dataset.read")
            np.testing.assert_array_equal(output.get(), np.full((1, 4, 4, 4), 93, dtype=np.uint8))

    @contextlib.contextmanager
    def native_pool(self, *, lanes="auto", capacity=16 << 20, arena_capacity_bytes=None):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        with contextlib.ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=capacity,
                record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20,
                record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context,
                device_resource=device, pinned_resource=pinned, decoder_lanes=lanes,
                arena_capacity_bytes=arena_capacity_bytes))
            yield pool

    def test_configured_lane_ceiling_is_captured_and_useful_lanes_can_grow(self):
        from cugeo.raster import _core
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host")
        pool = Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned, decoder_lanes=2)
        source = Jpeg2000Source(FIXTURE)
        pending = None
        windows = ((0,0,4,4), (64,48,4,4))
        pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98,130,4)
        expected = np.stack([pixels[y:y+h,x:x+w] for x,y,w,h in windows]).transpose(0, 3, 1, 2)
        try:
            with self.cp.cuda.Stream(non_blocking=True) as stream:
                first = self.cp.empty((1,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                output = self.cp.empty((2,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                untouched = self.cp.full(output.shape, 0xa5, dtype=self.cp.uint8)
                arguments = dict(context=context, stream=stream, max_compressed_bytes=1 << 20, pool=pool)
                receipt = source.read_many_device_into(first, tuple(cugeo.raster.windows.Window(*fields) for fields in windows[:1]), **arguments)
                self.assertEqual(receipt.decoder_lanes, 1)
                np.testing.assert_array_equal(first.get(), expected[:1])
                for ceiling in (1, 3):
                    with self.assertRaisesRegex(TypeError, "decoder_lanes"):
                        source.submit_many_device_into(untouched, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), decoder_lanes=ceiling, **arguments)
                    np.testing.assert_array_equal(untouched.get(), np.full(untouched.shape, 0xa5, dtype=np.uint8))
                receipt = source.read_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments)
                self.assertEqual(receipt.decoder_lanes, 2)
                np.testing.assert_array_equal(output.get(), expected)
                self.assertEqual(receipt.native_capacity_bytes, 64 << 20)
                pending = source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments)
                with self.assertRaisesRegex(TypeError, "decoder_lanes"):
                    source.submit_many_device_into(untouched, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), decoder_lanes=3, **arguments)
                values, receipt = pending.complete()
                np.testing.assert_array_equal(values.get(), expected)
                self.assertEqual(receipt.decoder_lanes, 2)
                self.assertEqual(device.info().hard_capacity_bytes, 64 << 20)
                np.testing.assert_array_equal(untouched.get(), np.full(untouched.shape, 0xa5, dtype=np.uint8))
        finally:
            if pending is not None: pending.close()
            source.close()
            pool.close()
            device.close()
            pinned.close()

    def test_capacity_refusal_preserves_pool_without_submission_or_output_writes(self):
        import gc
        import ctypes as ct
        from cugeo.raster import _core
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=1, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=32, record_capacity=128, residency="pinned-host")
        other = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=64 << 20, record_capacity=128)
        pool = Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned, decoder_lanes=2)
        source = Jpeg2000Source(FIXTURE)
        references = weakref.ref(device), weakref.ref(pinned)
        try:
            with self.cp.cuda.Stream(non_blocking=True) as stream:
                output = self.cp.full((1, 4, 4, 4), 0xa5, dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                arguments = dict(context=context, stream=stream, max_compressed_bytes=1 << 20, pool=pool)
                windows = ((0, 0, 4, 4),)
                # Two banks of even a single 4*4*4 ROI require 128 device
                # bytes before any SDK work; lane/tile alternatives cannot fit 1.
                original = _core._lib().cugeo_raster_jpeg2000_pool_submit_many_device_v1
                observations = []
                def submit(*args):
                    status = original(*args)
                    observations.append((status, args[6]._obj.value))
                    return status
                with mock.patch.object(_core._lib(), "cugeo_raster_jpeg2000_pool_submit_many_device_v1", side_effect=submit):
                    with self.assertRaises(_core.CugeoRasterError) as full:
                        source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows),
                            **arguments)
                self.assertEqual(full.exception.code, 8)
                self.assertTrue(observations)
                self.assertTrue(all(status == 8 and handle is None for status, handle in observations))
                np.testing.assert_array_equal(output.get(), np.full(output.shape, 0xa5, dtype=np.uint8))
                self.assertEqual(device.info().current_bytes, 0)
                with self.assertRaises(_core.CugeoRasterError) as conflict:
                    source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows),
                        device_resource=other, pinned_resource=pinned,
                        **{key: value for key, value in arguments.items() if key != "pool"})
                self.assertEqual(conflict.exception.code, 1)
                del device, pinned
                gc.collect()
                self.assertTrue(all(ref() is not None for ref in references))
                with self.assertRaises(_core.CugeoRasterError) as inherited:
                    source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments)
                self.assertEqual(inherited.exception.code, 8)
                np.testing.assert_array_equal(output.get(), np.full(output.shape, 0xa5, dtype=np.uint8))
        finally:
            source.close()
            pool.close()
            other.close()
            if "device" in locals(): device.close()
            if "pinned" in locals(): pinned.close()

    def test_wait_releases_lifecycle_locks_and_source_close_preserves_live_pendings(self):
        import threading
        from cugeo.raster import _core
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context, _CudaContext
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host")
        pool = Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned, decoder_lanes=2)
        source = Jpeg2000Source(FIXTURE)
        windows = ((0, 0, 4, 4),)
        expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)[None, :4, :4].transpose(0, 3, 1, 2)
        waiting, release_controller = threading.Event(), threading.Event()
        owners, failures = [], []
        reader = None
        with self.cp.cuda.Stream(non_blocking=True) as stream:
            outputs = [self.cp.full((1,4,4,4), 0xa5, dtype=self.cp.uint8).transpose(0, 3, 1, 2) for _ in range(3)]
            arguments = dict(context=context, stream=stream, max_compressed_bytes=1 << 20, pool=pool)
            def rescue():
                release_controller.wait(60)
                with _CudaContext(context):
                    for owner in owners:
                        owner.close()
            controller = threading.Thread(target=rescue)
            try:
                owners.append(source.submit_many_device_into(outputs[0], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments))
                owners.append(source.submit_many_device_into(outputs[1], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments))
                controller.start()
                library = _core._lib()
                wait_name = "cugeo_raster_jpeg2000_batch_availability_wait_v1" if hasattr(library, "cugeo_raster_jpeg2000_batch_availability_wait_v1") else "cugeo_raster_jpeg2000_source_read_many_device_v1"
                original = getattr(library, wait_name)
                def wait(*args):
                    waiting.set()
                    return original(*args)
                def read():
                    try:
                        with _CudaContext(context), stream:
                            source.read_many_device_into(outputs[2], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), **arguments)
                    except BaseException as error:
                        failures.append(error)
                with mock.patch.object(library, wait_name, side_effect=wait):
                    reader = threading.Thread(target=read)
                    reader.start()
                    if not waiting.wait(60):
                        self.fail("reader did not reach an availability wait")
                    acquired = []
                    try:
                        for owner in (source, device, pinned):
                            lock = owner._lifecycle_lock
                            self.assertTrue(lock.acquire(blocking=False), "availability wait prevents a pending holder from closing or inspecting its owners")
                            acquired.append(lock)
                    finally:
                        for lock in reversed(acquired): lock.release()
                    self.assertGreater(device.info().current_bytes, 0)
                    source.close()
                    with self.assertRaises(_core.CugeoRasterError) as retained:
                        device.close()
                    self.assertEqual(retained.exception.code, 3)
                    for owner in owners:
                        values, _ = owner.complete()
                        np.testing.assert_array_equal(values.get(), expected)
                    reader.join(60)
                    self.assertFalse(reader.is_alive(), "availability wake did not release the reader")
                    self.assertEqual(len(failures), 1)
                    self.assertIsInstance(failures[0], ValueError)
                    self.assertTrue(source.closed)
                    np.testing.assert_array_equal(outputs[2].get(), np.full(outputs[2].shape, 0xa5, dtype=np.uint8))
            finally:
                release_controller.set()
                if controller.ident is not None: controller.join()
                for owner in owners: owner.close()
                if reader is not None: reader.join()
                source.close()
                pool.close()
                failures.clear()
                device.close()
                pinned.close()

    def test_rejected_pair_then_accepted_pair_omission_and_caller_drop(self):
        import gc
        from cugeo.raster import _core
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        def pair():
            return (MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                        capacity_bytes=64 << 20, record_capacity=128),
                    MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                        capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
        rejected, accepted = pair(), pair()
        references = [weakref.ref(r) for r in accepted]
        pool = Jpeg2000Pool.create(context=context, device_resource=accepted[0], pinned_resource=accepted[1], decoder_lanes=2)
        source = Jpeg2000Source(FIXTURE)
        pending = None
        try:
            with self.cp.cuda.Stream(non_blocking=True) as stream:
                output = self.cp.full((1, 4, 4, 4), 0xa5, dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                arguments = dict(context=context, stream=stream, max_compressed_bytes=1 << 20)
                windows = ((0, 0, 4, 4),)
                with self.assertRaisesRegex(TypeError, "native_capacity_bytes"):
                    source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), native_capacity_bytes=1,
                        device_resource=rejected[0], pinned_resource=rejected[1], **arguments)
                np.testing.assert_array_equal(output.get(), np.full(output.shape, 0xa5, dtype=np.uint8))
                pending = source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), pool=pool, **arguments)
                values, _ = pending.complete()
                expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)[None, :4, :4].transpose(0, 3, 1, 2)
                np.testing.assert_array_equal(values.get(), expected)
                # The Pool retains its immutable pair after caller resource wrappers drop.
                del accepted
                gc.collect()
                self.assertTrue(all(r() is not None for r in references))
                pending = source.submit_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in windows), pool=pool, **arguments)
                source.close()
                values, receipt = pending.complete()
                np.testing.assert_array_equal(values.get(), expected)
                self.assertEqual(receipt.native_capacity_bytes, 64 << 20)
        finally:
            if pending is not None:
                pending.close()
            source.close()
            pool.close()
            for resource in rejected:
                resource.close()
            if "accepted" in locals():
                for resource in accepted:
                    resource.close()

    def test_inherited_source_close_and_adoption_reject_before_native_cleanup(self):
        import ctypes as ct
        from cugeo.raster import _core
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source
        source = Jpeg2000Source(FIXTURE)
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        self.cp.cuda.runtime.free(0)
        with self.cp.cuda.Stream(non_blocking=True) as stream:
            output = self.cp.empty((1,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
            context = _current_cuda_context()
            stream_pointer = stream.ptr
            source.read_many_device_into(output, tuple(cugeo.raster.windows.Window(*fields) for fields in ((0,0,4,4),)),
                context=context, stream=stream, max_compressed_bytes=1 << 20)
            inherited_output = types.SimpleNamespace(
                __cuda_array_interface__=dict(output.__cuda_array_interface__))
        try:
            for mode in ("close", "adopt", "read", "release"):
                child = os.fork()
                if child == 0:
                    try:
                        handle = ct.c_void_p(source._source.value)
                        if mode == "read":
                            try:
                                with mock.patch.object(_core, "_lib", side_effect=AssertionError("native queried before creator refusal")):
                                    source.read_many_device_into(inherited_output, tuple(cugeo.raster.windows.Window(*fields) for fields in ((0,0,4,4),)),  context=context, stream=stream_pointer, max_compressed_bytes=1 << 20)
                            except _core.CugeoRasterError as error:
                                os._exit(0 if error.code == 1 else 7)
                            os._exit(8)
                        if mode == "release":
                            _core._lib().cugeo_raster_jpeg2000_source_release(handle)
                            os._exit(6)
                        if mode == "adopt":
                            try:
                                Jpeg2000Source._adopt(handle, str(FIXTURE))
                            except _core.CugeoRasterError as error:
                                os._exit(0 if error.code == 1 and handle.value == source._source.value else 2)
                            os._exit(3)
                        error = _core._error()
                        status = _core._lib().cugeo_raster_jpeg2000_source_close_v1(ct.byref(handle), ct.byref(error))
                        os._exit(0 if status == 1 and handle.value == source._source.value else 4)
                    except BaseException as error:
                        os.write(2, f"{mode}: {type(error).__name__}: {error}\n".encode())
                        os._exit(5)
                _, status = os.waitpid(child, 0)
                self.assertEqual(os.waitstatus_to_exitcode(status), -6 if mode == "release" else 0, "native source creator provenance was lost")
        finally:
            source.close()

    def test_configured_later_wave_failure_preserves_primary_error_and_reuse(self):
        transaction_failure_case("decode", configured=True, dtype="float64")

    def test_decode_capacity_retry_leaves_decoded_bytes_unknown(self):
        import ctypes as ct
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context

        cp = self.cp
        control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        reject_next = control.cugeo_test_decode_allocation
        reject_next.argtypes = [ct.c_size_t]
        reject_next.restype = None
        windows = (cugeo.raster.windows.Window(0, 0, 4, 4),)
        pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
        expected = pixels[:4, :4].transpose(2, 0, 1)[None]
        capacity = 64 << 20
        with contextlib.ExitStack() as owners, cp.cuda.Stream(non_blocking=True) as stream:
            context = _current_cuda_context()
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            device = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=capacity, record_capacity=128,
            ))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20,
                record_capacity=128, residency="pinned-host",
            ))
            pool = owners.enter_context(Jpeg2000Pool.create(
                context=context, device_resource=device, pinned_resource=pinned, decoder_lanes=1,
            ))
            output = cp.empty(expected.shape, dtype=np.uint8)
            options = dict(context=context, stream=stream, max_compressed_bytes=1 << 20, pool=pool)
            reject_next(2 * capacity)
            try:
                retried = source.read_many_device_into(output, windows, **options)
            finally:
                reject_next(0)
            np.testing.assert_array_equal(output.get(), expected)
            self.assertIsNone(retried.decoded_bytes)
            control_receipt = source.read_many_device_into(output, windows, **options)
            np.testing.assert_array_equal(output.get(), expected)
            self.assertIsNotNone(control_receipt.decoded_bytes)
            self.assertGreater(retried.decode_count, control_receipt.decode_count)

    def test_configured_gather_failure_preserves_primary_error_and_reuse(self):
        transaction_failure_case(configured=True, dtype="int16")

    def test_explicit_pair_inheritance_banks_conflicts_and_lifetimes(self):
        from cugeo.raster import _core
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        import gc
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        cp = self.cp
        destroyed, destroy_errors = set(), []
        class ConsumerStream:
            def __init__(self):
                self._pointer = cp.cuda.runtime.streamCreateWithFlags(1)
                self.stream = cp.cuda.ExternalStream(self._pointer)
            @property
            def ptr(self):
                return self._pointer
            def __del__(self):
                try:
                    cp.cuda.runtime.streamDestroy(self._pointer)
                    destroyed.add(self._pointer)
                except BaseException as error:
                    destroy_errors.append(error)
        streams = [ConsumerStream() for _ in range(2)]
        consumer_pointers = {stream.ptr for stream in streams}
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host")
        other = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128)
        windows = ((0, 0, 4, 4), (64, 48, 4, 4))
        pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
        expected = np.stack([pixels[y:y+h, x:x+w] for x,y,w,h in windows]).transpose(0, 3, 1, 2)
        pool = Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned, decoder_lanes=2)
        source = Jpeg2000Source(FIXTURE)
        with streams[0].stream:
            first_output = self.cp.empty((2,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
            third_output = self.cp.empty((2,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
        with streams[1].stream:
            second_output = self.cp.empty((2,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
        outputs = [first_output, second_output, third_output]
        pending = []
        try:
            arguments = dict(context=context, max_compressed_bytes=1 << 20, pool=pool)
            with streams[0].stream:
                first = source.submit_many_device_into(outputs[0], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), stream=streams[0], **arguments)
            pending.append(first)
            with streams[1].stream:
                second = source.submit_many_device_into(outputs[1], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), stream=streams[1], **arguments)
            pending.append(second)
            with streams[0].stream:
                self.assertIsNone(source.submit_many_device_into(outputs[2], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), stream=streams[0], **arguments))
                with self.assertRaises(_core.CugeoRasterError) as conflict:
                    source.submit_many_device_into(outputs[2], tuple(cugeo.raster.windows.Window(*fields) for fields in windows), stream=streams[0],
                        device_resource=other, pinned_resource=pinned,
                        **{key: value for key, value in arguments.items() if key != "pool"})
            self.assertEqual(conflict.exception.code, 1)
            with self.assertRaises(_core.CugeoRasterError) as busy:
                pool.trim()
            self.assertEqual(busy.exception.code, 1)
            stream_refs = [weakref.ref(stream) for stream in streams]
            del streams
            gc.collect()
            self.assertTrue(all(ref() is not None for ref in stream_refs))
            source.close()
            with self.assertRaises(_core.CugeoRasterError) as retained:
                device.close()
            self.assertEqual(retained.exception.code, 3)
            for owner in reversed(pending):
                output, receipt = owner.complete()
                np.testing.assert_array_equal(output.get(), expected)
                self.assertEqual(receipt.accounting_scope, "shared-resource-cumulative-through-observation")
                self.assertEqual(receipt.native_capacity_bytes, 64 << 20)
                self.assertEqual(receipt.effective_pinned_capacity_bytes, 8 << 20)
            self.assertTrue(all(ref() is None for ref in stream_refs), "completed pending retained consumer streams")
            self.assertFalse(destroy_errors)
            self.assertEqual(destroyed, consumer_pointers)
            pool.trim()
            self.assertEqual(device.info().current_bytes, 0)
            self.assertEqual(pinned.info().current_bytes, 0)
        finally:
            for owner in pending:
                owner.close()
            source.close()
            pool.close()
            other.close()
            device.close()
            pinned.close()

    def test_configured_idle_trim_keeps_pair_and_reuses_explicit_pool(self):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host")
        pool = Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned, decoder_lanes=1, arena_capacity_bytes=128)
        windows = ((0, 0, 4, 4),)
        try:
            with cugeo.raster.open(FIXTURE) as dataset, self.cp.cuda.Stream(non_blocking=True) as stream:
                out = self.cp.empty((3,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                receipt = dataset._source.read_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in windows * 3),  context=context, stream=stream,
                    max_compressed_bytes=1 << 20,
                    pool=pool)
                self.assertEqual(receipt.route, "independent-roi")
                self.assertEqual(receipt.decoder_lanes, 1)
                np.testing.assert_array_equal(out.get(), np.stack([oracle(windows[0])] * 3))
                pool.trim()
                self.assertEqual(device.info().current_bytes, 0)
                self.assertEqual(pinned.info().current_bytes, 0)
                data = self.cp.empty((1,4,4,4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                receipt = dataset._source.read_many_device_into(data, tuple(cugeo.raster.windows.Window(*fields) for fields in windows),  stream=stream,
                    context=context, max_compressed_bytes=1 << 20, pool=pool)
                np.testing.assert_array_equal(data.get()[0], oracle(windows[0]))
                self.assertEqual(receipt.native_capacity_bytes, 64 << 20)
                self.assertEqual(receipt.accounting_scope, "shared-resource-cumulative-through-observation")
        finally:
            pool.close()
            device.close()
            pinned.close()

    def test_gated_gather_failure_drains_before_reuse(self):
        for synchronize in (False, True):
            with self.subTest(synchronize=synchronize):
                transaction_failure_case(synchronize=synchronize)

    def test_earlier_gather_then_later_wave_failure_preserves_primary_and_reuse(self):
        transaction_failure_case("decode")

    def test_unsafe_provisional_gather_cleanup_is_fail_stop(self):
        import signal
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "-c",
            "import resource; resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
            "from python_tests.test_jpeg2000_batch_gpu import transaction_failure_case; "
            "transaction_failure_case(unsafe_cleanup=True)"], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, -signal.SIGABRT, result.stdout + result.stderr)
        self.assertIn("injected unsafe gather drain failure", result.stderr)

    def test_read_without_a_current_context_names_the_cuda_out_remedy(self):
        import ctypes as ct
        import threading
        out = self.cp.full((24, 32, 1), 0xA5, dtype=self.cp.uint8).transpose(2, 0, 1)
        outcome = {}

        def read_on_a_thread_without_a_context():
            driver = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDA_DRIVER", "libcuda.so.1"))
            outcome["init"] = driver.cuInit(0)
            current = ct.c_void_p()
            outcome["lookup"] = driver.cuCtxGetCurrent(ct.byref(current))
            outcome["current"] = current.value
            if outcome["init"] or outcome["lookup"] or current.value:
                return
            try:
                with cugeo.raster.open(FIXTURE.parent / "raw_u8_c1.j2k") as dataset:
                    dataset.read(out=out)
            except BaseException as error:
                outcome["error"] = error

        thread = threading.Thread(target=read_on_a_thread_without_a_context)
        thread.start()
        thread.join()
        self.assertEqual((outcome["init"], outcome["lookup"], outcome["current"]), (0, 0, None))
        self.assertIsInstance(outcome.get("error"), cugeo.raster.CugeoRasterError)
        self.assertEqual(
            str(outcome["error"]),
            "no CUDA context is current; allocate CUDA out before calling read()",
        )
        self.assertTrue(bool(self.cp.all(out == 0xA5)))

    def test_ordinary_scalar_bindings_match_gdal_across_source_types(self):
        cases = (("raw_u8_c1.j2k", (24, 32, 1), np.uint8),
                 ("geojp2_u16_c3.jp2", (28, 40, 3), np.uint16),
                 ("raw_u8_c1.j2k", (24, 32, 1), np.uint8),
                 ("raw_u8_c4_tiled.j2k", (98, 130, 4), np.uint8))
        for name, shape, dtype in cases:
            path = FIXTURE.parent / name
            expected = np.fromfile(path.with_suffix(".oracle.bip"), dtype=dtype).reshape(shape).transpose(2, 0, 1)
            with self.subTest(source=name), self.cp.cuda.Stream(non_blocking=True) as stream:
                out = self.cp.empty(shape, dtype=dtype).transpose(2, 0, 1)
                with cugeo.raster.open(path) as dataset:
                    result = dataset.read(out=out,  backend="nvjpeg2k", stream=stream)
                    self.assertIs(result, out)
                np.testing.assert_array_equal(result.get(), expected)

    def test_submission_failure_drains_releases_then_grows_with_gdal_pixels(self):
        import ctypes as ct
        from cugeo.raster import _core
        control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_decode_failure_after.restype = None
        control.cugeo_test_successful_decodes.argtypes = []
        control.cugeo_test_successful_decodes.restype = ct.c_uint
        pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
        windows = ((0, 0, 4, 4), (64, 48, 4, 4), (0, 48, 4, 4))
        expected = np.stack([pixels[y:y+h, x:x+w] for x, y, w, h in windows]).transpose(0, 3, 1, 2)
        with cugeo.raster.open(FIXTURE) as dataset, self.native_pool(lanes=3) as pool:
            warm, warmed = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows[:1]), jpeg2000_pool=pool, return_receipt=True)
            np.testing.assert_array_equal(warm.get(), expected[:1])
            library = _core._lib()
            submit = library.cugeo_raster_jpeg2000_pool_submit_many_device_v1
            returned = []
            def observe(*args):
                ct.cast(args[6], ct.POINTER(ct.c_void_p))[0] = 1
                result = submit(*args)
                returned.append((result, ct.cast(args[6], ct.POINTER(ct.c_void_p))[0]))
                return result
            control.cugeo_test_decode_failure_after(2)
            try:
                with mock.patch.object(library, "cugeo_raster_jpeg2000_pool_submit_many_device_v1", observe):
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows[:2]), jpeg2000_pool=pool)
                self.assertEqual(caught.exception.code, 4)
                self.assertEqual(returned, [(4, None)])
                self.assertGreater(control.cugeo_test_successful_decodes(), 0)
            finally:
                control.cugeo_test_decode_failure_after(0)
            # Ordinary growth needs the failed submission's native claims returned.
            try:
                grown, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), jpeg2000_pool=pool, return_receipt=True)
            except cugeo.raster.CugeoRasterError as error:
                self.fail(f"same-source growth after drained failure must succeed: code {error.code}")
            self.assertGreater(receipt.decoder_lanes, warmed.decoder_lanes)
            np.testing.assert_array_equal(grown.get(), expected)

    def test_ordinary_cuda_batch_uses_the_selected_pool_arena(self):
        window = _WindowValue(0, 0, 4, 4)
        expected = oracle(window.flatten())[None, ...]
        arena_capacity = 4 << 20
        output = self.cp.full(expected.shape, 0xA5, dtype=self.cp.uint8)

        def reject_allocation(_):
            self.fail("a rejected batch must leave output unallocated")

        with cugeo.raster.open(FIXTURE) as dataset, self.native_pool(
            arena_capacity_bytes=arena_capacity
        ) as pool:
            with self.cp.cuda.using_allocator(reject_allocation):
                with self.assertRaisesRegex(ValueError, "arena_capacity_bytes.*jpeg2000_pool"):
                    dataset.read_many((window,), jpeg2000_pool=pool, memory_budget_bytes=arena_capacity)
            with self.assertRaisesRegex(ValueError, "arena_capacity_bytes.*jpeg2000_pool"):
                dataset.read_many((window,), out=output, jpeg2000_pool=pool, memory_budget_bytes=arena_capacity)
            np.testing.assert_array_equal(output.get(), 0xA5)
            output, receipt = dataset.read_many((window,), jpeg2000_pool=pool, return_receipt=True)
            np.testing.assert_array_equal(output.get(), expected)
            self.assertLessEqual(receipt.arena_bytes, arena_capacity)

    def test_persistent_tile_lanes_edges_layouts_and_waves(self):
        windows = ((0, 0, 2, 2), (64, 0, 2, 2), (128, 0, 2, 2),
                   (0, 48, 2, 2), (64, 48, 2, 2), (128, 96, 2, 2))
        for layout in ("bsq", "bip"):
            with self.subTest(layout=layout), cugeo.raster.open(FIXTURE) as dataset, self.native_pool(lanes=2) as pool:
                receipts = []
                out = (self.cp.empty((len(windows), 4, 2, 2), dtype=self.cp.uint8)
                    if layout == "bsq" else self.cp.empty((len(windows), 2, 2, 4), dtype=self.cp.uint8).transpose(0, 3, 1, 2))
                for _ in range(4):
                    data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out=out, jpeg2000_pool=pool, return_receipt=True)
                    self.assertIs(data, out)
                    np.testing.assert_array_equal(data.get(), np.stack([oracle(window) for window in windows]))
                    receipts.append(receipt)
                self.assertEqual(receipts[0].wave_count, 3)
                self.assertEqual(receipts[0].blocking_wait_count, 3)
                self.assertEqual(receipts[0].requested_bytes, len(windows) * 4 * 2 * 2)
                decoded = sum(min(64, 130 - x) * min(48, 98 - y) * 4 for x, y, _, _ in windows)
                self.assertEqual(receipts[0].decoded_bytes, decoded)
                self.assertEqual(receipts[0].output_bytes, receipts[0].requested_bytes)
                self.assertIsNone(receipts[0].iterator_budget_bytes)
                self.assertEqual(receipts[0].storage_read_bytes, FIXTURE.stat().st_size)
                self.assertEqual(receipts[1].storage_read_bytes, 0)
                self.assertTrue(receipts[2].decoder_reused)
                self.assertTrue(receipts[2].lanes_reused)
                self.assertEqual(receipts[2].device_allocation_calls, receipts[3].device_allocation_calls)

    def test_selected_tile_and_roi_batches_reuse_map_and_retain_outputs(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        cp = self.cp
        for path, dtype, source_shape in (
            (FIXTURE, np.dtype("uint8"), (98, 130, 4)),
            (pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2"), np.dtype("<u2"), (28, 40, 3)),
        ):
            full = np.fromfile(path.with_suffix(".oracle.bip"), dtype=dtype).reshape(source_shape)
            self.assertFalse(np.array_equal(full[:, :, 0], full[:, :, -1]))
            components = full.shape[2]
            indexes = (components, 1, components, 2, 1)
            for route in ("tile-reuse", "independent-roi"):
                if route == "independent-roi" and path != FIXTURE:
                    continue
                regions = (
                    ((60, 2, 7, 3), (9, 7, 7, 3)) if route == "independent-roi"
                    else ((3, 2, 7, 3), (9, 7, 7, 3))
                )
                windows = tuple(_WindowValue(*region) for region in regions)
                expected = np.stack([
                    full[y:y + h, x:x + w, np.array(indexes) - 1].transpose(2, 0, 1)
                    for x, y, w, h in regions
                ])
                with (
                    self.subTest(dtype=dtype, route=route),
                    self.native_pool(lanes=1, capacity=64 << 20) as pool,
                    cp.cuda.Stream(non_blocking=True) as stream,
                    contextlib.ExitStack() as pendings,
                ):
                    first_backing = cp.full((2, 5, 3, 11), 79, dtype=dtype)
                    first_out = first_backing[:, :, :, :7]
                    second_backing = cp.full((2, 3, 10, 5), 93, dtype=dtype)
                    second_out = second_backing[:, :, :7, :].transpose(0, 3, 1, 2)
                    with Jpeg2000Source(path) as source:
                        info = source.info
                        options = dict(
                            context=cp.cuda.driver.ctxGetCurrent(), stream=stream,
                            max_compressed_bytes=path.stat().st_size, pool=pool, indexes=indexes,
                        )
                        first = pendings.enter_context(source.submit_many_device_into(first_out, windows, **options))
                        second = pendings.enter_context(source.submit_many_device_into(second_out, windows, **options))
                    second_data, second_receipt = second.complete()
                    first_data, first_receipt = first.complete()
                    self.assertIs(first_data, first_out)
                    self.assertIs(second_data, second_out)
                    np.testing.assert_array_equal(first_data.get(), expected, strict=True)
                    np.testing.assert_array_equal(second_data.get(), expected, strict=True)
                    np.testing.assert_array_equal(first_backing[:, :, :, 7:].get(), 79)
                    np.testing.assert_array_equal(second_backing[:, :, 7:, :].get(), 93)
                    self.assertEqual(first_receipt.route, route)
                    self.assertEqual(first_receipt.requested_bytes, expected.nbytes)
                    self.assertEqual(first_receipt.host_to_device_bytes, 2 * 16 + 4 * len(indexes))
                    self.assertEqual(second_receipt.host_to_device_bytes, 2 * 16)
                    mapping_bytes = 2 * len(windows) * 16 + 4 * len(indexes)
                    self.assertEqual(first_receipt.mapping_bytes, mapping_bytes)
                    self.assertEqual(second_receipt.mapping_bytes, mapping_bytes)
                    decoded = (
                        min(info.tile_width, info.width) * min(info.tile_height, info.height)
                        if route == "tile-reuse" else 2 * 7 * 3
                    ) * components * dtype.itemsize
                    self.assertEqual(first_receipt.decoded_bytes, decoded)
                    self.assertEqual(second_receipt.decoded_bytes, decoded)
                    first_out[0, 0, 0, 0] = (int(expected[0, 0, 0, 0]) + 1) % (1 << (8 * dtype.itemsize))
                    self.assertEqual(first_out[0, 2, 0, 0].get(), expected[0, 2, 0, 0])
                    self.assertEqual(second_out[0, 0, 0, 0].get(), expected[0, 0, 0, 0])

    def test_disjoint_pitched_batches_share_one_allocation(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        windows = (_WindowValue(3, 2, 7, 3), _WindowValue(60, 2, 7, 3))
        index_sets = ((4, 1, 4, 2, 1), (1, 4, 1, 2, 4))
        expected = np.stack([oracle(window.flatten()) for window in windows])
        cp = self.cp
        with (
            self.native_pool(lanes=1, capacity=64 << 20) as pool,
            cp.cuda.Stream(non_blocking=True) as stream,
            contextlib.ExitStack() as pending,
        ):
            backing = cp.full((2, 5, 3, 18), 79, dtype=cp.uint8)
            outputs = (backing[..., :7], backing[..., 9:16])
            with Jpeg2000Source(FIXTURE) as source:
                options = dict(
                    context=cp.cuda.driver.ctxGetCurrent(), stream=stream,
                    max_compressed_bytes=FIXTURE.stat().st_size, pool=pool,
                )
                reads = [
                    pending.enter_context(source.submit_many_device_into(
                        out, windows, indexes=indexes, **options,
                    ))
                    for out, indexes in zip(outputs, index_sets, strict=True)
                ]
            for read, out, indexes in zip(reads, outputs, index_sets, strict=True):
                data, _ = read.complete()
                self.assertIs(data, out)
                np.testing.assert_array_equal(data.get(), expected[:, np.array(indexes) - 1], strict=True)
            np.testing.assert_array_equal(backing[..., 7:9].get(), 79)
            np.testing.assert_array_equal(backing[..., 16:].get(), 79)

    def test_uint16_multicomponent_batches_match_gdal_fixture_bytes(self):
        path = pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2")
        pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype="<u2").reshape(28, 40, 3)
        windows = ((0, 0, 4, 3), (30, 20, 4, 3), (36, 25, 4, 3))
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES
        for dtype, layout in ((dtype, layout) for dtype in TYPES for layout in ("bsq", "bip")):
            with self.subTest(layout=layout, dtype=dtype), cugeo.raster.open(path) as dataset:
                def output():
                    return (self.cp.empty((len(windows), 3, 3, 4), dtype=dtype)
                        if layout == "bsq" else self.cp.empty((len(windows), 3, 4, 3), dtype=dtype).transpose(0, 3, 1, 2))
                first_out, second_out = output(), output()
                with dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out=first_out) as first:
                    with dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out=second_out) as second:
                        for pending in (first, second):
                            data, receipt = pending.complete()
                            expected = np.stack([pixels[y:y+h, x:x+w] for x, y, w, h in windows]).transpose(0, 3, 1, 2)
                            expected = np.array([converted(float(v), dtype) for v in expected.ravel()], dtype=dtype).reshape(expected.shape)
                            np.testing.assert_array_equal(data.get(), expected, strict=True)
                            self.assertEqual(receipt.decode_count, 1)
                            self.assertEqual(receipt.reused_request_count, 2)

    def test_two_disjoint_pending_batches_busy_and_source_close(self):
        windows = ((0, 0, 4, 4), (64, 48, 4, 4))
        with cugeo.raster.open(FIXTURE) as dataset, self.native_pool(lanes=2, capacity=64 << 20) as pool:
            out = self.cp.empty((2, 4, 4, 4), dtype=self.cp.float64).transpose(0, 3, 1, 2)
            first = dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out=out, jpeg2000_pool=pool)
            try:
                second = dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out_dtype="int16", jpeg2000_pool=pool)
                try:
                    self.assertIsNone(dataset.submit_many(
                        tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out_dtype="int16", jpeg2000_pool=pool))
                    dataset.close()
                    for pending in (second, first):
                        data, _ = pending.complete()
                        np.testing.assert_array_equal(data.get(), np.stack([oracle(window) for window in windows]))
                finally:
                    second.close()
            finally:
                first.close()

    def test_trim_preserves_pending_and_caller_owned_outputs(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source
        from cugeo.raster.cuda import Jpeg2000Pool

        window = (62, 46, 4, 4)
        with self.cp.cuda.Stream(non_blocking=True) as stream, Jpeg2000Pool.lookup_default() as pool:
            with Jpeg2000Source(FIXTURE) as source:
                pool.trim()
                out = self.cp.empty((1, 4, 4, 4), dtype=self.cp.uint8).transpose(0, 3, 1, 2)
                pending = source.submit_many_device_into(
                    out, tuple(cugeo.raster.windows.Window(*fields) for fields in (window,)),  stream=stream.ptr,
                    context=self.cp.cuda.driver.ctxGetCurrent(),
                    max_compressed_bytes=FIXTURE.stat().st_size,
                )
                try:
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as failure:
                        pool.trim()
                    self.assertEqual(failure.exception.code, 1)
                    result, _ = pending.complete()
                    self.assertIs(result, out)
                finally:
                    pending.close()
                pool.trim()
            np.testing.assert_array_equal(out.get()[0], oracle(window))

    def test_roi_route_and_pool_geometry_growth(self):
        with cugeo.raster.open(FIXTURE) as dataset, self.native_pool(lanes=1) as pool:
            for windows in (((0, 0, 8, 4),), ((62, 46, 8, 4),), ((62, 46, 8, 12),), ((60, 45, 20, 3),), ((20, 45, 100, 3),)):
                data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), jpeg2000_pool=pool, return_receipt=True)
                np.testing.assert_array_equal(data.get(), np.stack([oracle(window) for window in windows]))
                self.assertFalse(receipt.fallback)

    def test_terminal_prefetch_error_releases_backings_while_exception_is_held(self):
        from cugeo.raster import _core
        from cugeo.raster._layout_cuda import CudaLayoutCopy

        owners = []
        allocate = CudaLayoutCopy.allocate_bip
        def capture(plan, **options):
            owner = allocate(plan, **options)
            owners.append(weakref.ref(owner))
            return owner
        library = _core._lib()
        submit = library.cugeo_raster_jpeg2000_pool_submit_many_device_v1
        submitted = []
        def fail_second(*args):
            submitted.append(None)
            if len(submitted) == 2:
                args[-1]._obj.message = b"controlled terminal submit failure"
                return 6
            return submit(*args)
        with cugeo.raster.open(FIXTURE) as dataset, self.native_pool() as pool:
            with mock.patch.object(CudaLayoutCopy, "allocate_bip", capture), mock.patch.object(
                    library, "cugeo_raster_jpeg2000_pool_submit_many_device_v1", fail_second):
                iterator = dataset.iter_chips(8, memory_budget_bytes=32 << 20, jpeg2000_pool=pool)
                held = []
                try:
                    next(iterator)
                except cugeo.raster.CugeoRasterError as error:
                    held.append(error)
                iterator.close()
                self.assertTrue(held)
                self.assertEqual(held[0].code, 6)
                self.assertEqual(str(held[0]), "controlled terminal submit failure")
                retained = sum(ref().info.requested_bytes for ref in owners if ref() is not None)
                print("terminal-exception retained output backing bytes:", retained)
                self.assertEqual(retained, 0)
            data = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in ((0, 0, 4, 4),)))
            np.testing.assert_array_equal(data.get()[0], oracle((0, 0, 4, 4)))

    def test_interleaved_direct_read_preserves_fixed_pool_and_output_envelope(self):
        from cugeo.raster._layout_cuda import CudaLayoutCopy

        owners = []
        allocate = CudaLayoutCopy.allocate_bip
        native = 16 << 20
        budget = 32 << 20

        def capture(plan, **options):
            live = sum(ref().info.requested_bytes for ref in owners if ref() is not None)
            self.assertLessEqual(live + options["capacity_bytes"], budget)
            owner = allocate(plan, **options)
            owners.append(weakref.ref(owner))
            return owner

        with cugeo.raster.open(FIXTURE) as dataset, self.native_pool(capacity=native) as pool:
            with mock.patch.object(CudaLayoutCopy, "allocate_bip", capture):
                iterator = dataset.iter_chips(8, batch_size=48,
                    memory_budget_bytes=budget, jpeg2000_pool=pool)
                try:
                    first = next(iterator)
                    snapshot = first.data.get()
                    with self.cp.cuda.Stream(non_blocking=True) as stream:
                        windows = tuple((x, y, 2, 2) for y in (0, 48, 96) for x in (0, 64, 128))
                        direct, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows),  stream=stream,
                            jpeg2000_pool=pool, return_receipt=True)
                    np.testing.assert_array_equal(direct.get(), np.stack([oracle(w) for w in windows]))
                    self.assertEqual(receipt.native_capacity_bytes, native)
                    self.assertGreater(receipt.native_retained_bytes, 0)
                    self.assertLessEqual(receipt.native_retained_bytes, native)
                    batches = [first, *iterator]
                    for batch in batches:
                        self.assertEqual(batch.receipt.native_capacity_bytes, native)
                        self.assertEqual(batch.receipt.iterator_output_capacity_bytes, budget)
                        for chip, window in zip(batch.data.get(), batch.windows, strict=True):
                            np.testing.assert_array_equal(chip, oracle(window.flatten()))
                    np.testing.assert_array_equal(first.data.get(), snapshot)
                finally:
                    iterator.close()
            pool.trim()
            self.assertEqual(pool.info().device_resource.current_bytes, 0)
            np.testing.assert_array_equal(first.data.get(), snapshot)
            del batches, first, batch, chip
            self.assertFalse(any(ref() is not None for ref in owners))

    def test_iterator_insufficient_positive_budget_has_resource_code(self):
        with cugeo.raster.open(FIXTURE) as dataset:
            for budget in (1, 8 * 8 * 4 - 1):
                with self.subTest(budget=budget), self.assertRaises(cugeo.raster.CugeoRasterError) as failure:
                    next(dataset.iter_chips(8, memory_budget_bytes=budget))
                self.assertEqual(failure.exception.code, 8)

    def test_iterator_output_native_envelopes_and_retained_oracle_pixels(self):
        for path, shape, dtype in ((FIXTURE, (98, 130, 4), np.uint8),
                (pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2"), (28, 40, 3), "<u2")):
            pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype=dtype).reshape(shape)
            for target in (1, 48):
                with self.subTest(path=path, target=target), cugeo.raster.open(path) as dataset, self.native_pool() as pool:
                    dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in ((0, 0, 8, 8),)),  jpeg2000_pool=pool)
                    with self.cp.cuda.Stream(non_blocking=True):
                        iterator = dataset.iter_chips(8, batch_size=target, memory_budget_bytes=32 << 20, jpeg2000_pool=pool)
                        held = next(iterator)
                        snapshot = held.data.get()
                        batches = [held, *iterator]
                        iterator.close()
                    windows = [w.flatten() for batch in batches for w in batch.windows]
                    self.assertEqual(len(windows), len(set(windows)))
                    for batch in batches:
                        self.assertGreater(len(batch.windows), 0)
                        self.assertLessEqual(len(batch.windows), target)
                        receipt = batch.receipt
                        self.assertEqual(receipt.iterator_budget_bytes, 32 << 20)
                        self.assertLessEqual(receipt.iterator_output_retained_bytes, receipt.iterator_output_capacity_bytes)
                        self.assertEqual(receipt.iterator_output_capacity_bytes, 32 << 20)
                        self.assertLessEqual(receipt.native_retained_bytes, receipt.native_capacity_bytes)
                        for chip, (x, y, w, h) in zip(batch.data.get(), map(_WindowValue.flatten, batch.windows), strict=True):
                            np.testing.assert_array_equal(chip, pixels[y:y+h, x:x+w].transpose(2, 0, 1))
                    print("iterator envelope:", path.name, target,
                          "B/O/N/output-peak/native-retained/native-lifetime-peak", 32 << 20,
                          max(b.receipt.iterator_output_capacity_bytes for b in batches),
                          batches[-1].receipt.native_capacity_bytes,
                          max(b.receipt.iterator_output_peak_bytes for b in batches),
                          batches[-1].receipt.native_retained_bytes,
                          max(b.receipt.native_peak_bytes for b in batches))
                    dataset.close()
                    np.testing.assert_array_equal(held.data.get(), snapshot)

    def test_one_tile_spans_deliveries_with_gdal_pixels_and_retained_backing(self):
        from cugeo.raster._layout_cuda import CudaLayoutCopy

        path = pathlib.Path("tests/data/jpeg2000/geojp2_u16_c3.jp2")
        pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype="<u2").reshape(28, 40, 3)
        expected_windows = [(x, y, 4, 4) for y in range(0, 28, 4) for x in range(0, 40, 4)]
        allocate = CudaLayoutCopy.allocate_bip
        owners = []
        def capture(plan, **options):
            owner = allocate(plan, **options)
            owners.append(weakref.ref(owner))
            return owner

        for early in (False, True):
            with self.subTest(early=early), mock.patch.object(CudaLayoutCopy, "allocate_bip", capture):
                with cugeo.raster.open(path) as dataset, self.native_pool() as pool, self.cp.cuda.Stream(non_blocking=True):
                    iterator = dataset.iter_chips(4, batch_size=6, memory_budget_bytes=32 << 20, jpeg2000_pool=pool)
                    self.addCleanup(iterator.close)
                    first = next(iterator)
                    saved = first.data[:1, :, :1, :1]
                    snapshot = saved.get()
                    second = next(iterator)
                    # iter_chips shares a complete physical output/receipt to
                    # reuse one codec tile across consumer deliveries.
                    self.assertIs(first.data.data.mem, second.data.data.mem)
                    self.assertIs(first.receipt, second.receipt)
                    self.assertEqual(first.receipt.decode_count, 1)
                    self.assertGreater(first.receipt.reused_request_count, 0)
                    batches = [first, second] if early else [first, second, *iterator]
                    iterator.close()
                    dataset.close()
                actual = []
                for batch in batches:
                    self.assertLessEqual(len(batch.windows), 6)
                    self.assertGreater(len(batch.windows), 0)
                    self.assertEqual(batch.receipt.iterator_output_retained_bytes,
                                     sum(ref().info.requested_bytes for ref in owners if ref() is not None))
                    for chip, (x, y, w, h) in zip(batch.data.get(), map(_WindowValue.flatten, batch.windows), strict=True):
                        np.testing.assert_array_equal(chip, pixels[y:y+h, x:x+w].transpose(2, 0, 1))
                        actual.append((x, y, w, h))
                self.assertEqual(actual, expected_windows[:len(actual)])
                if not early:
                    self.assertEqual(actual, expected_windows)
                    self.assertEqual([len(b.windows) for b in batches], [6] * 11 + [4])
                del batches, first, second, batch, chip
                np.testing.assert_array_equal(saved.get(), snapshot)
                self.assertGreater(sum(ref().info.requested_bytes for ref in owners if ref() is not None), saved.nbytes)
                del saved
                self.assertFalse(any(ref() is not None for ref in owners))

    def test_early_iterator_exit_releases_both_banks(self):
        with cugeo.raster.open(FIXTURE) as dataset:
            iterator = dataset.iter_chips(8, batch_size=48)
            first = next(iterator)
            expected = first.data.get()
            iterator.close()
            data = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in ((0, 0, 4, 4),)))
            np.testing.assert_array_equal(data.get()[0], oracle((0, 0, 4, 4)))
            np.testing.assert_array_equal(first.data.get(), expected)

    def test_small_tiles_emit_unique_oracle_chips_and_retain_outputs(self):
        path = FIXTURE
        pixels = np.fromfile(path.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)

        def check_batch(batch):
            for window, chip in zip(batch.windows, batch.data.get(), strict=True):
                x, y, width, height = window.flatten()
                expected = pixels[y:y + height, x:x + width].transpose(2, 0, 1)
                np.testing.assert_array_equal(chip, expected)

        with cugeo.raster.open(path) as dataset:
            iterator = dataset.iter_chips((64, 80), batch_size=1)
            first = next(iterator)
            second = next(iterator)
            check_batch(first)
            batches = (first, second, *iterator)
            windows = [window.flatten() for batch in batches for window in batch.windows]
            self.assertEqual(len(windows), len(set(windows)))
            for batch in batches:
                check_batch(batch)

            iterator = dataset.iter_chips((64, 80), batch_size=1)
            retained = next(iterator)
            iterator.close()
            check_batch(retained)

            repeated = ((0, 0, 80, 64), (0, 0, 80, 64))
            data = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in repeated))
            expected = pixels[:64, :80].transpose(2, 0, 1)
            np.testing.assert_array_equal(data.get(), np.stack((expected, expected)))

    def test_misaligned_uint16_output_is_rejected_before_mutation(self):
        backing = self.cp.full(64, 0xA5, dtype=self.cp.uint8)
        interface = dict(backing.__cuda_array_interface__)
        interface.update(shape=(1, 3, 1, 1), typestr="<u2", strides=None,
                         data=(backing.data.ptr + 1, False))
        output = types.SimpleNamespace(__cuda_array_interface__=interface)
        with cugeo.raster.open("tests/data/jpeg2000/geojp2_u16_c3.jp2") as dataset:
            with self.assertRaisesRegex(ValueError, "sample-aligned"):
                dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in ((0, 0, 1, 1),)), out=output)
            self.assertTrue(bool(self.cp.all(backing == 0xA5)))

    def test_ordinary_batches_reject_pool_settings_before_output_mutation(self):
        with cugeo.raster.open(FIXTURE) as dataset:
            out = self.cp.full((1, 4, 4, 4), 0xA5, dtype=self.cp.uint8)
            requests = (_WindowValue(0, 0, 4, 4),)
            for read in (dataset.read_many, dataset.submit_many):
                for name in ("arena_capacity_bytes", "native_capacity_bytes", "decoder_lanes"):
                    with self.subTest(method=read.__name__, option=name):
                        with self.assertRaisesRegex(TypeError, name):
                            read(requests, out=out, **{name: 1})
                for name in ("device_scratch_bytes", "pinned_scratch_bytes"):
                    with self.subTest(method=read.__name__, option=name):
                        with self.assertRaisesRegex(ValueError, name):
                            read(requests, out=out, **{name: 1})
                np.testing.assert_array_equal(out.get(), 0xA5)


@unittest.skipUnless(RUN_GPU, "set CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 with a visible GPU/nvjpeg2k build")
class Jpeg2000SharedPoolGpuTests(unittest.TestCase):
    # Merge tier: one native reservation, actual owner identity, independent C handles.
    def test_output_budget_resolver_shares_only_actual_configured_owner(self):
        import contextlib
        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryAdmission, MemoryResource
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        native = 8 << 20
        budget = 2 * native
        with contextlib.ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=native, record_capacity=32))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=1 << 20,
                record_capacity=16, residency="pinned-host"))
            configured = owners.enter_context(MemoryAdmission(budget, 8))
            impostor = owners.enter_context(MemoryAdmission(budget, 8))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context,
                device_resource=device, pinned_resource=pinned, admission=configured))
            first = owners.enter_context(pool._resolve_output_admission(record_capacity=3))
            second = owners.enter_context(pool._resolve_output_admission(
                budget, record_capacity=3, admission=configured))
            self.assertEqual((configured.info().current_bytes, configured.info().acquired), (native, 1))
            self.assertEqual((pool.info().state_capacity, pool.info().warmed_states), (16, 0))
            self.assertEqual(pool.info().admission_capacity_bytes, budget)
            for amount, admission in [(budget - 1, None), (None, impostor)]:
                with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                    pool._resolve_output_admission(amount, record_capacity=3, admission=admission)
                self.assertEqual(caught.exception.code, 1)
            configured.close()
            first.close()
            lease = owners.enter_context(second.try_admit(native))
            self.assertEqual(second.info().current_bytes, budget)
            self.assertEqual(second.info().acquired, 2)
            lease.close()
            local_pool = owners.enter_context(Jpeg2000Pool.create(
                context=context, device_resource=device, pinned_resource=pinned))
            gates = [owners.enter_context(local_pool._resolve_output_admission(
                budget, record_capacity=3)) for _ in range(2)]
            self.assertIsNone(local_pool.info().admission_capacity_bytes)
            held = owners.enter_context(gates[0].try_admit(native))
            self.assertEqual(gates[1].info().current_bytes, 0)
            self.assertEqual(gates[1].info().capacity_bytes, budget - native)
            self.assertEqual(gates[1].info().record_capacity, 3)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                local_pool._resolve_output_admission(native, record_capacity=3)
            self.assertEqual(caught.exception.code, 8)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                local_pool._resolve_output_admission(record_capacity=3, admission=impostor)
            self.assertEqual(caught.exception.code, 1)
            default = owners.enter_context(local_pool._resolve_output_admission(record_capacity=3))
            self.assertEqual(default.info().capacity_bytes, (1 << 30) - native)
            held.close()

    def test_configured_native_owners_survive_gc_exit_replacement_and_pending(self):
        import subprocess
        import sys
        for mode in ("configured-exit", "published-exit", "retained-exit", "pending", "race", "preallocated"):
            with self.subTest(mode=mode):
                subprocess.run([sys.executable, "-c",
                    "from python_tests.test_jpeg2000_batch_gpu import _configured_pool_lifetime_case; "
                    "import sys; _configured_pool_lifetime_case(sys.argv[1])", mode],
                    check=True, timeout=90)

    def test_automatic_lookup_rebinds_and_retains_pending_across_public_close(self):
        if os.environ.get("CUGEO_RASTER_DEFAULT_SHUTDOWN_CHILD") != "1":
            import subprocess
            import sys
            environment = os.environ.copy()
            environment["CUGEO_RASTER_DEFAULT_SHUTDOWN_CHILD"] = "1"
            result = subprocess.run([sys.executable, "-m", "unittest", "-v", self.id()],
                env=environment, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        first = Jpeg2000Pool.lookup_default()
        self.assertIsNotNone(first)
        info = first.info()
        # The public default contract fixes aggregate limits and lazy decoder growth.
        self.assertEqual((info.device_resource.hard_capacity_bytes, info.device_resource.record_capacity), (np.iinfo(np.uintp).max, 256))
        self.assertEqual((info.pinned_resource.hard_capacity_bytes, info.pinned_resource.record_capacity), (64 << 20, 128))
        self.assertEqual(info.warmed_lanes, 0)
        self.assertEqual(info.device_resource.allocation_requests, 0)
        self.assertEqual(info.pinned_resource.allocation_requests, 0)
        second = Jpeg2000Pool.lookup_default()
        observer = second.clone()
        first.close()
        with self.assertRaises(ValueError):
            first.info()
        source = Jpeg2000Source(FIXTURE)
        other_path = pathlib.Path("tests/data/jpeg2000_components/u8-c9.jp2")
        other = Jpeg2000Source(other_path)
        oracle_a = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)[:4, :4].transpose(2, 0, 1)
        oracle_b = np.fromfile(other_path.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(23, 37, 9)[:4, :4].transpose(2, 0, 1)
        streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        held = []
        try:
            for reader, expected in [(source, oracle_a), (other, oracle_b), (source, oracle_a)]:
                with streams[0]:
                    out = cp.empty((1, 4, 4, expected.shape[0]), dtype=cp.uint8).transpose(0, 3, 1, 2)
                    reader.read_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in [(0, 0, 4, 4)]),  context=context,
                                                 stream=streams[0], max_compressed_bytes=1 << 20, pool=second)
                np.testing.assert_array_equal(cp.asnumpy(out[0]), expected)
            for stream in streams:
                with stream:
                    out = cp.empty((1, 4, 4, 4), dtype=cp.uint8).transpose(0, 3, 1, 2)
                    work = source.submit_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in [(0, 0, 4, 4)]),  context=context,
                                                          stream=stream, max_compressed_bytes=1 << 20, pool=second)
                self.assertIsNotNone(work)
                held.append(work)
            with streams[0]:
                out = cp.empty((1, 4, 4, 4), dtype=cp.uint8).transpose(0, 3, 1, 2)
                self.assertIsNone(source.submit_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in [(0, 0, 4, 4)]),  context=context,
                                                                stream=streams[0], max_compressed_bytes=1 << 20, pool=observer))
            source.close()
            other.close()
            Jpeg2000Pool.shutdown_default()
            second.close()
            self.assertTrue(observer.info().shutdown)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                Jpeg2000Pool.lookup_default()
            self.assertEqual(caught.exception.code, 1)
            for work in held:
                self.assertIsInstance(work.query(), bool)
                out, _ = work.complete()
                np.testing.assert_array_equal(cp.asnumpy(out[0]), oracle_a)
            held.clear()
            observer.trim()
            for resource in (observer.info().device_resource, observer.info().pinned_resource):
                self.assertEqual((resource.current_bytes, resource.live_allocation_count, resource.pending_free_count), (0, 0, 0))
                self.assertEqual((resource.capacity_failures, resource.tracker_failures), (0, 0))
        finally:
            for work in held:
                work.close()
            source.close()
            other.close()
            Jpeg2000Pool.shutdown_default()
            second.close()
            observer.close()

    def test_explicit_admission_is_once_through_closed_handles_and_pending(self):
        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryAdmission, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                                               capacity_bytes=64 << 20, record_capacity=64)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                                               capacity_bytes=8 << 20, record_capacity=32, residency="pinned-host")
        admission = MemoryAdmission(64 << 20, 1)
        lease = admission.try_admit(64 << 20)
        self.assertIsNotNone(lease)
        self.assertIsNone(Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                                             admission=admission, decoder_lanes=2))
        lease.close()
        first = Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                                    admission=admission, decoder_lanes=2)
        self.assertIsNotNone(first)
        second = first.clone()
        first.close()
        source = Jpeg2000Source(FIXTURE)
        stream = cp.cuda.Stream(non_blocking=True)
        pending = None
        expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)[:4, :4].transpose(2, 0, 1)
        try:
            with stream:
                out = cp.empty((1, 4, 4, 4), dtype=cp.uint8).transpose(0, 3, 1, 2)
                pending = source.submit_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in [(0, 0, 4, 4)]),  context=context,
                                                         stream=stream, max_compressed_bytes=1 << 20, pool=second)
            self.assertIsNotNone(pending)
            # One N reservation covers aliases and retained pending execution.
            self.assertEqual(admission.info().current_bytes, 64 << 20)
            self.assertEqual(admission.info().live_leases, 1)
            second.shutdown()
            second.close()
            source.close()
            self.assertEqual(admission.info().current_bytes, 64 << 20)
            out, _ = pending.complete()
            np.testing.assert_array_equal(cp.asnumpy(out[0]), expected)
            pending = None
            self.assertEqual(admission.info().current_bytes, 0)
            for resource in (device.info(), pinned.info()):
                self.assertEqual((resource.current_bytes, resource.pending_free_count, resource.live_allocation_count), (0, 0, 0))
        finally:
            if pending is not None:
                pending.close()
            source.close()
            second.close()
            device.close()
            pinned.close()
            admission.close()


def _configured_pool_lifetime_case(mode):
    import gc
    import weakref
    import cupy as cp
    from cugeo.raster.cuda import Jpeg2000Pool, MemoryAdmission, MemoryResource
    from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context

    cp.cuda.runtime.free(0)
    context = _current_cuda_context()
    admission = MemoryAdmission(64 << 20, 1)
    held = admission.try_admit(64 << 20)
    assert held is not None

    allocations = []

    def configure():
        if mode == "preallocated":
            from cugeo.raster.cuda import CudaLayoutCopy
            layout = CudaLayoutCopy((4096, 4096, 4), np.uint8, context=context)
            allocation = layout.allocate_bip(capacity_bytes=64 << 20, row_pitch_alignment_bytes=256)
            device = MemoryResource.preallocated(allocation, capacity_bytes=64 << 20, record_capacity=64)
            allocations.append(allocation)
            try:
                allocation.close()
            except cugeo.raster.CugeoRasterError as error:
                assert error.code == 1
            else:
                raise AssertionError("explicit allocation close accepted a retained owner")
            layout.close()
        else:
            device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                                                    capacity_bytes=64 << 20, record_capacity=64)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                                                capacity_bytes=8 << 20, record_capacity=32, residency="pinned-host")
        refs = weakref.ref(device), weakref.ref(pinned)
        Jpeg2000Pool.configure_default(context=context, device_resource=device,
                                       pinned_resource=pinned, admission=admission, decoder_lanes=2)
        try:
            device.close()
        except cugeo.raster.CugeoRasterError as error:
            assert error.code == 3
        else:
            raise AssertionError("explicit resource close accepted a retained owner")
        if mode == "retained-exit":
            globals()["_exit_resources"] = (device, pinned, admission, held)
        return refs

    refs = configure()
    gc.collect()
    if mode == "retained-exit":
        assert all(ref() is not None for ref in refs)
        assert Jpeg2000Pool.lookup_default() is None
        return
    assert all(ref() is None for ref in refs), "native configuration must survive wrapper collection"
    assert Jpeg2000Pool.lookup_default() is None, "configuration must remain lazy under admission"
    if mode == "configured-exit":
        return
    # Replacement before publication releases only the replaced native references.
    refs = configure()
    gc.collect()
    assert all(ref() is None for ref in refs)
    held.close()
    if mode == "race":
        import ctypes as ct
        import threading
        driver = ct.CDLL("libcuda.so.1")
        driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        driver.cuCtxSetCurrent.restype = ct.c_int
        barrier = threading.Barrier(2)
        failures, readers = [], []

        def replace():
            try:
                assert driver.cuCtxSetCurrent(context) == 0
                barrier.wait()
                try:
                    configure()
                except cugeo.raster.CugeoRasterError as error:
                    assert error.code == 1
            except BaseException as error:
                failures.append(error)

        def lookup():
            try:
                assert driver.cuCtxSetCurrent(context) == 0
                barrier.wait()
                readers.append(Jpeg2000Pool.lookup_default())
            except BaseException as error:
                failures.append(error)

        workers = [threading.Thread(target=replace), threading.Thread(target=lookup)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        assert not failures, failures
        assert len(readers) == 1
        pool = readers.pop()
        gc.collect()
    else:
        pool = Jpeg2000Pool.lookup_default()
    assert pool is not None
    assert admission.info().live_leases == 1
    if mode == "published-exit":
        return
    source = Jpeg2000Source(FIXTURE)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        out = cp.empty((1, 4, 4, 4), dtype=cp.uint8).transpose(0, 3, 1, 2)
        pending = source.submit_many_device_into(out, tuple(cugeo.raster.windows.Window(*fields) for fields in [(0, 0, 4, 4)]),  context=context,
                                                 stream=stream, max_compressed_bytes=1 << 20, pool=pool)
    assert pending is not None
    Jpeg2000Pool.shutdown_default()
    pool.close()
    source.close()
    assert admission.info().current_bytes == 64 << 20
    result, _ = pending.complete()
    expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)[:4, :4].transpose(2, 0, 1)
    np.testing.assert_array_equal(cp.asnumpy(result[0]), expected)
    assert admission.info().current_bytes == 0
    for allocation in allocations:
        allocation.close()
    admission.close()
