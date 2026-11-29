# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand actual prepared-lane masks against pinned GDAL source arrays."""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

from contextlib import ExitStack
import ctypes as ct
import os
import json
import subprocess
import sys
import unittest

import numpy as np

from cugeo.raster import CugeoRasterError, io, _read_geometry
from cugeo.raster.io._jpeg2000_masks import prepared_spec, record_cost, record_payload_bytes
from cugeo.raster.io._mask_views_cuda import _BandView
from python_tests.test_jpeg2000_masks_cuda import (
    CORPUS, FACTS, open_source, reference, sample_reference,
)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1",
                     "on-demand real JPEG2000 lane masks")
class Jpeg2000MaskLanesCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, bridge
        import cupy as cp
        from cugeo.raster.io import _masks_cuda as bridge
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("requested JPEG2000 lane suite has no device")
        cp.empty(1)

    def source(self, stack, fact):
        opened = open_source(fact)
        source, reader = opened if isinstance(opened, tuple) else (opened, None)
        stack.callback((reader or source).close)
        return source, reader

    def check_masks(self, stack, specs, raw, expected, stream, context, owners):
        selected = list(reversed(range(len(specs)))) + [0]
        backing = cp.full((len(selected), expected.shape[1] * 2 + 1,
                           expected.shape[2] * 2 + 1), 93, dtype="uint8")
        output = backing[:, 1::2, 1::2]
        descriptor, interface = bridge._descriptor(output, writable=True)
        for index, band in enumerate(selected):
            spec = specs[band]
            job = bridge.sample(spec, raw if spec.source.kind == 1 and spec.grid.has_source else None,
                _BandView(output, descriptor, interface, index), stream=stream, context=context,
                memory_budget_bytes=1 << 27, owners=owners)
            stack.callback(job.close)
        job.wait()
        wanted = np.full(backing.shape, 93, dtype="uint8")
        wanted[:, 1::2, 1::2] = expected[selected]
        np.testing.assert_array_equal(cp.asnumpy(backing), wanted)

    def test_actual_direct_native_reduced_roi_source_pixels_and_masks(self):
        for name, discard in (("native_nodata", 0), ("raw_u8_c4", 1),
                              ("native_nodata_u16", 1), ("safe_finite", 0)):
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            bands, height, width = pixels.shape
            for explicit in (False, True):
                stream = cp.cuda.Stream(non_blocking=True) if explicit else cp.cuda.get_current_stream()
                with self.subTest(source=name, explicit=explicit), stream, ExitStack() as stack:
                    source, reader = self.source(stack, fact)
                    context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                    prepared = source.prepare_device(context=context, stream=stream,
                                                      max_compressed_bytes=1 << 24)
                    stack.callback(prepared.close)
                    windows = [None]
                    if discard == 0 and source.info.tile_width < width:
                        windows.append(RasterWindow(0, 0, source.info.tile_width, source.info.tile_height))
                    for window in windows:
                        x, y, w, h = (0, 0, width, height) if window is None else window.flatten()
                        specs = [prepared_spec(source, prepared, band, discard_levels=discard,
                                               window=window) for band in range(bands)]
                        raw = cp.empty((int(h), int(w), bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                        decode = prepared.read_device_into(raw, discard_levels=discard,
                            window=window, stream=stream, wait_for_slot=True)
                        self.assertIsNotNone(decode)
                        with ExitStack() as work:
                            work.callback(decode.close)
                            self.check_masks(work, specs, raw,
                                masks[:, int(y):int(y+h), int(x):int(x+w)], stream, context,
                                (source, reader, prepared, decode))
                            np.testing.assert_array_equal(cp.asnumpy(raw),
                                pixels[:, int(y):int(y+h), int(x):int(x+w)])

    def test_public_partitioned_foreign_backing_exact_budget_and_receipts(self):
        self._public_backing(4)

    def test_public_single_foreign_backing_exact_budget_and_receipts(self):
        self._public_backing(1)

    def test_public_nested_caller_and_disjoint_workspace_backings(self):
        for partitions in (1, 4):
            for layout in ("nested-caller", "disjoint"):
                with self.subTest(partitions=partitions, layout=layout):
                    self._public_backing(partitions, layout)

    def test_single_dataset_mask_checks_rounded_backing_before_next_allocation(self):
        from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader

        fact = FACTS["native_nodata_tiled"]
        with cp.cuda.Stream(non_blocking=True) as stream, open_reader(fact) as reader:
            backing = cp.full((fact["shape"][1] * 2 + 1, fact["shape"][2] * 2 + 1),
                              93, dtype="uint8")
            output = backing[1::2, 1::2]
            _, receipt = reader.dataset_mask(out=output, stream=stream,
                decoder_partitions=1, return_receipt=True)
            budget = (int(backing.data.mem.size) + receipt.intermediate_device_capacity_bytes
                      + receipt.retained_host_bytes)
            backing.fill(93)
            memory_pool = cp.cuda.MemoryPool()
            allocations = []

            def allocate(size):
                pointer = memory_pool.malloc(max(size, budget + 4096))
                allocations.append((int(pointer.mem.ptr), int(pointer.mem.size)))
                return pointer

            with cp.cuda.using_allocator(allocate):
                with self.assertRaises(CugeoRasterError) as caught:
                    reader.dataset_mask(out=output, stream=stream,
                        decoder_partitions=1, memory_budget_bytes=budget)
            self.assertEqual(caught.exception.code, 8)
            np.testing.assert_array_equal(cp.asnumpy(backing), 93)
            self.assertTrue(allocations, "no workspace allocation reached")
            self.assertGreater(allocations[0][1], budget)
            self.assertEqual(len(allocations), 1,
                "an over-budget complete backing must refuse before another allocation")

    def test_partitioned_checks_each_rounded_backing_before_next_allocation(self):
        from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader

        fact = FACTS["native_nodata_tiled"]
        for kind in ("pixels", "masks", "dataset"):
            with self.subTest(kind=kind), cp.cuda.Stream(non_blocking=True) as stream, open_reader(fact) as reader:
                shape = tuple(fact["shape"]) if kind != "dataset" else tuple(fact["shape"][-2:])
                backing = cp.full(shape, 93, dtype=fact["dtype"] if kind == "pixels" else "uint8")

                def read(budget):
                    options = dict(stream=stream, decoder_partitions=4,
                        memory_budget_bytes=budget, return_receipt=True)
                    if kind == "pixels":
                        return reader.read(out=backing, fill_value=7, **options)
                    if kind == "masks":
                        return reader.read_masks(out=backing, **options)
                    return reader.dataset_mask(out=backing, **options)

                _, receipt = read(64 << 20)
                budget = (int(backing.data.mem.size) + receipt.intermediate_device_capacity_bytes
                          + receipt.retained_host_bytes)
                backing.fill(93)
                memory_pool = cp.cuda.MemoryPool()
                allocations = []

                def allocate(size):
                    pointer = memory_pool.malloc(max(size, budget + 4096))
                    allocations.append((int(pointer.mem.ptr), int(pointer.mem.size)))
                    return pointer

                with cp.cuda.using_allocator(allocate):
                    with self.assertRaises(CugeoRasterError) as caught:
                        read(budget)
                self.assertEqual(caught.exception.code, 8)
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                self.assertTrue(allocations, "no workspace allocation reached")
                self.assertGreater(allocations[0][1], budget)
                self.assertEqual(len(allocations), 1,
                    "an over-budget complete backing must refuse before another allocation")

    def test_allocating_masks_known_native_cost_refuses_before_device_allocation(self):
        from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader

        with cp.cuda.Stream(non_blocking=True) as stream, open_reader(FACTS["native_nodata_tiled"]) as reader:
            reader.read_masks(1, stream=stream, decoder_partitions=1, return_receipt=True)
            native = record_payload_bytes((record_cost(reader._require_open()),))
            self.assertGreater(native, 1)
            known_host = native + bridge.primitive_host_bytes() * (reader.metadata.images[0].bands + 1)
            memory_pool = cp.cuda.MemoryPool()
            allocations = []

            def allocate(size):
                allocations.append(size)
                return memory_pool.malloc(size)

            for budget in (1, known_host):
                with self.subTest(budget=budget), cp.cuda.using_allocator(allocate):
                    allocations.clear()
                    with self.assertRaises(CugeoRasterError) as caught:
                        reader.dataset_mask(out_shape=(1, 1), stream=stream,
                            decoder_partitions=1, memory_budget_bytes=budget)
                    self.assertEqual(caught.exception.code, 8)
                    self.assertEqual(allocations, [])
            self.assertEqual(memory_pool.total_bytes(), 0)

    def test_empty_allocating_masks_preserve_rank_stream_and_receipt(self):
        from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader

        fact = FACTS["native_nodata_tiled"]
        window = RasterWindow(fact["shape"][2] + 2, 0, 3, 2)
        for explicit in (False, True):
            with cp.cuda.Stream(non_blocking=True) as stream, open_reader(fact) as reader:
                for indexes, shape in ((1, (2, 0)), ([3, 1, 3], (3, 2, 0)), (None, (2, 0))):
                    for receipt in (False, True):
                        with self.subTest(explicit=explicit, indexes=indexes, receipt=receipt):
                            options = dict(window=window, stream=stream if explicit else None,
                                memory_budget_bytes=1, return_receipt=receipt)
                            result = (reader.dataset_mask(**options) if indexes is None else
                                      reader.read_masks(indexes, **options))
                            output, completed = result if receipt else (result, None)
                            self.assertIsInstance(output, cp.ndarray)
                            self.assertEqual(output.shape, shape)
                            self.assertEqual(output.dtype, np.dtype("uint8"))
                            self.assertEqual(output.device.id, cp.cuda.runtime.getDevice())
                            if completed is not None:
                                self.assertEqual(completed.output_residency, "cuda-device")
                                self.assertEqual(completed.parser, "cugeo-raster-jpeg2000")
                                self.assertEqual((completed.codec, completed.storage), ("none", "none"))

    def _public_backing(self, partitions, layout="foreign-caller"):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from unittest.mock import patch
        from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader
        from python_tests.test_jpeg2000_public_masks_cuda import padded_output, padded_reference

        class Foreign:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = dict(owner.__cuda_array_interface__)

        fact = FACTS["native_nodata_tiled"]
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as codec_pool:
            for discard, window, boundless, shape in (
                    (0, None, False, tuple(fact["shape"][-2:])),
                    (1, RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31)),
                    (0, RasterWindow(-4, -4, 40, 24), True, (24, 40))):
                original, validity = reference(fact, discard)
                frame = window or RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
                pixels = sample_reference(fact, original, frame, boundless, shape, discard)
                masks = sample_reference(fact, validity, frame, boundless, shape, discard)
                coverage = sample_reference(fact, np.ones_like(validity), frame, boundless, shape, discard)
                selected = [3, 1, 3]
                for kind in ("pixels", "masks", "dataset"):
                    expected = (np.where((coverage if boundless else masks) == 0, 7, pixels)[[2, 0, 2]]
                        if kind == "pixels" else masks[[2, 0, 2]] if kind == "masks" else
                        np.any(masks != 0, axis=0).astype("uint8") * 255)
                    with self.subTest(discard=discard, window=window, kind=kind), \
                         cp.cuda.Stream(non_blocking=True) as stream, open_reader(fact) as reader:
                        memory_pool = cp.cuda.MemoryPool()
                        observed = []
                        fail_allocation = False
                        arena = cp.cuda.Memory(16 << 20) if layout == "nested-caller" else None
                        offset = 0
                        caller_allocated = False
                        gaps = []
                        private = []
                        allocation_index = 0

                        def allocate(size):
                            nonlocal offset, allocation_index
                            if fail_allocation:
                                raise cp.cuda.memory.OutOfMemoryError(size, memory_pool.total_bytes())
                            if arena is not None:
                                rounded = (size + 511) // 512 * 512
                                self.assertLessEqual(offset + rounded, arena.size)
                                memory = (arena if caller_allocated else
                                    cp.cuda.UnownedMemory(arena.ptr + offset, rounded, arena))
                                pointer = cp.cuda.MemoryPointer(memory, offset if caller_allocated else 0)
                                offset += rounded
                            elif layout == "disjoint":
                                if allocation_index == len(private):
                                    gaps.append(cp.cuda.Memory(4096))
                                    private.append(cp.cuda.Memory(size))
                                self.assertEqual(private[allocation_index].size, size)
                                pointer = cp.cuda.MemoryPointer(private[allocation_index], 0)
                                allocation_index += 1
                            else:
                                pointer = memory_pool.malloc(size)
                            observed.append((int(pointer.mem.ptr), int(pointer.mem.size)))
                            return pointer

                        with cp.cuda.using_allocator(allocate):
                            if layout == "foreign-caller":
                                reserve = cp.empty(8 << 20, dtype="uint8")
                                del reserve
                            backing, view = padded_output(cp, expected.shape, expected.dtype, bip=True)
                            caller_allocated = True
                            workspace_offset = offset
                            target = Foreign(view) if layout == "foreign-caller" else view
                            descriptor = bridge._descriptor(target, writable=True)[0]
                            region = bridge._backing(target, descriptor)
                            observed.clear()
                            queried = []
                            original_backing = bridge._backing

                            def observe_backing(array, desc):
                                fact = original_backing(array, desc)
                                queried.append((fact.base, fact.capacity))
                                return fact
                            options = dict(window=window, boundless=boundless, stream=stream,
                                discard_levels=discard, overview_policy="auto", decoder_partitions=partitions,
                                jpeg2000_pool=codec_pool, return_receipt=True)

                            workspace_index = allocation_index

                            def read(budget):
                                nonlocal offset, allocation_index
                                offset = workspace_offset
                                allocation_index = workspace_index
                                if kind == "pixels":
                                    return reader.read(out=target, indexes=selected, fill_value=7,
                                        memory_budget_bytes=budget, **options)
                                if kind == "masks":
                                    return reader.read_masks(selected, out=target,
                                        memory_budget_bytes=budget, **options)
                                return reader.dataset_mask(out=target, memory_budget_bytes=budget, **options)

                            with patch.object(bridge, "_backing", observe_backing):
                                actual, receipt = read(64 << 20)
                            self.assertIs(actual, target)
                            self.assertTrue(observed, "no internal device allocations observed")
                            if layout == "foreign-caller":
                                self.assertTrue(any(region.base <= base and base + size <= region.end
                                    for base, size in observed), "no private allocation inside foreign output")
                            elif layout == "nested-caller":
                                self.assertTrue(all(base <= region.base and region.end <= base + size
                                    for base, size in observed), "caller is not contained in workspace backing")
                                self.assertLess(region.capacity, arena.size)
                            else:
                                self.assertTrue(all(base + size <= region.base or region.end <= base
                                    for base, size in observed), "workspaces must be disjoint from caller")
                            ranges = {(base, base + size) for base, size in
                                (*observed, *queried, (region.base, region.capacity))}
                            endpoints = sorted({point for pair in ranges for point in pair})
                            known = sum(right - left for left, right in zip(endpoints, endpoints[1:])
                                if any(base <= left < end for base, end in ranges))
                            remaining, additional = set(ranges), 0
                            while remaining:
                                group, pending = [], [remaining.pop()]
                                while pending:
                                    span = pending.pop()
                                    group.append(span)
                                    overlaps = {other for other in remaining
                                        if max(span[0], other[0]) < min(span[1], other[1])}
                                    remaining.difference_update(overlaps)
                                    pending.extend(overlaps)
                                additional += any(base < region.base or end > region.end for base, end in group)
                            np.testing.assert_array_equal(cp.asnumpy(backing),
                                padded_reference(backing.shape, expected, bip=True))
                            self.assertEqual(receipt.intermediate_device_capacity_bytes, known - region.capacity)
                            self.assertEqual(receipt.intermediate_device_allocation_count, additional)
                            # The array contract charges known complete backing coverage once.
                            exact = known + receipt.retained_host_bytes
                            backing.fill(93)
                            if partitions == 1 and kind != "pixels":
                                fail_allocation = True
                                try:
                                    with self.assertRaises(cp.cuda.memory.OutOfMemoryError) as exhausted:
                                        read(64 << 20)
                                    self.assertIs(type(exhausted.exception), cp.cuda.memory.OutOfMemoryError)
                                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                                finally:
                                    fail_allocation = False
                            with self.assertRaises(CugeoRasterError) as caught:
                                read(exact - 1)
                            self.assertEqual(caught.exception.code, 8)
                            np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                            actual, completed = read(exact)
                            self.assertIs(actual, target)
                            self.assertEqual(completed.retained_host_bytes, receipt.retained_host_bytes)
                            np.testing.assert_array_equal(cp.asnumpy(backing),
                                padded_reference(backing.shape, expected, bip=True))
                        self.assertEqual(codec_pool.info().leased_states, 0)
            codec_pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_actual_ordinary_affine_fractional_clipped_boundless_and_early_close(self):
        for name, discard in (("native_nodata", 0), ("native_nodata_u16", 1),
                              ("raw_u8_c4", 1), ("safe_finite", 0)):
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            bands, height, width = fact["shape"]
            for window, boundless in ((RasterWindow(-.25, 1.25, width - .5, height - 1.5), False),
                                       (RasterWindow(-2, -1, width + 4, height + 2), True),
                                       (RasterWindow(width + 2, height + 1, 3, 2), True)):
                stream = cp.cuda.Stream(non_blocking=True)
                shape = (7, 11)
                with self.subTest(source=name, window=window), stream, ExitStack() as stack:
                    source, reader = self.source(stack, fact)
                    context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                    request = _read_geometry.request(window, source.info, shape,
                                                     boundless=boundless, fill_value=None)
                    prepared = source._prepare_window_device(geometry=request, destination_shape=shape,
                        context=context, stream=stream, max_compressed_bytes=1 << 24,
                        resampling=RasterResampling.nearest, source_nodata=None, discard_levels=discard)
                    stack.callback(prepared.close)
                    specs = [prepared_spec(source, prepared, band) for band in range(bands)]
                    roi = specs[0].grid.source_window
                    raw = (cp.empty((roi.height, roi.width, bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                           if specs[0].grid.has_source else None)
                    sampled = cp.empty((*shape, bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                    status = cp.empty(shape, dtype="uint8")
                    decode = prepared.enqueue(decode_scratch=raw, destination=sampled, status=status,
                                               stream=stream, wait_for_slot=True)
                    self.assertIsNotNone(decode)
                    stack.callback(decode.close)
                    prepared.close()
                    (reader or source).close()
                    expected = sample_reference(fact, masks, window, boundless, shape, discard)
                    self.check_masks(stack, specs, raw, expected, stream, context,
                                     (source, reader, prepared, decode))
                    decode.wait()
                    np.testing.assert_array_equal(cp.asnumpy(sampled),
                        sample_reference(fact, pixels, window, boundless, shape, discard))
                    if raw is not None:
                        np.testing.assert_array_equal(cp.asnumpy(raw),
                            pixels[:, roi.y:roi.y + roi.height, roi.x:roi.x + roi.width])

    def test_native_destination_windows_preserve_samples_masks_and_receipts(self):
        from cugeo.raster import _core

        rows = 0
        for name, discard in (("native_nodata", 0), ("native_nodata_u16", 1),
                              ("raw_u8_c4", 1), ("safe_absent", 0),
                              ("safe_zero", 0), ("safe_finite", 0)):
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            bands, height, width = fact["shape"]
            shape, local = (11, 31), (9, 1, 10, 7)
            for window, boundless in (
                    (RasterWindow(0, 0, width, height), False),
                    (RasterWindow(-.25, 1.25, width - .5, height - 1.5), False),
                    (RasterWindow(-2, -1, width + 4, height + 2), True),
                    (RasterWindow(width + 2, height + 1, 3, 2), True)):
                for explicit in (False, True):
                    stream = cp.cuda.Stream(non_blocking=True) if explicit else cp.cuda.get_current_stream()
                    with self.subTest(source=name, window=window, explicit=explicit), stream, ExitStack() as stack:
                        source, reader = self.source(stack, fact)
                        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                        request = _read_geometry.request(window, source.info, shape,
                            boundless=boundless, fill_value=None)
                        destination = _core._Window(ct.sizeof(_core._Window), 0, *local)
                        local_shape = (local[3], local[2])
                        prepared = source._prepare_window_device(geometry=request,
                            destination_shape=local_shape, destination_window=destination,
                            context=context, stream=stream, max_compressed_bytes=1 << 24,
                            resampling=RasterResampling.nearest, source_nodata=None, discard_levels=discard)
                        stack.callback(prepared.close)
                        self.assertEqual(prepared.explain()["destination_window"], local)
                        self.assertEqual(prepared.explain()["requested_window"], window.flatten())
                        specs = [prepared_spec(source, prepared, band) for band in range(bands)]
                        self.assertEqual(tuple(specs[0].sampling.destination_origin), local[:2])
                        roi = specs[0].grid.source_window
                        raw = (cp.empty((roi.height, roi.width, bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                               if specs[0].grid.has_source else None)
                        sampled = cp.empty((*local_shape, bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                        status = cp.empty(local_shape, dtype="uint8")
                        decode = prepared.enqueue(decode_scratch=raw, destination=sampled,
                            status=status, stream=stream, wait_for_slot=True)
                        self.assertIsNotNone(decode)
                        stack.callback(decode.close)
                        prepared.close()
                        (reader or source).close()
                        left, top, span_x, span_y = window.flatten()
                        right, bottom = left + span_x, top + span_y
                        if not boundless:
                            left, right = np.clip((left, right), 0, width)
                            top, bottom = np.clip((top, bottom), 0, height)
                        wanted_pixels = np.zeros((bands, *local_shape), dtype=pixels.dtype)
                        wanted_masks = np.zeros((bands, *local_shape), dtype="uint8")
                        # The contract evaluates the original binary64 global map
                        # before exact floor; source planes are independent GDAL bytes.
                        scale = 1 << discard
                        for row in range(local_shape[0]):
                            sy = top / scale + (local[1] + row + .5) * ((bottom - top) / shape[0] / scale)
                            for col in range(local_shape[1]):
                                sx = left / scale + (local[0] + col + .5) * ((right - left) / shape[1] / scale)
                                if (0 <= sx < pixels.shape[2] and 0 <= sy < pixels.shape[1]
                                        and sx < width / scale and sy < height / scale):
                                    wanted_pixels[:, row, col] = pixels[:, int(sy), int(sx)]
                                    wanted_masks[:, row, col] = masks[:, int(sy), int(sx)]
                        self.check_masks(stack, specs, raw, wanted_masks, stream, context,
                                         (source, reader, prepared, decode))
                        decode.wait()
                        np.testing.assert_array_equal(cp.asnumpy(sampled), wanted_pixels)
                        self.assertEqual(decode.explain()["destination_window"], local)
                        self.assertEqual(decode.explain()["requested_window"], window.flatten())
                        rows += 1
        self.assertGreater(rows, 0)

    def test_wrong_snapshot_band_and_selection_are_invalid(self):
        fact = FACTS["native_nodata"]
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, ExitStack() as stack:
            source, _ = self.source(stack, fact)
            # A distinct immutable snapshot of the identical path has identical dimensions.
            other = io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"])
            stack.callback(other.close)
            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
            prepared = source.prepare_device(context=context, stream=stream, max_compressed_bytes=1 << 24)
            stack.callback(prepared.close)
            other_prepared = other.prepare_device(context=context, stream=stream, max_compressed_bytes=1 << 24)
            stack.callback(other_prepared.close)
            for operation in (lambda: prepared_spec(other, prepared, 0),
                              lambda: prepared_spec(source, prepared, 3),
                              lambda: prepared_spec(source, prepared, 0, window=RasterWindow(33, 0, 1, 1))):
                with self.assertRaises(CugeoRasterError) as caught:
                    operation()
                self.assertEqual(caught.exception.code, 1)

    def test_uninspected_validity_refuses_while_geometric_coverage_remains_separate(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
            with self.assertRaises(CugeoRasterError) as caught:
                io.jpeg2000.Jpeg2000Source(CORPUS / FACTS["alpha"]["path"])
            self.assertEqual(caught.exception.code, 2)
            for name in ("external", "pam", "gml_nil", "gml_unknown"):
                with self.subTest(source=name), ExitStack() as stack:
                    source, _ = self.source(stack, FACTS[name])
                    prepared = source.prepare_device(context=context, stream=stream,
                                                      max_compressed_bytes=1 << 24)
                    stack.callback(prepared.close)
                    with self.assertRaises(CugeoRasterError) as caught:
                        prepared_spec(source, prepared, 0)
                    self.assertEqual(caught.exception.code, 2)
                    coverage = prepared_spec(source, prepared, 0, coverage=True)
                    self.assertEqual((coverage.source.kind, coverage.source.mask_flags,
                                      coverage.source.has_nodata), (0, 0, 0))

    def test_empty_direct_selection_remains_an_explicit_capability_gap(self):
        fact = FACTS["native_nodata"]
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, ExitStack() as stack:
            source, _ = self.source(stack, fact)
            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
            prepared = source.prepare_device(context=context, stream=stream, max_compressed_bytes=1 << 24)
            stack.callback(prepared.close)
            with self.assertRaises(CugeoRasterError) as caught:
                prepared_spec(source, prepared, 0, window=RasterWindow(0, 0, 0, 1))
            self.assertEqual(caught.exception.code, 2)

    def test_source_record_query_does_not_warm_snapshot_or_initialize_cuda(self):
        code = """
import ctypes as ct, json, sys
from cugeo.raster.io.jpeg2000 import Jpeg2000Source
from cugeo.raster.io._jpeg2000_masks import record_cost
cuda = ct.CDLL("libcuda.so.1")
cuda.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
cuda.cuCtxGetCurrent.restype = ct.c_int
context = ct.c_void_p()
before = cuda.cuCtxGetCurrent(ct.byref(context))
assert before == 3 and not context.value
with Jpeg2000Source(sys.argv[1]) as source:
    cost = record_cost(source)
    assert not any(getattr(cost, name) for name, _ in cost._fields_ if name != "abi_size")
after = cuda.cuCtxGetCurrent(ct.byref(context))
assert after == 3 and not context.value
print(json.dumps({"before": before, "after": after}))
"""
        result = json.loads(subprocess.check_output([sys.executable, "-c", code,
            str(CORPUS / FACTS["allvalid_u8"]["path"])], text=True))
        self.assertEqual(result, {"before": 3, "after": 3})

    def test_record_cost_shared_source_distinct_preparations_and_affine_plans(self):
        fact = FACTS["native_nodata"]
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, ExitStack() as stack:
            source, _ = self.source(stack, fact)
            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
            direct = [source.prepare_device(context=context, stream=stream,
                                             max_compressed_bytes=1 << 24) for _ in range(2)]
            for prepared in direct:
                stack.callback(prepared.close)
            costs = [record_cost(source, prepared) for prepared in direct]
            source_cost = record_cost(source)
            self.assertEqual(source_cost.source_identity, costs[0].source_identity)
            self.assertEqual(source_cost.source_payload_bytes, costs[0].source_payload_bytes)
            self.assertGreater(source_cost.source_payload_bytes, (CORPUS / fact["path"]).stat().st_size)
            self.assertEqual(record_payload_bytes((source_cost, *costs)), record_payload_bytes(costs))
            self.assertNotEqual(costs[0].source_identity, 0)
            self.assertEqual(costs[0].source_identity, costs[1].source_identity)
            self.assertEqual(costs[0].source_payload_bytes, costs[1].source_payload_bytes)
            self.assertEqual(record_payload_bytes(costs), costs[0].source_payload_bytes +
                             sum(c.prepared_payload_bytes + c.execution_payload_bytes for c in costs))
            self.assertGreaterEqual(costs[0].source_payload_bytes, (CORPUS / fact["path"]).stat().st_size)
            for cost in costs:
                self.assertGreater(cost.prepared_payload_bytes, 0)
                self.assertGreater(cost.execution_payload_bytes, 0)
                self.assertEqual((cost.plan_identity, cost.plan_payload_bytes,
                                  cost.sampling_plan_identity, cost.sampling_plan_payload_bytes), (0, 0, 0, 0))
            request = _read_geometry.request(RasterWindow(1.25, .25, 12.5, 8.5), source.info,
                                             (5, 9), boundless=False, fill_value=None)
            affine = [source._prepare_window_device(geometry=request, destination_shape=(5, 9),
                context=context, stream=stream, max_compressed_bytes=1 << 24,
                resampling=RasterResampling.nearest, source_nodata=None, discard_levels=0) for _ in range(2)]
            for prepared in affine:
                stack.callback(prepared.close)
            affine_costs = [record_cost(source, prepared) for prepared in affine]
            self.assertEqual(record_payload_bytes([*costs, *affine_costs]),
                costs[0].source_payload_bytes +
                sum(c.prepared_payload_bytes + c.execution_payload_bytes for c in [*costs, *affine_costs]) +
                sum(c.plan_payload_bytes + c.sampling_plan_payload_bytes for c in affine_costs))
            self.assertNotEqual(affine_costs[0].plan_identity, affine_costs[1].plan_identity)
            self.assertNotEqual(affine_costs[0].sampling_plan_identity, affine_costs[1].sampling_plan_identity)
            for cost in affine_costs:
                self.assertEqual(cost.source_identity, costs[0].source_identity)
                self.assertEqual(cost.source_payload_bytes, costs[0].source_payload_bytes)
                self.assertGreater(cost.plan_payload_bytes, 0)
                self.assertGreater(cost.sampling_plan_payload_bytes, 0)
                self.assertGreater(cost.prepared_payload_bytes, costs[0].prepared_payload_bytes)
                self.assertGreater(cost.execution_payload_bytes, costs[0].execution_payload_bytes)
            other, _ = self.source(stack, fact)
            with self.assertRaises(CugeoRasterError) as caught:
                record_cost(other, direct[0])
            self.assertEqual(caught.exception.code, 1)

    def retained_partitions(self, *, affine, failure=None):
        from cugeo.raster._affine import Affine
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io._abi import _FlatCudaByteAllocation
        from cugeo.raster.io._mask_views_cuda import _ArrayView
        from cugeo.raster.io._jpeg2000_partition import _CudaPartitionView, _CudaReadyView
        from cugeo.raster.io._jpeg2000_pixels_cuda import finish_read
        from cugeo.raster.io._reader_cuda import _DeviceRoute, _wait_and_close

        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        names = ("native_nodata_tiled",) if failure else (
            "allvalid_tiled", "native_nodata_tiled", "native_nodata_u16")
        for name in names:
            fact = FACTS[name]
            for discard in ((0,) if affine or failure else (0, 1)):
                streams = (cp.cuda.Stream(non_blocking=True),) if failure else (
                    0, 1, 2, cp.cuda.Stream(non_blocking=True))
                for stream in streams:
                    stream_value = int(getattr(stream, "ptr", stream))
                    publication = 1 if stream_value == 0 else stream_value
                    with self.subTest(source=name, discard=discard, stream=stream_value), \
                         cp.cuda.ExternalStream(stream_value), ExitStack() as stack:
                        reader = stack.enter_context(io.open(CORPUS / fact["path"]))
                        source, info = reader._require_open(), reader.metadata.images[0]
                        pixels, masks = reference(fact, discard)
                        source_shape = tuple(fact["shape"][-2:])
                        if affine:
                            shape = (37, 49)
                            window = RasterWindow(0, 0, source_shape[1], source_shape[0])
                            pixels = sample_reference(fact, pixels, window, False, shape, 0)
                            masks = sample_reference(fact, masks, window, False, shape, 0)
                        else:
                            shape = pixels.shape[-2:]
                        device = stack.enter_context(MemoryResource.cuda_async_pool(
                            cuda_context=context, device_ordinal=0, capacity_bytes=128 << 20,
                            record_capacity=128))
                        pinned = stack.enter_context(MemoryResource.cuda_async_pool(
                            cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20,
                            record_capacity=128, residency="pinned-host"))
                        pool = stack.enter_context(Jpeg2000Pool.create(context=context,
                            device_resource=device, pinned_resource=pinned, decoder_lanes=1))
                        selected = (info.bands, 1, info.bands)
                        producer = cp.cuda.Stream(non_blocking=True) if failure == "producer" else stream
                        producer_value = int(getattr(producer, "ptr", producer))
                        with cp.cuda.ExternalStream(producer_value):
                            backing = cp.full((3, shape[0] * 2 + 1, shape[1] * 2 + 1),
                                              93, dtype=fact["dtype"])
                            output = backing[:, 1::2, 1::2]
                            interface = dict(output.__cuda_array_interface__,
                                             stream=1 if producer_value == 0 else producer_value)

                        def setup(workers, jobs, scratch=None, status=None, sampled_scratch=None):
                            windows = tuple(job[0] for job in jobs) if affine else jobs
                            positions = {window: index for index, window in enumerate(windows)}
                            buffers = []
                            for index, managed in enumerate(workers.streams):
                                height = windows[index][3] if affine else max(w[3] for w in windows)
                                width = windows[index][2] if affine else max(w[2] for w in windows)
                                with cp.cuda.ExternalStream(managed.ptr):
                                    buffers.append(cp.empty((height, width, info.bands),
                                        dtype=fact["dtype"]).transpose(2, 0, 1))
                            costs = [record_cost(source, prepared) for prepared in workers.prepared]
                            specs = [[tuple(prepared_spec(source, prepared, band - 1,
                                **({} if affine else dict(discard_levels=discard, window=RasterWindow(*window))))
                                for band in selected) for window in windows] for prepared in workers.prepared]

                            def submit(slot, window, prepared, managed, wait):
                                index = positions[window] if affine else slot
                                managed = workers.streams[index]
                                prepared = workers.prepared[index]
                                sampled = buffers[index][:, :window[3], :window[2]]
                                ready = _CudaReadyView(sampled, managed.ptr)
                                if affine:
                                    decode = prepared.enqueue(decode_scratch=scratch[index],
                                        destination=ready, status=_FlatCudaByteAllocation(
                                            status[index], window[2] * window[3]),
                                        stream=managed, wait_for_slot=wait)
                                else:
                                    decode = prepared.read_device_into(ready, window=RasterWindow(*window),
                                        discard_levels=discard, stream=managed, wait_for_slot=wait)
                                if decode is None:
                                    return None
                                raw = _DeviceRoute(route="direct-nvjpeg2000", codec="nvjpeg2k",
                                    default_parser="native-jpeg2000", expected_backend="direct-nvjpeg2000",
                                    direct_jpeg2000=True, discard_levels=discard,
                                    source_resolution_shape=source_shape, resampling_executed=affine,
                                    execution=decode)
                                target = _ArrayView(output, _CudaPartitionView(output, interface,
                                    interface["stream"], window).__cuda_array_interface__)
                                return finish_read(source, info, raw, sampled, target, None,
                                    indexes=selected, fills=(7,), mode=1, stream=stream, context=context,
                                    memory_budget_bytes=64 << 20,
                                    owners=(producer,),
                                    native_records=lambda: (costs[index],),
                                    native_samples=lambda: (specs[index][positions[window]], None))
                            return submit

                        options = dict(context=context, producer_stream=publication, partitions=4,
                            max_compressed_bytes=1 << 24, device_scratch_bytes=None,
                            pinned_scratch_bytes=None, pool=pool,
                            _retained=(setup, lambda fixed, tail, group: (fixed, tail, group), None, None))
                        def read():
                            if affine:
                                return source.read_partitioned_affine_device_into(output,
                                    destination_shape=shape, destination_to_source=Affine.scale(
                                        source_shape[1] / shape[1], source_shape[0] / shape[0]),
                                    resampling=RasterResampling.nearest, source_nodata=None, **options)
                            return source.read_partitioned_device_into(output,
                                discard_levels=discard, **options)

                        if failure:
                            from unittest.mock import patch

                            setup_failure = failure in ("prepare", "scratch", "status")
                            if failure in ("decode", "finish"):
                                path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
                                if not path:
                                    raise RuntimeError("retained failure qualification requires the native failure preload")
                                control = ct.CDLL(path)
                                control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
                                control.cugeo_test_successful_decodes.restype = ct.c_uint

                            def failing_read():
                                _, _, unexpected = read()
                                stack.callback(unexpected.close)
                                unexpected.close()

                            with self.assertRaises(CugeoRasterError) as caught:
                                if failure == "producer":
                                    library = bridge._core._lib()
                                    record = library.cudaEventRecord
                                    record.argtypes, record.restype = [ct.c_void_p, ct.c_void_p], ct.c_int
                                    reached = []

                                    def reject_producer(event, writer):
                                        if writer.value == producer_value:
                                            reached.append(True)
                                            return 1
                                        return record(event, writer)

                                    with patch.object(library, "cudaEventRecord", reject_producer):
                                        failing_read()
                                elif setup_failure:
                                    from cugeo.raster._layout_cuda import CudaLayoutCopy

                                    calls = 0
                                    if failure == "prepare":
                                        prepare = source.prepare_affine_device

                                        def limited_prepare(**kwargs):
                                            nonlocal calls
                                            calls += 1
                                            if calls == 2:
                                                kwargs["max_compressed_bytes"] = 1
                                            return prepare(**kwargs)

                                        with patch.object(source, "prepare_affine_device", limited_prepare):
                                            failing_read()
                                    else:
                                        allocate = CudaLayoutCopy.allocate_bip

                                        def limited_allocation(plan, **kwargs):
                                            nonlocal calls
                                            calls += 1
                                            if calls == (3 if failure == "scratch" else 4):
                                                kwargs["capacity_bytes"] = 1
                                            return allocate(plan, **kwargs)

                                        with patch.object(CudaLayoutCopy, "allocate_bip", limited_allocation):
                                            failing_read()
                                elif failure == "decode":
                                    control.cugeo_test_decode_failure_after(2)
                                    try:
                                        failing_read()
                                    finally:
                                        successful_decodes = control.cugeo_test_successful_decodes()
                                        control.cugeo_test_decode_failure_after(0)
                                else:
                                    import threading

                                    control.cugeo_test_affine_record_failure.argtypes = [ct.c_size_t, ct.c_uint]
                                    control.cugeo_test_release_gather_gate.argtypes = []
                                    submit = bridge._library().cugeo_raster_mask_cuda_finish_pixels
                                    calls = 0

                                    def fail_second(*args):
                                        nonlocal calls
                                        calls += 1
                                        if calls != 2:
                                            return submit(*args)
                                        control.cugeo_test_affine_record_failure(stream_value, 1)
                                        releaser = threading.Thread(target=control.cugeo_test_release_gather_gate)
                                        releaser.start()
                                        try:
                                            return submit(*args)
                                        finally:
                                            control.cugeo_test_affine_record_failure(0, 0)
                                            releaser.join(20)
                                            self.assertFalse(releaser.is_alive())

                                    with patch.object(bridge._library(), "cugeo_raster_mask_cuda_finish_pixels", fail_second):
                                        failing_read()
                            self.assertEqual(caught.exception.code,
                                             None if failure == "producer" else
                                             3 if failure == "prepare" else 8 if setup_failure else 4 if failure == "decode" else 6)
                            if failure == "producer":
                                self.assertTrue(reached)
                            if failure == "decode":
                                self.assertGreater(successful_decodes, 0)
                            self.assertEqual(pool.info().leased_states, 0)
                            snapshot = cp.asnumpy(backing)
                            if setup_failure or failure == "producer":
                                np.testing.assert_array_equal(snapshot, 93)
                            np.testing.assert_array_equal(snapshot[:, ::2, :], 93)
                            np.testing.assert_array_equal(snapshot[:, :, ::2], 93)
                            stream.synchronize()
                            np.testing.assert_array_equal(cp.asnumpy(backing), snapshot)
                        _, tail, workers = read()
                        stack.callback(workers.close)
                        (reader or source).close()
                        for _, route in tail:
                            _wait_and_close(route)
                        workers.close()
                        expected = np.full(backing.shape, 93, dtype=fact["dtype"])
                        expected[:, 1::2, 1::2] = np.where(masks == 0, 7, pixels)[np.asarray(selected) - 1]
                        np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                        # jpeg2000-prepared-lifecycle.md: successful drain returns codec claims.
                        self.assertEqual(pool.info().leased_states, 0)

    def test_retained_direct_partitions_raw_masks_fill_and_pool_progress(self):
        self.retained_partitions(affine=False)

    def test_retained_affine_partitions_raw_masks_fill_and_pool_progress(self):
        self.retained_partitions(affine=True)

    def test_retained_partitions_partial_codec_failure_drains_and_recovers(self):
        for affine in (False, True):
            with self.subTest(affine=affine):
                self.retained_partitions(affine=affine, failure="decode")

    def test_retained_partitions_partial_finisher_failure_drains_and_recovers(self):
        for affine in (False, True):
            with self.subTest(affine=affine):
                self.retained_partitions(affine=affine, failure="finish")

    def test_retained_affine_setup_native_limit_failures_leave_output_untouched(self):
        for failure in ("prepare", "scratch", "status"):
            with self.subTest(stage=failure):
                self.retained_partitions(affine=True, failure=failure)

    def test_retained_partitions_preserve_original_caller_producer_snapshot(self):
        for affine in (False, True):
            with self.subTest(affine=affine):
                self.retained_partitions(affine=affine, failure="producer")


if __name__ == "__main__":
    unittest.main()
