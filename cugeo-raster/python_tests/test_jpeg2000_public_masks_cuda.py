# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand public JP2 pixels/fills and independently sourced validity."""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

import base64
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import subprocess
import threading
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from cugeo.raster import CugeoRasterError, io
from cugeo.raster.errors import ResourceLimitError
from python_tests.test_jpeg2000_masks_cuda import FACTS, reference, sample_reference
from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader

ROOT = Path(__file__).resolve().parents[1]


def padded_output(cp, shape, dtype, *, bip=False):
    if len(shape) == 2:
        height, width = shape
        backing = cp.full((2 * height + 2, 2 * width + 2), 93, dtype=dtype)
        return backing, backing[1:-1:2, 1:-1:2]
    bands, height, width = shape
    if bip:
        backing = cp.full((2 * height + 2, 2 * width + 2, 2 * bands), 93, dtype=dtype)
        return backing, backing[1:-1:2, 1:-1:2, ::2].transpose(2, 0, 1)
    backing = cp.full((2 * bands, 2 * height + 2, 2 * width + 2), 93, dtype=dtype)
    return backing, backing[::2, 1:-1:2, 1:-1:2]


def padded_reference(backing_shape, expected, *, bip=False):
    result = np.full(backing_shape, 93, dtype=expected.dtype)
    if expected.ndim == 2:
        result[1:-1:2, 1:-1:2] = expected
    elif bip:
        result[1:-1:2, 1:-1:2, ::2] = expected.transpose(1, 2, 0)
    else:
        result[::2, 1:-1:2, 1:-1:2] = expected
    return result


def assert_read_receipt(self, receipt, output, expected, selected, *, supplied):
    self.assertEqual(tuple(receipt.output_shape), expected.shape)
    self.assertEqual(tuple(receipt.source_bands), tuple(selected))
    self.assertEqual(receipt.output_bytes, expected.nbytes)
    extent = expected.dtype.itemsize + sum((n - 1) * stride for n, stride in
                                          zip(output.shape, output.strides))
    self.assertEqual(receipt.caller_output_bytes, extent if supplied else 0)
    self.assertEqual(receipt.allocated_output_bytes, 0 if supplied else extent)
    self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
    self.assertFalse(receipt.fallback)


def partitioned_pairs(self, cp, *, grid=None, transitions=False, families=False):
    from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
    from cugeo.raster.io import _masks_cuda as bridge
    rows = json.loads(subprocess.check_output([os.environ["CUGEO_RASTERIO_FILL_PYTHON"],
        str(ROOT / "scripts/probe_jpeg2000_fill_reference.py"),
        "--partition-families" if families else "--partitioned"], text=True))["cases"]
    self.assertTrue(rows, "partition reference compared no rows")
    cases = [(number, row) for number, row in enumerate(rows)
             if grid is None or (row["discard_levels"], row["resized"]) == grid]
    if families:
        cases = [(number, row) for number, row in cases if row["indexes"] ==
            (1, [1], [FACTS[row["source"]]["shape"][0], 1, FACTS[row["source"]]["shape"][0]])[
                row["discard_levels"] + 2 * int(row["resized"])]]
    if transitions:
        cases = [(number, row) for number, row in cases
                 if row["source"] == "native_nodata_tiled" and row["indexes"] in (1, [1])]
        cases.sort(key=lambda pair: (pair[1]["indexes"] != 1,
            pair[1]["discard_levels"] + 2 * int(pair[1]["resized"])))
    self.assertTrue(cases, "partition qualification selected no reference rows")
    context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
    streams = (0, 1, 2, cp.cuda.Stream(non_blocking=True))
    with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=128 << 20, record_capacity=128) as device, \
         MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
         Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
            decoder_lanes=1) as pool:
        for number, row in cases:
            fact = FACTS[row["source"]]
            selected = (tuple(range(1, fact["shape"][0] + 1)) if row["indexes"] is None else
                (row["indexes"],) if isinstance(row["indexes"], int) else tuple(row["indexes"]))
            expected = np.frombuffer(base64.b64decode(row["pixels"]),
                dtype=row["dtype"]).reshape(row["shape"])
            original, validity = reference(fact, row["discard_levels"])
            if row["resized"]:
                window = RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
                original = sample_reference(fact, original, window, False, expected.shape[-2:], 0)
                validity = sample_reference(fact, validity, window, False, expected.shape[-2:], 0)
            wanted_masks = validity[np.asarray(selected) - 1]
            if isinstance(row["indexes"], int):
                wanted_masks = wanted_masks[0]
            stream = streams[-1] if families else streams[number % len(streams)]

            def progress(phase):
                print(json.dumps({"jp2_partition_pair": {"row": number,
                    "source": row["source"], "indexes": row["indexes"],
                    "discard": row["discard_levels"], "resized": row["resized"],
                    "boundless": row["boundless"], "fill": row["fill"],
                    "shape": row["shape"], "stream_selector": len(streams) - 1 if families else number % len(streams),
                    "bip": families or number % 2 == 0, "phase": phase}}), flush=True)

            progress("start")
            with self.subTest(source=row["source"], selected=row["indexes"],
                    discard=row["discard_levels"], resized=row["resized"], stream=stream), \
                 cp.cuda.ExternalStream(int(getattr(stream, "ptr", stream))), open_reader(fact) as reader:
                options = dict(stream=stream, discard_levels=row["discard_levels"],
                    decoder_partitions=row.get("partitions", 4), jpeg2000_pool=pool, overview_policy="auto",
                    memory_budget_bytes=64 << 20, return_receipt=True)
                bip = families or number % 2 == 0
                backing, output = padded_output(cp, expected.shape, expected.dtype, bip=bip)
                actual, receipt = reader.read(out=output, indexes=row["indexes"],
                    fill_value=row["fill"], boundless=row["boundless"], **options)
                self.assertIs(actual, output)
                self.assertEqual(receipt.decoder_partitions_effective, row.get("partitions", 4))
                np.testing.assert_array_equal(cp.asnumpy(backing),
                    padded_reference(backing.shape, expected, bip=bip))
                assert_read_receipt(self, receipt, output, expected, selected, supplied=True)
                progress("pixels")
                masks_backing, masks_output = padded_output(cp, expected.shape, np.dtype("uint8"), bip=bip)
                masks_actual, masks_receipt = reader.read_masks(row["indexes"],
                    out=masks_output, boundless=row["boundless"], **options)
                self.assertIs(masks_actual, masks_output)
                np.testing.assert_array_equal(cp.asnumpy(masks_backing),
                    padded_reference(masks_backing.shape, wanted_masks, bip=bip))
                self.assertEqual(masks_receipt.decoder_partitions_effective,
                                 0 if all(value is None for value in fact["nodata"]) else row.get("partitions", 4))
                if families:
                    allocated_masks, _ = reader.read_masks(row["indexes"], out_shape=expected.shape,
                        boundless=row["boundless"], **options)
                    np.testing.assert_array_equal(cp.asnumpy(allocated_masks), wanted_masks)
                progress("band-masks")
                dataset_backing, dataset_output = padded_output(cp, expected.shape[-2:], np.dtype("uint8"))
                dataset_actual, _ = reader.dataset_mask(out=dataset_output,
                    boundless=row["boundless"], **options)
                self.assertIs(dataset_actual, dataset_output)
                np.testing.assert_array_equal(cp.asnumpy(dataset_backing),
                    padded_reference(dataset_backing.shape, np.any(validity, axis=0).astype("uint8") * 255))
                progress("dataset-mask")
                allocated, allocated_receipt = reader.read(row["indexes"], out_shape=expected.shape,
                    fill_value=row["fill"], boundless=row["boundless"], **options)
                np.testing.assert_array_equal(cp.asnumpy(allocated), expected)
                self.assertEqual(allocated_receipt.decoder_partitions_effective, row.get("partitions", 4))
                if row["fill"] is None:
                    wanted = original[np.asarray(selected) - 1]
                    np.testing.assert_array_equal(cp.asnumpy(actual), wanted.reshape(expected.shape))
                # jpeg2000-prepared-lifecycle.md: drained work returns every shared codec claim.
                self.assertEqual(pool.info().leased_states, 0)
                progress("complete")
        pool.trim()
        self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))





@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PublicMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)

    def test_large_generated_mask_uses_workspace_budget(self):
        fact = FACTS["allvalid_u8"]
        _, masks = reference(fact, 0)
        height, width = 8193, 8192
        limit = 64 << 20
        with open_reader(fact) as reader:
            actual, receipt = reader.read_masks(1, out_shape=(height, width), return_receipt=True)
            expected = np.broadcast_to(masks[0, 0, 0], (height, width))
            np.testing.assert_array_equal(actual.get(), expected)
            self.assertGreater(receipt.output_bytes, limit)
            self.assertEqual(receipt.allocated_output_bytes, actual.nbytes)
            self.assertEqual(receipt.caller_output_bytes, 0)
            self.assertEqual(receipt.intermediate_device_capacity_bytes, 0)
            with self.assertRaises(ResourceLimitError) as caught:
                reader.read_masks(1, out_shape=(height, width), memory_budget_bytes=limit)
            self.assertEqual(caught.exception.code, 8)

    def test_large_converted_pixels_use_workspace_budget(self):
        fact = FACTS["raw_u8_c1"]
        pixels, _ = reference(fact, 0)
        expected = pixels[0].repeat(256, axis=0).repeat(129, axis=1).astype(np.float32)
        limit = 64 << 20
        for partitions in (1, "auto"):
            with self.subTest(partitions=partitions), open_reader(fact) as reader:
                options = dict(out_shape=expected.shape, out_dtype="float32", decoder_partitions=partitions)
                actual, receipt = reader.read(1, return_receipt=True, **options)
                np.testing.assert_array_equal(actual.get(), expected)
                self.assertGreater(receipt.output_bytes, limit)
                self.assertEqual(receipt.allocated_output_bytes, expected.nbytes)
                self.assertEqual(receipt.caller_output_bytes, 0)
                self.assertGreater(receipt.intermediate_device_capacity_bytes, 0)
                with self.assertRaises(ResourceLimitError) as caught:
                    reader.read(1, memory_budget_bytes=limit, **options)
                self.assertEqual(caught.exception.code, 8)

    def test_public_partitioned_raw_singleband_and_safe_source_families(self):
        partitioned_pairs(self, cp, families=True)

    def test_retained_partition_coverage_preserves_in_image_nodata_samples(self):
        from cugeo.raster._affine import Affine
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge
        from cugeo.raster.io._jpeg2000_partition_cuda import partition_callbacks
        from cugeo.raster.io._reader_cuda import _wait_and_close

        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["native_nodata_u16"]
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool, cp.cuda.Stream(non_blocking=True) as stream:
            for discard, affine in ((0, False), (1, False), (0, True)):
                with self.subTest(discard=discard, affine=affine), open_reader(fact) as reader:
                    source, info = reader._require_open(), reader.metadata.images[0]
                    pixels, _ = reference(fact, discard)
                    shape = (37, 49) if affine else pixels.shape[-2:]
                    if affine:
                        pixels = sample_reference(fact, pixels,
                            RasterWindow(0, 0, info.width, info.height), False, shape, 0)
                    expected = pixels[[2, 0, 2]]
                    backing, output = padded_output(cp, expected.shape, expected.dtype, bip=True)
                    publication = dict(output.__cuda_array_interface__)
                    callbacks = partition_callbacks(source, info, output, publication,
                        indexes=(3, 1, 3), fills=(7,), mode=2, stream=stream, context=context,
                        budget=64 << 20, affine=affine, discard=discard,
                        source_shape=pixels.shape[-2:], owners=(reader._product_band,))
                    options = dict(context=context, producer_stream=stream.ptr, partitions=4,
                        max_compressed_bytes=1 << 28, device_scratch_bytes=None,
                        pinned_scratch_bytes=None, pool=pool, _retained=callbacks)
                    route = (source.read_partitioned_affine_device_into(output,
                        destination_shape=shape, destination_to_source=Affine.scale(
                            info.width / shape[1], info.height / shape[0]),
                        resampling=RasterResampling.nearest, **options) if affine else
                        source.read_partitioned_device_into(output, discard_levels=discard, **options))
                    _wait_and_close(route)
                    np.testing.assert_array_equal(cp.asnumpy(backing),
                        padded_reference(backing.shape, expected, bip=True))
                    self.assertEqual(pool.info().leased_states, 0)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_public_partitioned_live_record_budgets_precede_writes(self):
        self._partitioned_record_budgets(windowed=False)

    def test_public_partitioned_window_record_budgets_precede_writes(self):
        self._partitioned_record_budgets(windowed=True)

    def test_public_window_native_compressed_cap_precedes_submission(self):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge
        from cugeo.raster.io._jpeg2000_masks import record_cost
        from cugeo.raster.io._jpeg2000_prepared import Jpeg2000AffinePrepared

        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["native_nodata_u16"]
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool, cp.cuda.Stream(non_blocking=True) as stream:
            with open_reader(fact) as native_source:
                with native_source._require_open().prepare_device(context=context, stream=stream,
                        max_compressed_bytes=1 << 28, pool=pool) as prepared:
                    maximum = prepared.explain()["retained_compressed_bytes"]
            self.assertGreater(maximum, 1)
            for discard, window, boundless, shape in (
                    (0, RasterWindow(3, 5, 32, 16), False, (16, 32)),
                    (1, RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31)),
                    (0, RasterWindow(300, 200, 32, 16), True, (16, 32)),
                    (0, RasterWindow(-32, -16, 64, 32), True, (16, 32))):
                pixels, masks = reference(fact, discard)
                coverage = sample_reference(fact, np.ones((1, *pixels.shape[-2:]), dtype="uint8"),
                    window, boundless, shape, discard)
                pixels = sample_reference(fact, pixels, window, boundless, shape, discard)
                masks = sample_reference(fact, masks, window, boundless, shape, discard)
                expected = np.where((coverage if boundless else masks) == 0, 7, pixels)[[2, 0, 2]]
                for partitions in ("auto", 1, 4):
                    for warm in (False, True):
                        with self.subTest(discard=discard, window=window, partitions=partitions, warm=warm), \
                             stream, open_reader(fact) as reader:
                            source = reader._require_open()
                            backing, output = padded_output(cp, expected.shape, expected.dtype)
                            options = dict(window=window, boundless=boundless, stream=stream,
                                discard_levels=discard, decoder_partitions=partitions, overview_policy="auto",
                                jpeg2000_pool=pool, memory_budget_bytes=64 << 20, return_receipt=True)

                            def read(limit):
                                return reader.read(out=output, indexes=[3, 1, 3], fill_value=7,
                                    max_compressed_bytes=limit, **options)

                            if warm:
                                read(maximum)
                            self.assertEqual(bool(record_cost(source).source_identity), warm)
                            enqueue, submitted = Jpeg2000AffinePrepared.enqueue, []

                            def observe_enqueue(*args, **kwargs):
                                submitted.append(True)
                                return enqueue(*args, **kwargs)

                            for limit in (1, maximum - 1):
                                backing.fill(93)
                                with patch.object(Jpeg2000AffinePrepared, "enqueue", observe_enqueue):
                                    with self.assertRaises(CugeoRasterError) as caught:
                                        read(limit)
                                self.assertEqual(caught.exception.code, 3)
                                self.assertEqual(submitted, [])
                                np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                                self.assertEqual(bool(record_cost(source).source_identity), warm)
                                self.assertEqual(pool.info().leased_states, 0)
                            actual, _ = read(maximum)
                            self.assertIs(actual, output)
                            np.testing.assert_array_equal(cp.asnumpy(backing),
                                padded_reference(backing.shape, expected))
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def _partitioned_record_budgets(self, *, windowed):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["native_nodata_u16"]
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool, cp.cuda.Stream(non_blocking=True) as stream:
            cases = (((1, RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31)),
                      (0, RasterWindow(-32, -16, 64, 32), True, (16, 32)),
                      (0, RasterWindow(300, 200, 32, 16), True, (16, 32))) if windowed else
                     ((0, None, False, None), (1, None, False, None),
                      (0, None, False, (37, 49))))
            for discard, window, boundless, shape in cases:
                pixels, masks = reference(fact, discard)
                coverage = np.ones((1, *pixels.shape[-2:]), dtype="uint8")
                if shape is not None:
                    frame = window or RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
                    pixels = sample_reference(fact, pixels, frame, boundless, shape, discard)
                    masks = sample_reference(fact, masks, frame, boundless, shape, discard)
                    coverage = sample_reference(fact, coverage, frame, boundless, shape, discard)
                for kind in ("pixels", "masks", "dataset"):
                    with self.subTest(discard=discard, window=window, kind=kind), open_reader(fact) as reader:
                        expected = (np.where((coverage if boundless else masks) == 0, 7, pixels)[[2, 0, 2]] if kind == "pixels" else
                            masks[[2, 0, 2]] if kind == "masks" else
                            np.any(masks, axis=0).astype("uint8") * 255)
                        backing, output = padded_output(cp, expected.shape, expected.dtype)

                        def read(budget):
                            options = dict(stream=stream, decoder_partitions=4, discard_levels=discard,
                                jpeg2000_pool=pool, window=window, boundless=boundless,
                                memory_budget_bytes=budget, return_receipt=True)
                            if kind == "pixels":
                                return reader.read(out=output, indexes=[3, 1, 3], fill_value=7, **options)
                            if kind == "masks":
                                return reader.read_masks([3, 1, 3], out=output, **options)
                            return reader.dataset_mask(out=output, **options)

                        _, receipt = read(64 << 20)
                        exact = (backing.data.mem.size + receipt.intermediate_device_capacity_bytes +
                                 receipt.retained_host_bytes)
                        if windowed:
                            print(json.dumps({"jp2_window_budget": dict(kind=kind, discard=discard,
                                window=window.flatten(), exact=exact,
                                host=receipt.retained_host_bytes,
                                intermediate=receipt.intermediate_device_capacity_bytes)}), flush=True)
                        backing.fill(93)
                        with self.assertRaises(CugeoRasterError) as caught:
                            read(exact - 1)
                        self.assertEqual(caught.exception.code, 8)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                        self.assertEqual(pool.info().leased_states, 0)
                        actual, exact_receipt = read(exact)
                        self.assertIs(actual, output)
                        self.assertEqual(exact_receipt.retained_host_bytes, receipt.retained_host_bytes)
                        np.testing.assert_array_equal(cp.asnumpy(backing),
                            padded_reference(backing.shape, expected))
                        self.assertEqual(pool.info().leased_states, 0)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_public_partitioned_partial_failures_drain_before_reuse(self):
        self._partitioned_partial_failures(windowed=False)

    def test_public_partitioned_window_partial_failures_drain_before_reuse(self):
        self._partitioned_partial_failures(windowed=True)

    def _partitioned_partial_failures(self, *, windowed):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge
        path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not path:
            raise RuntimeError("partial-failure qualification requires the real failure preload")
        control = ct.CDLL(path)
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_successful_decodes.restype = ct.c_uint
        control.cugeo_test_affine_record_failure.argtypes = [ct.c_size_t, ct.c_uint]
        control.cugeo_test_release_gather_gate.argtypes = []
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["native_nodata_tiled"]
        original, validity = reference(fact, 0)
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool, cp.cuda.Stream(non_blocking=True) as stream:
            cases = (((1, RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31)),
                      (0, RasterWindow(-4, -4, 40, 24), True, (24, 40))) if windowed else
                     ((0, None, False, original.shape[-2:]), (0, None, False, (37, 49))))
            for discard, window, boundless, shape in cases:
                original, validity = reference(fact, discard)
                frame = window or RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
                coverage = sample_reference(fact, np.ones((1, *original.shape[-2:]), dtype="uint8"),
                    frame, boundless, shape, discard)
                pixels = sample_reference(fact, original, frame, boundless, shape, discard)
                masks = sample_reference(fact, validity, frame, boundless, shape, discard)
                for kind in ("pixels", "masks", "dataset"):
                    for failure in ("decode", "finish"):
                        with self.subTest(window=window, discard=discard, kind=kind, failure=failure), open_reader(fact) as reader:
                            expected = (np.where((coverage if boundless else masks) == 0, 7, pixels)[[2, 0, 2]] if kind == "pixels" else
                                masks[[2, 0, 2]] if kind == "masks" else
                                np.any(masks, axis=0).astype("uint8") * 255)
                            backing, output = padded_output(cp, expected.shape, expected.dtype)
                            options = dict(stream=stream, decoder_partitions=4, jpeg2000_pool=pool,
                                window=window, boundless=boundless, discard_levels=discard,
                                memory_budget_bytes=64 << 20, overview_policy="auto", return_receipt=True)

                            def read():
                                if kind == "pixels":
                                    return reader.read(out=output, indexes=[3, 1, 3], fill_value=7, **options)
                                if kind == "masks":
                                    return reader.read_masks([3, 1, 3], out=output, **options)
                                return reader.dataset_mask(out=output, **options)

                            if failure == "decode":
                                control.cugeo_test_decode_failure_after(2)
                                try:
                                    with self.assertRaises(CugeoRasterError) as caught:
                                        read()
                                    self.assertEqual(caught.exception.code, 4)
                                    self.assertGreater(control.cugeo_test_successful_decodes(), 0)
                                finally:
                                    control.cugeo_test_decode_failure_after(0)
                            else:
                                library = bridge._library()
                                name = ("cugeo_raster_mask_cuda_any_valid" if kind == "dataset" else
                                        "cugeo_raster_mask_cuda_finish_pixels")
                                submit, calls = getattr(library, name), 0

                                def fail_second(*args):
                                    nonlocal calls
                                    calls += 1
                                    if calls != 2:
                                        return submit(*args)
                                    control.cugeo_test_affine_record_failure(stream.ptr, 1)
                                    releaser = threading.Thread(target=control.cugeo_test_release_gather_gate)
                                    releaser.start()
                                    try:
                                        return submit(*args)
                                    finally:
                                        control.cugeo_test_affine_record_failure(0, 0)
                                        releaser.join(20)
                                        self.assertFalse(releaser.is_alive())

                                with patch.object(library, name, fail_second):
                                    with self.assertRaises(CugeoRasterError) as caught:
                                        read()
                                self.assertEqual(caught.exception.code, 6)
                            self.assertEqual(pool.info().leased_states, 0)
                            snapshot = cp.asnumpy(backing)
                            wanted = padded_reference(backing.shape, expected)
                            changed = snapshot != 93
                            np.testing.assert_array_equal(snapshot[changed], wanted[changed])
                            stream.synchronize()
                            np.testing.assert_array_equal(cp.asnumpy(backing), snapshot)
                            actual, _ = read()
                            self.assertIs(actual, output)
                            np.testing.assert_array_equal(cp.asnumpy(backing), wanted)
                            self.assertEqual(pool.info().leased_states, 0)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_allvalid_masks_charge_existing_source_snapshot_without_decode(self):
        from cugeo.raster.io import _masks_cuda as bridge
        from cugeo.raster.io._jpeg2000_masks import record_cost
        fact = FACTS["allvalid_tiled"]
        expected = reference(fact, 0)[1]
        with cp.cuda.Stream(non_blocking=True) as stream, open_reader(fact) as reader:
            source = reader._require_open()
            self.assertEqual(record_cost(source).source_payload_bytes, 0)
            for warm in (False, True):
                if warm:
                    reader.read([3, 1, 3], stream=stream, decoder_partitions=4,
                        memory_budget_bytes=64 << 20, return_receipt=True)
                cost = record_cost(source)
                self.assertEqual(bool(cost.source_identity), warm)
                if warm:
                    self.assertGreater(cost.source_payload_bytes, (Path(source.path)).stat().st_size)
                for dataset in (False, True):
                    with self.subTest(warm=warm, dataset=dataset):
                        wanted = (np.any(expected, axis=0).astype("uint8") * 255 if dataset else
                                  expected[[2, 0, 2]])
                        backing, output = padded_output(cp, wanted.shape, np.dtype("uint8"))

                        def read(budget):
                            options = dict(out=output, stream=stream, decoder_partitions=4,
                                memory_budget_bytes=budget, return_receipt=True)
                            return (reader.dataset_mask(**options) if dataset else
                                    reader.read_masks([3, 1, 3], **options))

                        _, receipt = read(64 << 20)
                        self.assertEqual((receipt.codec, receipt.decoded_bytes,
                            receipt.host_to_device_bytes, receipt.decoder_partitions_effective), ("none", 0, 0, 0))
                        self.assertEqual(receipt.retained_host_bytes, cost.source_payload_bytes +
                            bridge.primitive_host_bytes() * (expected.shape[0] + int(dataset)))
                        exact = (backing.data.mem.size + receipt.intermediate_device_capacity_bytes +
                                 receipt.retained_host_bytes)
                        backing.fill(93)
                        with self.assertRaises(CugeoRasterError) as caught:
                            read(exact - 1)
                        self.assertEqual(caught.exception.code, 8)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                        actual, _ = read(exact)
                        self.assertIs(actual, output)
                        np.testing.assert_array_equal(cp.asnumpy(backing),
                            padded_reference(backing.shape, wanted))
                        self.assertEqual(record_cost(source).source_identity, cost.source_identity)

    def test_public_stream_producers_and_complete_backing_record_budget(self):
        fact = FACTS["native_nodata_u16"]
        pixels, masks = reference(fact, 0)
        window, shape = RasterWindow(.25, .25, 31, 15), (3, 5)
        original = sample_reference(fact, pixels, window, False, shape, 0)
        valid = sample_reference(fact, masks, window, False, shape, 0)
        expected = np.where(valid == 0, 7, original)[[2, 0, 2]]
        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        for selected in (0, 1, 2, cp.cuda.Stream(non_blocking=True), None):
            with self.subTest(stream=selected), producer, open_reader(fact) as reader:
                backing, output = padded_output(cp, expected.shape, expected.dtype)
                actual, receipt = reader.read(out=output, indexes=[3, 1, 3], window=window,
                    fill_value=7, stream=selected, overview_policy="base", return_receipt=True)
                self.assertIs(actual, output)
                exact = backing.data.mem.size + receipt.intermediate_device_capacity_bytes + receipt.retained_host_bytes
                returned, exact_receipt = reader.read(out=output, indexes=[3, 1, 3], window=window,
                    fill_value=7, stream=selected, overview_policy="base", return_receipt=True,
                    memory_budget_bytes=exact)
                self.assertIs(returned, output)
                self.assertEqual(exact_receipt.intermediate_device_capacity_bytes,
                                 receipt.intermediate_device_capacity_bytes)
                np.testing.assert_array_equal(cp.asnumpy(output), expected)
                output.fill(93)
                producer.synchronize()
                with self.assertRaises(CugeoRasterError) as caught:
                    reader.read(out=output, indexes=[3, 1, 3], window=window, fill_value=7,
                        stream=selected, overview_policy="base", memory_budget_bytes=exact - 1)
                self.assertEqual(caught.exception.code, 8)
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                actual = reader.read(out=output, indexes=[3, 1, 3], window=window,
                    fill_value=7, stream=selected, overview_policy="base")
                completion = cp.cuda.Event()
                completion.record(producer if selected is None else cp.cuda.ExternalStream(
                    getattr(selected, "ptr", selected)))
                with consumer:
                    consumer.wait_event(completion)
                    observed = actual.copy()
                consumer.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(observed), expected)
                for retirement in reader._read_retirements:
                    retirement.join()

    def test_public_semantic_invalid_outputs_stay_untouched(self):
        from cugeo.raster.io._mask_views_cuda import _ArrayView
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, open_reader(FACTS["native_nodata"]) as reader:
            backing, output = padded_output(cp, (3, 3, 5), np.dtype("uint8"))
            readonly = _ArrayView(output, {**output.__cuda_array_interface__,
                "data": (output.data.ptr, True)})
            semantic = ((output[0], {}, ValueError), (output[:, :, ::-1], {}, ValueError),
                        (readonly, {}, ValueError))
            for value, options, kind in semantic:
                with self.subTest(shape=value.__cuda_array_interface__["shape"]):
                    with self.assertRaises(kind):
                        reader.read(out=value, indexes=[3, 1, 3], window=RasterWindow(0, 0, 31, 15),
                                         stream=stream, **options)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
            for options in ({"device_scratch_bytes": 1}, {"pinned_scratch_bytes": 1}):
                with self.subTest(options=options):
                    with self.assertRaises(CugeoRasterError) as caught:
                        reader.read(out=output, indexes=[3, 1, 3], window=RasterWindow(0, 0, 31, 15),
                                         stream=stream, **options)
                    self.assertEqual(caught.exception.code, 1)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
            with self.assertRaises(ValueError):
                reader.read(out=output, indexes=[3, 1, 3], window=RasterWindow(0, 0, 31, 15),
                                 decoder_partitions=2, stream=stream)
            np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_public_unsupported_profiles_fill_and_resource_limits_stay_untouched(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, open_reader(FACTS["native_nodata"]) as reader:
            backing, output = padded_output(cp, (3, 3, 5), np.dtype("uint8"))
            for options, code in (({"fill_value": np.longdouble(7.5)}, 2),
                                  ({"memory_budget_bytes": 1}, 8), ({"max_compressed_bytes": 1}, 3)):
                with self.subTest(options=options):
                    with self.assertRaises(CugeoRasterError) as caught:
                        reader.read(out=output, indexes=[3, 1, 3], window=RasterWindow(0, 0, 31, 15),
                                         stream=stream, **options)
                    self.assertEqual(caught.exception.code, code)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
            wrong_dtype = cp.full(output.shape, 93, dtype="int8")
            with self.assertRaises(CugeoRasterError) as caught:
                reader.read(out=wrong_dtype, indexes=[3, 1, 3], stream=stream)
            self.assertEqual(caught.exception.code, 2)
            np.testing.assert_array_equal(cp.asnumpy(wrong_dtype), 93)
        with self.assertRaises(CugeoRasterError) as caught:
            open_reader(FACTS["alpha"])
        self.assertEqual(caught.exception.code, 2)
        for name in ("external", "pam", "gml_unknown", "gml_nil"):
            fact = FACTS[name]
            with self.subTest(source=name), stream, open_reader(fact) as reader:
                backing, output = padded_output(cp, tuple(fact["shape"]), np.dtype(fact["dtype"]))
                with self.assertRaises(CugeoRasterError) as caught:
                    reader.read(out=output, fill_value=7, stream=stream, overview_policy="base")
                self.assertEqual(caught.exception.code, 2)
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                actual, _ = reader.read(out=output, stream=stream, overview_policy="base", return_receipt=True)
                np.testing.assert_array_equal(cp.asnumpy(actual), reference(fact, 0)[0])
        fact = FACTS["geojp2_mask"]
        with stream, open_reader(fact) as reader:
            original, masks = reference(fact, 0)
            expected = np.where(masks == 0, 7, original)
            actual, _ = reader.read(fill_value=7, stream=stream, overview_policy="base", return_receipt=True)
            np.testing.assert_array_equal(cp.asnumpy(actual), expected)

    def test_public_preserves_original_supplied_producer_publication(self):
        from cugeo.raster.io import _masks_cuda as bridge
        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        library = bridge._core._lib()
        record = library.cudaEventRecord
        record.argtypes, record.restype = [ct.c_void_p, ct.c_void_p], ct.c_int
        reached = []

        def reject_producer(event, writer):
            if writer.value == producer.ptr:
                reached.append(True)
                return 1
            return record(event, writer)

        for name, window, shape, partitions, discard in (
                ("native_nodata", RasterWindow(.25, .25, 31, 15), (3, 5), 1, 0),
                ("native_nodata_tiled", None, (193, 257), 4, 0),
                ("native_nodata_tiled", None, (97, 129), 4, 1),
                ("native_nodata_tiled", None, (37, 49), 4, 0),
                ("native_nodata_tiled", RasterWindow(.25, 1.25, 63.5, 31.5), (7, 31), 4, 1)):
            with self.subTest(source=name, shape=shape, discard=discard), \
                 producer, open_reader(FACTS[name]) as reader:
                backing, output = padded_output(cp, (3, *shape), np.dtype("uint8"))
                reached.clear()
                with patch.object(library, "cudaEventRecord", reject_producer):
                    with self.assertRaises(CugeoRasterError):
                        reader.read(out=output, indexes=[3, 1, 3], window=window,
                            fill_value=7, stream=consumer, decoder_partitions=partitions,
                            discard_levels=discard, overview_policy="auto")
                self.assertTrue(reached)
                producer.synchronize()
                consumer.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_public_pending_retirement_retains_source_product_output_and_pool(self):
        self._pending_retirement(((name, 1, 0, True) for name in
                                  ("native_nodata", "safe_finite", "safe_absent")))

    def test_public_partitioned_pending_retirement_retains_source_output_and_pool(self):
        self._pending_retirement((("native_nodata_tiled", 4, 0, False),
                                  ("native_nodata_tiled", 4, 1, False),
                                  ("native_nodata_tiled", 4, 0, True)))

    def test_public_partitioned_pending_masks_retain_output_and_pool(self):
        for kind in ("masks", "dataset_mask"):
            self._pending_retirement((("native_nodata_tiled", 4, 0, False),
                                      ("native_nodata_tiled", 4, 1, False),
                                      ("native_nodata_tiled", 4, 0, True)), kind=kind)

    def test_public_partitioned_window_pending_retirement_retains_owners(self):
        for kind in ("pixels", "masks", "dataset_mask"):
            self._pending_retirement((
                ("native_nodata_tiled", 4, 1, True,
                 RasterWindow(.25, 1.25, 63.5, 31.5), (7, 31), False),
                ("safe_finite_tiled", 4, 0, True,
                 RasterWindow(-4, -4, 40, 24), (24, 40), True)), kind=kind)

    def _pending_retirement(self, cases, *, kind="pixels"):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge, _reader_cuda as ordinary
        from cugeo.raster.io._jpeg2000_partition import _PartitionWorkers
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        stream, release = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        hold = cp.RawKernel('extern "C" __global__ void hold(unsigned *g) { while(atomicAdd(g,0u)==0u) {} }', 'hold')
        unlock = cp.RawKernel('extern "C" __global__ void unlock(unsigned *g) { atomicExch(g,1u); }', 'unlock')
        with release:
            flag = cp.ones(1, dtype="uint32")
            hold((1,), (1,), (flag,))
            unlock((1,), (1,), (flag,))
        release.synchronize()
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool:
            for case in cases:
                name, partitions, discard, affine = case[:4]
                with self.subTest(source=name, partitions=partitions, discard=discard, affine=affine, kind=kind):
                    fact = FACTS[name]
                    pixels, masks = reference(fact, discard)
                    window, shape, boundless = (case[4:] if len(case) > 4 else (
                        RasterWindow(.25, .25, 31, 15) if partitions == 1 else
                        RasterWindow(0, 0, fact["shape"][2], fact["shape"][1]),
                        (3, 5) if partitions == 1 else (37, 49) if affine else pixels.shape[-2:], False))
                    original = sample_reference(fact, pixels, window, boundless, shape, discard)
                    valid = sample_reference(fact, masks, window, boundless, shape, discard)
                    coverage = sample_reference(fact, np.ones((1, *pixels.shape[-2:]), dtype="uint8"),
                        window, boundless, shape, discard)
                    selected = [fact["shape"][0], 1, fact["shape"][0]]
                    expected = np.where((coverage if boundless else valid) == 0, 7, original)[np.asarray(selected) - 1]
                    if kind == "masks":
                        expected = valid[np.asarray(selected) - 1]
                    elif kind == "dataset_mask":
                        expected = np.any(valid, axis=0).astype("uint8") * 255
                    reader = open_reader(fact)
                    with stream:
                        output = cp.empty(expected.shape, dtype=expected.dtype)
                        options = dict(window=window, boundless=boundless, stream=stream,
                                       overview_policy="auto" if discard else "base", jpeg2000_pool=pool,
                                       discard_levels=discard, decoder_partitions=partitions)

                        def read(**extra):
                            if kind == "pixels":
                                return reader.read(out=output, indexes=selected, fill_value=7, **options, **extra)
                            if kind == "masks":
                                return reader.read_masks(selected, out=output, **options, **extra)
                            return reader.dataset_mask(out=output, **options, **extra)

                        warm, receipt = read(return_receipt=True)
                        self.assertEqual(receipt.decoder_partitions_effective, partitions)
                        del warm
                    with release:
                        flag.fill(0)
                    release.synchronize()
                    main_thread = threading.get_ident()
                    observe = ordinary._wait_and_close
                    finisher = "any_valid" if kind == "dataset_mask" else "finish_pixels"
                    finish = getattr(bridge, finisher)
                    controller_read = _PartitionWorkers.read
                    remaining = 1

                    def count_actual_jobs(workers, destination, interface, windows, *args, **kwargs):
                        nonlocal remaining
                        remaining = len(windows)
                        return controller_read(workers, destination, interface, windows, *args, **kwargs)

                    def observe_in_retirement(route):
                        if threading.get_ident() == main_thread and (partitions == 1 or
                                route.route.endswith("mask-finish-partitioned")):
                            with release:
                                unlock((1,), (1,), (flag,))
                            release.synchronize()
                            observe(route)
                            self.fail("plain arrays must not observe completion on the caller")
                        return observe(route)

                    def finish_after_gate(*args, **kwargs):
                        nonlocal remaining
                        remaining -= 1
                        if remaining == 0:
                            hold((1,), (1,), (flag,), stream=stream)
                        return finish(*args, **kwargs)

                    closing, closed, failures = threading.Event(), threading.Event(), []

                    def close_reader():
                        try:
                            reader.close()
                        except BaseException as error:
                            failures.append(error)
                        finally:
                            closed.set()

                    try:
                        with stream, \
                             patch.object(ordinary, "_wait_and_close", observe_in_retirement), \
                             patch.object(bridge, finisher, finish_after_gate), \
                             patch.object(_PartitionWorkers, "read", count_actual_jobs):
                            returned = read()
                            self.assertIs(returned, output)
                            self.assertFalse(stream.done)
                            retained = weakref.ref(output)
                            del returned, output
                            gc.collect()
                            self.assertIsNotNone(retained())
                            closer = threading.Thread(target=close_reader)
                            retirement = reader._read_retirements[-1]
                            join = retirement.join

                            def observe_join():
                                closing.set()
                                join()

                            with patch.object(retirement, "join", observe_join):
                                closer.start()
                                closing.wait()
                                self.assertFalse(closed.is_set())
                                self.assertGreater(pool.info().leased_states, 0)
                                visible = retained()
                    finally:
                        with release:
                            unlock((1,), (1,), (flag,))
                        release.synchronize()
                    closer.join()
                    self.assertEqual(failures, [])
                    for retirement in reader._read_retirements:
                        retirement.join()
                    np.testing.assert_array_equal(cp.asnumpy(visible), expected)
                    del visible
                    gc.collect()
                    self.assertIsNone(retained())
                    self.assertEqual(pool.info().leased_states, 0)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_public_partial_decode_failure_drains_before_recovery(self):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge
        path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not path:
            raise RuntimeError("public partial-decode qualification requires the real failure-boundary preload")
        control = ct.CDLL(path)
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_successful_decodes.restype = ct.c_uint
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["raw_u8_c4"]
        shape, window = (31, 43), RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
        expected = sample_reference(fact, reference(fact, 1)[0], window, False, shape, 1)[[3, 0, 3]]
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool:
            for selected in (0, 1, 2, cp.cuda.Stream(non_blocking=True)):
                with self.subTest(stream=selected), cp.cuda.ExternalStream(getattr(selected, "ptr", selected)), open_reader(fact) as reader:
                    backing, output = padded_output(cp, expected.shape, expected.dtype)
                    options = dict(window=window, discard_levels=1, stream=selected,
                                   jpeg2000_pool=pool, return_receipt=True)
                    reader.read(out=output, indexes=[4, 1, 4], **options)
                    backing.fill(93)
                    control.cugeo_test_decode_failure_after(2)
                    try:
                        with self.assertRaises(CugeoRasterError) as caught:
                            reader.read(out=output, indexes=[4, 1, 4], **options)
                        self.assertEqual(caught.exception.code, 4)
                        self.assertGreater(control.cugeo_test_successful_decodes(), 0)
                    finally:
                        control.cugeo_test_decode_failure_after(0)
                    self.assertEqual(pool.info().leased_states, 0)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                    actual, _ = reader.read(out=output, indexes=[4, 1, 4], **options)
                    np.testing.assert_array_equal(cp.asnumpy(actual), expected)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_public_partial_finisher_submission_drains_original_owners(self):
        from cugeo.raster.io import _masks_cuda as bridge
        path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not path:
            raise RuntimeError("public finisher failure qualification requires the real boundary preload")
        control = ct.CDLL(path)
        control.cugeo_test_affine_record_failure.argtypes = [ct.c_size_t, ct.c_uint]
        control.cugeo_test_release_gather_gate.argtypes = []
        stream = cp.cuda.Stream(non_blocking=True)
        fact = FACTS["native_nodata"]
        window, shape = RasterWindow(.25, .25, 31, 15), (3, 5)
        pixels, masks = reference(fact, 0)
        original = sample_reference(fact, pixels, window, False, shape, 0)
        valid = sample_reference(fact, masks, window, False, shape, 0)
        expected = np.where(valid == 0, 7, original)[[2, 0, 2]]
        library = bridge._library()
        submit = library.cugeo_raster_mask_cuda_finish_pixels

        def fail_record(*args):
            control.cugeo_test_affine_record_failure(stream.ptr, 1)
            releaser = threading.Thread(target=control.cugeo_test_release_gather_gate)
            releaser.start()
            try:
                return submit(*args)
            finally:
                control.cugeo_test_affine_record_failure(0, 0)
                releaser.join(20)
                self.assertFalse(releaser.is_alive(), "finisher submission did not reach the real failure gate")

        with stream, open_reader(fact) as reader:
            for dtype in (expected.dtype, np.dtype("float64")):
                output = cp.full(expected.shape, 93, dtype=dtype)
                options = dict(window=window, fill_value=7, stream=stream, overview_policy="base", return_receipt=True)
                with patch.object(library, "cugeo_raster_mask_cuda_finish_pixels", fail_record):
                    with self.assertRaises(CugeoRasterError) as caught:
                        reader.read(out=output, indexes=[3, 1, 3], **options)
                self.assertEqual(caught.exception.code, 6)
                actual, _ = reader.read(out=output, indexes=[3, 1, 3], **options)
                np.testing.assert_array_equal(cp.asnumpy(actual), expected)


if __name__ == "__main__":
    unittest.main()
