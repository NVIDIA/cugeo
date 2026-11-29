# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand retained codec/finisher composition; ordinary dispatch is separate."""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

import base64
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import subprocess
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from cugeo.raster import io, diagnostics, CugeoRasterError, _read_geometry as geometry
from cugeo.raster.io.sentinel2 import Sentinel2Product
from cugeo.raster.io import _masks_cuda as bridge
from cugeo.raster.io._jpeg2000_pixels_cuda import finish_read
from cugeo.raster.io._jpeg2000_masks import record_cost, record_payload_bytes, sample_spec
from cugeo.raster.io._reader_cuda import (_AllocatedReadOutput, _DeviceRoute, _affine_read,
                                        _jpeg2000_route, _wait_and_close)
from cugeo.raster.io._presentation import _jpeg2000_resolution_shape
from python_tests.test_jpeg2000_masks_cuda import reference, sample_reference

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/data/jpeg2000_masks"
FACTS = json.loads((CORPUS / "oracles.json").read_text())


def open_reader(fact):
    if "product" not in fact:
        return io.open(CORPUS / fact["path"])
    with Sentinel2Product(CORPUS / fact["product"]) as product:
        return product.open_band("B02", resolution_metres=10)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PixelFinishing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)
        cls.context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        reference = os.environ["CUGEO_RASTERIO_FILL_PYTHON"]
        cls.reference = json.loads(subprocess.check_output(
            [reference, str(ROOT / "scripts/probe_jpeg2000_fill_reference.py")], text=True))["cases"]

    def test_public_destination_conversion_native_reduced_and_sampled(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        for name, discard in (("allvalid_u8", 0), ("native_nodata_u16", 1),
                              ("native_nodata_tiled", 0), ("safe_zero", 0)):
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            window = RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
            for shape in (pixels.shape[-2:], (7, 11)):
                raw = sample_reference(fact, pixels, window, False, shape, discard)
                valid = sample_reference(fact, masks, window, False, shape, discard)
                selected = (pixels.shape[0], 1, pixels.shape[0])
                for dtype in TYPES:
                    expected = np.array([converted(float(v), dtype) for v in raw.ravel()],
                                        dtype=dtype).reshape(raw.shape)
                    expected[valid == 0] = converted(300.5, dtype)
                    expected = expected[np.asarray(selected) - 1]
                    with self.subTest(source=name, discard=discard, shape=shape, dtype=dtype), \
                         cp.cuda.Stream(non_blocking=True) as stream:
                        with stream:
                            backing = cp.full((3, shape[0] + 2, 2 * shape[1] + 3), 93, dtype=dtype)
                            output = backing[:, 1:-1, 1:1 + 2 * shape[1]:2]
                            reader = open_reader(fact)
                            actual, receipt = reader.read(selected, out=output, fill_value=300.5,
                                stream=stream, discard_levels=discard, return_receipt=True)
                            self.assertIs(actual, output)
                            allocated = reader.read(selected, out_shape=expected.shape, out_dtype=dtype,
                                fill_value=300.5, stream=stream, discard_levels=discard)
                            reader.close()
                            consumed = allocated.copy()
                        stream.synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)
                        np.testing.assert_array_equal(cp.asnumpy(consumed), expected, strict=True)
                        canary = cp.asnumpy(backing)
                        canary[:, 1:-1, 1:1 + 2 * shape[1]:2] = 93
                        np.testing.assert_array_equal(canary, 93)
                        self.assertEqual(receipt.output_bytes, expected.nbytes)
                        self.assertIn(receipt.device_to_host_bytes, (None, 0))

    def test_explicit_comparator_converts_into_strided_destinations(self):
        from python_tests.extension_support import require_backend
        require_backend(self, "nvimagecodec")
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        fact = FACTS["allvalid_u16"]
        pixels, _ = reference(fact, 0)
        for dtype in TYPES:
            expected = np.array([converted(float(v), dtype) for v in pixels.ravel()],
                                dtype=dtype).reshape(pixels.shape)
            with self.subTest(dtype=dtype), cp.cuda.Stream(non_blocking=True) as stream:
                with stream, open_reader(fact) as reader:
                    backing = cp.full((pixels.shape[0], pixels.shape[1], pixels.shape[2] * 2), 93, dtype=dtype)
                    output = (cp.empty((*pixels.shape[1:], pixels.shape[0]), dtype=dtype).transpose(2, 0, 1)
                              if dtype == "uint16" else backing[:, :, ::2])
                    self.assertIs(reader.read(out=output, backend="nvimagecodec", stream=stream), output)
                np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)
                np.testing.assert_array_equal(cp.asnumpy(backing[:, :, 1::2]), 93)

    def test_bilinear_converts_after_native_source_rounding(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES
        from scripts.generate_read_sampling_reference import analytic

        fact = FACTS["allvalid_u16"]
        pixels, _ = reference(fact, 0)
        case = dict(window=["2", "2", "4", "4"], source_hw=pixels.shape[-2:],
            output=(8, 8), method="bilinear", dtype="uint16", nodata=None,
            fill=None, boundless=False, validity="preserve")
        sampled = analytic(case, pixels)[1]
        for dtype in TYPES:
            expected = np.array([converted(float(v), dtype) for v in sampled.ravel()],
                                dtype=dtype).reshape(sampled.shape)
            with self.subTest(dtype=dtype), cp.cuda.Stream(non_blocking=True) as stream:
                with stream, open_reader(fact) as reader:
                    output = cp.empty((*expected.shape[1:], expected.shape[0]), dtype=dtype).transpose(2, 0, 1)
                    self.assertIs(reader.read(out=output, window=RasterWindow(2, 2, 4, 4),
                        resampling=RasterResampling.bilinear, stream=stream, overview_policy="base"), output)
                np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)

    def test_conversion_charges_exposed_native_records(self):
        from scripts.generate_read_sampling_reference import analytic
        from cugeo.raster.io import _pixels_cuda

        finish = _pixels_cuda.finish_read
        for backend, shape, warm, full in (
                ("nvjpeg2k", (8, 8), False, False), ("nvjpeg2k", (4, 4), False, False),
                ("nvimagecodec", (4, 4), False, False), ("nvimagecodec", (4, 4), True, False),
                ("nvjpeg2k", (16, 32), False, True), ("nvjpeg2k", (32, 64), False, True)):
            if not diagnostics.capabilities()[backend]:
                with self.subTest(backend=backend, shape=shape, warm=warm, full=full):
                    self.skipTest(f"native {backend} backend omitted")
                continue
            fact = FACTS["allvalid_u8" if full else "allvalid_u16"]
            pixels, _ = reference(fact, 0)
            window = (0, 0, fact["shape"][2], fact["shape"][1]) if full else (2, 2, 4, 4)
            method = RasterResampling.bilinear if backend == "nvjpeg2k" else RasterResampling.nearest
            case = dict(window=list(map(str, window)), source_hw=pixels.shape[-2:],
                output=shape, method=method.value, dtype=fact["dtype"], nodata=None,
                fill=None, boundless=False, validity="preserve")
            expected = analytic(case, pixels)[1].astype("float64")
            for stream in (cp.cuda.Stream.null, cp.cuda.Stream(non_blocking=True)):
                with self.subTest(backend=backend, shape=shape, warm=warm, full=full, stream=stream.ptr), \
                     stream, open_reader(fact) as reader:
                    if warm:
                        reader.read(out=cp.empty((1, 4, 4), dtype="uint16"),
                            window=RasterWindow(2, 2, 4, 4), resampling=RasterResampling.bilinear,
                            stream=stream, overview_policy="base")
                    quotes, retained, drained = [], [], []
                    def observe(raw, sampled, output, **options):
                        prepared = [resource.prepared for resource in raw.resources]
                        cached = reader._source._partition_workers if raw.execution is None else None
                        if cached is not None:
                            prepared.extend(cached.prepared)
                        if not prepared and raw.execution is not None and backend == "nvjpeg2k":
                            self.assertTrue(raw.execution._prepared_owner.closed)
                        costs = [record_cost(reader._source, owner) for owner in prepared or (None,)]
                        native = int(costs[0].source_payload_bytes) + sum(
                            int(getattr(cost, field + "_payload_bytes")) for cost in costs
                            for field in ("plan", "sampling_plan", "prepared", "execution"))
                        if raw.execution is None:
                            native -= sum(int(cost.execution_payload_bytes) for cost in costs)
                        device = output.data.mem.size + sampled.data.mem.size + sum(
                            bridge._backing_bytes(owner, bridge._descriptor(owner, writable=False)[0])
                            for resource in raw.resources for owner in resource.allocations)
                        common = bridge.finish_host_bytes(sampled, None, None, output,
                            indexes=options["indexes"], retained_device_bytes=device,
                            memory_budget_bytes=ct.c_size_t(-1).value)
                        quotes.append((native, common, device))
                        retained.extend(weakref.ref(owner) for owner in (
                            sampled, *raw.resources, *prepared,
                            *((raw.execution,) if raw.execution is not None else ())))
                        if raw.execution is None:
                            drained.append(raw.diagnostics["device_completion"] == "complete")
                            return finish(raw, sampled, output, **options)
                        wait = raw.execution.wait
                        def observe_wait():
                            wait()
                            facts = raw.execution.explain()
                            drained.append(facts["device_complete"] if backend == "nvimagecodec"
                                else facts["device_completion"] == "complete")
                        with patch.object(raw.execution, "wait", observe_wait):
                            return finish(raw, sampled, output, **options)
                    bands, height, width = expected.shape
                    backing = cp.full((bands, height + 2, width * 2 + 3), 93, dtype="float64")
                    output = backing[:, 1:-1, 1:1 + 2 * width:2]
                    options = dict(out=output, window=RasterWindow(*window),
                        resampling=method, stream=stream, overview_policy="base",
                        backend=backend, return_receipt=True)
                    with patch.object(_pixels_cuda, "finish_read", observe):
                        actual, receipt = reader.read(**options)
                        self.assertIs(actual, output)
                        np.testing.assert_array_equal(cp.asnumpy(actual), expected, strict=True)
                        native, common, device = quotes[-1]
                        if backend == "nvjpeg2k" or warm:
                            self.assertGreater(native, 0)
                        else:
                            self.assertEqual(native, 0)
                        exact = native + common + device
                        with self.subTest(check="retained records"):
                            self.assertEqual(receipt.retained_host_bytes, native + common)
                        with self.subTest(check="boundary budget"):
                            backing.fill(93)
                            with self.assertRaises(CugeoRasterError) as caught:
                                reader.read(**options, memory_budget_bytes=exact - 1)
                            self.assertEqual(caught.exception.code, 8)
                            np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                            if native:
                                self.assertTrue(drained[-1])
                        actual, receipt = reader.read(**options, memory_budget_bytes=exact)
                        self.assertIs(actual, output)
                        np.testing.assert_array_equal(cp.asnumpy(actual), expected, strict=True)
                        canary = cp.asnumpy(backing)
                        canary[:, 1:-1, 1:1 + 2 * width:2] = 93
                        np.testing.assert_array_equal(canary, 93)
                        reader.close()
                        gc.collect()
                        self.assertTrue(all(owner() is None for owner in retained))

    def test_boundless_conversion_preserves_source_invalid_values(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        fact = FACTS["native_nodata"]
        pixels, _ = reference(fact, 0)
        bands, height, width = pixels.shape
        for dtype in TYPES:
            expected = np.full((bands, height + 2, width + 2), converted(300.5, dtype), dtype=dtype)
            expected[:, 1:-1, 1:-1] = np.array([converted(float(v), dtype) for v in pixels.ravel()], dtype=dtype).reshape(pixels.shape)
            with self.subTest(dtype=dtype), cp.cuda.Stream(non_blocking=True) as stream:
                with stream, open_reader(fact) as reader:
                    output = cp.full(expected.shape, 93, dtype=dtype)
                    self.assertIs(reader.read(out=output, window=RasterWindow(-1, -1, width + 2, height + 2),
                        boundless=True, fill_value=300.5, stream=stream, overview_policy="base"), output)
                np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)

    def test_affine_controller_allocations_admit_before_next_allocation(self):
        from cugeo.raster._layout_cuda import CudaLayoutCopy
        from cugeo.raster.io import _jpeg2000_partition_cuda as adapter

        original_allocate, original_cost = CudaLayoutCopy.allocate_bip, adapter.record_cost
        minimum_checks = 0
        for name, window, boundless, shape, discard, partitions in (
                ("native_nodata_tiled", RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31), 1, 4),
                ("native_nodata_tiled", RasterWindow(-4, -4, 40, 24), True, (24, 40), 0, 4),
                ("native_nodata_tiled", RasterWindow(-.25, 1.25, 39.5, 20.5), False, (11, 19), 0, 2),
                ("native_nodata_u16", RasterWindow(0, 0, 257, 193), False, (37, 49), 0, 4)):
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            pixels = sample_reference(fact, pixels, window, boundless, shape, discard)
            validity = sample_reference(fact, masks, window, boundless, shape, discard)
            coverage = sample_reference(fact, np.ones_like(masks), window, boundless, shape, discard)
            for kind in ("pixels", "masks", "dataset"):
                expected = (np.where((coverage if boundless else validity) == 0, 7, pixels)[[2, 0, 2]]
                    if kind == "pixels" else validity[[2, 0, 2]] if kind == "masks" else
                    np.any(validity != 0, axis=0).astype("uint8") * 255)
                with self.subTest(source=name, window=window, kind=kind), \
                     cp.cuda.Stream(non_blocking=True) as stream, open_reader(fact) as reader:
                    memory_pool = cp.cuda.MemoryPool()
                    cupy_regions = []

                    def cupy_allocate(size):
                        pointer = memory_pool.malloc(size)
                        cupy_regions.append((int(pointer.mem.ptr), int(pointer.mem.size)))
                        return pointer

                    with cp.cuda.using_allocator(cupy_allocate):
                        height, width = expected.shape[-2:]
                        backing = cp.full((height + 2, width + 2) if expected.ndim == 2 else
                            (height + 2, width + 2, expected.shape[0] + 2), 93, dtype=expected.dtype)
                        output = (backing[1:-1, 1:-1] if expected.ndim == 2 else
                                  backing[1:-1, 1:-1, 1:-1].transpose(2, 0, 1))
                        wanted = np.full(backing.shape, 93, dtype=expected.dtype)
                        if expected.ndim == 2:
                            wanted[1:-1, 1:-1] = expected
                        else:
                            wanted[1:-1, 1:-1, 1:-1] = expected.transpose(1, 2, 0)
                        caller = (int(backing.data.mem.ptr), int(backing.data.mem.size))
                        allocations, observed, costs = [], [], {}
                        oversized = False
                        budget = 64 << 20

                        def union_bytes(ranges):
                            points = sorted({v for base, size in ranges for v in (base, base + size)})
                            return sum(b - a for a, b in zip(points, points[1:])
                                if any(base <= a < base + size for base, size in ranges))

                        def allocate(plan, **options):
                            requested = options["capacity_bytes"]
                            allocations.append((requested, None))
                            if oversized:
                                alignment = 1 << (budget + 4096).bit_length()
                                options["row_pitch_alignment_bytes"] = alignment
                                options["capacity_bytes"] = alignment * plan.shape[1]
                            allocation = original_allocate(plan, **options)
                            desc = bridge._descriptor(allocation, writable=False)[0]
                            region = bridge._backing(allocation, desc)
                            allocations[-1] = (requested, (region.base, region.capacity))
                            return allocation

                        def backing_fact(array, desc):
                            region = original_backing(array, desc)
                            observed.append((region.base, region.capacity))
                            return region

                        def native_cost(source, prepared=None):
                            cost = original_cost(source, prepared)
                            if prepared is not None:
                                costs[prepared._prepared.value] = cost
                            return cost

                        def read():
                            options = dict(window=window, boundless=boundless, stream=stream,
                                discard_levels=discard, decoder_partitions=partitions,
                                overview_policy="auto", memory_budget_bytes=budget, return_receipt=True)
                            if kind == "pixels":
                                return reader.read(out=output, indexes=[3, 1, 3], fill_value=7, **options)
                            if kind == "masks":
                                return reader.read_masks([3, 1, 3], out=output, **options)
                            return reader.dataset_mask(out=output, **options)

                        original_backing = bridge._backing
                        with patch.object(CudaLayoutCopy, "allocate_bip", allocate), \
                             patch.object(adapter, "record_cost", native_cost), \
                             patch.object(bridge, "_backing", backing_fact):
                            actual, receipt = read()
                            self.assertIs(actual, output)
                            self.assertTrue(allocations)
                            known = union_bytes([caller, *observed, *cupy_regions])
                            self.assertEqual(receipt.intermediate_device_capacity_bytes, known - caller[1])
                            np.testing.assert_array_equal(cp.asnumpy(backing),
                                wanted)
                            exact = known + receipt.retained_host_bytes
                            host = record_payload_bytes(costs.values()) - sum(
                                c.execution_payload_bytes for c in costs.values())
                            tight = caller[1] + receipt.retained_host_bytes
                            self.assertGreaterEqual(receipt.retained_host_bytes, host)
                            quotas = [(tight, 0), (exact - 1, None), (exact, None)]
                            cupy_only = union_bytes([caller, *cupy_regions])
                            native_minimum = allocations[0][0]
                            if native_minimum > cupy_only:
                                minimum_budget = receipt.retained_host_bytes + native_minimum - 1
                                self.assertGreaterEqual(minimum_budget,
                                    receipt.retained_host_bytes + cupy_only)
                                quotas.insert(0, (minimum_budget, 0))
                                minimum_checks += 1
                            for budget, expected_calls in quotas:
                                allocations.clear()
                                backing.fill(93)
                                if budget == exact:
                                    actual, completed = read()
                                    self.assertIs(actual, output)
                                    self.assertEqual(completed.retained_host_bytes, receipt.retained_host_bytes)
                                    np.testing.assert_array_equal(cp.asnumpy(backing),
                                        wanted)
                                else:
                                    with self.assertRaises(CugeoRasterError) as caught:
                                        read()
                                    self.assertEqual(caught.exception.code, 8)
                                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                                if expected_calls is not None:
                                    self.assertEqual(len(allocations), expected_calls,
                                        "affine scratch/status must be admitted before another allocation")
                            oversized = True
                            budget = exact
                            allocations.clear()
                            backing.fill(93)
                            with self.assertRaises(CugeoRasterError) as caught:
                                read()
                            self.assertEqual(caught.exception.code, 8)
                            self.assertEqual(len(allocations), 1)
                            self.assertGreater(allocations[0][1][1], budget)
                            np.testing.assert_array_equal(cp.asnumpy(backing), 93)
        self.assertGreater(minimum_checks, 0, "no native minimum boundary reached")
        print(json.dumps({"jp2_native_minimum_controls": minimum_checks}), flush=True)

    def test_retained_native_pixels_masks_selection_and_exact_fill(self):
        rows = []
        for row in self.reference:
            fact = FACTS[row["source"]]
            expected = np.frombuffer(base64.b64decode(row["pixels"]), dtype=row["dtype"]).reshape(row["shape"])
            indexes = row["indexes"]
            selected = tuple(range(1, fact["shape"][0] + 1)) if indexes is None else ((indexes,) if isinstance(indexes, int) else tuple(indexes))
            window = RasterWindow(0, 0, fact["shape"][2], fact["shape"][1]) if row["window"] is None else RasterWindow(*row["window"])
            boundless = row["boundless"] if row["window"] is not None else False
            source_masks = reference(fact, 0)[1]
            expected_masks = sample_reference(fact, source_masks, window, boundless, expected.shape[-2:], 0)
            expected_masks = expected_masks[np.asarray(selected) - 1]
            if isinstance(indexes, int):
                expected_masks = expected_masks[0]
            mode = 2 if boundless else 0 if row["fill"] is None else 1
            stream = cp.cuda.Stream(non_blocking=True)
            with self.subTest(source=row["source"], indexes=indexes, window=row["window"], boundless=row["boundless"], fill=row["fill"]), stream:
                reader = open_reader(fact)
                source = reader._require_open()
                info = reader.metadata.images[0]
                height, width = expected.shape[-2:]
                sampled = cp.empty((height, width, info.bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                backing = cp.full(tuple(2 * n for n in expected.shape), 93, dtype=fact["dtype"])
                output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                normalized = geometry.normalize(window, info, (height, width), boundless=boundless, fill_value=None)
                request = geometry.request(window, info, (height, width), boundless=boundless, fill_value=None)
                publication = _AllocatedReadOutput(sampled, stream)
                raw = _jpeg2000_route(source, info, window, publication, publication.__cuda_array_interface__,
                    (height, width), window_is_default=row["window"] is None,
                    resampling=RasterResampling.nearest, overview_policy=io.OverviewPolicy.BASE,
                    backend="nvjpeg2k", stream=stream, context=self.context,
                    max_compressed_bytes=1 << 20, device_scratch_bytes=None, pinned_scratch_bytes=None,
                    decoder_partitions="auto", discard_levels=0, pool=None, source_nodata=None,
                    geometry=normalized)
                final = finish_read(source, info, raw, sampled, output, request, indexes=selected,
                    fills=() if mode == 0 else (row["fill"],), mode=mode, stream=stream,
                    context=self.context, memory_budget_bytes=64 << 20, owners=(reader._product_band,))
                reader.close()
                _wait_and_close(final)
                np.testing.assert_array_equal(cp.asnumpy(output), expected)
                wanted_backing = np.full(backing.shape, 93, dtype=fact["dtype"])
                wanted_backing[tuple(slice(None, None, 2) for _ in expected.shape)] = expected
                np.testing.assert_array_equal(cp.asnumpy(backing), wanted_backing)
                with open_reader(fact) as mask_reader:
                    if row["mask_refusal"]:
                        actual_mask = cp.full(expected.shape, 93, dtype="uint8")
                        with self.assertRaises(CugeoRasterError) as caught:
                            mask_reader.read_masks(indexes, window=window, boundless=boundless,
                                out=actual_mask, stream=stream, overview_policy="base")
                        self.assertEqual(caught.exception.code, 2)
                    else:
                        actual_mask = mask_reader.read_masks(indexes, window=window, boundless=boundless,
                            out_shape=expected.shape, stream=stream, overview_policy="base")
                stream.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(actual_mask), 93 if row["mask_refusal"] else expected_masks)
                rows.append({k: row[k] for k in ("source", "indexes", "window", "boundless", "fill", "shape", "mask_refusal")})
        if path := os.environ.get("CUGEO_RASTER_JP2_PIXEL_FINISH_EVIDENCE"):
            Path(path).write_text(json.dumps({"cases": rows}, indent=2) + "\n")

    def test_retained_affine_roi_failure_drain_and_pending_finisher_lifetime(self):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        stream = cp.cuda.Stream(non_blocking=True)
        release = cp.cuda.Stream(non_blocking=True)
        producer = cp.cuda.Stream(non_blocking=True)
        gate = cp.RawKernel('extern "C" __global__ void hold(unsigned *g) { while(atomicAdd(g,0u)==0u) {} }', 'hold')
        release_gate = cp.RawKernel('extern "C" __global__ void release_gate(unsigned *g) { atomicExch(g,1u); }', 'release_gate')
        with release:
            flag = cp.empty(1, dtype="uint32")
            release_gate((1,), (1,), (flag,))
            cp.cuda.runtime.memsetAsync(flag.data.ptr, 0, flag.nbytes, release.ptr)
            release.synchronize()
        fact = FACTS["native_nodata"]
        pixels, masks = reference(fact, 0)
        window = RasterWindow(.25, .25, 31, 15)
        original = sample_reference(fact, pixels, window, False, (3, 5), 0)
        validity = sample_reference(fact, masks, window, False, (3, 5), 0)
        expected = np.where(validity == 0, 7, original)[[2, 0, 2]]
        with MemoryResource.cuda_async_pool(cuda_context=self.context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=self.context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=self.context, device_resource=device,
                pinned_resource=pinned, decoder_lanes=1) as pool:
            exact_budget = None
            for bad in ("records", "fill", "budget", "producer", "warm", "exact", "one_below", None):
                with self.subTest(refusal=bad), stream:
                    reader = io.open(CORPUS / FACTS["native_nodata"]["path"])
                    source, info = reader._require_open(), reader.metadata.images[0]
                    window = RasterWindow(.25, .25, 31, 15)
                    normalized = geometry.normalize(window, info, (3, 5), boundless=False, fill_value=None)
                    request = geometry.request(window, info, (3, 5), boundless=False, fill_value=None)
                    sampled = cp.empty((3, 5, 3), dtype="uint8").transpose(2, 0, 1)
                    output = cp.full((3, 3, 5), 93, dtype="uint8")
                    publication = _AllocatedReadOutput(sampled, stream)
                    raw = _jpeg2000_route(source, info, window, publication, publication.__cuda_array_interface__,
                        (3, 5), window_is_default=False, resampling=RasterResampling.nearest,
                        overview_policy=io.OverviewPolicy.BASE, backend="nvjpeg2k", stream=stream,
                        context=self.context, max_compressed_bytes=1 << 20,
                        device_scratch_bytes=None, pinned_scratch_bytes=None,
                        decoder_partitions="auto", discard_levels=0, pool=pool,
                        source_nodata=None, geometry=normalized)
                    lane_records = lambda: (record_cost(source, raw.execution._prepared_owner),)
                    if bad == "records":
                        with io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"]) as other:
                            with self.assertRaises(CugeoRasterError) as caught:
                                finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                                    fills=(7,), mode=1, stream=stream, context=self.context,
                                    memory_budget_bytes=64 << 20,
                                    native_records=lambda: (record_cost(other, raw.execution._prepared_owner),))
                        self.assertEqual(caught.exception.code, 1)
                        self.assertEqual(pool.info().leased_states, 0)
                        np.testing.assert_array_equal(cp.asnumpy(output), 93)
                        reader.close()
                        continue
                    if bad == "producer":
                        library = bridge._core._lib()
                        record = library.cudaEventRecord
                        record.argtypes = [ct.c_void_p, ct.c_void_p]
                        record.restype = ct.c_int

                        def reject_producer(event, writer):
                            return 1 if writer.value == producer.ptr else record(event, writer)

                        with producer:
                            output = cp.full((3, 3, 5), 93, dtype="uint8")
                            with patch.object(library, "cudaEventRecord", reject_producer):
                                with self.assertRaises(CugeoRasterError) as caught:
                                    finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                                        fills=(7,), mode=1, stream=stream, context=self.context,
                                        memory_budget_bytes=64 << 20, native_records=lane_records)
                        self.assertIsNone(caught.exception.code)
                        producer.synchronize()
                        self.assertEqual(pool.info().leased_states, 0)
                        np.testing.assert_array_equal(cp.asnumpy(output), 93)
                        reader.close()
                        continue
                    if bad in ("fill", "budget", "one_below"):
                        with self.assertRaises(CugeoRasterError) as caught:
                            finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                                fills=(7, 8) if bad == "fill" else (7,), mode=1, stream=stream,
                                context=self.context, memory_budget_bytes=(1 if bad == "budget" else
                                    exact_budget - 1 if bad == "one_below" else 64 << 20),
                                native_records=lane_records)
                        self.assertEqual(caught.exception.code, 1 if bad == "fill" else 8)
                        self.assertEqual(pool.info().leased_states, 0)
                        np.testing.assert_array_equal(cp.asnumpy(output), 93)
                        reader.close()
                        continue
                    if bad in ("warm", "exact"):
                        final = finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                            fills=(7,), mode=1, stream=stream, context=self.context,
                            memory_budget_bytes=exact_budget if bad == "exact" else 64 << 20,
                            native_records=lane_records)
                        self.assertEqual(final.diagnostics["retained_native_lane_host_bytes"],
                                         record_payload_bytes(lane_records()))
                        accounted = (final.diagnostics["retained_finishing_device_bytes"]
                                     + final.diagnostics["retained_finishing_host_bytes"])
                        if bad == "exact":
                            self.assertEqual(accounted, exact_budget)
                        else:
                            exact_budget = accounted
                        _wait_and_close(final)
                        reader.close()
                        np.testing.assert_array_equal(cp.asnumpy(output), expected)
                        continue
                    gate((1,), (1,), (flag,))
                    try:
                        final = finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                            fills=(7,), mode=1, stream=stream, context=self.context,
                            memory_budget_bytes=64 << 20, native_records=lane_records)
                        self.assertFalse(stream.done)
                        retained = weakref.ref(output)
                        del output
                        gc.collect()
                        self.assertIsNotNone(retained())
                    finally:
                        with release:
                            release_gate((1,), (1,), (flag,))
                        release.synchronize()
                    reader.close()
                    final.execution.wait()
                    visible = retained()
                    self.assertIsNotNone(visible)
                    np.testing.assert_array_equal(cp.asnumpy(sampled), original)
                    np.testing.assert_array_equal(cp.asnumpy(visible), expected)
                    _wait_and_close(final)
                    del visible, final
                    gc.collect()
                    self.assertIsNone(retained())
                    self.assertEqual(pool.info().leased_states, 0)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_resampled_partitioned_route_without_original_roi_refuses_before_write(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, io.open(CORPUS / FACTS["native_nodata"]["path"]) as reader:
            source, info = reader._require_open(), reader.metadata.images[0]
            window = RasterWindow(0, 0, info.width, info.height)
            normalized = geometry.normalize(window, info, (3, 5), boundless=False, fill_value=None)
            request = geometry.request(window, info, (3, 5), boundless=False, fill_value=None)
            sampled = cp.empty((3, 5, 3), dtype="uint8").transpose(2, 0, 1)
            output = cp.full((3, 3, 5), 93, dtype="uint8")
            publication = _AllocatedReadOutput(sampled, stream)
            raw = _jpeg2000_route(source, info, window, publication, publication.__cuda_array_interface__,
                (3, 5), window_is_default=True, resampling=RasterResampling.nearest,
                overview_policy=io.OverviewPolicy.BASE, backend="nvjpeg2k", stream=stream,
                context=self.context, max_compressed_bytes=1 << 20, device_scratch_bytes=None,
                pinned_scratch_bytes=None, decoder_partitions="auto", discard_levels=0, pool=None,
                source_nodata=None, geometry=normalized)
            with self.assertRaises(CugeoRasterError) as caught:
                finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                    fills=(7,), mode=1, stream=stream, context=self.context,
                    memory_budget_bytes=64 << 20)
            self.assertEqual(caught.exception.code, 2)
            np.testing.assert_array_equal(cp.asnumpy(output), 93)
            pixels, _ = reference(FACTS["native_nodata"], 0)
            np.testing.assert_array_equal(cp.asnumpy(sampled),
                sample_reference(FACTS["native_nodata"], pixels, window, False, (3, 5), 0))

    def test_existing_retained_producer_full_source_resize_pixels_and_masks(self):
        for name, discard in (("native_nodata", 0), ("native_nodata_u16", 0),
                              ("native_nodata_u16", 1)):
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            shape = (3, 5)
            for fill in (None, 7):
                stream = cp.cuda.Stream(non_blocking=True)
                with self.subTest(source=name, discard=discard, fill=fill), stream:
                    reader = open_reader(fact)
                    source, info = reader._require_open(), reader.metadata.images[0]
                    window = RasterWindow(0, 0, info.width, info.height)
                    request = geometry.request(window, info, shape, boundless=False, fill_value=None)
                    normalized = geometry.normalize(window, info, shape, boundless=False, fill_value=None)
                    sampled = cp.empty((*shape, info.bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                    backing = cp.full((6, 2 * shape[0], 2 * shape[1]), 93, dtype=fact["dtype"])
                    output = backing[::2, ::2, ::2]
                    publication = _AllocatedReadOutput(sampled, stream)
                    execution, resources, _ = _affine_read(source, window, publication,
                        publication.__cuda_array_interface__, shape, resampling=RasterResampling.nearest,
                        stream=stream, context_value=self.context, max_compressed_bytes=1 << 20,
                        device_scratch_bytes=None, pinned_scratch_bytes=None,
                        effective_discard_levels=discard, pool=None, source_nodata=None,
                        geometry=normalized)
                    raw = _DeviceRoute("retained-jpeg2000-producer-qualification", "direct-nvjpeg2000",
                        "cugeo-raster-jpeg2000", "direct-nvjpeg2000", True, discard,
                        _jpeg2000_resolution_shape(info, discard), True,
                        execution=execution, resources=resources)
                    final = finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                        fills=() if fill is None else (fill,), mode=0 if fill is None else 1,
                        stream=stream, context=self.context, memory_budget_bytes=64 << 20)
                    reader.close()
                    _wait_and_close(final)
                    original = sample_reference(fact, pixels, window, False, shape, discard)
                    validity = sample_reference(fact, masks, window, False, shape, discard)
                    expected = original if fill is None else np.where(validity == 0, fill, original)
                    expected = expected[[2, 0, 2]]
                    np.testing.assert_array_equal(cp.asnumpy(sampled), original)
                    np.testing.assert_array_equal(cp.asnumpy(output), expected)
                    expected_backing = np.full(backing.shape, 93, dtype=fact["dtype"])
                    expected_backing[::2, ::2, ::2] = expected
                    np.testing.assert_array_equal(cp.asnumpy(backing), expected_backing)
                    with open_reader(fact) as mask_reader:
                        actual = mask_reader.read_masks([3, 1, 3], out_shape=(3, *shape),
                            stream=stream, discard_levels=discard)
                    stream.synchronize()
                    np.testing.assert_array_equal(cp.asnumpy(actual), validity[[2, 0, 2]])

    def test_retained_selected_resolution_fractional_clipped_and_padding_pairs(self):
        fact = FACTS["native_nodata_u16"]
        bands, height, width = fact["shape"]
        shape = (31, 43)
        for discard in (0, 1):
            pixels, masks = reference(fact, discard)
            for window, boundless in ((RasterWindow(2.25, 1.25, width - 4.5, height - 2.5), False),
                                      (RasterWindow(-2.25, -.25, width + .5, height + .5), False),
                                      (RasterWindow(-20, -10, width + 40, height + 20), True)):
                stream = cp.cuda.Stream(non_blocking=True)
                with self.subTest(discard=discard, window=window, boundless=boundless), stream:
                    reader = open_reader(fact)
                    source, info = reader._require_open(), reader.metadata.images[0]
                    request = geometry.request(window, info, shape, boundless=boundless, fill_value=None)
                    normalized = geometry.normalize(window, info, shape, boundless=boundless, fill_value=None)
                    spec = sample_spec(source, request, 0, discard_levels=discard)
                    roi = spec.grid.source_window
                    sampled = cp.empty((*shape, bands), dtype="uint16").transpose(2, 0, 1)
                    backing = cp.full((6, 2 * shape[0], 2 * shape[1]), 93, dtype="uint16")
                    output = backing[::2, ::2, ::2]
                    publication = _AllocatedReadOutput(sampled, stream)
                    raw = _jpeg2000_route(source, info, window, publication, publication.__cuda_array_interface__,
                        shape, window_is_default=False, resampling=RasterResampling.nearest,
                        overview_policy=io.OverviewPolicy.AUTO, backend="nvjpeg2k", stream=stream,
                        context=self.context, max_compressed_bytes=1 << 20, device_scratch_bytes=None,
                        pinned_scratch_bytes=None, decoder_partitions="auto", discard_levels=discard,
                        pool=None, source_nodata=None, geometry=normalized)
                    decoded = raw.execution.decode_scratch
                    final = finish_read(source, info, raw, sampled, output, request, indexes=(3, 1, 3),
                        fills=(7,), mode=2 if boundless else 1, stream=stream, context=self.context,
                        memory_budget_bytes=64 << 20)
                    reader.close()
                    final.execution.wait()
                    original = sample_reference(fact, pixels, window, boundless, shape, discard)
                    validity = sample_reference(fact, masks, window, boundless, shape, discard)
                    if boundless:
                        coverage = sample_reference(fact, np.ones_like(masks), window, True, shape, discard)
                        expected = np.where(coverage == 0, 7, original)[[2, 0, 2]]
                    else:
                        expected = np.where(validity == 0, 7, original)[[2, 0, 2]]
                    np.testing.assert_array_equal(cp.asnumpy(sampled), original)
                    np.testing.assert_array_equal(cp.asnumpy(cp.asarray(decoded)),
                        pixels[:, roi.y:roi.y + roi.height, roi.x:roi.x + roi.width])
                    np.testing.assert_array_equal(cp.asnumpy(output), expected)
                    expected_backing = np.full(backing.shape, 93, dtype="uint16")
                    expected_backing[::2, ::2, ::2] = expected
                    np.testing.assert_array_equal(cp.asnumpy(backing), expected_backing)
                    _wait_and_close(final)
                    with open_reader(fact) as mask_reader:
                        actual_mask = mask_reader.read_masks([3, 1, 3], window=window, boundless=boundless,
                            out_shape=(3, *shape), stream=stream, discard_levels=discard)
                    stream.synchronize()
                    np.testing.assert_array_equal(cp.asnumpy(actual_mask), validity[[2, 0, 2]])


if __name__ == "__main__":
    unittest.main()
