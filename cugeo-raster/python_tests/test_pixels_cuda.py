# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand shared pixel finishing against independent source-mask fixtures."""
from cugeo.raster.windows import Window as RasterWindow

import ctypes as ct
import json
import os
from pathlib import Path
import unittest

import numpy as np

from cugeo.raster import CugeoRasterError, io
from cugeo.raster.io import _masks_cuda as bridge
from cugeo.raster.io._pixels_cuda import finish_read
from cugeo.raster.io._reader_cuda import _DeviceRoute, _wait_and_close

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/data/dataset_masks"
CASES = json.loads((CORPUS / "oracles.json").read_text())


@unittest.skipUnless(any(os.environ.get(name) == "1" for name in (
    "CUGEO_RASTER_RUN_MASKS_CUDA", "CUGEO_RASTER_RUN_JP2_MASKS_CUDA")),
                     "on-demand shared CUDA pixel finishing")
class PixelsCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cp.empty(1)
        cls.context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)

    def test_failed_preflight_releases_completed_route_close_only_lease(self):
        from cugeo.raster.cuda import MemoryAdmission

        cp = self.cp
        with MemoryAdmission(4096, 4) as admission, cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.arange(18, dtype="uint8").reshape(3, 2, 3)
            output = cp.full((3, 2, 4), 93, dtype="uint16")
            lease = admission.try_admit(4096)
            self.assertIsNotNone(lease)
            raw = _DeviceRoute("completed-raw-device", "none", "native", None,
                False, 0, (2, 3), False, resources=(lease,))
            with self.assertRaises(ValueError) as caught:
                finish_read(raw, source, output, specs=(), mask_inputs=(), cover=None,
                    native_host=0, indexes=(1, 2, 3), fills=(), mode=0, stream=stream,
                    producer_stream=stream, context=self.context, memory_budget_bytes=1 << 20)
            self.assertFalse(getattr(caught.exception, "__notes__", ()))
            self.assertEqual((admission.info().current_bytes, admission.info().live_leases), (0, 0))
            np.testing.assert_array_equal(cp.asnumpy(output), 93)

    def test_all_native_conversion_pairs_and_positive_scatter(self):
        from scripts.generate_read_conversion import DEST, verify

        cp = self.cp
        for case in verify():
            with self.subTest(pair=case["id"]), np.load(DEST / case["oracle"], allow_pickle=False) as oracle:
                expected = oracle["expected_" + case["destination_dtype"]][[2, 0, 2]]
                with cp.cuda.Stream(non_blocking=True) as producer, cp.cuda.Stream(non_blocking=True) as stream:
                    with producer:
                        source = cp.asarray(oracle["source"])
                    publication = {**source.__cuda_array_interface__, "stream": producer.ptr}
                    from cugeo.raster.io._mask_views_cuda import _ArrayView
                    source = _ArrayView(source, publication)
                    with stream:
                        backing = cp.full((3, expected.shape[1] + 2, 2 * expected.shape[2] + 3), 93,
                                          dtype=expected.dtype)
                        output = backing[:, 1:-1, 1:1 + 2 * expected.shape[2]:2]
                    job = bridge.finish_pixels(source, None, None, output, indexes=(3, 1, 3),
                        stream=stream, context=self.context, memory_budget_bytes=1 << 20)
                    try:
                        del source
                        with stream:
                            consumed = output.copy()
                        stream.synchronize()
                        actual = cp.asnumpy(consumed)
                        np.testing.assert_array_equal(actual, expected, strict=True)
                        np.testing.assert_array_equal(np.signbit(actual[actual == 0]),
                                                      np.signbit(expected[expected == 0]))
                        if case["source_dtype"] == case["destination_dtype"]:
                            np.testing.assert_array_equal(actual.view("uint8"), expected.copy().view("uint8"))
                        canary = cp.asnumpy(backing)
                        canary[:, 1:-1, 1:1 + 2 * expected.shape[2]:2] = 93
                        np.testing.assert_array_equal(canary, 93)
                        self.assertEqual(job.explain()["output_bytes"], expected.nbytes)
                        self.assertEqual(job.explain()["device_to_host_bytes"], 0)
                    finally:
                        job.close()

    def test_conversion_retains_foreign_scratch_and_output_until_completion(self):
        import gc
        import weakref
        from cugeo.raster.io._mask_views_cuda import _ArrayView

        cp = self.cp
        hold = cp.RawKernel('extern "C" __global__ void hold(int *p) { while (atomicAdd(p, 0) == 0) {} }', "hold")
        with cp.cuda.Stream(non_blocking=True) as stream, cp.cuda.Stream(non_blocking=True) as release:
            with release:
                flag = cp.zeros(1, dtype="int32")
                source = cp.asarray(np.array([[-1.5, 0.5, 300, np.nan]], dtype="float32"))
                output = cp.empty((1, 4), dtype="uint8")
            release.synchronize()
            source_view = _ArrayView(source, {**source.__cuda_array_interface__, "stream": release.ptr})
            source_ref, output_ref = weakref.ref(source_view), weakref.ref(output)
            warm = bridge.finish_pixels(source_view, None, None, output, stream=stream,
                context=self.context, memory_budget_bytes=1 << 20)
            warm.wait()
            warm.close()
            hold((1,), (1,), (flag,), stream=stream)
            job = None
            try:
                job = bridge.finish_pixels(source_view, None, None, output, stream=stream,
                    context=self.context, memory_budget_bytes=1 << 20)
                self.assertFalse(job.query())
                del source, source_view, output
                gc.collect()
                self.assertIsNotNone(source_ref())
                self.assertIsNotNone(output_ref())
            finally:
                cp.cuda.runtime.memsetAsync(flag.data.ptr, 1, flag.nbytes, release.ptr)
                release.synchronize()
                if job is not None:
                    job.wait()
            try:
                np.testing.assert_array_equal(cp.asnumpy(output_ref()), np.array([[0, 1, 255, 0]], "uint8"))
            finally:
                job.close()
            gc.collect()
            self.assertIsNone(source_ref())
            self.assertIsNone(output_ref())

    def test_fills_convert_directly_to_each_destination(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            with stream:
                source = cp.full((1, 7), 19, dtype="uint16")
                invalid = cp.zeros(source.shape, dtype="uint8")
            for dtype in TYPES:
                for fill in (float("nan"), float("inf"), -float("inf"), -1, 0.1, 1.5, 300.5):
                    with self.subTest(dtype=dtype, fill=fill), stream:
                        output = cp.empty(source.shape, dtype=dtype)
                        execution = bridge.finish_pixels(source, invalid, None, output,
                            fills=(fill,), mode=1, stream=stream, context=self.context,
                            memory_budget_bytes=1 << 20)
                        try:
                            execution.wait()
                            expected = np.full(source.shape, converted(float(fill), dtype), dtype=dtype)
                            np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)
                        finally:
                            execution.close()

    def test_disjoint_views_charge_their_whole_shared_backing_once(self):
        cp = self.cp
        original = np.arange(18, dtype="uint16").reshape(3, 2, 3)
        for interleaved in (False, True):
            with self.subTest(interleaved=interleaved), cp.cuda.Stream(non_blocking=True) as stream:
                if interleaved:
                    memory = cp.cuda.Memory(36 * original.dtype.itemsize)
                    backing = cp.ndarray((36,), dtype="uint16",
                        memptr=cp.cuda.MemoryPointer(memory, 0))
                    backing.fill(93)
                    source_slice, output_slice = slice(None, None, 2), slice(1, None, 2)
                else:
                    backing = cp.full(96, 93, dtype="uint16")
                    source_slice, output_slice = slice(0, 18), slice(48, 66)
                expected = np.full(backing.shape, 93, dtype="uint16")
                expected[source_slice] = original.reshape(-1)
                source = backing[source_slice].reshape(original.shape)
                output = backing[output_slice].reshape(original.shape)
                source[:] = cp.asarray(original)
                retained = backing.data.mem.size
                records = bridge.finish_host_bytes(source, None, None, output,
                    indexes=(3, 1, 3), retained_device_bytes=retained,
                    memory_budget_bytes=1 << 20)

                def read(budget):
                    raw = _DeviceRoute("borrowed-device-input", "none", "native", None,
                        False, 0, (2, 3), False,
                        diagnostics={"decoded_bytes": 0, "host_to_device_bytes": 0,
                                     "device_to_host_bytes": 0})
                    return finish_read(raw, source, output, specs=(), mask_inputs=(),
                        cover=None, native_host=0, indexes=(3, 1, 3), fills=(), mode=0,
                        stream=stream, producer_stream=stream, context=self.context,
                        memory_budget_bytes=budget)

                # The array contract charges each complete retained backing once,
                # even when disjoint input and output views share that backing.
                with self.assertRaises(CugeoRasterError) as caught:
                    read(retained + records - 1)
                self.assertEqual(caught.exception.code, 8)
                np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                try:
                    route = read(retained + records)
                except CugeoRasterError as error:
                    self.fail(f"exact distinct-backing budget refused with code {error.code}")
                facts = _wait_and_close(route)
                expected[output_slice] = original[[2, 0, 2]].reshape(-1)
                np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                self.assertEqual(facts["retained_host_bytes"], records)
                self.assertEqual(facts["intermediate_device_capacity_bytes"], 0)
                self.assertEqual(facts["intermediate_device_allocation_count"], 0)

    def test_future_workspaces_use_observed_coverage_and_stop_after_actual_excess(self):
        from unittest.mock import patch
        cp = self.cp
        case = CASES["nodata"]
        pixels = np.stack([np.frombuffer(bytes.fromhex(p), dtype=case["dtype"]).reshape(
            case["shape"][1:]) for p in case["pixels_hex"]])
        validity = np.asarray(case["band_masks"], dtype="uint8")
        selected = (pixels.shape[0], 1, pixels.shape[0])
        shape = (128, 128)
        ys = (2 * np.arange(shape[0]) + 1) * pixels.shape[1] // (2 * shape[0])
        xs = (2 * np.arange(shape[1]) + 1) * pixels.shape[2] // (2 * shape[1])
        raw = pixels[:, ys[:, None], xs[None, :]]
        masks = validity[:, ys[:, None], xs[None, :]]
        expected = raw[np.asarray(selected) - 1].copy()
        expected[masks[np.asarray(selected) - 1] == 0] = 7
        with io.open(CORPUS / "nodata.tif") as reader:
            info = reader.metadata.images[0]
            geometry = bridge._read_geometry.request(RasterWindow(0, 0, info.width, info.height),
                info, shape, boundless=False, fill_value=None)
            with bridge._MaskPlan(reader._source._source, 0, geometry, indexes=selected,
                                  memory_budget_bytes=1 << 24) as plan:
                specs = [plan.sample_spec(i)[1] for i in range(len(selected))]
                cover = plan.sample_spec(0, projection=bridge._PlanProjection.COVERAGE)[1]
        class Foreign:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = owner.__cuda_array_interface__
        pool = cp.cuda.MemoryPool()
        with cp.cuda.Stream(non_blocking=True) as stream, cp.cuda.using_allocator(pool.malloc):
            reserve = cp.empty(1 << 20, dtype="uint8")
            del reserve
            decoded, sampled = cp.asarray(pixels), cp.asarray(raw)
            backing = cp.full((shape[0], shape[1] + 2, len(selected)), 93, dtype=pixels.dtype)
            output = Foreign(backing[:, 1:-1].transpose(2, 0, 1))
            parent = bridge._backing(output, bridge._descriptor(output, writable=True)[0])
            self.assertEqual(parent.capacity, 1 << 20)
            def read(budget):
                route = _DeviceRoute("borrowed-device-input", "none", "native", None,
                    False, 0, shape, False, diagnostics={"decoded_bytes": 0,
                        "host_to_device_bytes": 0, "device_to_host_bytes": 0})
                return finish_read(route, sampled, output, specs=specs,
                    mask_inputs=(decoded,) * len(specs), cover=cover, native_host=0,
                    indexes=selected, fills=(7,), mode=1, stream=stream,
                    producer_stream=stream, context=self.context, memory_budget_bytes=budget)
            facts = _wait_and_close(read(1 << 24))
            exact = parent.capacity + facts["retained_host_bytes"]
            for budget in (exact - 1, exact):
                backing.fill(93)
                if budget < exact:
                    with patch.object(bridge, "sample", wraps=bridge.sample) as submitted, \
                         self.assertRaises(CugeoRasterError) as caught:
                        read(budget)
                    self.assertEqual(caught.exception.code, 8)
                    self.assertEqual(submitted.call_count, 0)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                else:
                    facts = _wait_and_close(read(budget))
                    canary = np.full(backing.shape, 93, dtype=pixels.dtype)
                    canary[:, 1:-1] = expected.transpose(1, 2, 0)
                    np.testing.assert_array_equal(cp.asnumpy(backing), canary)
                    self.assertEqual(facts["retained_finishing_device_bytes"], parent.capacity)
                    self.assertEqual(facts["intermediate_device_capacity_bytes"], 0)
            for exhausted in (False, True):
                backing.fill(93)
                allocations = []
                def allocator(size):
                    allocations.append(size)
                    if exhausted:
                        raise MemoryError("injected workspace allocator exhaustion")
                    memory = cp.cuda.Memory(2 << 20)
                    self.assertTrue(memory.ptr >= parent.end or memory.ptr + memory.size <= parent.base)
                    return cp.cuda.MemoryPointer(memory, 0)
                with self.subTest(exhausted=exhausted), cp.cuda.using_allocator(allocator), \
                     patch.object(bridge, "sample", wraps=bridge.sample) as submitted, \
                     self.assertRaises(MemoryError if exhausted else CugeoRasterError) as caught:
                    read(exact)
                if exhausted:
                    self.assertIs(type(caught.exception), MemoryError)
                else:
                    self.assertEqual(caught.exception.code, 8)
                # Admission observes rounded complete storage before requesting
                # the second workspace or submitting any source sampler.
                self.assertEqual(len(allocations), 1)
                self.assertEqual(submitted.call_count, 0)
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_nested_foreign_and_cupy_regions_exact_budget_masks_pixels_and_padding(self):
        import gc
        import weakref
        cp = self.cp
        case = CASES["nodata"]
        pixels = np.stack([np.frombuffer(bytes.fromhex(p), dtype=case["dtype"]).reshape(
            case["shape"][1:]) for p in case["pixels_hex"]])
        validity = np.asarray(case["band_masks"], dtype="uint8")
        selected = (pixels.shape[0], 1, pixels.shape[0])
        height, width = pixels.shape[-2:]

        class Foreign:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = owner.__cuda_array_interface__

        with io.open(CORPUS / "nodata.tif") as reader:
            info = reader.metadata.images[0]
            geometry = bridge._read_geometry.request(RasterWindow(0, 0, width, height), info, None,
                boundless=False, fill_value=None)
            with bridge._MaskPlan(reader._source._source, 0, geometry,
                                  memory_budget_bytes=1 << 26) as plan:
                specs = [plan.sample_spec(band - 1)[1] for band in selected]
        for foreign_output in (True, False):
            for kind in ("pixels", "masks", "dataset_mask"):
                with self.subTest(foreign_output=foreign_output, kind=kind), \
                     cp.cuda.Stream(non_blocking=True) as stream:
                    pool = cp.cuda.MemoryPool()
                    with cp.cuda.using_allocator(pool.malloc):
                        reserve = cp.empty(1 << 20, dtype="uint8")
                        del reserve
                        source = cp.asarray(pixels)
                        dtype = np.dtype("float64") if kind == "pixels" else np.dtype("uint8")
                        count = 1 if kind == "dataset_mask" else len(selected)
                        backing = cp.full((height * 2, width * 2, count * 2), 93, dtype=dtype)
                        view = backing[::2, ::2, ::2].transpose(2, 0, 1)
                        output = view[0] if kind == "dataset_mask" else view
                        masks = cp.empty((len(selected), height, width), dtype="uint8")
                    raw = source if foreign_output else Foreign(source)
                    target = Foreign(output) if foreign_output else output
                    foreign = target if foreign_output else raw
                    foreign_desc = bridge._descriptor(foreign, writable=foreign_output)[0]
                    region = bridge._backing(foreign, foreign_desc)
                    del foreign
                    # The authorized foreign range contains the logical pool owners;
                    # each original CuPy capacity remains an independent view fact.
                    for array in (source, backing, masks):
                        self.assertLessEqual(region.base, array.data.mem.ptr)
                        self.assertGreaterEqual(region.end, array.data.mem.ptr + array.data.mem.size)
                    self.assertGreater(region.capacity, sum(a.data.mem.size for a in (source, backing, masks)))
                    final_host = (bridge.primitive_host_bytes() if kind == "dataset_mask" else
                        bridge.finish_host_bytes(raw if kind == "pixels" else masks,
                            masks if kind == "pixels" else None, None, target,
                            indexes=selected if kind == "pixels" else None,
                            fills=(7,) if kind == "pixels" else (), mode=1 if kind == "pixels" else 0,
                            retained_device_bytes=region.capacity, memory_budget_bytes=1 << 26))
                    host = len(specs) * bridge.primitive_host_bytes() + final_host
                    canary = np.full(backing.shape, 93, dtype=dtype)
                    def read(budget):
                        route = _DeviceRoute("borrowed-device-input", "none", "native", None,
                            False, 0, (height, width), False,
                            diagnostics={"decoded_bytes": 0, "host_to_device_bytes": 0,
                                         "device_to_host_bytes": 0})
                        return finish_read(route, raw, target, specs=specs,
                            mask_inputs=(raw,) * len(specs), cover=None, native_host=0,
                            indexes=selected, fills=(7,) if kind == "pixels" else (),
                            mode=1 if kind == "pixels" else 0, stream=stream,
                            producer_stream=stream, context=self.context,
                            memory_budget_bytes=budget, workspace=(masks, None), finish_kind=kind)
                    with self.assertRaises(CugeoRasterError) as caught:
                        read(region.capacity + host - 1)
                    self.assertEqual(caught.exception.code, 8)
                    np.testing.assert_array_equal(cp.asnumpy(backing), canary)
                    route = read(region.capacity + host)
                    weak_source = weakref.ref(raw)
                    del raw, source
                    gc.collect()
                    self.assertIsNotNone(weak_source())
                    facts = _wait_and_close(route)
                    del route
                    gc.collect()
                    self.assertIsNone(weak_source())
                    expected = (pixels[np.asarray(selected) - 1].astype(dtype) if kind == "pixels"
                                else validity[np.asarray(selected) - 1].copy())
                    if kind == "pixels":
                        expected[validity[np.asarray(selected) - 1] == 0] = 7
                    elif kind == "dataset_mask":
                        expected = np.max(expected, axis=0, keepdims=True)
                    canary[::2, ::2, ::2] = expected.transpose(1, 2, 0)
                    np.testing.assert_array_equal(cp.asnumpy(backing), canary)
                    np.testing.assert_array_equal(cp.asnumpy(masks), validity[np.asarray(selected) - 1])
                    self.assertEqual(facts["retained_finishing_device_bytes"], region.capacity)
                    self.assertEqual(facts["retained_host_bytes"], host)
                    self.assertEqual(facts["intermediate_device_capacity_bytes"],
                        0 if foreign_output else region.capacity - backing.data.mem.size)
                    self.assertEqual(facts["intermediate_device_allocation_count"], 0 if foreign_output else 1)
                    self.assertEqual(facts["host_to_device_bytes"], 0)
                    self.assertEqual(facts["device_to_host_bytes"], 0)
                    del target, output, view, backing, masks
                    gc.collect()

    def test_native_specs_workspace_backing_budget_and_completed_raw_facts(self):
        cp = self.cp
        for name in ("nodata", "alpha_u8", "alpha_u16"):
            case = CASES[name]
            pixels = np.stack([np.frombuffer(bytes.fromhex(p), dtype=case["dtype"]).reshape(
                case["shape"][1:]) for p in case["pixels_hex"]])
            validity = np.asarray(case["band_masks"], dtype="uint8")
            selections = ((1,), (case["shape"][0], 1, case["shape"][0]))
            for selected in selections:
                for stream in (0, 1, 2, cp.cuda.Stream(non_blocking=True)):
                    stream_value = int(getattr(stream, "ptr", stream))
                    with self.subTest(source=name, selected=selected, stream=stream_value), \
                         cp.cuda.ExternalStream(stream_value), io.open(CORPUS / (name + ".tif")) as reader:
                        info = reader.metadata.images[0]
                        geometry = bridge._read_geometry.request(RasterWindow(0, 0, info.width, info.height), info, None,
                            boundless=False, fill_value=None)
                        with bridge._MaskPlan(reader._source._source, 0, geometry,
                                              memory_budget_bytes=1 << 26) as plan:
                            specs = [plan.sample_spec(band - 1)[1] for band in selected]
                        shape = (len(selected), *pixels.shape[-2:])
                        backing = cp.full(tuple(2*n for n in shape), 93, dtype=pixels.dtype)
                        output = backing[::2, ::2, ::2]
                        source = cp.asarray(pixels)
                        sampled = cp.empty_like(source)
                        masks = cp.empty(shape, dtype="uint8")
                        retained = sum(a.data.mem.size for a in (backing, source, sampled, masks))
                        common = (len(specs) * bridge.primitive_host_bytes() +
                            bridge.finish_host_bytes(sampled, masks, None, output,
                                indexes=selected, fills=(7,), mode=1,
                                retained_device_bytes=retained, memory_budget_bytes=1 << 26))
                        expected = pixels[np.asarray(selected) - 1].copy()
                        expected[validity[np.asarray(selected) - 1] == 0] = 7
                        canary = np.full(backing.shape, 93, dtype=pixels.dtype)
                        for exact in (False, True):
                            raw_execution = bridge.finish_pixels(source, None, None, sampled,
                                stream=stream, context=self.context, memory_budget_bytes=1 << 26)
                            native_host = raw_execution.explain()["retained_host_bytes"]

                            def raw_facts(row):
                                return {"backend": "retained-device-input", "storage": "none",
                                    "output_allocation_calls": 0,
                                    "logical_output_bytes": row["output_bytes"],
                                    "public_wait_count": row["host_waits"],
                                    "host_to_device_bytes": row["host_to_device_bytes"],
                                    "device_to_host_bytes": row["device_to_host_bytes"]}

                            raw = _DeviceRoute("retained-device-input", "none", "native",
                                None, False, 0, pixels.shape[-2:], False,
                                execution=raw_execution, completed_facts=raw_facts)
                            options = dict(specs=specs, mask_inputs=tuple(sampled if spec.source.kind else None for spec in specs), cover=None, native_host=native_host,
                                indexes=selected, fills=(7,), mode=1, stream=stream,
                                producer_stream=stream, context=self.context,
                                memory_budget_bytes=retained + native_host + common - (not exact),
                                owners=(reader,), workspace=(masks, None), retained_arrays=(source,))
                            if not exact:
                                with self.assertRaises(CugeoRasterError) as caught:
                                    finish_read(raw, sampled, output, **options)
                                self.assertEqual(caught.exception.code, 8)
                                np.testing.assert_array_equal(cp.asnumpy(backing), canary)
                            else:
                                finished = finish_read(raw, sampled, output, **options)
                                reader.close()
                                facts = _wait_and_close(finished)
                                self.assertEqual(facts["backend"], "retained-device-input")
                                self.assertEqual(facts["decoded_bytes"], pixels.nbytes)
                                self.assertEqual(facts["retained_host_bytes"], native_host + common)
                                self.assertEqual(facts["host_to_device_bytes"], 0)
                                self.assertEqual(facts["device_to_host_bytes"], 0)
                                np.testing.assert_array_equal(cp.asnumpy(masks),
                                    validity[np.asarray(selected) - 1])
                                canary[::2, ::2, ::2] = expected
                                np.testing.assert_array_equal(cp.asnumpy(backing), canary)


if __name__ == "__main__":
    unittest.main()
