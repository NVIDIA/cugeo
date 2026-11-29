# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real-CuPy allocation checks; requires exclusive gpu_run admission."""

import gc
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from cugeo.raster import Affine, diagnostics
from cugeo.raster.warp import reproject
from python_tests.test_allocating_reproject import cases, compare_grid, declaration, compare_pixels


def arguments(case):
    return dict(src_transform=Affine.from_gdal(*case["source_transform"]),
                src_crs=case["source_crs"], dst_crs=case["target_crs"],
                src_nodata=declaration(case.get("nodata")), dst_nodata=declaration(case["fill"]),
                dst_resolution=case["resolution"], resampling=1 if case["method"] == "bilinear" else 0)


def drain_retirements(test):
    for job in threading.enumerate():
        if job.name == "cugeo-raster-retirement":
            job.join(timeout=10)
            test.assertFalse(job.is_alive(), "ordinary execution did not retire")
    gc.collect()


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_ALLOCATING_REPROJECT_GPU") == "1",
                     "SKIP on-demand real-CuPy allocating reprojection")
class AllocatingReprojectCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp

        cls.cp = cp
        cp.cuda.runtime.getDevice()
        if not all(diagnostics.capabilities().get(f) for f in ("cuda", "cugeo_proj")):
            raise RuntimeError("requested qualification requires CUDA/cuGeo-proj native build")
        if not cases():
            raise RuntimeError("missing independent allocation oracle")

    def tearDown(self):
        drain_retirements(self)

    def check_result(self, result, case, bands, *, initialize=True, supplied=False):
        cp = self.cp
        expected = np.array(case["pixels"], dtype=case["dtype"]).reshape(case["expected_shape"])[:bands]
        hw = expected.shape[-2:]
        self.assertIs(type(result.data), cp.ndarray)
        self.assertEqual(result.data.shape, expected.shape[1:] if supplied and result.data.ndim == 2 else expected.shape)
        self.assertEqual(result.data.dtype, expected.dtype)
        self.grid_comparisons = getattr(self, "grid_comparisons", 0) + compare_grid(self, result.transform, case)
        status = np.array(case["status"], np.uint8).reshape(hw)
        valid = np.array(case["validity"], bool).reshape(hw)
        np.testing.assert_array_equal(cp.asnumpy(result.status), status)
        np.testing.assert_array_equal(cp.asnumpy(result.validity), valid)
        defined = np.ones(hw, bool) if initialize or supplied else valid
        if supplied and not initialize:
            expected = expected.copy()
            expected[:, ~valid] = 241
        image = result.data.reshape((bands, *hw))
        compare_pixels(cp.asnumpy(image[:, cp.asarray(defined)]), expected[:, defined])
        return int(np.count_nonzero(defined)) * bands

    def test_independent_grids_pixels_current_explicit_and_default_streams(self):
        cp = self.cp
        compared = workflows = 0
        corpus = cases()
        for mode in ("current", "explicit", "default"):
            selected = cp.cuda.Stream.null if mode == "default" else cp.cuda.Stream(non_blocking=True)
            with selected:
                for case in (corpus if mode == "explicit" else corpus[:1]):
                    for rank in case.get("ranks", ("HW", "1HW", "CHW")):
                        for initialize in case.get("initialization", (True, False)):
                            with self.subTest(mode=mode, case=case["name"], rank=rank, initialize=initialize):
                                values = np.array(case["source"], dtype=case["dtype"]).reshape(case["source_shape"])
                                bands = values.shape[0] if rank == "CHW" else 1
                                values = values if rank == "CHW" else values[:1] if rank == "1HW" else values[0]
                                source = cp.asarray(values)
                                supplied = case["dimensions"] is not None
                                for explicit in ((False, True) if supplied else (False,)):
                                    hw = case["expected_shape"][-2:]
                                    backing = cp.full((bands, hw[0] + 2, hw[1] * 2 + 2), 241, values.dtype)
                                    out = backing[:, 1:-1, 1:-1:2] if supplied else None
                                    if supplied and rank == "HW":
                                        out = out[0]
                                    kwargs = arguments(case)
                                    if explicit:
                                        kwargs.update(dst_transform=Affine.from_gdal(*case["expected_transform"]), dst_resolution=object())
                                    result = reproject(source, out, **kwargs, init_dest_nodata=initialize,
                                        stream=selected if mode == "explicit" else None, return_status=True)
                                    image = result.data.reshape((bands, *hw))
                                    consumed = image[:, result.validity] + 1
                                    selected.synchronize()
                                    if out is not None:
                                        self.assertIs(result.data, out)
                                        self.assertEqual(result.data.strides, out.strides)
                                    compared += self.check_result(result, case, bands, initialize=initialize, supplied=supplied)
                                    valid = np.array(case["validity"], bool).reshape(hw)
                                    np.testing.assert_array_equal(cp.asnumpy(consumed),
                                        cp.asnumpy(image[:, cp.asarray(valid)]) + 1)
                                    np.testing.assert_array_equal(cp.asnumpy(backing[:, :, ::2]), 241)
                                    workflows += 1
        self.assertGreater(compared, 0)
        print(f"CUDA allocation comparisons: {workflows} workflows, {compared} defined pixels, {self.grid_comparisons} coefficient/world ordinates")

    def test_event_ordered_foreign_producer_cross_stream_consumer_and_receipt(self):
        cp = self.cp
        case = cases()[0]
        values = np.array(case["source"], dtype=case["dtype"]).reshape(case["source_shape"])
        producer, selected, consumer = (cp.cuda.Stream(non_blocking=True) for _ in range(3))
        with producer:
            source = cp.asarray(values)
            source += 1
            source -= 1
        class Foreign:
            def __init__(self, owner):
                self.owner = owner
            @property
            def __cuda_array_interface__(self):
                return dict(self.owner.__cuda_array_interface__, stream=producer.ptr)
        with selected:
            result = reproject(Foreign(source), **arguments(case), return_status=True)
            ready = selected.record()
        with consumer:
            consumer.wait_event(ready)
            consumed = result.data.copy()
        consumer.synchronize()
        self.check_result(result, case, values.shape[0])
        np.testing.assert_array_equal(cp.asnumpy(consumed), cp.asnumpy(result.data))
        with selected:
            completed = reproject(source, **arguments(case), return_status=True, return_receipt=True)
            self.check_result(completed, case, values.shape[0])
            receipt = completed.receipt
            self.assertGreater(receipt.wait_count, 0)
            self.assertEqual(receipt.host_to_device_transfer_bytes, 0)
            self.assertEqual(receipt.device_to_host_transfer_bytes, 0)
            self.assertGreaterEqual(receipt.allocated_bytes,
                receipt.scratch_bytes + completed.data.nbytes + receipt.preparation_allocated_bytes + receipt.workspace_bytes)
            self.assertEqual(receipt.retained_destination_bytes, completed.data.data.mem.size)

    def test_queued_return_retains_source_and_allocated_result_until_drained(self):
        from cugeo.raster._ffi import arrays, cuda_driver
        from cugeo.raster._ffi.facade import library
        from python_tests.cuda_stream_gate import StreamGate

        cp = self.cp
        case = cases()[0]
        values = np.array(case["source"], dtype=case["dtype"]).reshape(case["source_shape"])
        with cp.cuda.Stream(non_blocking=True) as selected:
            source = cp.asarray(values)
            source_owner = weakref.ref(source)
            selected.synchronize()
            convert = arrays.convert_validity
            gates = []
            def hold_tail(*args, **kwargs):
                if not kwargs["pack"]:
                    gates.append(StreamGate(library(), cuda_driver.driver(), selected,
                        context=cuda_driver.current_context(cuda_driver.driver), timeout=5))
                return convert(*args, **kwargs)
            try:
                with patch.object(arrays, "convert_validity", hold_tail):
                    result = reproject(source, **arguments(case), return_status=True)
                self.assertTrue(gates)
                self.assertTrue(all(gate.claim() for gate in gates), "ordinary return required stream completion")
                result_owner = weakref.ref(result.data)
                self.assertFalse(selected.done)
                del source, result
                gc.collect()
                self.assertIsNotNone(source_owner())
                self.assertIsNotNone(result_owner())
            finally:
                for gate in gates:
                    gate.close()
        drain_retirements(self)
        self.assertIsNone(source_owner())
        self.assertIsNone(result_owner())

    def test_completed_receipts_include_route_projection_and_full_backing(self):
        cp = self.cp
        corpus = cases()
        chosen = [corpus[0]] + [c for c in corpus if c["name"] in
            ("planner-full-units", "utm-forward-allocated")]
        for case in chosen:
            with self.subTest(case=case["name"]), cp.cuda.Stream(non_blocking=True) as stream:
                values = case["source"]
                backing = cp.zeros((values.shape[0], values.shape[1] + 4, values.shape[2] * 2 + 8), values.dtype)
                source = backing[:, 2:-2, 4:-4:2]
                source[:] = cp.asarray(values)
                result = reproject(source, **arguments(case), stream=stream,
                    return_status=True, return_receipt=True)
                self.check_result(result, case, values.shape[0])
                receipt = result.receipt
                self.assertEqual(receipt.retained_source_bytes, backing.data.mem.size)
                self.assertEqual(receipt.retained_destination_bytes, result.data.data.mem.size)
                if case["source_crs"] != case["target_crs"]:
                    self.assertGreater(receipt.preparation_allocation_count, 0)
                    self.assertGreater(receipt.preparation_allocated_bytes, 0)
                    if case["name"] == "planner-full-units":
                        self.assertGreater(receipt.workspace_bytes, 0)
                        self.assertGreater(receipt.host_to_device_transfer_bytes, 0)
                self.assertEqual(receipt.device_to_host_transfer_bytes, 0)
                self.assertGreaterEqual(receipt.allocated_bytes,
                    result.data.nbytes + receipt.scratch_bytes + receipt.workspace_bytes
                    + receipt.preparation_allocated_bytes)
                self.assertGreater(receipt.wait_count, 0)

    def test_cupy_pool_capacity_failure_and_eventual_release(self):
        cp = self.cp
        case = cases()[0]
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(case["source"])
            pool = cp.cuda.MemoryPool()
            with cp.cuda.using_allocator(pool.malloc):
                result = reproject(source, **arguments(case), stream=stream,
                    return_status=True, return_receipt=True)
                self.check_result(result, case, source.shape[0])
                capacity = pool.total_bytes()
                self.assertGreaterEqual(capacity, result.data.nbytes)
                del result
            drain_retirements(self)
            self.assertEqual(pool.used_bytes(), 0)
            pool.free_all_blocks()
            for limit in (capacity, capacity - 1):
                bounded = cp.cuda.MemoryPool()
                bounded.set_limit(size=limit)
                with cp.cuda.using_allocator(bounded.malloc):
                    if limit == capacity:
                        result = reproject(source, **arguments(case), stream=stream,
                            return_status=True, return_receipt=True)
                        self.check_result(result, case, source.shape[0])
                        del result
                    else:
                        with self.assertRaises(cp.cuda.memory.OutOfMemoryError):
                            reproject(source, **arguments(case), stream=stream, return_status=True,
                                return_receipt=True)
                drain_retirements(self)
                self.assertEqual(bounded.used_bytes(), 0)
                bounded.free_all_blocks()
            np.testing.assert_array_equal(cp.asnumpy(source), case["source"])
            print(f"CuPy pool capacity: {capacity} physical pool bytes; one byte below refuses")

    def test_public_allocator_observes_the_selected_stream(self):
        cp = self.cp
        case = cases()[0]
        pool = cp.cuda.MemoryPool()
        observed = []
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(case["source"])
            def allocate(size):
                observed.append(cp.cuda.get_current_stream().ptr)
                self.assertEqual(observed[-1], stream.ptr)
                return pool.malloc(size)
            with cp.cuda.using_allocator(allocate):
                result = reproject(source, **arguments(case), stream=stream, return_status=True)
                stream.synchronize()
                self.check_result(result, case, source.shape[0])
                del result
        drain_retirements(self)
        self.assertTrue(observed)
        self.assertEqual(pool.used_bytes(), 0)
        pool.free_all_blocks()

    def test_native_ancillary_allocator_exact_capacity_and_resource_code(self):
        from contextlib import closing
        from cugeo.raster._layout_cuda import CudaLayoutCopy
        from cugeo.raster import CugeoRasterError
        from cugeo.raster._ffi import cuda_driver

        cp = self.cp
        with cp.cuda.Stream(non_blocking=True):
            context = cuda_driver.current_context(cuda_driver.driver)
            with closing(CudaLayoutCopy((1, 2, 3), np.uint16, context=context)) as provider:
                with closing(provider.allocate_bip(row_pitch_alignment_bytes=2, capacity_bytes=12)) as allocation:
                    self.assertEqual(allocation.info.requested_bytes, 12)
                    self.assertEqual(allocation.info.capacity_bytes, 12)
                with self.assertRaises(CugeoRasterError) as caught:
                    provider.allocate_bip(row_pitch_alignment_bytes=2, capacity_bytes=11)
                self.assertEqual(caught.exception.code, 8)

    def test_incompatible_current_context_refuses_and_restores(self):
        import ctypes as ct
        from cugeo.raster._ffi import cuda_driver
        from cugeo.raster import CugeoRasterError
        from cugeo.raster.lowlevel import Reproject

        cp = self.cp
        driver = cuda_driver.driver()
        primary = cuda_driver.current_context(cuda_driver.driver)
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxCreate_v2.restype = ct.c_int
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.restype = ct.c_int
        other = ct.c_void_p()
        case = cases()[0]
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(case["source"])
            output = cp.full(tuple(case["expected_shape"]), 241, source.dtype)
            status = cp.empty(output.shape[-2:], cp.uint8)
            plan = Reproject(source.shape, output.shape, source.dtype,
                Affine.from_gdal(*case["source_transform"]),
                Affine.from_gdal(*case["expected_transform"]),
                source_crs=case["source_crs"], destination_crs=case["target_crs"])
            prepared = plan.prepare_cuda()
            scratch = cp.empty(plan.cuda_scratch_bytes(), cp.uint8)
            stream.synchronize()
            self.assertEqual(driver.cuCtxCreate_v2(ct.byref(other), 0, 0), 0)
            try:
                with self.assertRaises(CugeoRasterError) as caught:
                    reproject(source, **arguments(case), stream=stream, return_receipt=True)
                self.assertEqual(caught.exception.code, 1)
                with self.assertRaises(CugeoRasterError) as caught:
                    prepared.enqueue(source, output, status, scratch, stream=stream)
                self.assertEqual(caught.exception.code, 5)
            finally:
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)
                self.assertEqual(driver.cuCtxDestroy_v2(other), 0)
                try:
                    prepared.close()
                finally:
                    plan.close()
            self.assertEqual(cuda_driver.current_context(cuda_driver.driver), primary)
            np.testing.assert_array_equal(cp.asnumpy(source), case["source"])
            np.testing.assert_array_equal(cp.asnumpy(output), 241)

    def provider_child(self, mode):
        from cugeo.proj import native_library_path
        from python_tests.test_grid_boundary import coordinate_include

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="cugeo-allocation-provider-") as directory:
            provider = Path(directory) / "provider.so"
            subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra",
                "-Werror", "-fPIC", "-shared", "-I" + str(coordinate_include()),
                str(root / "tests/allocation_boundary.c"), "-ldl", "-o", str(provider)],
                check=True, capture_output=True, text=True)
            environment = dict(os.environ, LD_PRELOAD=str(provider),
                CUGEO_ALLOCATION_PROJ_LIBRARY=str(native_library_path()), CUGEO_ALLOCATION_FAULT=mode)
            result = subprocess.run([sys.executable, str(root / "python_tests/allocation_cuda_child.py"),
                mode], env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            print(result.stdout.strip())

    def test_partial_native_provider_submission_drains_and_releases(self):
        self.provider_child("partial")

    def test_late_device_error_cannot_publish_a_completed_receipt(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(root / "python_tests/allocation_cuda_child.py"),
            "late"], capture_output=True, text=True, timeout=60)
        self.assertIn("late CUDA failure queued", result.stdout)
        self.assertEqual(result.returncode, -signal.SIGABRT, result.stdout + result.stderr)

    def test_native_preparation_allocator_error_rolls_back(self):
        self.provider_child("resource")

    def test_unavailable_cupy_refuses_allocation_and_keeps_caller_output_alternative(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(root / "python_tests/allocation_cuda_child.py"),
            "no-cupy"], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        print(result.stdout.strip())

    def test_queued_route_survives_early_plan_prepared_and_array_release(self):
        from cugeo.raster._ffi import cuda_driver
        from cugeo.raster._ffi.facade import library
        from cugeo.raster.lowlevel import Reproject
        from python_tests.cuda_stream_gate import StreamGate

        cp = self.cp
        case = next(c for c in cases() if c["name"] == "planner-full-units")
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(case["source"])
            output = cp.empty(tuple(case["expected_shape"]), source.dtype)
            status = cp.empty(output.shape[-2:], cp.uint8)
            plan = Reproject(source.shape, output.shape, source.dtype,
                Affine.from_gdal(*case["source_transform"]),
                Affine.from_gdal(*case["expected_transform"]),
                source_crs=case["source_crs"], destination_crs=case["target_crs"],
                output_fill=case["fill"])
            prepared = plan.prepare_cuda()
            scratch = cp.empty(plan.cuda_scratch_bytes(), cp.uint8)
            warmup = prepared.enqueue(source, output, status, scratch, stream=stream)
            warmup.wait()
            warmup.close()
            del warmup
            gate = StreamGate(library(), cuda_driver.driver(), stream,
                context=cuda_driver.current_context(cuda_driver.driver), timeout=5)
            try:
                execution = prepared.enqueue(source, output, status, scratch, stream=stream)
                self.assertTrue(gate.claim(), "enqueue required completion")
                source_owner, output_owner, status_owner = (weakref.ref(a) for a in (source, output, status))
                plan_owner, prepared_owner = weakref.ref(plan), weakref.ref(prepared)
                plan.close()
                del source, output, status, scratch, plan, prepared
                gc.collect()
                self.assertIsNotNone(source_owner())
                self.assertIsNotNone(output_owner())
            finally:
                gate.close()
            execution.wait()
            compare_pixels(cp.asnumpy(output_owner()), case["pixels"])
            np.testing.assert_array_equal(cp.asnumpy(status_owner()), case["status"])
            execution.close()
            del execution
            gc.collect()
            for owner in (source_owner, output_owner, status_owner, plan_owner, prepared_owner):
                self.assertIsNone(owner())

    def test_allocated_hw_returns_chw_for_every_result_flag(self):
        from cugeo.raster.warp import WarpResult

        cp = self.cp
        case = cases()[0]
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(case["source"][0])
            for status, receipt in ((False, False), (True, False), (False, True), (True, True)):
                result = reproject(source, **arguments(case), stream=stream,
                    return_status=status, return_receipt=receipt)
                if status or receipt:
                    self.assertIsInstance(result, WarpResult)
                    output, transform = result.data, result.transform
                    self.assertEqual(result.status is not None, status)
                    self.assertEqual(result.validity is not None, status)
                    self.assertEqual(result.receipt is not None, receipt)
                    if status:
                        np.testing.assert_array_equal(cp.asnumpy(result.status), case["status"])
                        np.testing.assert_array_equal(cp.asnumpy(result.validity), case["validity"])
                else:
                    self.assertIs(type(result), tuple)
                    output, transform = result
                self.assertEqual(output.shape, (1, *case["expected_shape"][-2:]))
                compare_pixels(cp.asnumpy(output), case["pixels"][:1])
                compare_grid(self, transform, case)


if __name__ == "__main__":
    unittest.main()
