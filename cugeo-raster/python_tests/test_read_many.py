# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import ctypes as ct
import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

import cugeo.raster
from benchmarks import benchmark_read_many
from cugeo.raster import _core
from cugeo.raster.io import _chips
from cugeo.raster._ffi.errors import ErrorCode


FIXTURE = "tests/data/sentinel2_bgr_10m_1001x1001.tif"


def requests_64():
    patterns = (
        cugeo.raster.windows.Window(10, 20, 4, 3),
        cugeo.raster.windows.Window(10, 20, 4, 3),  # duplicate
        cugeo.raster.windows.Window(11, 21, 2, 1),  # nested
        cugeo.raster.windows.Window(9, 19, 3, 3),  # overlaps
        cugeo.raster.windows.Window(30, 40, 1, 1),
        cugeo.raster.windows.Window(31, 40, 7, 2),
        cugeo.raster.windows.Window(50, 60, 2, 6),
        cugeo.raster.windows.Window(70, 80, 5, 4),
    )
    return tuple(
        cugeo.raster.io.ReadRequest(patterns[index % len(patterns)], request_id=1000 + index)
        for index in range(64)
    )


class TestReadMany(unittest.TestCase):
    def test_dataset_host_batch_honors_memory_budget(self):
        root = "tests/data/portable_tiff"
        requests = (_WindowValue(0, 0, 19, 17),)
        expected = np.fromfile(f"{root}/oracle_u16_c3.bip", dtype="<u2").reshape(17, 19, 3)
        output = np.full((3, 17, 19), 65535, dtype=np.uint16)
        with cugeo.raster.open(f"{root}/lzw_tile_big_p1.tif") as dataset:
            for name in ("device_scratch_bytes", "pinned_scratch_bytes"):
                with self.subTest(option=name), self.assertRaisesRegex(ValueError, "CUDA TIFF batch"):
                    dataset.read_many(requests, out=(output,), **{name: 1})
            with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                dataset.read_many(requests, out=(output,), memory_budget_bytes=1)
            self.assertEqual(caught.exception.code, ErrorCode.RESOURCE_LIMIT)
            np.testing.assert_array_equal(output, 65535)
            for options in ({}, {"memory_budget_bytes": 64 << 20}):
                output.fill(65535)
                batch = dataset.read_many(requests, out=(output,), **options)
                self.assertIs(batch.outputs[0], output)
                np.testing.assert_array_equal(output, expected.transpose(2, 0, 1))

    def test_benchmark_scalar_comparator_uses_chw_bip(self):
        root = "tests/data/portable_tiff"
        requests = tuple(
            cugeo.raster.io.ReadRequest(cugeo.raster.windows.Window(0, 0, 19, 17), request_id=i)
            for i in range(64)
        )
        expected = np.fromfile(f"{root}/oracle_u16_c3.bip", dtype="<u2").reshape(17, 19, 3).transpose(2, 0, 1)
        with cugeo.raster.lowlevel.RasterSource(f"{root}/lzw_tile_big_p1.tif") as source:
            result = benchmark_read_many.run_scalar_comparator(
                source, requests, (expected,) * len(requests),
                {"bands": 3, "dtype": "uint16"}, 0, 1,
            )
        self.assertEqual(result["output_shape"], (3, 17, 19))
        self.assertEqual(result["output_strides_bytes"], (2, 114, 6))

    def test_benchmark_outputs_plan_as_chw_bip(self):
        root = "tests/data/portable_tiff"
        requests = (cugeo.raster.io.ReadRequest(cugeo.raster.windows.Window(0, 0, 19, 17)),)
        outputs = benchmark_read_many.allocate_outputs(requests, {"bands": 3, "dtype": "uint16"})
        output = outputs[0]
        self.assertEqual(output.shape, (3, 17, 19))
        self.assertEqual(output.strides, (2, 114, 6))
        expected = np.fromfile(f"{root}/oracle_u16_c3.bip", dtype="<u2").reshape(17, 19, 3).transpose(2, 0, 1)
        with cugeo.raster.lowlevel.RasterSource(f"{root}/lzw_tile_big_p1.tif") as source:
            with source.plan_reads(requests, out=outputs) as plan:
                batch = source.read_many_into(plan, outputs)
        self.assertIs(batch.outputs[0], output)
        np.testing.assert_array_equal(output, expected)

    def test_tiff_chip_waves_keep_shared_edge_tiles_together_and_cover_source(self):
        info = types.SimpleNamespace(width=83, height=71, tiled=True, block_width=16, block_height=16)
        waves = _chips._tiff_chip_waves(info, (16, 16), 8)
        covered = np.zeros((71, 83), dtype=bool)
        tile_waves = {}
        seen = set()
        for index, wave in enumerate(waves):
            tiles = set()
            for window in wave:
                x, y, w, h = window.flatten()
                self.assertNotIn(window.flatten(), seen)
                seen.add(window.flatten())
                covered[y:y+h, x:x+w] = True
                for ty in range(y // 16, (y+h-1) // 16 + 1):
                    for tx in range(x // 16, (x+w-1) // 16 + 1):
                        tile = tx, ty
                        self.assertEqual(tile_waves.setdefault(tile, index), index)
                        tiles.add(tile)
            self.assertLessEqual(len(tiles), 8)
        self.assertTrue(covered.all())
        self.assertEqual(len(tile_waves), 30)
        with self.assertRaisesRegex(ValueError, "connected"):
            _chips._tiff_chip_waves(info, (16, 16), 1)

    def test_public_types_and_policy_are_discoverable(self):
        names = (
            "ChipBatch",
            "ReadRequest",
            "ReadPolicy",
            "ReadBatchPlan",
            "ReadBatchPlanInfo",
            "ReadResult",
            "ReadBatchReceipt",
            "ReadBatch",
            "ReadBatchError",
            "ReadCancellation",
        )
        for name in names:
            self.assertIn(name, cugeo.raster.io.__all__)
            self.assertIsNotNone(getattr(cugeo.raster.io, name))
        self.assertIs(cugeo.raster.windows.Window, cugeo.raster.lowlevel.Window)
        policy = cugeo.raster.io.ReadPolicy(backend="auto", memory_budget_bytes=4096)
        self.assertEqual(policy.backend, cugeo.raster.io.ReadBackendPolicy.AUTO)
        self.assertEqual(policy.memory_budget_bytes, 4096)
        self.assertEqual(policy.max_workers, 0)
        self.assertEqual(cugeo.raster.io.ReadPolicy(max_workers=8).max_workers, 8)
        with self.assertRaises(ValueError):
            cugeo.raster.io.ReadPolicy(memory_budget_bytes=0)
        for invalid in (-1, 9):
            with self.assertRaises(ValueError):
                cugeo.raster.io.ReadPolicy(max_workers=invalid)
        with self.assertRaises(TypeError):
            cugeo.raster.io.ReadPolicy(max_workers=1.5)

    def test_64_requests_execute_through_one_native_call_in_order(self):
        requests = requests_64()
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            expected = source.read(_WindowValue(0, 0, 80, 90))
            native = _core._lib().cugeo_raster_dataset_read_many_v1
            calls = 0

            def counted(*args):
                nonlocal calls
                calls += 1
                return native(*args)

            with mock.patch.object(
                _core._lib(), "cugeo_raster_dataset_read_many_v1", side_effect=counted
            ):
                batch = source.read_many(requests)

        self.assertEqual(calls, 1)
        self.assertEqual(len(batch.outputs), 64)
        self.assertEqual(
            tuple(result.request_id for result in batch.results),
            tuple(request.request_id for request in requests),
        )
        self.assertTrue(
            all(
                result.status is cugeo.raster.io.ReadStatus.COMPLETED
                for result in batch.results
            )
        )
        self.assertTrue(
            all(
                result.actual_io_strategy is cugeo.raster.io.IoStrategy.BOUNDED_CHUNK_STAGING
                for result in batch.results
            )
        )

        self.assertEqual(
            batch.receipt.completion, cugeo.raster.io.ReadBatchCompletion.COMPLETE
        )
        self.assertEqual(
            batch.receipt.actual_io_strategy,
            cugeo.raster.io.IoStrategy.BOUNDED_CHUNK_STAGING,
        )
        self.assertEqual(batch.receipt.request_count, 64)
        self.assertEqual(batch.receipt.completed_prefix_count, 64)
        self.assertGreaterEqual(batch.receipt.worker_count, 1)
        self.assertLessEqual(batch.receipt.worker_count, 8)
        for timing in (
            batch.receipt.storage_read_time_ns,
            batch.receipt.decode_endian_predictor_time_ns,
            batch.receipt.scatter_conversion_time_ns,
        ):
            self.assertIsInstance(timing, int)
            self.assertGreaterEqual(timing, 0)
        self.assertIsInstance(batch.receipt.read_amplification, float)
        self.assertAlmostEqual(
            batch.receipt.read_amplification,
            batch.receipt.stored_bytes / batch.receipt.requested_bytes,
        )
        for request, output in zip(requests, batch.outputs):
            window = request.window
            np.testing.assert_array_equal(
                output,
                expected[
                    :, window.row_off : window.row_off + window.height,
                    window.col_off : window.col_off + window.width,
                ],
            )

    def test_portable_compressed_plan_reports_scratch_and_preserves_atomic_failure(self):
        root = "tests/data/portable_tiff"
        request = (cugeo.raster.io.ReadRequest(_WindowValue(0, 0, 19, 17), request_id=75),)
        oracle = np.fromfile(f"{root}/oracle_u16_c3.bip", dtype="<u2").reshape(
            17, 19, 3
        ).transpose(2, 0, 1)
        output = np.full_like(oracle, 65535)
        with cugeo.raster.lowlevel.RasterSource(f"{root}/lzw_tile_big_p1.tif") as source:
            with source.plan_reads(request, out=(output,)) as plan:
                self.assertGreater(plan.info.codec_scratch_bytes, 0)
                batch = source.read_many_into(plan, (output,))
                self.assertEqual(
                    batch.receipt.codec_scratch_bytes,
                    plan.info.codec_scratch_bytes,
                )
        np.testing.assert_array_equal(output, oracle)

        output.fill(65535)
        with cugeo.raster.lowlevel.RasterSource(
            f"{root}/lzw_tile_little_p2_corrupt.tif"
        ) as source:
            with source.plan_reads(request, out=(output,)) as plan:
                with self.assertRaises(cugeo.raster.io.ReadBatchError) as caught:
                    source.read_many_into(plan, (output,))
        self.assertEqual(
            caught.exception.receipt.completion,
            cugeo.raster.io.ReadBatchCompletion.FAILED,
        )
        self.assertEqual(caught.exception.code, ErrorCode.IO_ERROR)
        np.testing.assert_array_equal(output, 65535)

    def test_cache_only_execution_reports_actual_route_through_c_abi(self):
        window = cugeo.raster.windows.Window(10, 20, 4, 3)
        request = (cugeo.raster.io.ReadRequest(window, request_id=71),)
        with cugeo.raster.lowlevel.RasterSource(
            FIXTURE, cache_bytes=64 * 1024 * 1024
        ) as source:
            expected = source.read(_WindowValue(window.col_off, window.row_off, window.width, window.height))
            batch = source.read_many(request)

        self.assertEqual(batch.receipt.system_calls, 0)
        self.assertEqual(batch.receipt.cache_hits, batch.receipt.unique_blocks)
        self.assertEqual(
            batch.receipt.actual_io_strategy,
            cugeo.raster.io.IoStrategy.BOUNDED_CHUNK_CACHE,
        )
        self.assertEqual(
            batch.results[0].actual_io_strategy,
            cugeo.raster.io.IoStrategy.BOUNDED_CHUNK_CACHE,
        )
        self.assertGreater(batch.receipt.read_amplification, 0.0)
        self.assertAlmostEqual(
            batch.receipt.read_amplification,
            batch.receipt.stored_bytes / batch.receipt.requested_bytes,
        )
        np.testing.assert_array_equal(batch.outputs[0], expected)

    def test_reusable_plan_keeps_64_caller_outputs_and_does_not_allocate(self):
        requests = requests_64()
        backing = tuple(
            np.full(
                (3, request.window.height, request.window.width * 2),
                65535,
                dtype=np.uint16,
            )
            for request in requests
        )
        outputs = tuple(value[:, :, ::2] for value in backing)
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            with source.plan_reads(requests, out=outputs) as plan:
                first = source.read_many(plan, out=outputs)
                for actual, caller in zip(first.outputs, outputs):
                    self.assertIs(actual, caller)
                replacement_backing = tuple(
                    np.full_like(value, 65535) for value in backing
                )
                replacements = tuple(value[:, :, ::2] for value in replacement_backing)
                native = _core._lib().cugeo_raster_dataset_read_many_v1
                calls = 0
                request_array_addresses = []
                result_array_addresses = []
                receipt_addresses = []

                def counted(*args):
                    nonlocal calls
                    calls += 1
                    request_array_addresses.append(ct.addressof(args[2]))
                    result_array_addresses.append(ct.addressof(args[4]))
                    receipt_addresses.append(ct.addressof(args[7]._obj))
                    return native(*args)

                no_allocation = mock.patch(
                    "numpy.empty", side_effect=AssertionError("allocated output")
                )
                one_submission = mock.patch.object(
                    _core._lib(),
                    "cugeo_raster_dataset_read_many_v1",
                    side_effect=counted,
                )
                with no_allocation, one_submission:
                    second = source.read_many_into(plan, replacements)
                self.assertEqual(calls, 1)
                self.assertEqual(
                    request_array_addresses, [ct.addressof(plan._native_requests)]
                )
                self.assertEqual(
                    result_array_addresses, [ct.addressof(plan._native_results)]
                )
                self.assertEqual(
                    receipt_addresses, [ct.addressof(plan._native_receipt)]
                )
                for actual, caller in zip(second.outputs, replacements):
                    self.assertIs(actual, caller)
                self.assertEqual(second.receipt.completed_requests, 64)
        for value in replacement_backing:
            np.testing.assert_array_equal(value[:, :, 1::2], 65535)

    def test_reusable_plan_serializes_cached_execution_records(self):
        requests = (cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 4, 2), request_id=91),)
        outputs = tuple(np.full((3, 2, 4), 65535, dtype=np.uint16) for _ in range(2))
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            expected = source.read(_WindowValue(10, 20, 4, 2))
            with source.plan_reads(requests, out=(outputs[0],)) as plan:
                native = _core._lib().cugeo_raster_dataset_read_many_v1
                state_lock = threading.Lock()
                start = threading.Barrier(3)
                active = 0
                peak_active = 0
                errors = []

                def delayed(*args):
                    nonlocal active, peak_active
                    with state_lock:
                        active += 1
                        peak_active = max(peak_active, active)
                    try:
                        time.sleep(0.01)
                        return native(*args)
                    finally:
                        with state_lock:
                            active -= 1

                def execute(output):
                    try:
                        start.wait()
                        source.read_many_into(plan, (output,))
                    except Exception as error:
                        errors.append(error)

                threads = tuple(
                    threading.Thread(target=execute, args=(output,))
                    for output in outputs
                )
                with mock.patch.object(
                    _core._lib(), "cugeo_raster_dataset_read_many_v1", side_effect=delayed
                ):
                    for thread in threads:
                        thread.start()
                    start.wait()
                    for thread in threads:
                        thread.join()
                self.assertEqual(errors, [])
                self.assertEqual(peak_active, 1)
        for output in outputs:
            np.testing.assert_array_equal(output, expected)

    def test_reusable_plan_revalidates_every_replacement_output_before_native_call(
        self,
    ):
        request = (cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 4, 2), request_id=93),)
        planned_output = np.full((3, 2, 4), 65535, dtype=np.uint16)
        invalid_outputs = []

        readonly = np.full_like(planned_output, 65535)
        readonly.flags.writeable = False
        invalid_outputs.append(readonly)
        invalid_outputs.append(np.full((3, 2, 4), 255, dtype=np.uint8))
        invalid_outputs.append(np.full((3, 2, 5), 65535, dtype=np.uint16))
        invalid_outputs.append(np.full_like(planned_output, 65535)[:, ::-1, :])
        invalid_outputs.append(np.full((3, 2, 8), 65535, dtype=np.uint16)[:, :, ::2])

        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            expected = source.read(_WindowValue(10, 20, 4, 2))
            with source.plan_reads(
                request, out=(planned_output,)
            ) as plan:
                with mock.patch.object(
                    _core._lib(), "cugeo_raster_dataset_read_many_v1"
                ) as native:
                    for invalid in invalid_outputs:
                        with self.assertRaises((ValueError, cugeo.raster.UnsupportedError)):
                            source.read_many_into(plan, (invalid,))
                    native.assert_not_called()

                valid = np.full_like(planned_output, 65535)
                batch = source.read_many_into(plan, (valid,))
                self.assertIs(batch.outputs[0], valid)
                np.testing.assert_array_equal(valid, expected)

        np.testing.assert_array_equal(planned_output, 65535)

    def test_chw_allocation_and_mixed_physical_views(self):
        requests = tuple(cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 3, 3), request_id=i) for i in range(3))
        def outputs():
            return (np.full((3, 3, 3), 65535, dtype=np.uint16).transpose(2, 0, 1),
                    np.full((3, 3, 3), 65535, dtype=np.uint16).transpose(1, 0, 2),
                    np.full((3, 3, 3), 65535, dtype=np.uint16))
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            expected = source.read(_WindowValue(10, 20, 3, 3))
            allocated = source.read_many(requests).outputs
            self.assertTrue(all(image.shape == (3, 3, 3) for image in allocated))
            supplied = outputs()
            with source.plan_reads(requests, out=supplied) as plan:
                self.assertEqual(plan.layouts, ("bip", "bil", "bsq"))
                for actual, out in zip(source.read_many_into(plan, supplied).outputs, supplied):
                    self.assertIs(actual, out)
                    np.testing.assert_array_equal(out, expected)
                replacements = outputs()
                source.read_many_into(plan, replacements)
                for out in replacements:
                    np.testing.assert_array_equal(out, expected)
            backing = np.full((3, 3, 6), 65535, dtype=np.uint16)
            out = backing[:, :, ::2]
            source.read_many_into(requests[:1], (out,))
            np.testing.assert_array_equal(out, expected)
            np.testing.assert_array_equal(backing[:, :, 1::2], 65535)

    def test_preflight_output_capacity_leaves_every_output_unchanged(self):
        requests = (
            cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 3, 2), request_id=1),
            cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 3, 2), request_id=2),
        )
        shared = np.full((3, 2, 3), 65535, dtype=np.uint16)
        other = np.full((3, 2, 3), 65535, dtype=np.uint16)
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            with self.assertRaises(ValueError):
                source.read_many_into(requests, (shared,))
            np.testing.assert_array_equal(shared, 65535)
            np.testing.assert_array_equal(other, 65535)
            with self.assertRaises(ValueError):
                source.read_many_into(
                    requests, (shared, other[:, ::-1, :])
                )
            np.testing.assert_array_equal(shared, 65535)
            np.testing.assert_array_equal(other, 65535)

            duplicate_ids = (
                cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 3, 2), request_id=9),
                cugeo.raster.io.ReadRequest(_WindowValue(20, 30, 3, 2), request_id=9),
            )
            with mock.patch.object(
                _core._lib(), "cugeo_raster_dataset_read_many_v1"
            ) as native:
                with self.assertRaisesRegex(ValueError, "request_id"):
                    source.read_many_into(duplicate_ids, (shared, other))
                native.assert_not_called()
            np.testing.assert_array_equal(shared, 65535)
            np.testing.assert_array_equal(other, 65535)

    def test_capacity_rejection_and_precancelled_statuses(self):
        requests = requests_64()
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            policy = cugeo.raster.io.ReadPolicy(
                memory_budget_bytes=64 * 1024 * 1024, max_workers=2
            )
            with source.plan_reads(requests, policy=policy) as plan:
                self.assertEqual(
                    plan.info.memory_budget_bytes, policy.memory_budget_bytes
                )
                self.assertEqual(plan.info.backend_policy, policy.backend)
                self.assertEqual(plan.info.max_workers, 2)
                self.assertEqual(plan.info.worker_count, 2)
                self.assertEqual(
                    plan.worker_decision.selection,
                    cugeo.raster.io.ReadWorkerSelection.EXPLICIT,
                )
                self.assertEqual(plan.worker_decision.worker_count, 2)
                self.assertEqual(
                    plan.worker_decision.output_bytes, plan.info.output_bytes
                )
                self.assertEqual(
                    plan.worker_decision.automatic_threshold_bytes, 32 * 1024 * 1024
                )
                self.assertGreaterEqual(plan.worker_decision.candidate_jobs, 2)
                self.assertEqual(plan.info.worker_stack_count, 2)
                self.assertGreater(plan.info.worker_stack_bytes, 0)
                self.assertGreater(plan.info.worker_queue_requested_bytes, 0)
                self.assertGreater(plan.info.worker_queue_capacity, 0)
                self.assertEqual(
                    plan.info.total_retained_host_requested_bytes,
                    plan.info.payload_arena_required_bytes
                    + plan.info.schedule_bytes
                    + plan.info.workspace_io_scratch_bytes
                    + plan.info.worker_stack_bytes
                    + plan.info.worker_queue_requested_bytes,
                )
                self.assertLessEqual(
                    plan.info.total_retained_host_requested_bytes,
                    plan.info.memory_budget_bytes,
                )
                self.assertEqual(
                    plan.info.retained_heap_memory_resource,
                    cugeo.raster.io.ReadBatchMemoryResource.RUST_GLOBAL_ALLOCATOR,
                )
                self.assertEqual(
                    plan.info.worker_stack_memory_resource,
                    cugeo.raster.io.ReadBatchMemoryResource.SYSTEM_THREAD_STACK,
                )
                self.assertTrue(plan.info.requested_byte_accounting_is_exact)
                self.assertFalse(plan.info.allocator_bytes_are_exact)
                self.assertFalse(plan.info.allocator_bytes_are_measured)
                self.assertEqual(plan.info.chunk_cache_capacity_bytes, 0)
                for value in (
                    plan.info.device_bytes,
                    plan.info.pinned_host_bytes,
                    plan.info.host_to_device_transfer_bytes,
                    plan.info.device_to_host_transfer_bytes,
                    plan.info.codec_scratch_bytes,
                ):
                    self.assertEqual(value, 0)
                self.assertEqual(
                    plan.info.planned_io_strategy,
                    cugeo.raster.io.IoStrategy.BOUNDED_CHUNK_STAGING,
                )
                self.assertIsInstance(plan.info.read_amplification, float)
                self.assertAlmostEqual(
                    plan.info.read_amplification,
                    plan.info.stored_bytes / plan.info.requested_bytes,
                )
            with self.assertRaises(ValueError):
                source.plan_reads(
                    requests,
                    policy=policy,
                    memory_budget_bytes=policy.memory_budget_bytes,
                )
            with self.assertRaises(ValueError):
                source.plan_reads(requests, policy=policy, max_workers=1)
            with source.plan_reads(requests, max_workers=1) as ergonomic_plan:
                self.assertEqual(ergonomic_plan.info.max_workers, 1)
                self.assertEqual(ergonomic_plan.info.worker_count, 1)
            with self.assertRaises(cugeo.raster.CugeoRasterError):
                source.plan_reads(requests, memory_budget_bytes=1)
            outputs = tuple(
                np.full(
                    (3, request.window.height, request.window.width),
                    65535,
                    dtype=np.uint16,
                )
                for request in requests
            )
            with cugeo.raster.io.ReadCancellation() as cancellation:
                cancellation.cancel()
                batch = source.read_many_into(
                    requests, outputs,  cancellation=cancellation
                )
        self.assertEqual(
            batch.receipt.completion, cugeo.raster.io.ReadBatchCompletion.CANCELLED
        )
        self.assertEqual(batch.receipt.completed_prefix_count, 0)
        self.assertEqual(batch.receipt.cancelled_requests, 64)
        self.assertEqual(batch.receipt.worker_count, 0)
        self.assertEqual(batch.receipt.active_payload_high_water_bytes, 0)
        self.assertGreater(batch.receipt.transient_host_high_water_bytes, 0)
        self.assertEqual(batch.receipt.execution_allocation_count, 1)
        self.assertGreater(batch.receipt.execution_allocation_bytes, 0)
        self.assertEqual(
            batch.receipt.execution_memory_resource,
            cugeo.raster.io.ReadBatchMemoryResource.RUST_GLOBAL_ALLOCATOR,
        )
        self.assertTrue(batch.receipt.execution_requested_byte_accounting_is_exact)
        self.assertFalse(batch.receipt.execution_allocator_bytes_are_exact)
        self.assertFalse(batch.receipt.execution_allocator_bytes_are_measured)
        self.assertEqual(batch.receipt.physical_storage_range_count, 0)
        for value in (
            batch.receipt.device_bytes,
            batch.receipt.pinned_host_bytes,
            batch.receipt.host_to_device_transfer_bytes,
            batch.receipt.device_to_host_transfer_bytes,
            batch.receipt.codec_scratch_bytes,
        ):
            self.assertEqual(value, 0)
        self.assertEqual(batch.receipt.storage_read_time_ns, 0)
        self.assertEqual(batch.receipt.decode_endian_predictor_time_ns, 0)
        self.assertEqual(batch.receipt.scatter_conversion_time_ns, 0)
        self.assertIsNone(batch.receipt.read_amplification)
        self.assertTrue(
            all(
                result.status is cugeo.raster.io.ReadStatus.CANCELLED
                for result in batch.results
            )
        )
        for output in outputs:
            np.testing.assert_array_equal(output, 65535)

    def test_closed_source_and_plan_identity_are_rejected(self):
        request = (cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 3, 2), request_id=1),)
        first = cugeo.raster.lowlevel.RasterSource(FIXTURE)
        second = cugeo.raster.lowlevel.RasterSource(FIXTURE)
        plan = None
        try:
            plan = first.plan_reads(request)
            with self.assertRaises(ValueError):
                second.read_many(plan)
            first.close()
            with self.assertRaises(ValueError):
                first.read_many(plan)
        finally:
            if plan is not None:
                plan.close()
            first.close()
            second.close()

    def test_runtime_io_failure_carries_typed_partial_batch(self):
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as temporary:
            path = temporary.name
        shutil.copyfile(FIXTURE, path)
        source = None
        plan = None
        output = np.full((3, 2, 3), 65535, dtype=np.uint16)
        try:
            source = cugeo.raster.lowlevel.RasterSource(path)
            requests = (cugeo.raster.io.ReadRequest(_WindowValue(10, 20, 3, 2), request_id=77),)
            plan = source.plan_reads(requests, out=(output,))
            os.truncate(path, 128)
            with self.assertRaises(cugeo.raster.io.ReadBatchError) as caught:
                source.read_many_into(plan, (output,))
            failure = caught.exception
            self.assertEqual(failure.code, ErrorCode.IO_ERROR)
            self.assertIs(failure.outputs[0], output)
            self.assertIsInstance(failure.receipt, cugeo.raster.io.ReadBatchReceipt)
            self.assertEqual(
                failure.receipt.completion, cugeo.raster.io.ReadBatchCompletion.FAILED
            )
            self.assertEqual(failure.receipt.failed_requests, 1)
            self.assertGreater(failure.receipt.transient_host_high_water_bytes, 0)
            self.assertEqual(failure.receipt.execution_allocation_count, 1)
            self.assertGreater(failure.receipt.execution_allocation_bytes, 0)
            self.assertEqual(
                failure.receipt.execution_memory_resource,
                cugeo.raster.io.ReadBatchMemoryResource.RUST_GLOBAL_ALLOCATOR,
            )
            self.assertTrue(
                failure.receipt.execution_requested_byte_accounting_is_exact
            )
            self.assertGreater(failure.receipt.physical_storage_range_count, 0)
            self.assertIsNone(failure.receipt.read_amplification)
            self.assertEqual(failure.results[0].status, cugeo.raster.io.ReadStatus.FAILED)
            np.testing.assert_array_equal(output, 65535)
        finally:
            if plan is not None:
                plan.close()
            if source is not None:
                source.close()
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
