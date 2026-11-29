# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier scheduling/lifetime qualification at the codec boundary.

The byte-addressed host destination models pitched CUDA output; pixels are
computed from source coordinates independently of the scheduling strategy.
GPU qualification supplies the actual codec and independent GDAL pixels.
"""
from __future__ import annotations

import contextlib
import ctypes as ct
import gc
import multiprocessing
import os
import threading
import types
import unittest
import weakref
from unittest import mock

import numpy as np

from cugeo.raster import _core
from cugeo.raster.io import jpeg2000
from cugeo.raster.io._jpeg2000_partition import _native_tile_jobs
from cugeo.raster.io._types import DType


class Destination:
    def __init__(self, height=9, width=13, bands=3, *, padding=5):
        self.pixels = np.full((height, width + padding, bands), 0xa5, np.uint16)
        self.__cuda_array_interface__ = {
            "version": 3, "shape": (bands, height, width),
            "strides": (self.pixels.strides[2], *self.pixels.strides[:2]), "typestr": self.pixels.dtype.str,
            "data": (self.pixels.ctypes.data, False), "stream": 0x2500,
        }


class CodecBoundary:
    def __init__(self):
        self.streams = []
        self.prepared = []
        self.records = []
        self.failure = None
        self.close_failure = False
        self.prepared_close_failure = False
        self.stream_close_failure = False
        self.hold_first = False
        self.entered = threading.Event()
        self.release = threading.Event()
        self.progressed = threading.Event()
        self.lock = threading.Lock()

    def stream(self, context):
        owner = types.SimpleNamespace(ptr=0x3000 + len(self.streams), closed=False)
        def close():
            if self.stream_close_failure:
                self.stream_close_failure = False
                raise ValueError("injected retryable stream close failure")
            assert not any(not record.closed for record in self.records)
            owner.closed = True
        owner.close = close
        self.streams.append(owner)
        return owner

    def prepare(self, **options):
        boundary = self
        index = len(self.prepared)
        if self.failure == "prepare" and index == 1:
            raise ValueError("injected preparation failure")
        class Prepared:
            closed = False
            def explain(self):
                return {"storage_read_bytes": 101 if index == 0 else 0,
                        "retained_compressed_bytes": 101}
            def read_device_into(self, destination, *, window, **_options):
                if boundary.failure == "enqueue" and not boundary.records:
                    raise ValueError("injected submission failure")
                if self.closed:
                    raise AssertionError("closed preparation reused")
                interface = destination.__cuda_array_interface__
                x, y, width, height = window.flatten()
                address = interface["data"][0]
                extent = (height - 1) * interface["strides"][1] + width * 3 * 2
                pixels = np.ndarray((height, width, 3), np.uint16,
                    buffer=(ct.c_ubyte * extent).from_address(address),
                    strides=(*interface["strides"][1:], interface["strides"][0]))
                pixels[:] = ((np.arange(y, y + height)[:, None, None] * 13
                    + np.arange(x, x + width)[None, :, None]) * 3 + np.arange(3))
                with boundary.lock:
                    record = types.SimpleNamespace(closed=False, waited=False,
                        window=window, thread=threading.get_ident())
                    boundary.records.append(record)
                    first = len(boundary.records) == 1
                    if len(boundary.records) > 2:
                        boundary.progressed.set()
                class Execution:
                    def __init__(self):
                        self.destination = destination
                    def query(self):
                        if boundary.hold_first and first:
                            boundary.entered.set()
                            return boundary.release.is_set()
                        return True
                    def wait(self):
                        record.waited = True
                        if boundary.hold_first and first:
                            boundary.entered.set()
                            if not boundary.release.wait(10):
                                raise AssertionError("test did not release execution")
                        if boundary.failure == "wait" and first:
                            raise ValueError("injected wait failure")
                    def explain(self):
                        if boundary.failure == "receipt" and first:
                            raise ValueError("injected receipt failure")
                        return {"storage_read_bytes": 101,
                            "device_scratch_capacity_bytes": 512,
                            "device_scratch_high_water_bytes": 256,
                            "pinned_scratch_capacity_bytes": 64,
                            "pinned_scratch_high_water_bytes": 32,
                            "foreign_device_capacity_bytes": None,
                            "foreign_device_high_water_bytes": None,
                            "foreign_pinned_capacity_bytes": None,
                            "foreign_pinned_high_water_bytes": None,
                            "compressed_h2d_bytes": 7, "d2h_bytes": 0, "d2d_bytes": 0,
                            "host_controller_wait_ns": None}
                    def close(self):
                        if boundary.close_failure and first:
                            boundary.close_failure = False
                            raise ValueError("injected retryable close failure")
                        record.closed = True
                        self.destination = None
                return Execution()
            def close(self):
                if boundary.prepared_close_failure:
                    boundary.prepared_close_failure = False
                    raise ValueError("injected retryable preparation close failure")
                assert all(record.closed for record in boundary.records)
                self.closed = True
        owner = Prepared()
        self.prepared.append(owner)
        return owner


class PartitionTests(unittest.TestCase):
    def test_partial_factory_retains_auxiliary_close_failure_for_retry(self):
        from cugeo.raster.io._jpeg2000_partition import _PartitionWorkers

        source, boundary = self.source(), CodecBoundary()
        primary = ValueError("injected partial affine factory failure")
        allocations = []

        class Allocation:
            closed = False
            fail = True

            def close(self):
                if self.fail:
                    self.fail = False
                    raise ValueError("injected retryable auxiliary close failure")
                self.closed = True

        def prepare(group, index, managed):
            owner = boundary.prepare(stream=managed)
            group.prepared.append(owner)
            allocation = Allocation()
            allocations.append(allocation)
            group.allocations.append(allocation)
            if index == 1:
                raise primary
            return owner

        with self.boundary(source, boundary):
            with self.assertRaises(ValueError) as caught:
                _PartitionWorkers(source, (0x2000, 2, 1024, None, None, None),
                                  prepare=prepare)
            self.assertIs(caught.exception, primary)
            self.assertIsNotNone(source._partition_workers)
            self.assertTrue(all(owner.closed for owner in boundary.prepared))
            self.assertTrue(all(not allocation.closed for allocation in allocations))
            self.assertTrue(all(not stream.closed for stream in boundary.streams))
            source._close_partition_workers()
            self.assertIsNone(source._partition_workers)
            self.assertTrue(all(allocation.closed for allocation in allocations))
            self.assertTrue(all(stream.closed for stream in boundary.streams))

    def source(self):
        source = object.__new__(jpeg2000.Jpeg2000Source)
        source.path = "image.jp2"
        source._source = ct.c_void_p(1)
        source._creator_pid = os.getpid()
        source._lifecycle_lock = threading.RLock()
        source._partition_lock = threading.RLock()
        source._partition_workers = None
        source.info = jpeg2000.Jpeg2000Info(13, 9, 3, 16, DType.UINT16,
            "jpeg2000", "jp2", "none", resolution_levels=2,
            tile_width=3, tile_height=4, tiles_x=5, tiles_y=3)
        self.addCleanup(setattr, source, "_source", ct.c_void_p())
        return source

    @contextlib.contextmanager
    def boundary(self, source, boundary):
        def native_close(pointer, _error):
            self.assertTrue(all(owner.closed for owner in boundary.prepared))
            self.assertTrue(all(owner.closed for owner in boundary.streams))
            pointer._obj.value = None
            return 0
        library = types.SimpleNamespace(cugeo_raster_jpeg2000_source_close_v1=native_close)
        with (mock.patch.object(source, "prepare_device", side_effect=boundary.prepare),
              mock.patch.object(jpeg2000, "_ManagedCudaStream", boundary.stream),
              mock.patch.object(jpeg2000, "_CudaContext", lambda _ctx: contextlib.nullcontext()),
              mock.patch.object(jpeg2000, "_current_cuda_context", return_value=0x2000),
              mock.patch.object(jpeg2000, "_synchronize_stream"),
              mock.patch.object(jpeg2000.os.path, "getsize", return_value=101),
              mock.patch.object(_core, "_lib", return_value=library)):
            try:
                yield
            finally:
                source.close()

    def read(self, source, out=None, **options):
        return source.read_partitioned_device_into(out if out is not None else Destination(),
            **{**dict(context=0x2000, producer_stream=0x2500, partitions=2,
                   max_compressed_bytes=1024, device_scratch_bytes=None,
                   pinned_scratch_bytes=None), **options})

    def test_tile_jobs_cover_partial_edges_once_in_area_order(self):
        source = self.source()
        for width, height, tw, th in ((13, 9, 3, 4), (10_980, 10_980, 1024, 1024),
                                     (17, 5, 4, 5), (3, 3, 3, 3)):
            with self.subTest(size=(width, height, tw, th)):
                info = types.SimpleNamespace(width=width, height=height,
                    tile_width=tw, tile_height=th)
                windows = _native_tile_jobs(info)
                covered = set()
                areas = []
                for x, y, w, h in windows:
                    self.assertEqual(x % tw, 0)
                    self.assertEqual(y % th, 0)
                    self.assertLessEqual(w, tw)
                    self.assertLessEqual(h, th)
                    areas.append(w * h)
                    for yy in range(y // th, (y + h + th - 1) // th):
                        for xx in range(x // tw, (x + w + tw - 1) // tw):
                            self.assertNotIn((xx, yy), covered)
                            covered.add((xx, yy))
                expected = {(x, y) for x in range((width + tw - 1) // tw)
                            for y in range((height + th - 1) // th)}
                self.assertEqual(covered, expected)
                self.assertEqual(sum(areas), width * height)
                self.assertEqual(areas, sorted(areas, reverse=True))

    def test_repeated_reads_release_output_and_account_shared_scratch_once(self):
        source, boundary = self.source(), CodecBoundary()
        with self.boundary(source, boundary):
            for iteration in range(3):
                out = Destination()
                weak = weakref.ref(out)
                facts = self.read(source, out)
                np.testing.assert_array_equal(out.pixels[:, :13],
                    np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))
                np.testing.assert_array_equal(out.pixels[:, 13:], 0xa5)
                # docs/python-api.md: shared scratch is cumulative; waits count executions.
                self.assertEqual(facts["storage_read_bytes"], 101 if iteration == 0 else 0)
                self.assertEqual(facts["retained_compressed_bytes"], 101)
                self.assertEqual(facts["device_scratch_capacity_bytes"], 512)
                self.assertEqual(facts["pinned_scratch_high_water_bytes"], 32)
                self.assertIsNone(facts["foreign_device_capacity_bytes"])
                self.assertEqual(facts["wait_count"], facts["job_count"])
                self.assertEqual(facts["compressed_h2d_bytes"], 7 * facts["job_count"])
                self.assertEqual(facts["partition_count"], 2)
                del out
                gc.collect()
                self.assertIsNone(weak(), "cached work retained caller output")
            # docs/python-api.md: one compatible source group reuses host/codec resources.
            self.assertEqual(len(boundary.streams), 2)
            self.assertEqual(len(boundary.prepared), 2)
            self.assertLessEqual(len({r.thread for r in boundary.records}), 2)
            self.assertTrue(all(r.waited and r.closed for r in boundary.records))
        self.assertIsNone(source._partition_workers)

    def test_idle_worker_takes_more_jobs_while_another_execution_is_pending(self):
        source, boundary = self.source(), CodecBoundary()
        boundary.hold_first = True
        errors = []
        with self.boundary(source, boundary):
            def read():
                try:
                    self.read(source)
                except BaseException as error:
                    errors.append(error)
            worker = threading.Thread(target=read)
            worker.start()
            try:
                self.assertTrue(boundary.entered.wait(5))
                self.assertTrue(boundary.progressed.wait(5), "idle worker could not take another job")
            finally:
                boundary.release.set()
                worker.join(10)
            self.assertFalse(worker.is_alive())
            self.assertEqual(errors, [])

    def test_inherited_cached_read_rejects_before_cuda_and_source_lock(self):
        source, boundary = self.source(), CodecBoundary()
        with self.boundary(source, boundary):
            self.read(source)

            def inherited_read():
                exit_code = 3
                try:
                    with (
                        mock.patch.object(jpeg2000, "_current_cuda_context",
                            side_effect=AssertionError("inherited read reached CUDA")),
                        mock.patch.object(_core, "_lib",
                            side_effect=AssertionError("inherited read reached native code")),
                    ):
                        try:
                            self.read(source)
                        except _core.CugeoRasterError as error:
                            exit_code = 0 if error.code == 1 else 2
                        else:
                            exit_code = 4
                finally:
                    # Inherited executors cannot safely run normal exit cleanup.
                    os._exit(exit_code)

            for locked in (False, True):
                with self.subTest(inherited_lock=locked):
                    held, release = threading.Event(), threading.Event()

                    def hold():
                        with source._partition_lock:
                            held.set()
                            release.wait()

                    holder = threading.Thread(target=hold) if locked else None
                    child = multiprocessing.get_context("fork").Process(target=inherited_read)
                    try:
                        if holder is not None:
                            holder.start()
                            self.assertTrue(held.wait(5), "source lock was not held before fork")
                        child.start()
                        child.join(5)
                        self.assertFalse(child.is_alive(),
                            "inherited cached read blocked instead of rejecting before locks")
                        self.assertEqual(child.exitcode, 0,
                            "inherited cached read must raise code 1 before CUDA or native work")
                    finally:
                        if child.is_alive():
                            child.kill()
                            child.join()
                        child.close()
                        release.set()
                        if holder is not None and holder.ident is not None:
                            holder.join()

            out = Destination()
            self.read(source, out)
            np.testing.assert_array_equal(out.pixels[:, :13],
                np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))

    def test_incompatible_group_retires_before_replacement(self):
        changes = (
            dict(max_compressed_bytes=2048), dict(partitions=4),
            dict(device_scratch_bytes=512), dict(pinned_scratch_bytes=64),
            dict(context=0x2100),
        )
        for changed in changes:
            with self.subTest(changed=changed):
                source, boundary = self.source(), CodecBoundary()
                with self.boundary(source, boundary):
                    self.read(source)
                    previous = list(boundary.prepared)
                    out = Destination()
                    with mock.patch.object(jpeg2000, "_current_cuda_context",
                            return_value=changed.get("context", 0x2000)):
                        self.read(source, out, **changed)
                    # docs/python-api.md: incompatible cached owners retire before replacement.
                    self.assertTrue(previous)
                    self.assertTrue(all(owner.closed for owner in previous))
                    np.testing.assert_array_equal(out.pixels[:, :13],
                        np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))
                    with self.assertRaises(ValueError):
                        self.read(source, max_compressed_bytes=100)
                    with mock.patch.object(jpeg2000, "_current_cuda_context", return_value=0x9000):
                        with self.assertRaises(_core.CugeoRasterError) as failure:
                            self.read(source)
                        self.assertEqual(failure.exception.code, 1)

    def test_changing_only_explicit_pool_retires_its_cached_owners(self):
        from cugeo.raster.cuda import Jpeg2000Pool

        source, boundary = self.source(), CodecBoundary()
        pools = [Jpeg2000Pool(ct.c_void_p()) for _ in range(2)]
        for pointer, pool in enumerate(pools, start=0x7000):
            pool._handle = ct.c_void_p(pointer)
            pool._creator_pid = os.getpid()
            self.addCleanup(setattr, pool, "_handle", ct.c_void_p())
        with self.boundary(source, boundary):
            self.read(source, pool=pools[0])
            previous = list(boundary.prepared)
            out = Destination()
            self.read(source, out, pool=pools[1])
            # docs/python-api.md: changing the explicit pool releases old cached owners.
            self.assertTrue(previous)
            self.assertTrue(all(owner.closed for owner in previous))
            np.testing.assert_array_equal(out.pixels[:, :13],
                np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))

    def test_failures_drain_submissions_and_retire_cache_before_retry(self):
        for fault in ("prepare", "enqueue", "wait", "receipt", "close"):
            with self.subTest(fault=fault):
                source, boundary = self.source(), CodecBoundary()
                boundary.failure = fault
                boundary.close_failure = fault == "close"
                with self.boundary(source, boundary):
                    with self.assertRaises(ValueError):
                        self.read(source)
                    self.assertTrue(all(r.closed for r in boundary.records))
                    self.assertTrue(all(p.closed for p in boundary.prepared))
                    self.assertTrue(all(s.closed for s in boundary.streams))
                    self.assertIsNone(source._partition_workers)
                    boundary.failure = None
                    facts = self.read(source)
                    self.assertEqual(facts["device_completion"], "complete")

    def test_close_and_concurrent_read_wait_for_accepted_work(self):
        source, boundary = self.source(), CodecBoundary()
        boundary.hold_first = True
        outputs = [Destination(), Destination()]
        outcomes = {}
        with self.boundary(source, boundary):
            def read(index):
                try:
                    self.read(source, outputs[index])
                    outcomes[index] = None
                except BaseException as error:
                    outcomes[index] = error
            first = threading.Thread(target=read, args=(0,))
            second = threading.Thread(target=read, args=(1,))
            close_errors = []
            def close():
                try:
                    source.close()
                except BaseException as error:
                    close_errors.append(error)
            closer = threading.Thread(target=close)
            first.start()
            try:
                self.assertTrue(boundary.entered.wait(5))
                second.start()
                closer.start()
                self.assertFalse(source.closed)
                self.assertTrue(any(not r.closed for r in boundary.records))
            finally:
                boundary.release.set()
                for worker in (first, second, closer):
                    if worker.ident is not None:
                        worker.join(10)
                        self.assertFalse(worker.is_alive())
            self.assertEqual(set(outcomes), set(range(len(outputs))))
            self.assertIsNone(outcomes[0], "the accepted read must complete")
            self.assertEqual(close_errors, [])
            self.assertTrue(source.closed)
            for index, error in outcomes.items():
                if error is None:
                    np.testing.assert_array_equal(outputs[index].pixels[:, :13],
                        np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))
                else:
                    self.assertIsInstance(error, ValueError)
                    np.testing.assert_array_equal(outputs[index].pixels, 0xa5)
            self.assertTrue(all(r.closed for r in boundary.records))

    def test_overlapping_reads_serialize_caller_output_access(self):
        source, boundary = self.source(), CodecBoundary()
        boundary.hold_first = True
        first_out, second_out = Destination(), Destination()
        inspected, overlap = threading.Event(), threading.Event()
        errors = []

        class SecondOutput:
            @property
            def __cuda_array_interface__(self):
                if not boundary.release.is_set():
                    overlap.set()
                inspected.set()
                return second_out.__cuda_array_interface__

        with self.boundary(source, boundary):
            def first_read():
                try:
                    self.read(source, first_out)
                except BaseException as error:
                    errors.append(error)
            def finish_first():
                inspected.wait(2)
                boundary.release.set()
            first = threading.Thread(target=first_read)
            controller = threading.Thread(target=finish_first)
            first.start()
            try:
                self.assertTrue(boundary.entered.wait(5))
                controller.start()
                self.read(source, SecondOutput())
            finally:
                boundary.release.set()
                first.join(10)
                if controller.ident is not None:
                    controller.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(controller.is_alive())
            self.assertEqual(errors, [])
            # docs/python-api.md: overlapping direct partitioned calls serialize.
            self.assertTrue(inspected.is_set())
            self.assertFalse(overlap.is_set(), "second output accessed during the first execution")
            for out in (first_out, second_out):
                np.testing.assert_array_equal(out.pixels[:, :13],
                    np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))
            self.assertTrue(all(record.closed for record in boundary.records))

    def test_source_close_retains_failed_resources_for_retry(self):
        for field in ("prepared_close_failure", "stream_close_failure"):
            with self.subTest(failure=field):
                source, boundary = self.source(), CodecBoundary()
                with self.boundary(source, boundary):
                    self.read(source)
                    setattr(boundary, field, True)
                    with self.assertRaises(ValueError):
                        source.close()
                    self.assertFalse(source.closed)
                    self.assertIsNotNone(source._partition_workers)
                    if field == "prepared_close_failure":
                        self.assertTrue(all(not stream.closed for stream in boundary.streams))
                    source.close()
                    self.assertTrue(source.closed)
                    self.assertIsNone(source._partition_workers)

    def test_read_retries_failed_cache_retirement_with_identical_options(self):
        for field in ("prepared_close_failure", "stream_close_failure"):
            with self.subTest(failure=field):
                source, boundary = self.source(), CodecBoundary()
                with self.boundary(source, boundary):
                    self.read(source)
                    previous = list(boundary.prepared)
                    setattr(boundary, field, True)
                    with self.assertRaises(ValueError):
                        source.close()
                    self.assertFalse(source.closed)
                    out = Destination()
                    self.read(source, out)
                    np.testing.assert_array_equal(out.pixels[:, :13],
                        np.arange(9 * 13 * 3, dtype=np.uint16).reshape(9, 13, 3))
                    self.assertTrue(all(owner.closed for owner in previous))
                    self.assertTrue(all(record.closed for record in boundary.records))

    def test_controller_start_failure_releases_resources(self):
        source, boundary = self.source(), CodecBoundary()
        with self.boundary(source, boundary):
            self.read(source)
            executor = source._partition_workers.executor
            with mock.patch.object(executor, "submit", side_effect=RuntimeError("injected controller failure")):
                with self.assertRaises(RuntimeError):
                    self.read(source)
            self.assertIsNone(source._partition_workers)
            self.assertTrue(all(record.closed for record in boundary.records))
            self.assertTrue(all(owner.closed for owner in boundary.prepared))
            self.assertTrue(all(stream.closed for stream in boundary.streams))

    def test_output_extent_is_validated_before_any_submission(self):
        source, boundary = self.source(), CodecBoundary()
        with self.boundary(source, boundary):
            with self.assertRaises(ValueError):
                self.read(source, Destination(width=12))
            self.assertEqual(boundary.records, [])

    def test_overlapping_queue_failures_preserve_one_coded_primary(self):
        from cugeo.raster.io._jpeg2000_queue import _TileQueue

        queue = object.__new__(_TileQueue)
        queue._lock = threading.RLock()
        queue._failure, queue._failed = None, False
        entered, release, worker_done = (threading.Event() for _ in range(3))

        class CleanupError(_core.CugeoRasterError):
            @property
            def code(self):
                entered.set()
                if not release.wait(5):
                    raise AssertionError("caller failure gate was not released")
                return 6

        def cause():
            try:
                raise ValueError("foreign failure")
            except ValueError as error:
                return error

        decode = _core.CugeoRasterError("decode")
        decode.code = 4
        cleanup = CleanupError("producer cleanup")
        decode_cause, cleanup_context = cause(), cause()
        decode.__cause__, cleanup.__context__ = decode_cause, cleanup_context
        results, errors = {}, []

        def fail(name, error):
            try:
                results[name] = queue._fail(error)
            except BaseException as failure:
                errors.append(failure)
            finally:
                if name == "worker":
                    worker_done.set()

        caller = threading.Thread(target=fail, args=("caller", cleanup))
        worker = threading.Thread(target=fail, args=("worker", decode))
        caller.start()
        try:
            self.assertTrue(entered.wait(5))
            available = queue._lock.acquire(blocking=False)
            if available:
                queue._lock.release()
            worker.start()
            if available:
                self.assertTrue(worker_done.wait(5))
        finally:
            release.set()
            caller.join(5)
            if worker.ident is not None:
                worker.join(5)
        self.assertFalse(caller.is_alive())
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertIs(results["caller"], results["worker"])
        primary = results["caller"]
        self.assertIs(queue._failure, primary)
        self.assertIn(primary.code, (4, 6))
        self.assertEqual((results["caller"].code, results["worker"].code),
                         (primary.code, primary.code))
        self.assertTrue(queue._failed)
        self.assertTrue(primary.__notes__)
        self.assertIs(decode.__cause__, decode_cause)
        self.assertIs(cleanup.__context__, cleanup_context)
        self.assertIsNone(decode_cause.__traceback__)
        self.assertIsNone(cleanup_context.__traceback__)
        later = _core.CugeoRasterError("later cleanup")
        later.code = 3
        with queue._lock:
            self.assertIs(queue._fail(later), primary)

    def test_inherited_public_reader_rejects_before_queue_lock(self):
        import cugeo.raster as raster

        for operation in ("close", "submit"):
            with self.subTest(operation=operation), raster.open("tests/data/jpeg2000/raw_u8_c1.j2k") as reader:
                held, release = threading.Event(), threading.Event()
                def hold():
                    with reader._read_queue_lock:
                        held.set()
                        release.wait()
                def inherited():
                    try:
                        if operation == "close":
                            reader.close()
                        else:
                            reader.submit(out=None, stream=4)
                    except raster.CugeoRasterError as error:
                        os._exit(0 if error.code == 1 else 2)
                    os._exit(3)
                holder = threading.Thread(target=hold)
                child = multiprocessing.get_context("fork").Process(target=inherited)
                holder.start()
                try:
                    self.assertTrue(held.wait(5))
                    child.start()
                    child.join(3)
                    self.assertFalse(child.is_alive(), "inherited reader waited on its queue lock")
                    self.assertEqual(child.exitcode, 0)
                finally:
                    if child.pid is not None and child.is_alive():
                        child.kill()
                        child.join(5)
                    child.close()
                    release.set()
                    holder.join(5)
