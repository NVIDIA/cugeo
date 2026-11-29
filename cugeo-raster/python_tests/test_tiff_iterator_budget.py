# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier shared budget/lifetime checks; docs/python-api.md iterator contract."""

from cugeo.raster.windows import Window as _WindowValue

import ctypes as ct
import gc
import types
import unittest
import weakref
from contextlib import ExitStack, nullcontext
from unittest import mock

import numpy as np

from cugeo.raster import _core
from cugeo.raster.io import DatasetReader, DType, nvcomp
from cugeo.raster.io import jpeg2000 as jp2


class _TiffOutputHarness:
    def setUp(self):
        self.budget = 4096
        self.minimum_native = 800
        self.owners = weakref.WeakValueDictionary()
        self.active = {}
        self.allocations = []
        self.live_output_totals = []
        self.submissions = []
        self.trimmed = None
        self.warm = 1 << 20
        self.failure = None
        self.caller_only = set()
        self.presentation_failure = None
        self.output_layout = "bsq"
        self.complete_failure = self.close_failure = 0
        self.keep_open_on_error = False
        self.close_attempts = []
        self.failed_pending = []
        self.pending_owners = weakref.WeakValueDictionary()
        self.trim_history = []
        probe = self

        class Array(np.ndarray):
            def __new__(cls, shape, dtype, memptr):
                result = np.empty(shape, dtype).view(cls)
                result.memory = memptr
                if probe.presentation_failure is not None:
                    probe.presentation_failure()
                return result

            def __array_finalize__(self, parent):
                self.memory = getattr(parent, "memory", None)

            @property
            def data(self):
                storage = self
                while isinstance(storage.base, np.ndarray):
                    storage = storage.base
                return types.SimpleNamespace(ptr=self.ctypes.data,
                    mem=types.SimpleNamespace(ptr=storage.ctypes.data, size=storage.nbytes))

            @property
            def __cuda_array_interface__(self):
                return dict(version=3, shape=self.shape, typestr=self.dtype.str,
                            strides=None, data=(self.ctypes.data, False), stream=73)

        class Plan:
            def __init__(self, shape, dtype, *, context):
                self.shape, self.dtype = shape, np.dtype(dtype)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def allocate_bip(self, *, row_pitch_alignment_bytes, capacity_bytes):
                # The existing allocation contract bounds the aligned row before malloc.
                row = self.shape[1] * self.shape[2] * self.dtype.itemsize
                requested = ((row + row_pitch_alignment_bytes - 1) // row_pitch_alignment_bytes
                             * row_pitch_alignment_bytes * self.shape[0])
                probe.assertLessEqual(requested, capacity_bytes)
                probe.assertIsNotNone(probe.trimmed)
                retained = sum(item.info.requested_bytes for key, item in probe.owners.items() if key not in probe.caller_only)
                probe.assertLessEqual(probe.warm + retained + requested, probe.budget)
                probe.assertLessEqual(probe.trimmed + retained + requested, probe.budget)
                class Owner:
                    pass
                owner = Owner()
                owner.info = types.SimpleNamespace(device_pointer=100 + len(probe.allocations),
                                                   device_ordinal=7, requested_bytes=requested)
                probe.owners[owner.info.device_pointer] = owner
                probe.allocations.append(requested)
                probe.live_output_totals.append(sum(o.info.requested_bytes for key, o in probe.owners.items()
                                                    if key not in probe.caller_only))
                return owner

        class Stream:
            ptr = 73
            def __init__(self, *_args, **_):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *_):
                pass

        def memory(pointer, size, owner, *, device_id):
            probe.assertEqual(device_id, 7)
            probe.assertEqual(size, owner.info.requested_bytes)
            return types.SimpleNamespace(owner=owner)

        class Source:
            closed = False
            def close(self):
                self.closed = True

        self.reader = object.__new__(DatasetReader)
        self.reader._read_queue_lock = nullcontext()
        self.reader._read_queues = None
        self.reader._format, self.reader._source = "jpeg2000", Source()
        self.reader._metadata = types.SimpleNamespace(file_size_bytes=1234,
            images=(types.SimpleNamespace(bands=1, dtype=DType.UINT16),))
        cupy = types.SimpleNamespace(ndarray=Array, cuda=types.SimpleNamespace(Stream=Stream, ExternalStream=Stream,
            get_current_stream=Stream, runtime=types.SimpleNamespace(free=lambda _: None, getDevice=lambda: 7),
            UnownedMemory=memory, MemoryPointer=lambda mem, offset: mem))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.dict("sys.modules", cupy=cupy))
        self.stack.enter_context(mock.patch("cugeo.raster._layout_cuda.CudaLayoutCopy", Plan))
        self.stack.enter_context(mock.patch.object(jp2, "_current_cuda_context", return_value=19))
        self.stack.enter_context(mock.patch.object(jp2, "_CudaContext", nullcontext))

    def check_repeated_selection_preflight(self):
        # docs/python-api.md: unsupported chip selections fail before output
        # allocation or submission, even when CuPy and the native profile exist.
        with mock.patch(
            "cugeo.raster._layout_cuda.CudaLayoutCopy.allocate_bip",
            side_effect=AssertionError("unsupported selection reached output allocation"),
        ), self.assertRaises(_core.UnsupportedError) as caught:
            next(self.reader.iter_chips(8, indexes=(1, 1), memory_budget_bytes=self.budget))
        self.assertIsNone(caught.exception.code)
        self.assertFalse(self.submissions)


class TiffBudgetTests(_TiffOutputHarness, unittest.TestCase):
    def test_repeated_selection_fails_before_output_allocation(self):
        self.check_repeated_selection_preflight()

    def test_bip_and_singleton_selection_keep_stacked_chip_axes(self):
        # docs/python-api.md: stacked chip images retain singleton channels.
        iterator = self.reader.iter_chips(8, indexes=(1,),  batch_size=5,
                                          memory_budget_bytes=self.budget)
        self.addCleanup(iterator.close)
        batch = next(iterator)
        self.assertEqual(batch.data.shape, (len(batch.windows), 1, 8, 8))
        for chip, (x, y, w, h) in zip(batch.data, map(_WindowValue.flatten, batch.windows), strict=True):
            np.testing.assert_array_equal(chip[0], np.arange(y, y+h)[:, None] * 96 + np.arange(x, x+w))
        iterator.close()

    def setUp(self):
        super().setUp()
        self.reader._format = "tiff"
        self.reader._source._source = ct.c_void_p(19)
        self.reader._metadata.images[0].__dict__.update(
            width=96, height=48, tiled=True, block_width=32, block_height=24)
        self.sessions, self.native_caps = {}, []
        self.per_request = 0
        self.refuse_cached = False
        self.integrity_failure = False
        self.warming = True
        probe = self

        def create(options, handle, error):
            cap = options._obj.max_device_bytes
            if not probe.warming:
                probe.assertGreater(cap, 0)
            handle._obj.value = max(probe.sessions, default=0) + 1
            probe.sessions[handle._obj.value] = dict(cap=cap, banks=[0, 0])
            probe.trimmed = cap
            return 0

        def release(handle):
            if any(entry[0] == handle.value for entry in probe.active.values()):
                probe.sessions[handle.value]["released"] = True
            else:
                del probe.sessions[handle.value]
            probe.warm = sum(sum(s["banks"]) for s in probe.sessions.values())
            probe.trimmed = 0

        def submit(handle, requests, count, pending, error):
            session = probe.sessions[handle.value]
            cap = session["cap"]
            live = sum(o.info.requested_bytes for key, o in probe.owners.items() if key not in probe.caller_only)
            probe.assertLessEqual(cap + live, probe.budget)
            windows = tuple((r.window.x, r.window.y, r.window.width, r.window.height) for r in requests)
            probe.submissions.append(windows)
            probe.native_caps.append(cap)
            if probe.failure:
                probe.failure()
            if probe.refuse_cached and not probe.active and any(session["banks"]):
                error._obj.message = b"controlled retained maxima refusal"
                error._obj.code = 8
                return 8
            busy = {entry[1] for entry in probe.active.values()}
            bank = next(i for i in (0, 1) if i not in busy)
            needed = max(probe.minimum_native + probe.per_request * count, session["banks"][bank])
            if needed + session["banks"][1-bank] > cap:
                error._obj.message = b"controlled aggregate capacity refusal"
                error._obj.code = 8
                return 8
            session["banks"][bank] = needed
            probe.warm = sum(sum(s["banks"]) for s in probe.sessions.values())
            probe.assertLessEqual(probe.warm, cap)
            pending._obj.value = len(probe.submissions)
            probe.active[pending._obj.value] = (handle.value, bank, tuple(requests))
            return 0

        def complete(handle, results, count, receipt, error):
            if probe.complete_failure:
                error._obj.message = b"controlled completion failure"
                return probe.complete_failure
            session, bank, requests = probe.active[handle.value]
            for request in requests:
                out, window = request.destination, request.window
                for y in range(window.height):
                    for x in range(window.width):
                        ct.c_uint16.from_address(out.data + y*out.row_stride_bytes + x*out.pixel_stride_bytes).value = (window.y+y)*96 + window.x+x
            if probe.integrity_failure:
                results[0].status = nvcomp.DeflateTiffStatus.CHECKSUM_MISMATCH
                results[0].failed_tile_count = 1
                receipt._obj.failed_request_count = 1
            receipt._obj.device_capacity_bytes = sum(probe.sessions[session]["banks"])
            receipt._obj.bank_index = bank
            return 0

        def close(handle, error):
            probe.close_attempts.append(handle._obj.value)
            if probe.close_failure:
                error._obj.message = b"controlled close failure"
                return probe.close_failure
            session = probe.active.pop(handle._obj.value)[0]
            if probe.sessions[session].get("released") and not any(entry[0] == session for entry in probe.active.values()):
                del probe.sessions[session]
            handle._obj.value = None
            return probe.close_failure

        library = types.SimpleNamespace(**{
            "cugeo_raster_deflate_tiff_reader_create_v1": create,
            "cugeo_raster_deflate_tiff_reader_release_v1": release,
            "cugeo_raster_deflate_tiff_reader_submit_many_v1": submit,
            "cugeo_raster_deflate_tiff_batch_complete_v1": complete,
            "cugeo_raster_deflate_tiff_batch_close_v1": close,
        })
        self.stack.enter_context(mock.patch.object(nvcomp, "_library", return_value=library))
        # An existing uncapped session must be retired before the first output allocation.
        warm = nvcomp.DeflateTiffReader(stream=types.SimpleNamespace(ptr=73))
        self.sessions[warm._handle.value]["banks"][0] = self.warm
        self.reader._tiff_batch_session = (None, warm, None)
        self.warming = False
        self.addCleanup(self.reader.close)

    def iterate(self):
        iterator = self.reader.iter_chips(8, batch_size=3, decode_tiles=2, memory_budget_bytes=self.budget)
        self.addCleanup(iterator.close)
        return iterator

    def consume(self):
        windows, receipts = [], []
        iterator = self.iterate()
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                break
            self.assertLessEqual(len(batch.windows), 3)
            receipts.append(batch.receipt)
            live = sum(o.info.requested_bytes for o in self.owners.values())
            self.assertEqual(batch.receipt.iterator_output_retained_bytes, live)
            self.assertLessEqual(live, batch.receipt.iterator_output_capacity_bytes)
            self.assertEqual(batch.receipt.iterator_output_peak_bytes, max(self.live_output_totals))
            self.assertLessEqual(live, batch.receipt.iterator_output_peak_bytes)
            self.assertLessEqual(batch.receipt.iterator_output_peak_bytes, max(self.budget-cap for cap in self.native_caps))
            self.assertLessEqual(batch.receipt.iterator_output_capacity_bytes + batch.receipt.iterator_native_capacity_bytes, self.budget)
            self.assertLessEqual(batch.receipt.device_capacity_bytes, batch.receipt.iterator_native_capacity_bytes)
            for chip, (x,y,w,h) in zip(batch.data, map(_WindowValue.flatten, batch.windows), strict=True):
                np.testing.assert_array_equal(chip[0], np.arange(y,y+h)[:,None]*96 + np.arange(x,x+w))
                windows.append((x,y,w,h))
            del batch, chip
        self.assertEqual(windows, [(x,y,8,8) for ty in (0,24) for tx in (0,32,64)
                                   for y in range(ty,ty+24,8) for x in range(tx,tx+32,8)])
        self.assertFalse(self.owners)
        self.assertFalse(self.active)
        return receipts

    def test_full_backings_across_first_middle_last_slice_and_next_allocation(self):
        receipts = self.consume()
        self.assertTrue(any(r.bank_index == 1 for r in receipts))
        self.assertTrue(any(r.iterator_output_retained_bytes > 3*128 for r in receipts))

    def test_native_pressure_shrinks_candidates_and_retires_drained_cached_maxima(self):
        self.per_request = 110
        receipts = self.consume()
        self.assertTrue(any(r.iterator_native_capacity_bytes > self.native_caps[0] for r in receipts))

    def test_second_bank_pressure_changes_partition_only_after_drain(self):
        def fail():
            if self.active:
                failure = _core.CugeoRasterError("controlled second-bank resource limit")
                failure.code = 8
                raise failure
        self.failure = fail
        receipts = self.consume()
        self.assertGreater(receipts[-1].iterator_native_capacity_bytes, receipts[0].iterator_native_capacity_bytes)

    def test_validation_and_exact_minimum_positive_budget(self):
        for value, kind in ((0,ValueError),(-1,ValueError),(1<<64,ValueError),(1<<100,ValueError),(1.5,TypeError),("4096",TypeError)):
            with self.subTest(value=value), self.assertRaises(kind):
                next(self.reader.iter_chips(8, memory_budget_bytes=value))
        self.assertFalse(self.allocations)
        for value in (1,128,927,np.int64(928)):
            self.budget = value
            iterator = self.iterate()
            if value < 928:
                with self.assertRaises(_core.CugeoRasterError) as failure:
                    next(iterator)
                self.assertEqual(failure.exception.code, 8)
            else:
                batch = next(iterator)
                self.assertEqual(batch.receipt.iterator_native_capacity_bytes, 800)
                iterator.close()
                del batch
            self.assertFalse(self.owners)
            self.assertFalse(self.active)

    def test_early_source_close_and_caller_retained_view(self):
        iterator = self.iterate()
        batch = next(iterator)
        saved = batch.data[:1]
        expected = saved.copy()
        del batch
        self.reader.close()
        iterator.close()
        np.testing.assert_array_equal(saved, expected)
        del saved, expected
        self.assertFalse(self.owners)
        self.assertFalse(self.active)

    def test_terminal_nonresource_errors_release_speculation_with_error_held(self):
        for code in (4,6,1):
            failed = []
            def fail():
                self.assertFalse(failed, "submission continued after a nonresource failure")
                if self.active:
                    failed.append(self.submissions[-1])
                    failure = _core.CugeoRasterError("controlled nonresource failure")
                    failure.code = code
                    raise failure
            self.failure = fail
            held = []
            try:
                next(self.iterate())
            except _core.CugeoRasterError as error:
                held.append(error)
            self.assertEqual(held[0].code, code)
            self.assertTrue(failed)
            self.assertEqual(self.submissions[-1], failed[-1])
            self.assertFalse(self.active)
            self.assertFalse(self.owners)

    def test_completion_failure_preserves_primary_and_attempts_all_closes(self):
        self.complete_failure, self.close_failure = 6, 4
        held = []
        try:
            try:
                next(self.iterate())
            except _core.CugeoRasterError as error:
                held.append(error)
            self.assertEqual(held[0].code, 6)
            self.assertTrue(held[0].__notes__)
            self.assertEqual(set(self.close_attempts), set(self.active))
            self.assertTrue(self.owners)
        finally:
            self.complete_failure = self.close_failure = 0
            for pending in list(self.reader._tiff_batch_session[1]._pending):
                pending.close()
            pending = None
            held.clear()
            gc.collect()
        self.assertFalse(self.active)
        self.assertFalse(self.owners)

    def test_caller_only_output_survives_later_allocations(self):
        iterator = self.iterate()
        batch = next(iterator)
        saved = batch.data[:1]
        expected = np.array(saved, copy=True)
        delivered = len(batch.windows)
        first_wave = len(self.submissions[0])
        del batch
        while delivered < first_wave:
            batch = next(iterator)
            delivered += len(batch.windows)
            del batch
        self.caller_only.add(saved.memory.owner.info.device_pointer)
        batch = next(iterator)
        self.assertEqual(batch.receipt.iterator_output_peak_bytes, max(self.live_output_totals))
        self.assertGreater(sum(o.info.requested_bytes for o in self.owners.values()),
                           batch.receipt.iterator_output_retained_bytes)
        iterator.close()
        self.reader.close()
        np.testing.assert_array_equal(saved, expected)
        del batch, saved, expected
        self.assertFalse(self.owners)

    def test_default_budget_preserves_physical_groups_and_edge_order(self):
        self.budget = 1 << 30
        self.reader._metadata.images[0].__dict__.update(width=83, height=71, block_width=16, block_height=16)
        iterator = self.reader.iter_chips(16, batch_size=3, decode_tiles=8)
        self.addCleanup(iterator.close)
        windows, tiles = [], set()
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                break
            self.assertEqual(batch.receipt.iterator_budget_bytes, self.budget)
            windows.extend(w.flatten() for w in batch.windows)
            del batch
        expected = [(x,y,16,16) for y in (0,16,32) for x in (0,16,32,48,64,67)] + [
            (x,y,16,16) for xs in ((0,), (16,), (32,), (48,), (64,67)) for y in (48,55) for x in xs]
        self.assertEqual(windows, expected)
        for submitted in self.submissions:
            touched = {(tx,ty) for x,y,w,h in submitted for ty in range(y//16,(y+h-1)//16+1)
                       for tx in range(x//16,(x+w-1)//16+1)}
            self.assertFalse(touched & tiles)
            tiles.update(touched)
        self.assertEqual(windows, [w for submitted in self.submissions for w in submitted])
        self.assertFalse(self.owners)

    def test_minimum_schedule_retries_after_retiring_stale_native_maxima(self):
        self.budget = 928
        self.refuse_cached = True
        receipts = self.consume()
        self.assertTrue(receipts)
        self.assertEqual({r.iterator_native_capacity_bytes for r in receipts}, {800})

    def test_integrity_primary_survives_cleanup_failure(self):
        self.integrity_failure, self.close_failure = True, 4
        held = []
        try:
            try:
                next(self.iterate())
            except BaseException as error:
                held.append(error)
            self.assertIsInstance(held[0], nvcomp.DeflateTiffIntegrityError)
            self.assertEqual(held[0].receipt.results[0].status, nvcomp.DeflateTiffStatus.CHECKSUM_MISMATCH)
            self.assertTrue(held[0].__notes__)
            self.assertEqual(set(self.close_attempts), set(self.active))
            self.assertTrue(self.owners)
        finally:
            self.close_failure = 0
            for pending in list(self.reader._tiff_batch_session[1]._pending):
                pending.close()
            pending = None
            held.clear()
            gc.collect()
        self.assertFalse(self.active)
        self.assertFalse(self.owners)

    def test_interleaved_direct_read_retires_idle_cache_before_next_output(self):
        def refuse_prefetch():
            if self.active:
                failure = _core.CugeoRasterError("controlled second-bank resource limit")
                failure.code = 8
                raise failure
        self.failure = refuse_prefetch
        iterator = self.iterate()
        batch = next(iterator)
        initial_capacity = batch.receipt.iterator_output_capacity_bytes
        while batch.receipt.iterator_output_capacity_bytes == initial_capacity:
            del batch
            batch = next(iterator)
        del batch
        self.failure = None
        out = __import__("sys").modules["cupy"].ndarray((1,1,8,8), np.dtype("uint16"), None)
        budget, self.budget = self.budget, 1 << 40
        self.per_request = 3000
        try:
            self.reader.read_many((_WindowValue(0, 0, 8, 8),), out=out, backend="nvcomp", stream=types.SimpleNamespace(ptr=73))
        finally:
            self.budget, self.per_request = budget, 0
        self.assertEqual(self.warm, 3800)
        del out
        for batch in iterator:
            del batch
        self.assertFalse(self.owners)

    def test_untiled_capability_precedes_minimum_resource_failure(self):
        self.reader._metadata.images[0].__dict__.update(tiled=False, block_width=0, block_height=0)
        for budget in (1, 64, 4096):
            with self.subTest(budget=budget), self.assertRaises(_core.UnsupportedError):
                next(self.reader.iter_chips(8, memory_budget_bytes=budget))
        for budget, kind in ((0, ValueError), (-1, ValueError), (1 << 64, ValueError), (1.5, TypeError)):
            with self.subTest(invalid=budget), self.assertRaises(kind):
                next(self.reader.iter_chips(8, memory_budget_bytes=budget))
        self.assertFalse(self.allocations)

    def test_large_physical_group_keeps_order_under_minimum_wave_pressure(self):
        self.reader._metadata.images[0].__dict__.update(width=256, height=256, block_width=256, block_height=256)
        self.per_request = 1800
        actual = []
        iterator = self.iterate()
        for batch in iterator:
            for chip, (x,y,w,h) in zip(batch.data, map(_WindowValue.flatten, batch.windows), strict=True):
                np.testing.assert_array_equal(chip[0], np.arange(y,y+h)[:,None]*96 + np.arange(x,x+w))
                actual.append((x,y,w,h))
            del batch, chip
        self.assertEqual(actual, [(x,y,8,8) for y in range(0,256,8) for x in range(0,256,8)])
        self.assertFalse(self.active)
        self.assertFalse(self.owners)
