# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand compact L1B device acceptance through the ordinary reader."""

import os
import contextlib
import ctypes as ct
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
import weakref
import gc
from unittest import mock

import numpy as np
import cugeo.raster as raster
from python_tests.test_sentinel2_l1b import BANDS, FIXTURES, assert_raw, copy_granule


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_L1B_GPU") == "1", "L1B GPU acceptance is opt-in")
class Sentinel2L1BGpuTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"),
                         "requires the real SDK failure boundary")
    def test_partial_failure_drains_claims_and_preserves_primary_error(self):
        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool

        control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_decode_failure_after.restype = None
        control.cugeo_test_successful_decodes.argtypes = []
        control.cugeo_test_successful_decodes.restype = ct.c_uint
        with tempfile.TemporaryDirectory() as directory, raster.open(copy_granule(directory)) as product:
            with product.open_band("B02") as reader, cp.cuda.Stream(non_blocking=True) as stream:
                with stream:
                    out = cp.empty((reader.height, reader.width), cp.float64)
                with reader.submit(out=out, stream=stream, decoder_slots=2) as warm:
                    warm.complete()
                with Jpeg2000Pool.lookup_default() as pool:
                    control.cugeo_test_decode_failure_after(2)
                    try:
                        pending = reader.submit(out=out, stream=stream, decoder_slots=2)
                        for observe in (pending.complete, pending.query, pending.close):
                            with self.assertRaises(raster.CugeoRasterError) as caught:
                                observe()
                            self.assertEqual(caught.exception.code, 4)
                        self.assertTrue(pending.closed)
                        self.assertNotEqual(control.cugeo_test_successful_decodes(), 0)
                        # docs/architecture.md: execution close returns the shared state claim.
                        self.assertEqual(pool.info().leased_states, 0)
                    finally:
                        control.cugeo_test_decode_failure_after(0)
                    expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(out.shape)
                    with stream:
                        out.fill(0xA55A)
                    with reader.submit(out=out, stream=stream, decoder_slots=2) as retry:
                        np.testing.assert_array_equal(retry.complete()[0].get(stream=stream), expected)

    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"),
                         "requires the real SDK failure boundary")
    def test_failed_read_drains_other_accepted_producers(self):
        self.check_failed_producer_drain(0)

    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"),
                         "requires the real SDK failure boundary")
    def test_failed_producer_drain_retains_owners_until_retry(self):
        for mode in (1, 2):
            with self.subTest(failure="wait" if mode == 1 else "close"):
                self.check_failed_producer_drain(mode)

    def check_failed_producer_drain(self, mode):
        import cupy as cp

        control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        hook_type = ct.CFUNCTYPE(None)
        control.cugeo_test_decode_host_gate.argtypes = [ct.c_size_t, hook_type]
        control.cugeo_test_decode_host_gate.restype = None
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_decode_failure_after.restype = None
        control.cugeo_test_producer_failure.argtypes = [ct.c_uint, ct.c_size_t, ct.c_size_t]
        control.cugeo_test_producer_failure.restype = None
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as owners:
            for name in ("cudaEventRecord", "cudaEventSynchronize", "cudaEventDestroy"):
                owners.enter_context(mock.patch.object(raster._core._lib(), name, getattr(control, name)))
            product = owners.enter_context(raster.open(copy_granule(directory)))
            first = owners.enter_context(product.open_band("B02"))
            second = owners.enter_context(product.open_band("B03"))
            caller = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            producer = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            first_out = cp.empty((first.height, first.width), cp.uint16)
            backing = cp.empty((second.height, second.width), cp.uint16)
            spare = cp.empty_like(backing)
            ready = cp.cuda.Event(disable_timing=True)
            for reader, out in ((first, first_out), (second, backing)):
                with reader.submit(out=out, stream=caller, decoder_slots=2) as warm:
                    warm.complete()

            class Output:
                def __init__(self):
                    self.owner = backing
                    self.__cuda_array_interface__ = dict(backing.__cuda_array_interface__, stream=producer.ptr)

            class Stream:
                def __init__(self):
                    self.owner = caller
                    self.ptr = caller.ptr

            output, stream = Output(), Stream()
            output_ref, stream_ref = weakref.ref(output), weakref.ref(stream)
            decode_entered, decode_gate, producer_gate = (threading.Event() for _ in range(3))
            errors, retained = [], []

            @hook_type
            def hold_decode():
                decode_entered.set()
                if not decode_gate.wait(20):
                    errors.append("decode host gate timed out")

            def hold_producer(_stream, status, _data):
                if status:
                    errors.append(status)
                if not producer_gate.wait(20):
                    errors.append("producer host gate timed out")
                retained.append((output_ref() is not None, stream_ref() is not None))

            pending = []
            timer = None
            try:
                control.cugeo_test_decode_failure_after(2)
                control.cugeo_test_decode_host_gate(ct.c_size_t(-1).value, hold_decode)
                pending.append(first.submit(out=first_out, stream=caller, decoder_slots=2))
                self.assertTrue(decode_entered.wait(10))
                producer.add_callback(hold_producer, None)
                cp.cuda.runtime.memsetAsync(backing.data.ptr, 0xA5, backing.nbytes, producer.ptr)
                ready.record(producer)
                control.cugeo_test_producer_failure(mode, caller.ptr, producer.ptr)
                pending.append(second.submit(out=output, stream=stream, decoder_slots=2))
                self.assertTrue(all(item is not None for item in pending))
                del output, stream
                # The independent timer releases only a host gate, never decode work.
                timer = threading.Timer(1, producer_gate.set)
                timer.start()
                decode_gate.set()
                for item in pending:
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        item.complete()
                    self.assertEqual(caught.exception.code, 4)
                    if mode:
                        self.assertTrue(getattr(caught.exception, "__notes__", ()))
                if not mode:
                    self.assertTrue(ready.done, "failed read published before its accepted producer completed")
                else:
                    gc.collect()
                    self.assertIsNotNone(output_ref())
                    self.assertIsNotNone(stream_ref())
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        second.submit(out=spare, stream=caller, decoder_slots=2)
                    self.assertEqual(caught.exception.code, 4)
                    with self.assertRaises(ValueError):
                        second.submit(out=spare[:, :-1], stream=caller, decoder_slots=1)
            finally:
                decode_gate.set()
                producer_gate.set()
                if timer is not None:
                    timer.join(5)
                    self.assertFalse(timer.is_alive())
                producer.synchronize()
                control.cugeo_test_decode_host_gate(0, hook_type())
                control.cugeo_test_decode_failure_after(0)
                control.cugeo_test_producer_failure(0, 0, 0)
                for item in pending:
                    if item is not None:
                        try:
                            item.close()
                        except raster.CugeoRasterError as error:
                            self.assertEqual(error.code, 4)
            self.assertEqual(errors, [])
            self.assertEqual(retained, [(True, True)])
            with caller:
                backing.fill(0xA55A)
            with second.submit(out=backing, stream=caller, decoder_slots=2) as retry:
                expected = np.fromfile(FIXTURES / "l1b_B03.u16", dtype="<u2").reshape(backing.shape)
                np.testing.assert_array_equal(retry.complete()[0].get(stream=caller), expected)
            gc.collect()
            self.assertIsNone(output_ref())
            self.assertIsNone(stream_ref())

    def make_pool(self, owners, lanes):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import _current_cuda_context

        context = _current_cuda_context()
        device = owners.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=context, device_ordinal=0, capacity_bytes=128 << 20, record_capacity=256))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20,
            record_capacity=128, residency="pinned-host"))
        return owners.enter_context(Jpeg2000Pool.create(context=context,
            device_resource=device, pinned_resource=pinned, decoder_lanes=lanes))

    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"),
                         "requires the real SDK failure boundary")
    def test_failed_cleanup_keeps_claim_and_coded_error_until_retry(self):
        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool

        control = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        control.cugeo_test_decode_cleanup_failure.argtypes = [ct.c_uint]
        control.cugeo_test_decode_cleanup_failure.restype = None
        with tempfile.TemporaryDirectory() as directory, raster.open(copy_granule(directory)) as product:
            with product.open_band("B01") as reader, cp.cuda.Stream(non_blocking=True) as stream:
                with stream:
                    out = cp.empty((reader.height, reader.width), cp.uint16)
                    spare = cp.empty_like(out)
                with reader.submit(out=out, stream=stream, decoder_slots=1) as warm:
                    warm.complete()
                with Jpeg2000Pool.lookup_default() as pool:
                    control.cugeo_test_decode_cleanup_failure(1)
                    pending = None
                    try:
                        pending = reader.submit(out=out, stream=stream, decoder_slots=1)
                        with self.assertRaises(raster.CugeoRasterError) as caught:
                            pending.complete()
                        self.assertEqual(caught.exception.code, 6)
                        # docs/jpeg2000-prepared-lifecycle.md: failed close retains the claim.
                        self.assertNotEqual(pool.info().leased_states, 0)
                        with self.assertRaises(raster.CugeoRasterError) as caught:
                            reader.submit(out=spare, stream=stream, decoder_slots=1)
                        self.assertEqual(caught.exception.code, 6)
                        self.assertNotEqual(pool.info().leased_states, 0)
                    finally:
                        control.cugeo_test_decode_cleanup_failure(0)
                        if pending is not None:
                            with self.assertRaises(raster.CugeoRasterError):
                                pending.close()
                    with stream:
                        out.fill(0xA55A)
                    with reader.submit(out=out, stream=stream, decoder_slots=1) as retry:
                        expected = np.fromfile(FIXTURES / "l1b_B01.u16", dtype="<u2").reshape(out.shape)
                        np.testing.assert_array_equal(retry.complete()[0].get(stream=stream), expected)
                    self.assertEqual(pool.info().leased_states, 0)

    def test_cross_configuration_disjoint_views_and_completed_output_reuse(self):
        import cupy as cp

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as owners:
            product = owners.enter_context(raster.open(copy_granule(directory)))
            first = owners.enter_context(product.open_band("B02"))
            second = owners.enter_context(product.open_band("B03"))
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            producer = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            a, b = self.make_pool(owners, 1), self.make_pool(owners, 2)
            owners.callback(product.close)
            owners.callback(first.close)
            owners.callback(second.close)
            with stream:
                storage = cp.full((4, 1, first.height, first.width + 5), 0xA55A, cp.uint16)
                output = storage[0, 0, :, :first.width]
                concurrent_outputs = [storage[index, 0, :, :first.width] for index in range(1, 4)]
                spare = cp.empty_like(output)
            for slots, pool in ((1, None), (2, None), (1, a), (2, b)):
                with first.submit(out=output, stream=stream, decoder_slots=slots,
                                  jpeg2000_pool=pool) as warm:
                    warm.complete()
            for slots, pool in ((2, a), (1, None), (2, None), (1, b), (2, b)):
                with second.submit(out=concurrent_outputs[0], stream=stream, decoder_slots=slots,
                                   jpeg2000_pool=pool) as warm:
                    warm.complete()
            for pool in (None, b):
                with self.subTest(pool=pool is not None):
                    with stream:
                        storage[:, :, :, :first.width].fill(0xA55A)
                        ready = cp.cuda.Event(disable_timing=True)
                        ready.record(stream)
                    producer.wait_event(ready)
                    gate = threading.Event()
                    def hold(_stream, _status, _data):
                        gate.wait(30)
                    producer.add_callback(hold, None)
                    reads = []
                    try:
                        reads.append(first.submit(out=output, stream=producer,
                            decoder_slots=1, jpeg2000_pool=a))
                        self.assertIsNotNone(reads[0])
                        self.assertFalse(reads[0].query())
                        self.assertIsNone(first.submit(out=spare, stream=producer,
                            decoder_slots=1, jpeg2000_pool=a))
                        for index, (slots, selected) in enumerate(((2, a), (1, pool), (2, pool)), 1):
                            with self.subTest(slots=slots, selected=selected is not None):
                                concurrent = concurrent_outputs[index - 1]
                                read = second.submit(out=concurrent, stream=stream,
                                    decoder_slots=slots, jpeg2000_pool=selected)
                                self.assertIsNotNone(read)
                                reads.append(read)
                    finally:
                        gate.set()
                        for read in reads:
                            read.complete()
                            owners.enter_context(read)
                    expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(output.shape)
                    np.testing.assert_array_equal(output.get(stream=stream), expected)
                    for concurrent, read in zip(concurrent_outputs, reads[1:]):
                        result = read.complete()[0]
                        self.assertIs(result, concurrent)
                        expected = np.fromfile(FIXTURES / "l1b_B03.u16", dtype="<u2").reshape(result.shape)
                        np.testing.assert_array_equal(result.get(stream=stream), expected)
                    chw = storage[1, :, :, :first.width]
                    with stream:
                        chw.fill(0xA55A)
                        result = second.read(indexes=[1], out=chw, stream=stream)
                    self.assertIs(result, chw)
                    expected = np.fromfile(FIXTURES / "l1b_B03.u16", dtype="<u2").reshape(chw.shape)
                    np.testing.assert_array_equal(result.get(stream=stream), expected)
                    with stream:
                        output.fill(0xA55A)
                    with second.submit(out=output, stream=stream, decoder_slots=2,
                                       jpeg2000_pool=pool) as read:
                        expected = np.fromfile(FIXTURES / "l1b_B03.u16", dtype="<u2").reshape(output.shape)
                        np.testing.assert_array_equal(read.complete()[0].get(stream=stream), expected)
                    with stream:
                        spare.fill(0xA55A)
                    with first.submit(out=spare, stream=stream, decoder_slots=1,
                                      jpeg2000_pool=a) as read:
                        expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(spare.shape)
                        np.testing.assert_array_equal(read.complete()[0].get(stream=stream), expected)
                    np.testing.assert_array_equal(storage[:, :, :, first.width:].get(stream=stream), 0xA55A)
            for options in (dict(out=output[:, :-1]), dict(out=output, stream=-1),
                            dict(out=output, max_compressed_bytes=1)):
                arguments = dict(out=output, stream=stream, decoder_slots=1)
                arguments.update(options)
                with self.assertRaises((ValueError, raster.CugeoRasterError)):
                    first.submit(**arguments)
                with stream:
                    output.fill(0xA55A)
                with first.submit(out=output, stream=stream, decoder_slots=2) as read:
                    expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(output.shape)
                    np.testing.assert_array_equal(read.complete()[0].get(stream=stream), expected)

    def test_explicit_pool_validation_and_cache_lifetime(self):
        import cupy as cp

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as owners:
            product = owners.enter_context(raster.open(copy_granule(directory)))
            reader = owners.enter_context(product.open_band("B02"))
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            producer = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            pool = self.make_pool(owners, 1)
            other = self.make_pool(owners, 2)
            owners.callback(product.close)
            owners.callback(reader.close)
            with stream:
                out = cp.empty((reader.height, reader.width), cp.uint16)
                spare = cp.empty_like(out)
            expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(out.shape)
            with reader.submit(out=out, stream=stream, decoder_slots=1, jpeg2000_pool=pool) as read:
                read.complete()
            gate = threading.Event()
            errors = []
            def hold(_stream, status, _data):
                if status != 0:
                    errors.append(status)
                if not gate.wait(30):
                    errors.append("producer was not released")
            pending = None
            try:
                with producer:
                    out.fill(0xA55A)
                producer.add_callback(hold, None)
                pending = reader.submit(out=out, stream=producer, decoder_slots=1, jpeg2000_pool=pool)
                self.assertIsNotNone(pending)
                pool.close()
                with self.assertRaises(ValueError):
                    reader.submit(out=spare, stream=stream, decoder_slots=1, jpeg2000_pool=pool)
            finally:
                gate.set()
                if pending is not None:
                    with pending:
                        np.testing.assert_array_equal(pending.complete()[0].get(stream=producer), expected)
            self.assertEqual(errors, [])
            pool.close()
            with self.assertRaises(ValueError):
                read = reader.submit(out=out, stream=stream, decoder_slots=1, jpeg2000_pool=pool)
                if read is not None:
                    with read:
                        read.complete()
            with self.assertRaises(TypeError):
                reader.submit(out=out, stream=stream, jpeg2000_pool=object())
            with self.assertRaises(ValueError):
                reader.submit(out=out, stream=stream, decoder_slots=3, jpeg2000_pool=self.make_pool(owners, 1))
            with stream:
                out.fill(0xA55A)
            with reader.submit(out=out, stream=stream, decoder_slots=3, jpeg2000_pool=other) as read:
                np.testing.assert_array_equal(read.complete()[0].get(stream=stream), expected)
            # docs/python-api.md: cached configurations retain their supplied pool object.
            retained = other.clone()
            reference = weakref.ref(retained)
            with stream:
                out.fill(0xA55A)
            with reader.submit(out=out, stream=stream, decoder_slots=1, jpeg2000_pool=retained) as read:
                np.testing.assert_array_equal(read.complete()[0].get(stream=stream), expected)
            del retained, read
            gc.collect()
            self.assertIsNotNone(reference())
            reader.close()
            product.close()
            gc.collect()
            self.assertIsNone(reference())

    def test_async_busy_and_invalid_shape_with_pending_producer(self):
        import cupy as cp

        gate = threading.Event()
        errors = []
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as owners:
            product = owners.enter_context(raster.open(copy_granule(directory)))
            readers = [owners.enter_context(product.open_band(name)) for name in ("B01", "B09")]
            streams = [owners.enter_context(cp.cuda.Stream(non_blocking=True)) for _ in readers]
            outputs = []
            for reader, stream in zip(readers, streams):
                with stream:
                    out = cp.empty((reader.height, reader.width), cp.uint16)
                outputs.append(out)
                with reader.submit(out=out, stream=stream, decoder_slots=2) as pending:
                    pending.complete()
                with stream:
                    out.fill(0xA55A)
                stream.synchronize()
            spare = cp.empty_like(outputs[0])

            def hold_producer(_stream, status, _data):
                if status != 0:
                    errors.append(status)
                if not gate.wait(30):
                    errors.append("producer was not released")

            streams[0].add_callback(hold_producer, None)
            pending = []
            try:
                cp.cuda.runtime.memsetAsync(outputs[0].data.ptr, 0xA5,
                    outputs[0].nbytes, streams[0].ptr)
                for reader, out, stream in zip(readers, outputs, streams):
                    read = reader.submit(out=out, stream=stream, decoder_slots=2)
                    self.assertIsNotNone(read)
                    pending.append(read)
                self.assertFalse(pending[0].query())
                # docs/architecture.md: unfinished reads bound queue admission.
                self.assertIsNone(readers[0].submit(out=spare, stream=streams[0], decoder_slots=2))
                with self.assertRaises(ValueError):
                    readers[0].submit(out=spare[:, :-1], stream=streams[0], decoder_slots=2)
            finally:
                gate.set()
                for read in pending:
                    owners.enter_context(read)
            streams[0].synchronize()
            for read, out, name in zip(pending, outputs, ("B01", "B09")):
                self.assertIs(read.complete()[0], out)
                expected = np.fromfile(FIXTURES / f"l1b_{name}.u16", dtype="<u2").reshape(out.shape)
                np.testing.assert_array_equal(out.get(), expected)
            self.assertEqual(errors, [])

    def test_standalone_uint8_async_close_observes_completion(self):
        import cupy as cp

        path = Path("tests/data/jpeg2000/raw_u8_c1.j2k")
        with cp.cuda.Stream(non_blocking=True) as stream:
            reader = raster.open(path)
            expected = np.fromfile(path.with_suffix(".oracle.bip"), np.uint8).reshape(reader.height, reader.width)
            storage = cp.full((reader.height, reader.width + 3), 0xA5, cp.uint8)
            out = storage[:, :reader.width]
            pending = reader.submit(out=out, stream=stream)
            reader.close()
            pending.close()
            self.assertTrue(pending.closed)
            np.testing.assert_array_equal(out.get(), expected)
            np.testing.assert_array_equal(storage[:, expected.shape[1]:].get(), 0xA5)

    def test_async_bands_survive_catalog_and_reader_close(self):
        import cupy as cp

        with tempfile.TemporaryDirectory() as directory, cp.cuda.Stream(non_blocking=True) as stream:
            product = raster.open(copy_granule(directory))
            pending = []
            try:
                for name in BANDS:
                    reader = product.open_band(name)
                    try:
                        expected = np.fromfile(FIXTURES / f"l1b_{name}.u16", dtype="<u2").reshape(reader.height, reader.width)
                        storage = cp.full((reader.height, reader.width + 7), 0xA55A, cp.uint16)
                        out = storage[:, :reader.width]
                        execution = reader.submit(out=out, stream=stream)
                        self.assertIsNotNone(execution)
                        pending.append((execution, out, storage, expected))
                    finally:
                        reader.close()
                product.close()
                for execution, out, storage, expected in pending:
                    result, receipt = execution.complete()
                    self.assertIs(result, out)
                    self.assertTrue(execution.query())
                    self.assertFalse(receipt.fallback)
                    self.assertEqual(receipt.decoder_partitions_requested, "auto")
                    self.assertEqual(receipt.source_resolution_level, 0)
                    self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
                    np.testing.assert_array_equal(result.get(), expected)
                    np.testing.assert_array_equal(storage[:, expected.shape[1]:].get(), 0xA55A)
            finally:
                for execution, *_ in pending:
                    execution.close()
                product.close()

    def test_async_reuse_validation_and_producer_fences(self):
        import cupy as cp

        with tempfile.TemporaryDirectory() as directory, raster.open(copy_granule(directory)) as product:
            with product.open_band("B02") as reader, cp.cuda.Stream(non_blocking=True) as producer, cp.cuda.Stream(non_blocking=True) as stream:
                expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(reader.height, reader.width)
                with producer:
                    storage = cp.full((reader.height, reader.width + 5), 0xA55A, cp.uint16)
                    out = storage[:, :reader.width]
                for iteration in range(3):
                    with self.subTest(producer="ptds" if iteration == 1 else "explicit", iteration=iteration):
                        active_producer = cp.cuda.Stream.ptds if iteration == 1 else producer
                        with reader.submit(out=out, stream=stream, decoder_slots=2) as warm:
                            warm.complete()
                        gate, returned = threading.Event(), threading.Event()
                        errors = []
                        def hold(_stream, status, _data):
                            if status:
                                errors.append(status)
                            gate.wait(30)
                        execution = None
                        waiter = None
                        try:
                            with active_producer:
                                class ProducerView:
                                    owner = out
                                    __cuda_array_interface__ = dict(out.__cuda_array_interface__)
                                view = ProducerView()
                                active_producer.add_callback(hold, None)
                                cp.cuda.runtime.memsetAsync(storage.data.ptr, 0xA5,
                                    storage.nbytes, active_producer.ptr)
                            execution = reader.submit(out=view, stream=stream, decoder_slots=2)
                            def observe():
                                try:
                                    execution.complete()
                                except BaseException as error:
                                    errors.append(error)
                                finally:
                                    returned.set()
                            waiter = threading.Thread(target=observe)
                            waiter.start()
                            returned.wait(1)
                        finally:
                            gate.set()
                            active_producer.synchronize()
                            if waiter is not None:
                                waiter.join(10)
                        self.assertFalse(waiter.is_alive())
                        self.assertEqual(errors, [])
                        with execution:
                            self.assertIs(execution.complete()[0], view)
                            np.testing.assert_array_equal(out.get(), expected)
                            np.testing.assert_array_equal(storage[:, reader.width:].get(), 0xA5A5)
                with self.assertRaises(ValueError):
                    reader.submit(out=out[:, :-1], stream=stream)
                misaligned_rows = cp.lib.stride_tricks.as_strided(
                    storage, shape=out.shape, strides=(storage.strides[0] - 1, 2))
                with self.assertRaises(ValueError):
                    reader.submit(out=misaligned_rows, stream=stream)
                with self.assertRaises(ValueError):
                    reader.submit(out=out, stream=stream, decoder_slots=0)
                with self.assertRaises(ValueError):
                    reader.submit(out=out, stream=stream, decoder_slots=1 << 20)
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    reader.submit(out=out, stream=stream, decoder_slots=2, max_compressed_bytes=1)
                self.assertEqual(caught.exception.code, 2)
                with stream:
                    out.fill(0xA55A)
                with reader.submit(out=out, stream=stream, decoder_slots=2) as execution:
                    np.testing.assert_array_equal(execution.complete()[0].get(stream=stream), expected)

    def test_async_queue_progresses_with_an_external_pool_claim(self):
        import cupy as cp
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as owners:
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            cp.cuda.runtime.free(0)
            context = _current_cuda_context()
            device = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(
                cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20,
                record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context,
                device_resource=device, pinned_resource=pinned, decoder_lanes=1))
            product = owners.enter_context(raster.open(copy_granule(directory)))
            reader = owners.enter_context(product.open_band("B02"))
            source = owners.enter_context(Jpeg2000Source(reader.name))
            prepared = owners.enter_context(source.prepare_device(
                context=context, stream=stream, pool=pool, max_compressed_bytes=1 << 20))
            with stream:
                held_out = cp.full((reader.height, reader.width), 0xA55A, cp.uint16)
                out = cp.full_like(held_out, 0xA55A)
            held = owners.enter_context(prepared.read_device_into(held_out))
            expected = np.fromfile(FIXTURES / "l1b_B02.u16", dtype="<u2").reshape(out.shape)
            with reader.submit(out=out, stream=stream, jpeg2000_pool=pool) as pending:
                np.testing.assert_array_equal(pending.complete()[0].get(), expected)
            held.wait()
            np.testing.assert_array_equal(held_out.get(), expected)

    def test_exact_full_window_reductions_padding_stream_and_retained_readers(self):
        import cupy as cp

        with tempfile.TemporaryDirectory() as directory:
            root = copy_granule(directory)
            product = raster.open(root)
            readers = [product.open_band(name) for name in BANDS]
            product.close()
            for reader in readers:
                name = reader.radiometry.name
                peers = {10: ("B02", "B03"), 20: ("B05", "B06"), 60: ("B01", "B09")}
                left, right = peers[reader.radiometry.resolution_metres]
                replacement = left if name != left else right
                path = Path(reader.name)
                path.rename(path.with_suffix(".retained"))
                shutil.copyfile(FIXTURES / f"l1b_{replacement}.jp2", path)
            try:
                with cp.cuda.Stream(non_blocking=True) as stream:
                    for reader in readers:
                        with self.subTest(band=reader.radiometry.name):
                            assert_raw(self, reader)
                            name = reader.radiometry.name
                            base = np.fromfile(FIXTURES / f"l1b_{name}.u16", dtype="<u2").reshape(reader.height, reader.width)
                            requests = [(base, None, 0)]
                            requests.append((base[1:5, 2:19], raster.windows.Window(2, 1, 17, 4), 0))
                            for discard in (1, 2):
                                shape = ((reader.height + (1 << discard) - 1) >> discard,
                                         (reader.width + (1 << discard) - 1) >> discard)
                                expected = np.fromfile(FIXTURES / f"l1b_{name}.discard{discard}.u16", dtype="<u2").reshape(shape)
                                requests.append((expected, None, discard))
                            for expected, window, discard in requests:
                                height, width = expected.shape
                                with stream:
                                    storage = cp.full((height + 2, width + 5), 0xA55A, dtype=cp.uint16)
                                    out = storage[1:height + 1, 2:width + 2]
                                    result, receipt = reader.read(
                                        indexes=1, out=out, window=window, discard_levels=discard,
                                        stream=stream, return_receipt=True)
                                    self.assertIs(result, out)
                                    self.assertFalse(receipt.fallback)
                                stream.synchronize()
                                actual = storage.get()
                                np.testing.assert_array_equal(actual[1:height + 1, 2:width + 2], expected)
                                actual[1:height + 1, 2:width + 2] = 0xA55A
                                np.testing.assert_array_equal(actual, 0xA55A)
            finally:
                for reader in readers:
                    reader.close()



if __name__ == "__main__":
    if os.environ.get("CUGEO_RASTER_RUN_L1B_GPU") != "1":
        print("SKIP L1B GPU acceptance requires CUGEO_RASTER_RUN_L1B_GPU=1")
        raise SystemExit(77)
    try:
        import cupy as cp
        available = cp.cuda.runtime.getDeviceCount() > 0
    except Exception as error:
        print(f"SKIP L1B GPU prerequisites unavailable: {error}")
        raise SystemExit(77) from error
    if not available:
        print("SKIP L1B GPU acceptance requires a CUDA device")
        raise SystemExit(77)
    unittest.main()
