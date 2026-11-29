# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import ctypes as ct
import gc
import inspect
import pathlib
import signal
import subprocess
import sys
import tempfile
import unittest
import weakref
from unittest import mock
from itertools import product

import numpy as np

from cugeo.raster import _core


class _CudaArray:
    _next_pointer = 0x1000

    def __init__(self, shape, dtype=np.uint8, *, stream=None):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.storage = bytearray(int(np.prod(self.shape)) * self.dtype.itemsize)
        self.pointer = _CudaArray._next_pointer
        _CudaArray._next_pointer += max(len(self.storage), 1) + 0x100
        self.stream = stream

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.pointer, False),
            "strides": None,
            "version": 3,
            "stream": self.stream,
        }


class _Stream:
    def __init__(self, pointer):
        self.ptr = pointer


class _Owner:
    pass


class _Plan:
    _source_dimensions = (1, 1, 1)
    source_shape = (1, 1, 1)
    _destination_dimensions = (1, 1, 1)
    destination_shape = (1, 1, 1)
    dtype = np.dtype(np.uint8)

    @staticmethod
    def cuda_scratch_bytes(_shape):
        return 1


class _FakeLib:
    def __init__(self):
        self.calls = []
        self.close_status = 0

    @staticmethod
    def _set_handle(argument, value=0x1234):
        argument._obj.value = value

    def cugeo_raster_warp_cuda_enqueue(self, *arguments):
        self.calls.append("warp")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_reproject_cuda_enqueue(self, *arguments):
        self.calls.append("reproject")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_execution_release(self, _handle):
        self.calls.append("warp_release")

    def cugeo_raster_execution_close_v1(self, handle, _error):
        self.calls.append("warp_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_reproject_execution_release(self, _handle):
        self.calls.append("reproject_release")

    def cugeo_raster_reproject_execution_close_v1(self, handle, _error):
        self.calls.append("reproject_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_prepared_close_v1(self, handle, _error):
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_reproject_prepared_close_v1(self, handle, _error):
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_orthorect_prepared_close_v1(self, handle, _error):
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_decode_nvimagecodec(self, *arguments):
        self.calls.append("nvimagecodec_decode")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_decode_nvimagecodec_window(self, *arguments):
        self.calls.append("nvimagecodec_decode_window")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_decode_nvtiff(self, *arguments):
        self.calls.append("nvtiff_decode")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_decode_nvtiff_window(self, *arguments):
        self.calls.append("nvtiff_decode_window")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_prepare_nvtiff(self, *arguments):
        self.calls.append("nvtiff_prepare")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_write_nvimagecodec_tiff(self, *_arguments):
        self.calls.append("nvimagecodec_encode")
        return 0

    def cugeo_raster_decode_nvtiff_prepared(self, *arguments):
        self.calls.append("nvtiff_prepared_decode")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_nvtiff_prepared_release(self, _handle):
        self.calls.append("nvtiff_prepared_release")

    def cugeo_raster_nvtiff_prepared_close_v1(self, handle, _error):
        self.calls.append("nvtiff_prepared_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_nvtiff_decode_release(self, _handle):
        self.calls.append("nvtiff_decode_release")

    def cugeo_raster_nvtiff_decode_close_v1(self, handle, _error):
        self.calls.append("nvtiff_decode_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_nvimagecodec_decode_close_v1(self, handle, _error):
        self.calls.append("nvimagecodec_decode_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_orthorect_sample_cuda_enqueue(self, *arguments):
        self.calls.append("orthorect_sample")
        self._set_handle(arguments[-2])
        return 0

    def cugeo_raster_orthorect_geometry_release(self, _handle):
        self.calls.append("orthorect_geometry_release")

    def cugeo_raster_orthorect_geometry_close_v1(self, handle, _error):
        self.calls.append("orthorect_geometry_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status

    def cugeo_raster_orthorect_execution_release(self, _handle, _error):
        self.calls.append("orthorect_execution_release")
        return 0

    def cugeo_raster_orthorect_execution_close_v1(self, handle, _error):
        self.calls.append("orthorect_execution_close")
        if self.close_status == 0:
            handle._obj.value = None
        return self.close_status


def _cuda_warp():
    warp = object.__new__(_core.CudaWarp)
    warp._plan = _Plan()
    warp._prepared = ct.c_void_p(1)
    return warp


def _cuda_reproject():
    reproject = object.__new__(_core.CudaReproject)
    reproject._plan = _Plan()
    reproject.maximum_pixels = 1
    reproject._prepared = ct.c_void_p(1)
    return reproject


def _source():
    source = object.__new__(_core.RasterSource)
    source.path = "does-not-exist.tif"
    source._source = ct.c_void_p()
    source.info = {
        "images": [{"width": 1, "height": 1, "bands": 1, "dtype": "uint8"}]
    }
    return source


class CudaStreamHardeningTests(unittest.TestCase):
    def test_all_synchronous_python_owners_use_atomic_owner_slot_close(self):
        owners = (
            _core.RpcModel,
            _core.Terrain,
            _core.Orthorectify,
            _core.CudaOrthorectify,
            _core.OrthorectifyHostBuffers,
            _core.OrthorectifyCancellation,
            _core.OrthorectifyFilePlan,
            _core.AffineWarp,
            _core.Reproject,
            _core.CudaReproject,
            _core.CudaWarp,
            _core.PreparedLayoutCopy,
            _core.ReadCancellation,
            _core.RasterSource,
            _core.Reducer,
            _core.Composite,
            _core.CompositeHostSession,
        )
        for owner in owners:
            with self.subTest(owner=owner.__name__):
                source = inspect.getsource(owner.close)
                self.assertIn("_close_v1", source)
                self.assertNotIn("_release(", source)
                self.assertNotIn("_release_v1(", source)

    def test_sync_close_native_null_survives_post_close_exception(self):
        class Lib:
            calls = 0

            @classmethod
            def cugeo_raster_plan_close_v1(cls, handle, _error):
                cls.calls += 1
                handle._obj.value = None
                return 0

        plan = object.__new__(_core.AffineWarp)
        plan._plan = ct.c_void_p(0x101)
        with mock.patch.object(_core, "_lib", return_value=Lib()):
            with mock.patch.object(
                _core, "_check", side_effect=MemoryError("post-close")
            ):
                with self.assertRaisesRegex(MemoryError, "post-close"):
                    plan.close()
            self.assertFalse(plan._plan)
            plan.close()
        self.assertEqual(Lib.calls, 1)

    def test_reducer_publication_failure_closes_exact_native_handle(self):
        class Lib:
            closed = []

            @staticmethod
            def cugeo_raster_reducer_create(_options, handle, _error):
                handle._obj.value = 0x202
                return 0

            @classmethod
            def cugeo_raster_reducer_close_v1(cls, handle, _error):
                cls.closed.append(handle._obj.value)
                handle._obj.value = None
                return 0

        reducer = _core.Reducer("first_valid")
        with mock.patch.object(_core, "_lib", return_value=Lib()):
            with mock.patch.object(
                _core, "_check", side_effect=MemoryError("publication")
            ):
                with self.assertRaisesRegex(MemoryError, "publication"):
                    reducer._bind(1, np.dtype("uint8"))
        self.assertEqual(Lib.closed, [0x202])
        self.assertFalse(reducer._reducer)

    def test_composite_and_host_session_publish_owners_before_native_call(self):
        composite = inspect.getsource(_core.Composite.__init__)
        self.assertLess(
            composite.index("self._products = products"),
            composite.index("cugeo_raster_composite_plan_create"),
        )
        session = inspect.getsource(_core.CompositeHostSession.__init__)
        self.assertLess(
            session.index("self._finalized = False"),
            session.index("cugeo_raster_composite_host_begin"),
        )

    def test_finalizer_close_failure_aborts_even_after_module_global_teardown(self):
        script = """
import ctypes as ct
import gc
from cugeo.raster import _core
from cugeo.raster._ffi import library

class Lib:
    def cugeo_raster_execution_close_v1(self, _handle, _error):
        return 3

library._loaded = Lib()
execution = _core.CudaExecution(ct.c_void_p(0x101), (object(),))
_core._abort_process = None
del execution
gc.collect()
raise SystemExit(99)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            check=False,
        )
        self.assertEqual(completed.returncode, -signal.SIGABRT)

    def test_retryable_close_preserves_exact_handles_and_owners_on_failure(self):
        fake = _FakeLib()
        owner = _Owner()
        prepared = _Owner()
        prepared.status = _Owner()
        executions = (
            (_core.CudaExecution(ct.c_void_p(0x101), (owner,)), "_execution"),
            (
                _core.CudaReprojectExecution(ct.c_void_p(0x102), (owner,)),
                "_execution",
            ),
            (
                _core.CudaOrthorectifyGeometry(
                    ct.c_void_p(0x103),
                    prepared,
                    (0, 0, 1, 1),
                    prepared.status,
                    (owner,),
                ),
                "_geometry",
            ),
            (
                _core.NvImageCodecExecution(ct.c_void_p(0x104), owner, prepared),
                "_decode",
            ),
            (_core.NvTiffExecution(ct.c_void_p(0x105), owner, prepared), "_decode"),
        )
        with mock.patch.object(_core, "_lib", return_value=fake):
            fake.close_status = 3
            for execution, attribute in executions:
                original = getattr(execution, attribute).value
                with self.assertRaises(_core.CugeoRasterError):
                    execution.close()
                self.assertEqual(getattr(execution, attribute).value, original)
            self.assertEqual(executions[0][0]._owners, (owner,))
            self.assertEqual(executions[1][0]._owners, (owner,))
            self.assertEqual(executions[2][0]._owners, (owner,))
            self.assertIs(executions[3][0]._source, prepared)
            self.assertIs(executions[4][0]._source, prepared)

            fake.close_status = 0
            for execution, attribute in executions:
                execution.close()
                self.assertFalse(getattr(execution, attribute))

    def test_stream_normalization_rejects_non_integral_and_out_of_range_handles(self):
        for stream in (True, False, -1, 1.25, 1 << (ct.sizeof(ct.c_size_t) * 8)):
            with self.subTest(stream=stream), self.assertRaises(
                (TypeError, ValueError)
            ):
                _core._cuda_stream(stream, "test operation")[0]
        self.assertEqual(_core._cuda_stream(3, "test operation")[0], 3)
        self.assertEqual(_core._cuda_stream(_Stream(17))[0], 17)

    def test_producer_stream_follows_cuda_array_interface_v3(self):
        for interface, expected in (
            ({}, None),
            ({"stream": None}, None),
            ({"stream": 1}, 1),
            ({"stream": 2}, 2),
            ({"stream": 0x3000}, 0x3000),
        ):
            with self.subTest(interface=interface):
                self.assertEqual(
                    _core._cuda_array_producer_stream(interface, "array"), expected
                )
        with self.assertRaisesRegex(ValueError, "array advertises .*stream 0"):
            _core._cuda_array_producer_stream({"stream": 0}, "array")
        for producer in (-1, 1.5, "17", 1 << (ct.sizeof(ct.c_size_t) * 8)):
            with self.subTest(producer=producer), self.assertRaises(ValueError):
                _core._cuda_array_producer_stream({"stream": producer}, "array")

    def test_readiness_accepts_only_unordered_or_consumer_stream_producers(self):
        consumer = 0x3000
        for producer in (None, consumer):
            with self.subTest(producer=producer):
                _core._require_cuda_array_ready({"stream": producer}, consumer, "array")
        for producer in (1, 2, 0x4000):
            with self.subTest(producer=producer), self.assertRaisesRegex(
                ValueError, "another or default stream"
            ):
                _core._require_cuda_array_ready({"stream": producer}, consumer, "array")
        for consumer in (1, 2, 0x3000):
            with self.subTest(consumer=consumer), self.assertRaisesRegex(
                ValueError, "stream 0"
            ):
                _core._require_cuda_array_ready({"stream": 0}, consumer, "array")

    def test_warp_and_reproject_accept_default_compute_streams(self):
        fake = _FakeLib()
        destination = _CudaArray((1, 1))
        destination.storage[:] = b"\xa5"
        before = bytes(destination.storage)
        with mock.patch.object(_core, "_lib", return_value=fake):
            for operation, arguments in (
                (
                    _cuda_warp(),
                    (_CudaArray((1, 1)), destination, _CudaArray((1,))),
                ),
                (
                    _cuda_reproject(),
                    (
                        _CudaArray((1, 1)),
                        destination,
                        _CudaArray((1,)),
                        _CudaArray((1,)),
                    ),
                ),
            ):
                for stream in range(3):
                    with self.subTest(
                        operation=type(operation).__name__, stream=stream
                    ):
                        execution = operation.enqueue(*arguments, stream=stream)
                        execution.close()
                operation._prepared = ct.c_void_p()
        self.assertEqual(fake.calls.count("warp"), 3)
        self.assertEqual(fake.calls.count("reproject"), 3)
        self.assertEqual(bytes(destination.storage), before)

    def test_every_warp_and_reproject_array_must_be_ready_on_consumer_stream(self):
        fake = _FakeLib()
        consumer = 17
        with mock.patch.object(_core, "_lib", return_value=fake):
            for role in (
                "source",
                "destination",
                "status",
                "source_validity",
                "destination_validity",
            ):
                arrays = {
                    "source": _CudaArray((1, 1)),
                    "destination": _CudaArray((1, 1)),
                    "status": _CudaArray((1,)),
                    "source_validity": _CudaArray((1,)),
                    "destination_validity": _CudaArray((1,)),
                }
                arrays[role].stream = 1
                before = bytes(arrays["destination"].storage)
                with self.subTest(operation="warp", role=role):
                    with self.assertRaisesRegex(ValueError, role):
                        _cuda_warp().enqueue(
                            arrays["source"],
                            arrays["destination"],
                            arrays["status"],
                            source_validity=arrays["source_validity"],
                            destination_validity=arrays["destination_validity"],
                            stream=consumer,
                        )
                self.assertEqual(bytes(arrays["destination"].storage), before)

            for role in (
                "source",
                "destination",
                "status",
                "scratch",
                "source_validity",
                "destination_validity",
            ):
                arrays = {
                    "source": _CudaArray((1, 1)),
                    "destination": _CudaArray((1, 1)),
                    "status": _CudaArray((1,)),
                    "scratch": _CudaArray((1,)),
                    "source_validity": _CudaArray((1,)),
                    "destination_validity": _CudaArray((1,)),
                }
                arrays[role].stream = 2 if role != "scratch" else 99
                before = bytes(arrays["destination"].storage)
                with self.subTest(operation="reproject", role=role):
                    with self.assertRaisesRegex(ValueError, role):
                        _cuda_reproject().enqueue(
                            arrays["source"],
                            arrays["destination"],
                            arrays["status"],
                            arrays["scratch"],
                            source_validity=arrays["source_validity"],
                            destination_validity=arrays["destination_validity"],
                            stream=consumer,
                        )
                self.assertEqual(bytes(arrays["destination"].storage), before)
        self.assertEqual(fake.calls, [])

    def test_orthorect_rejects_foreign_and_invalid_producers_before_submission(self):
        fake = _FakeLib()
        consumer = 17
        terrain = _Owner()
        terrain.dtype = np.dtype(np.int16)
        plan = _Plan()
        plan.terrain = terrain
        prepared = _Owner()
        prepared._plan = plan
        prepared._prepared = ct.c_void_p(1)
        prepared.scratch_layout = lambda _tile: {"bytes": 1, "alignment": 1}
        with mock.patch.object(_core, "_lib", return_value=fake):
            for role, producer in product(("terrain", "terrain_validity", "scratch", "status"), (0, 1, 2, 99)):
                arrays = {
                    "terrain": _CudaArray((1, 1), np.int16),
                    "terrain_validity": _CudaArray((1,)),
                    "scratch": _CudaArray((1,)),
                    "status": _CudaArray((1,)),
                }
                arrays[role].stream = producer
                before = {
                    name: bytes(array.storage) for name, array in arrays.items()
                }
                with self.subTest(phase="geometry", role=role, producer=producer):
                    with self.assertRaisesRegex(ValueError, role):
                        _core.CudaOrthorectify.plan_geometry(
                            prepared,
                            arrays["terrain"],
                            tile=(0, 0, 1, 1),
                            scratch=arrays["scratch"],
                            status=arrays["status"],
                            terrain_validity=arrays["terrain_validity"],
                            stream=consumer,
                        )
                self.assertEqual(
                    {name: bytes(array.storage) for name, array in arrays.items()},
                    before,
                )

            for role, producer in product((
                "source",
                "destination",
                "source_validity",
                "destination_validity",
                "status",
            ), (0, 1, 2, 99)):
                arrays = {
                    "source": _CudaArray((1, 1)),
                    "destination": _CudaArray((1, 1)),
                    "source_validity": _CudaArray((1,)),
                    "destination_validity": _CudaArray((1,)),
                    "status": _CudaArray((1,)),
                }
                arrays[role].stream = producer
                geometry = _core.CudaOrthorectifyGeometry(
                    ct.c_void_p(1),
                    prepared,
                    (0, 0, 1, 1),
                    arrays["status"],
                    (prepared,),
                )
                geometry._receipt = {"source_window": (0, 0, 1, 1)}
                before = {
                    name: bytes(array.storage) for name, array in arrays.items()
                }
                with self.subTest(phase="sample", role=role, producer=producer):
                    with self.assertRaisesRegex(ValueError, role):
                        geometry.sample(
                            arrays["source"],
                            arrays["destination"],
                            source_origin=(0, 0),
                            source_validity=arrays["source_validity"],
                            destination_validity=arrays["destination_validity"],
                            stream=consumer,
                        )
                self.assertEqual(
                    {name: bytes(array.storage) for name, array in arrays.items()},
                    before,
                )
                geometry._geometry = ct.c_void_p()
        self.assertEqual(fake.calls, [])

    def test_warp_and_reproject_execution_retain_stream_owner_until_close(self):
        fake = _FakeLib()
        with mock.patch.object(_core, "_lib", return_value=fake):
            for operation, arguments in (
                (
                    _cuda_warp(),
                    (
                        _CudaArray((1, 1), stream=17),
                        _CudaArray((1, 1), stream=17),
                        _CudaArray((1,), stream=17),
                    ),
                ),
                (
                    _cuda_reproject(),
                    (
                        _CudaArray((1, 1), stream=17),
                        _CudaArray((1, 1), stream=17),
                        _CudaArray((1,), stream=17),
                        _CudaArray((1,), stream=17),
                    ),
                ),
            ):
                stream = _Stream(17)
                stream_ref = weakref.ref(stream)
                execution = operation.enqueue(*arguments, stream=stream)
                del stream
                gc.collect()
                self.assertIsNotNone(stream_ref())
                execution.close()
                gc.collect()
                self.assertIsNone(stream_ref())
                operation._prepared = ct.c_void_p()

    def test_execution_wrapper_allocation_precedes_native_submission(self):
        fake = _FakeLib()
        warp = _cuda_warp()
        arrays = (
            _CudaArray((1, 1), stream=17),
            _CudaArray((1, 1), stream=17),
            _CudaArray((1,), stream=17),
        )
        with (
            mock.patch.object(_core, "_lib", return_value=fake),
            mock.patch.object(_core, "CudaExecution", side_effect=MemoryError),
            self.assertRaises(MemoryError),
        ):
            warp.enqueue(*arrays, stream=_Stream(17))
        self.assertEqual(fake.calls, [])
        warp._prepared = ct.c_void_p()

    def test_post_submit_python_failure_closes_the_exact_raw_handle(self):
        fake = _FakeLib()
        warp = _cuda_warp()
        arrays = (
            _CudaArray((1, 1), stream=17),
            _CudaArray((1, 1), stream=17),
            _CudaArray((1,), stream=17),
        )
        with (
            mock.patch.object(_core, "_lib", return_value=fake),
            mock.patch.object(_core, "_check", side_effect=MemoryError),
            self.assertRaises(MemoryError),
        ):
            warp.enqueue(*arrays, stream=_Stream(17))
        self.assertEqual(fake.calls, ["warp", "warp_close"])
        warp._prepared = ct.c_void_p()

    def test_scalar_codecs_accept_default_consumers_and_reject_unordered_producers(self):
        fake = _FakeLib()
        source = _source()
        destination = _CudaArray((1, 1))
        destination.storage[:] = b"\xa5"
        capabilities = {
            "nvimagecodec": True,
            "nvtiff": True,
        }
        with (
            mock.patch.object(_core, "_lib", return_value=fake),
            mock.patch.object(_core, "capabilities", return_value=capabilities),
        ):
            for stream in range(3):
                with self.subTest(stream=stream):
                    source.read_device_into(destination, stream=stream).close()
                    source.read_device_into(destination, window=_WindowValue(0, 0, 1, 1), stream=stream).close()
                    source.read_device_into_nvtiff(destination, stream=stream).close()
                    source.read_device_into_nvtiff(destination, window=_WindowValue(0, 0, 1, 1), stream=stream).close()
                    source.prepare_nvtiff(stream=stream).close()
            self.assertTrue(fake.calls)
            fake.calls.clear()
            for producer in (1, 2):
                destination.stream = producer
                for operation in (
                    lambda: source.read_device_into(destination, stream=17),
                    lambda: source.read_device_into_nvtiff(destination, stream=17),
                ):
                    with self.subTest(producer=producer):
                        with self.assertRaisesRegex(ValueError, "default stream"):
                            operation()
                prepared = _core.NvTiffPrepared(
                    ct.c_void_p(1), source, 17, _Stream(17), source.info["images"][0]
                )
                with self.assertRaisesRegex(ValueError, "default stream"):
                    prepared.decode_into(destination)
                prepared._prepared = ct.c_void_p()
        self.assertEqual(fake.calls, [])
        self.assertEqual(bytes(destination.storage), b"\xa5")

    def test_prepared_nvtiff_retains_source_and_stream_after_prepare_close(self):
        fake = _FakeLib()
        source_owner = _Owner()
        source_owner.info = {
            "images": [{"width": 1, "height": 1, "bands": 1, "dtype": "uint8"}]
        }
        stream_owner = _Stream(17)
        source_ref = weakref.ref(source_owner)
        stream_ref = weakref.ref(stream_owner)
        destination = _CudaArray((1, 1), stream=17)
        prepared = _core.NvTiffPrepared(
            ct.c_void_p(1), source_owner, 17, stream_owner, source_owner.info["images"][0]
        )
        with mock.patch.object(_core, "_lib", return_value=fake):
            execution = prepared.decode_into(destination)
            prepared.close()
            del source_owner, stream_owner
            gc.collect()
            self.assertIsNotNone(source_ref())
            self.assertIsNotNone(stream_ref())
            execution.close()
            del execution, prepared
            gc.collect()
            self.assertIsNone(source_ref())
            self.assertIsNone(stream_ref())

    def test_orthorect_execution_copies_geometry_owners_before_geometry_close(self):
        fake = _FakeLib()
        prepared = _Owner()
        prepared._plan = _Plan()
        status = _CudaArray((1,), stream=17)
        geometry_owners = (_Owner(), _Owner(), _Stream(19))
        owner_refs = tuple(weakref.ref(owner) for owner in geometry_owners)
        geometry = _core.CudaOrthorectifyGeometry(
            ct.c_void_p(1), prepared, (0, 0, 1, 1), status, geometry_owners
        )
        geometry._receipt = {"source_window": None}
        destination = _CudaArray((1, 1), stream=17)
        with mock.patch.object(_core, "_lib", return_value=fake):
            execution = geometry.sample(None, destination, stream=_Stream(17))
            geometry.close()
            del geometry_owners, geometry
            gc.collect()
            self.assertTrue(all(reference() is not None for reference in owner_refs))
            execution.close()
            del execution
            gc.collect()
            self.assertTrue(all(reference() is None for reference in owner_refs))


class CudaDriverLoadFailureTests(unittest.TestCase):
    def setUp(self):
        load = ct.CDLL

        def without_libcuda(name, *args, **kwargs):
            if name == "libcuda.so.1":
                raise OSError("libcuda.so.1: cannot open shared object file")
            return load(name, *args, **kwargs)

        capabilities = {"cuda_layout_copy": True, "orthorect_cuda": True}
        for patch in (
            mock.patch.object(ct, "CDLL", without_libcuda),
            mock.patch.object(_core, "capabilities", return_value=capabilities),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_layout_copy_lets_the_loader_error_escape(self):
        from cugeo.raster.cuda import CudaLayoutCopy

        with self.assertRaisesRegex(OSError, "^libcuda.so.1: cannot open"):
            CudaLayoutCopy((1, 1, 1), np.uint8)

    def test_orthorectify_reports_cuda_unavailable(self):
        from cugeo.raster.cuda import CudaOrthorectify

        with self.assertRaisesRegex(
            _core.CugeoRasterError,
            r"^CUDA unavailable: libcuda.so.1 could not be loaded$",
        ) as raised:
            CudaOrthorectify(object())
        self.assertIsInstance(raised.exception.__cause__, OSError)


if __name__ == "__main__":
    unittest.main()
