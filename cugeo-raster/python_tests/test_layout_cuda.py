# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
import gc
import subprocess
import sys
import textwrap
import threading
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster import _layout_cuda as layout_cuda


class FakeCudaArray:
    def __init__(self, interface: dict[str, object]) -> None:
        self.__cuda_array_interface__ = interface


def cai(
    shape: tuple[int, ...],
    typestr: str,
    *,
    strides: tuple[int, ...] | None = None,
    stream: int | None = None,
    read_only: bool = False,
    pointer: int = 0x10000,
) -> dict[str, object]:
    return {
        "version": 3,
        "shape": shape,
        "typestr": typestr,
        "data": (pointer, read_only),
        "strides": strides,
        "stream": stream,
    }


class CudaLayoutPythonTests(unittest.TestCase):
    def test_python_rejects_invalid_band_indexes_before_native_preparation(self) -> None:
        for indexes, expected in (((), ValueError), ((0,), ValueError), ((4,), ValueError),
                                  ((2.5,), TypeError)):
            with self.subTest(indexes=indexes), mock.patch.object(layout_cuda, "_library") as library:
                with self.assertRaises(expected):
                    layout_cuda.CudaLayoutCopy((3, 2, 2), np.uint8, context=1, indexes=indexes)
                library.assert_not_called()

    def test_native_rejects_invalid_band_maps_before_device_admission(self) -> None:
        prepare = layout_cuda._library().cugeo_raster_layout_cuda_prepare_v1
        options = layout_cuda._LayoutCudaOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.cuda_context = 1
        options.width = options.height = 2
        options.source_bands = 3
        options.dtype = 1
        values = (ct.c_uint32 * 3)(1, 0, 4)
        pointer = ct.POINTER(ct.c_uint32)
        cases = [(None, 1, 1), (ct.cast(values, pointer), 0, 1),
                 (ct.cast(ct.addressof(values) + 1, pointer), 1, 3)]
        if _core.capabilities()["cuda_layout_copy"]:
            cases.extend((ct.cast(ct.byref(values, offset), pointer), 1, 1) for offset in (4, 8))
        for indexes, count, code in cases:
            with self.subTest(indexes=indexes, count=count, code=code):
                options.band_indexes, options.band_index_count = indexes, count
                output, error = ct.c_void_p(1), _core._error()
                self.assertEqual(prepare(ct.byref(options), ct.byref(output), ct.byref(error)), code)
                self.assertIsNone(output.value)

        output, error = ct.c_void_p(1), _core._error()
        for control in (output, error):
            with self.subTest(control=type(control)):
                options.band_indexes, options.band_index_count = ct.cast(ct.byref(control), pointer), 1
                before = bytes(control)
                self.assertEqual(prepare(ct.byref(options), ct.byref(output), ct.byref(error)), 1)
                self.assertEqual(bytes(control), before)
                self.assertEqual(output.value, 1)
        legacy = (ct.c_uint64 * 10)()
        legacy[0] = ct.sizeof(legacy)
        self.assertEqual(prepare(ct.cast(legacy, ct.POINTER(type(options))),
                                 ct.byref(output), ct.byref(error)), 1)
        self.assertIsNone(output.value)

    def test_cuda_layout_ctypes_records_match_frozen_lp64_sizes(self) -> None:
        self.assertEqual(ct.sizeof(layout_cuda._CudaOwnerV1), 64)
        self.assertEqual(ct.sizeof(layout_cuda._LayoutCudaOptionsV1), 96)
        self.assertEqual(ct.sizeof(layout_cuda._LayoutCudaIoV1), 312)
        self.assertEqual(ct.sizeof(layout_cuda._LayoutCudaReceiptV1), 160)
        self.assertEqual(ct.sizeof(layout_cuda._CudaBipAllocationOptionsV1), 96)
        self.assertEqual(ct.sizeof(layout_cuda._CudaBipAllocationInfoV1), 160)

    def test_bip_and_bsq_presentations_map_to_logical_strides_without_copy(self) -> None:
        bip = FakeCudaArray(cai((4, 3, 5), "<u2", strides=(2, 64, 8)))
        view = layout_cuda._raster(bip, "source", writable=False)
        self.assertEqual(view.logical_shape, (4, 3, 5))
        self.assertEqual(
            (
                view.descriptor.row_stride_bytes,
                view.descriptor.pixel_stride_bytes,
                view.descriptor.band_stride_bytes,
            ),
            (64, 8, 2),
        )

        bsq = FakeCudaArray(cai((4, 3, 5), "<u2", strides=(192, 64, 2)))
        view = layout_cuda._raster(bsq, "destination", writable=True)
        self.assertEqual(view.logical_shape, (4, 3, 5))
        self.assertEqual(
            (
                view.descriptor.row_stride_bytes,
                view.descriptor.pixel_stride_bytes,
                view.descriptor.band_stride_bytes,
            ),
            (64, 2, 192),
        )

    def test_cuda_array_validation_rejects_layout_dtype_and_write_errors(self) -> None:
        cases = [
            (FakeCudaArray(cai((3, 5, 4), "<i2")), "bip", "dtype"),
            (FakeCudaArray(cai((3, 5, 4), "<u2", read_only=True)), "bip", "read-only"),
        ]
        for array, layout, message in cases:
            with self.subTest(layout=layout, message=message):
                with self.assertRaisesRegex((ValueError, cugeo.raster.UnsupportedError), message):
                    layout_cuda._raster(array, "array", writable=True)

    def test_producer_stream_requires_same_explicit_consumer_stream(self) -> None:
        interface = cai((2, 2, 3), "|u1", stream=0x4444)
        _core._require_cuda_array_ready(interface, 0x4444, "source")
        with self.assertRaisesRegex(ValueError, "another or default stream"):
            _core._require_cuda_array_ready(interface, 0x5555, "source")
        with self.assertRaisesRegex(ValueError, "stream 0"):
            _core._require_cuda_array_ready(
                cai((2, 2, 3), "|u1", stream=0), 0x4444, "source"
            )
        for execution_stream in (0, 1, 2):
            self.assertEqual(_core._cuda_stream(execution_stream), (execution_stream, execution_stream))

    def test_owned_pitched_bip_cai_publishes_pitch_and_writer_stream(self) -> None:
        info = layout_cuda._CudaBipAllocationInfoV1()
        info.abi_size = ct.sizeof(type(info))
        info.cuda_context = 0x1234
        info.device_ordinal = 0
        info.width = 5
        info.height = 3
        info.bands = 4
        info.device_pointer = 0x20000
        info.row_pitch_bytes = 128
        info.row_pitch_alignment_bytes = 128
        info.minimum_extent_bytes = 296
        info.requested_bytes = 384
        info.capacity_bytes = 384
        info.allocation_high_water_bytes = 384
        info.memory_resource = 1
        allocation = layout_cuda.CudaBipAllocation(ct.c_void_p(1), info, np.dtype("uint16"))
        self.assertEqual(allocation.__cuda_array_interface__["strides"], (2, 128, 8))
        allocation._begin_write(0x7777)
        self.assertEqual(allocation.__cuda_array_interface__["stream"], 0x7777)
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "in-flight"):
            allocation.close()
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "in-flight"):
            allocation._begin_write(0x8888)
        allocation._complete_write()
        self.assertIsNone(allocation.__cuda_array_interface__["stream"])
        try:
            for stream in (0, 1, 2):
                allocation._begin_write(stream)
                interface = allocation.__cuda_array_interface__
                self.assertEqual(_core._cuda_array_producer_stream(interface, "allocation"),
                                 1 if stream == 0 else stream)
                _core._require_cuda_array_ready(interface, stream, "allocation")
                allocation._complete_write()
        finally:
            allocation._allocation = ct.c_void_p()
        # This is a metadata-only fake handle and must not reach native destroy.
        allocation._allocation = ct.c_void_p()
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "closed"):
            _ = allocation.__cuda_array_interface__

    def test_execution_lease_retains_owners_through_release(self):
        source = FakeCudaArray(cai((3, 2, 2), "|u1", pointer=0x10000))
        destination = FakeCudaArray(cai((3, 2, 2), "|u1", pointer=0x20000))
        references = weakref.ref(source), weakref.ref(destination)
        token = layout_cuda._register_execution_lease(
            layout_cuda._raster(source, "source", writable=False),
            layout_cuda._raster(destination, "destination", writable=True),
            source, destination, 0x4444,
        )
        del source, destination
        gc.collect()
        self.assertTrue(all(reference() is not None for reference in references))
        layout_cuda._release_execution_lease(token)
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    def test_execution_lease_registration_is_atomic_across_host_threads(self) -> None:
        shape = (1, 1, 1)
        for same_stream in (True, False):
            with self.subTest(same_stream=same_stream):
                first_source = FakeCudaArray(cai(shape, "|u1", pointer=0x60000))
                first_destination = FakeCudaArray(cai(shape, "|u1", pointer=0x61000))
                second_source = FakeCudaArray(cai(shape, "|u1", pointer=0x62000))
                second_destination = FakeCudaArray(cai(shape, "|u1", pointer=0x63000))
                first_source_view = layout_cuda._raster(
                    first_source, "source", writable=False
                )
                first_destination_view = layout_cuda._raster(
                    first_destination, "destination", writable=True
                )
                second_source_view = layout_cuda._raster(
                    second_source, "source", writable=False
                )
                second_destination_view = layout_cuda._raster(
                    second_destination, "destination", writable=True
                )
                streams = (0x4444, 0x4444 if same_stream else 0x5555)
                ready = (threading.Event(), threading.Event())
                result_lock = threading.Lock()
                tokens: list[object] = []
                errors: list[BaseException] = []

                def register(index: int) -> None:
                    arguments = (
                        (
                            first_source_view,
                            first_destination_view,
                            first_source,
                            first_destination,
                        ),
                        (
                            second_source_view,
                            second_destination_view,
                            second_source,
                            second_destination,
                        ),
                    )[index]
                    ready[index].set()
                    try:
                        token = layout_cuda._register_execution_lease(
                            *arguments, streams[index]
                        )
                    except BaseException as error:
                        with result_lock:
                            errors.append(error)
                    else:
                        with result_lock:
                            tokens.append(token)

                threads = [threading.Thread(target=register, args=(index,)) for index in range(2)]
                # Hold the exact registry lock until both host threads are
                # attempting registration. Neither may pass a detached check
                # before the atomic check-and-register critical section.
                with layout_cuda._EXECUTION_LEASE_LOCK:
                    for thread in threads:
                        thread.start()
                    for event in ready:
                        self.assertTrue(event.wait(timeout=5))
                    self.assertFalse(tokens)
                    self.assertFalse(errors)
                for thread in threads:
                    thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
                self.assertEqual(len(tokens), 2)
                self.assertEqual(errors, [])
                for token in tokens:
                    layout_cuda._release_execution_lease(token)

    def test_enqueue_owner_failure_releases_atomic_execution_lease(self) -> None:
        prepared = object.__new__(layout_cuda.CudaLayoutCopy)
        prepared._prepared = ct.c_void_p(1)
        prepared._source_shape = prepared.shape = (1, 1, 1)
        prepared.dtype = np.dtype("uint8")
        prepared.context = 0x1234
        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x70000))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x71000))
        try:
            with mock.patch.object(
                layout_cuda, "_python_owner", side_effect=RuntimeError("owner failure")
            ):
                with self.assertRaisesRegex(RuntimeError, "owner failure"):
                    prepared.enqueue(
                        source,


                        out=destination,
                        stream=0x4444,
                    )
            self.assertFalse(layout_cuda._OUTSTANDING_EXECUTION_LEASES)
        finally:
            prepared._prepared = ct.c_void_p()

    def test_enqueue_failure_without_native_library_raises_instead_of_aborting(self) -> None:
        # A regression aborts the interpreter from the owner's finalizer, so the
        # scenario runs in a child whose exit status the parent checks.
        child = textwrap.dedent(
            f"""
            import ctypes as ct
            import gc
            import sys
            from unittest import mock

            import numpy as np

            sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
            from test_layout_cuda import FakeCudaArray, cai
            from cugeo.raster import _layout_cuda as layout_cuda

            prepared = object.__new__(layout_cuda.CudaLayoutCopy)
            prepared._prepared = ct.c_void_p(1)
            prepared._source_shape = prepared.shape = (1, 1, 1)
            prepared.dtype = np.dtype("uint8")
            prepared.context = 0x1234
            source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x70800))
            destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x71800))
            with mock.patch.object(
                layout_cuda, "_python_owner", side_effect=RuntimeError("owner failure")
            ), mock.patch.object(
                layout_cuda, "_library", side_effect=OSError("native library unavailable")
            ):
                try:
                    prepared.enqueue(
                        source,


                        out=destination,
                        stream=0x4444,
                    )
                except RuntimeError as error:
                    assert str(error) == "owner failure", error
                else:
                    raise AssertionError("enqueue did not raise")
            assert not layout_cuda._OUTSTANDING_EXECUTION_LEASES
            prepared._prepared = ct.c_void_p()
            del prepared, source, destination
            gc.collect()
            print("enqueue failure raised and finalized")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", child],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("enqueue failure raised and finalized", result.stdout)

    def test_execution_owner_allocation_precedes_lease_publication(self) -> None:
        prepared = object.__new__(layout_cuda.CudaLayoutCopy)
        prepared._prepared = ct.c_void_p(1)
        prepared._source_shape = prepared.shape = (1, 1, 1)
        prepared.dtype = np.dtype("uint8")
        prepared.context = 0x1234
        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x72000))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x73000))
        try:
            with mock.patch.object(
                layout_cuda,
                "CudaLayoutCopyExecution",
                side_effect=MemoryError("execution owner"),
            ):
                with self.assertRaisesRegex(MemoryError, "execution owner"):
                    prepared.enqueue(
                        source,


                        out=destination,
                        stream=0x4444,
                    )
            self.assertFalse(layout_cuda._OUTSTANDING_EXECUTION_LEASES)
        finally:
            prepared._prepared = ct.c_void_p()

    def test_execution_owner_adopts_lease_before_registration_returns(self) -> None:
        prepared = object.__new__(layout_cuda.CudaLayoutCopy)
        prepared._prepared = ct.c_void_p(1)
        prepared._source_shape = prepared.shape = (1, 1, 1)
        prepared.dtype = np.dtype("uint8")
        prepared.context = 0x1234
        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x73500))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x73600))
        register = layout_cuda._register_execution_lease

        def raise_after_registration_returns(*args: object, **kwargs: object) -> object:
            register(*args, **kwargs)
            raise MemoryError("lost registration return")

        try:
            with mock.patch.object(
                layout_cuda,
                "_register_execution_lease",
                side_effect=raise_after_registration_returns,
            ):
                with self.assertRaisesRegex(MemoryError, "lost registration return"):
                    prepared.enqueue(
                        source,


                        out=destination,
                        stream=0x4444,
                    )
            self.assertFalse(layout_cuda._OUTSTANDING_EXECUTION_LEASES)
        finally:
            prepared._prepared = ct.c_void_p()

    def test_lease_publication_rolls_back_if_registry_store_raises(self) -> None:
        class RaiseAfterStore(dict[object, object]):
            def __setitem__(self, key: object, value: object) -> None:
                super().__setitem__(key, value)
                raise MemoryError("registry store")

        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x74000))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x75000))
        source_view = layout_cuda._raster(source, "source", writable=False)
        destination_view = layout_cuda._raster(
            destination, "destination", writable=True
        )
        registry: RaiseAfterStore = RaiseAfterStore()
        with mock.patch.object(
            layout_cuda, "_OUTSTANDING_EXECUTION_LEASES", registry
        ):
            with self.assertRaisesRegex(MemoryError, "registry store"):
                layout_cuda._register_execution_lease(
                    source_view,
                    destination_view,
                    source,
                    destination,
                    0x4444,
                )
            self.assertFalse(registry)

    def test_lease_publication_rolls_back_if_owner_adoption_raises(self) -> None:
        class RaiseAfterAdoption:
            _lease_token: object | None = None

            def __setattr__(self, name: str, value: object) -> None:
                object.__setattr__(self, name, value)
                if name == "_lease_token" and value is not None:
                    raise MemoryError("owner adoption")

        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x76000))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x77000))
        source_view = layout_cuda._raster(source, "source", writable=False)
        destination_view = layout_cuda._raster(
            destination, "destination", writable=True
        )
        owner = RaiseAfterAdoption()
        with self.assertRaisesRegex(MemoryError, "owner adoption"):
            layout_cuda._register_execution_lease(
                source_view,
                destination_view,
                source,
                destination,
                0x4444,
                owner,
            )
        self.assertIsNone(owner._lease_token)
        self.assertFalse(layout_cuda._OUTSTANDING_EXECUTION_LEASES)

    def test_allocation_close_cannot_cross_enqueue_owner_retention(self) -> None:
        class FakeLibrary:
            def __init__(self) -> None:
                self.destroy_entered = threading.Event()
                self.destroy_calls = 0
                self.owner_retained = False
                self.state_lock = threading.Lock()

            def cugeo_raster_cuda_bip_allocation_get_owner_v1(
                self, _handle: object, _owner: object, _error: object
            ) -> int:
                return 0

            def cugeo_raster_layout_cuda_enqueue_v1(
                self,
                _prepared: object,
                _descriptor: object,
                _stream: int,
                execution: object,
                _error: object,
            ) -> int:
                with self.state_lock:
                    self.owner_retained = True
                execution._obj.value = 7
                return 0

            def cugeo_raster_cuda_bip_allocation_destroy_v1(
                self, handle: object, _error: object
            ) -> int:
                self.destroy_entered.set()
                self.destroy_calls += 1
                with self.state_lock:
                    if self.owner_retained:
                        return 6
                handle._obj.value = None
                return 0

            def cugeo_raster_layout_cuda_execution_destroy_v1(
                self, handle: object, _error: object
            ) -> int:
                with self.state_lock:
                    self.owner_retained = False
                handle._obj.value = None
                return 0

        for allocation_role in ("source", "destination"):
            with self.subTest(allocation_role=allocation_role):
                self.assertFalse(layout_cuda._OUTSTANDING_EXECUTION_LEASES)
                fake = FakeLibrary()
                info = layout_cuda._CudaBipAllocationInfoV1()
                info.abi_size = ct.sizeof(type(info))
                info.width = info.height = info.bands = 1
                info.device_pointer = 0x80000
                info.row_pitch_bytes = info.row_pitch_alignment_bytes = 1
                info.minimum_extent_bytes = info.requested_bytes = 1
                info.capacity_bytes = info.allocation_high_water_bytes = 1
                allocation = layout_cuda.CudaBipAllocation(
                    ct.c_void_p(5), info, np.dtype("uint8")
                )
                external = FakeCudaArray(
                    cai((1, 1, 1), "|u1", pointer=0x81000)
                )
                source, destination = (
                    (allocation, external)
                    if allocation_role == "source"
                    else (external, allocation)
                )
                prepared = object.__new__(layout_cuda.CudaLayoutCopy)
                prepared._prepared = ct.c_void_p(1)
                prepared._source_shape = prepared.shape = (1, 1, 1)
                prepared.dtype = np.dtype("uint8")
                prepared.context = 0x1234
                registered = threading.Event()
                allow_enqueue = threading.Event()
                close_started = threading.Event()
                executions: list[layout_cuda.CudaLayoutCopyExecution] = []
                enqueue_errors: list[BaseException] = []
                close_errors: list[BaseException] = []
                register = layout_cuda._register_execution_lease

                def blocked_register(*arguments: object) -> object:
                    token = register(*arguments)
                    registered.set()
                    if not allow_enqueue.wait(timeout=5):
                        layout_cuda._release_execution_lease(token)
                        raise TimeoutError("test did not release enqueue")
                    return token

                def enqueue() -> None:
                    try:
                        executions.append(
                            prepared.enqueue(
                                source,


                                out=destination,
                                stream=0x4444,
                            )
                        )
                    except BaseException as error:
                        enqueue_errors.append(error)

                def close() -> None:
                    close_started.set()
                    try:
                        allocation.close()
                    except BaseException as error:
                        close_errors.append(error)

                enqueue_thread = threading.Thread(target=enqueue)
                close_thread = threading.Thread(target=close)
                try:
                    with (
                        mock.patch.object(layout_cuda, "_library", return_value=fake),
                        mock.patch.object(
                            layout_cuda,
                            "_register_execution_lease",
                            side_effect=blocked_register,
                        ),
                    ):
                        enqueue_thread.start()
                        self.assertTrue(registered.wait(timeout=5))
                        close_thread.start()
                        self.assertTrue(close_started.wait(timeout=5))
                        self.assertFalse(fake.destroy_entered.wait(timeout=0.2))
                        self.assertTrue(close_thread.is_alive())
                        allow_enqueue.set()
                        enqueue_thread.join(timeout=5)
                        close_thread.join(timeout=5)
                        self.assertFalse(enqueue_thread.is_alive())
                        self.assertFalse(close_thread.is_alive())
                        self.assertFalse(enqueue_errors)
                        self.assertEqual(len(executions), 1)
                        self.assertEqual(len(close_errors), 1)
                        self.assertIsInstance(close_errors[0], cugeo.raster.CugeoRasterError)
                        self.assertEqual(allocation._allocation.value, 5)
                        self.assertEqual(allocation._pointer, 0x80000)

                        executions[0].close()
                        allocation.close()
                        self.assertFalse(allocation._allocation)
                        self.assertEqual(allocation._pointer, 0)
                        self.assertEqual(
                            fake.destroy_calls,
                            2 if allocation_role == "source" else 1,
                        )
                        self.assertFalse(layout_cuda._OUTSTANDING_EXECUTION_LEASES)
                finally:
                    allow_enqueue.set()
                    enqueue_thread.join(timeout=5)
                    close_thread.join(timeout=5)
                    prepared._prepared = ct.c_void_p()
                    allocation._allocation = ct.c_void_p()

    def test_python_close_failures_preserve_handles_registry_and_retry(self) -> None:
        class FakeLibrary:
            def __init__(self) -> None:
                self.allocation_calls = 0
                self.execution_calls = 0

            def cugeo_raster_cuda_bip_allocation_destroy_v1(self, handle: object, _error: object) -> int:
                self.allocation_calls += 1
                if self.allocation_calls == 1:
                    return 6
                handle._obj.value = None
                return 0

            def cugeo_raster_layout_cuda_execution_destroy_v1(self, handle: object, _error: object) -> int:
                self.execution_calls += 1
                if self.execution_calls == 1:
                    return 6
                handle._obj.value = None
                return 0

        fake = FakeLibrary()
        info = layout_cuda._CudaBipAllocationInfoV1()
        info.abi_size = ct.sizeof(type(info))
        info.width = info.height = info.bands = 1
        info.device_pointer = 0x30000
        info.row_pitch_bytes = info.row_pitch_alignment_bytes = 1
        info.minimum_extent_bytes = info.requested_bytes = info.capacity_bytes = 1
        allocation = layout_cuda.CudaBipAllocation(ct.c_void_p(5), info, np.dtype("uint8"))
        with mock.patch.object(layout_cuda, "_library", return_value=fake):
            with self.assertRaises(cugeo.raster.CugeoRasterError):
                allocation.close()
            self.assertEqual(allocation._allocation.value, 5)
            self.assertEqual(allocation._pointer, 0x30000)
            allocation.close()
        self.assertFalse(allocation._allocation)
        self.assertEqual(allocation._pointer, 0)

        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x31000))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x30000))
        source_view = layout_cuda._raster(source, "source", writable=False)
        destination_view = layout_cuda._raster(
            destination, "destination", writable=True
        )
        token = layout_cuda._register_execution_lease(
            source_view, destination_view, source, destination, 0x4444
        )
        execution = layout_cuda.CudaLayoutCopyExecution(
            ct.c_void_p(7), object(), source, destination, object(), token
        )
        read_alias = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x30000))
        read_view = layout_cuda._raster(read_alias, "source", writable=False)
        scratch = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x32000))
        scratch_view = layout_cuda._raster(scratch, "destination", writable=True)
        with mock.patch.object(layout_cuda, "_library", return_value=fake):
            with self.assertRaises(cugeo.raster.CugeoRasterError):
                execution.close()
            self.assertEqual(execution._execution.value, 7)
            self.assertIn(token, layout_cuda._OUTSTANDING_EXECUTION_LEASES)
            execution.close()
        self.assertFalse(execution._execution)
        self.assertNotIn(token, layout_cuda._OUTSTANDING_EXECUTION_LEASES)
        after_retry = layout_cuda._register_execution_lease(
            read_view, scratch_view, read_alias, scratch, 0x5555
        )
        layout_cuda._release_execution_lease(after_retry)

    def test_native_null_close_retry_repairs_execution_bookkeeping(self) -> None:
        class FakeLibrary:
            @staticmethod
            def cugeo_raster_layout_cuda_execution_destroy_v1(
                handle: object, _error: object
            ) -> int:
                handle._obj.value = None
                return 0

        source = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x41000))
        destination = FakeCudaArray(cai((1, 1, 1), "|u1", pointer=0x42000))
        source_view = layout_cuda._raster(source, "source", writable=False)
        destination_view = layout_cuda._raster(
            destination, "destination", writable=True
        )
        token = layout_cuda._register_execution_lease(
            source_view, destination_view, source, destination, 0x4444
        )
        execution = layout_cuda.CudaLayoutCopyExecution(
            ct.c_void_p(7), object(), source, destination, object(), token
        )
        with mock.patch.object(layout_cuda, "_library", return_value=FakeLibrary()):
            with mock.patch.object(
                layout_cuda, "_check", side_effect=MemoryError("post-close")
            ):
                with self.assertRaisesRegex(MemoryError, "post-close"):
                    execution.close()
            self.assertFalse(execution._execution)
            self.assertFalse(execution._complete)
            self.assertIn(token, layout_cuda._OUTSTANDING_EXECUTION_LEASES)
            execution.close()
        self.assertTrue(execution._complete)
        self.assertNotIn(token, layout_cuda._OUTSTANDING_EXECUTION_LEASES)
        self.assertEqual(execution._owners, ())

    def test_cuda_receipt_keeps_enqueue_and_event_boundaries_distinct(self) -> None:
        value = layout_cuda._LayoutCudaReceiptV1()
        value.source_layout = 2
        value.destination_layout = 6
        value.path = 105
        value.logical_bytes = 120
        value.output_bytes = 120
        value.copy_bytes = 120
        value.layout_conversion_bytes = 120
        value.device_to_device_copy_bytes = 120
        value.enqueue_time_ns = 1700
        value.device_execution_time_ns = 900
        value.device_complete = 1
        receipt = layout_cuda._receipt(value)
        self.assertEqual(receipt.backend, "cuda")
        self.assertEqual(receipt.source_residency, "cuda-device")
        self.assertEqual(receipt.destination_residency, "cuda-device")
        self.assertEqual(receipt.memory_resource, "none")
        self.assertEqual(receipt.host_to_device_transfer_bytes, 0)
        self.assertEqual(receipt.device_to_host_transfer_bytes, 0)
        self.assertEqual(receipt.enqueue_time_ns, 1700)
        self.assertEqual(receipt.device_execution_time_ns, 900)
        self.assertEqual(receipt.path, "cuda-bip-to-bsq-c3")
        value.memory_resource = 1
        self.assertEqual(layout_cuda._receipt(value).memory_resource, "cuda-runtime")

    def test_cuda_unavailable_preparation_is_unsupported_and_keeps_its_code(self) -> None:
        class FakeLibrary:
            def __init__(self, code: int, message: bytes) -> None:
                self.code = code
                self.message = message

            def cugeo_raster_layout_cuda_prepare_v1(
                self, _options: object, _prepared: object, error: object
            ) -> int:
                error._obj.code = self.code
                error._obj.message = self.message
                return self.code

        for code, message, expected, text in (
            (5, b"", cugeo.raster.UnsupportedError, "CUDA layout copy is unavailable"),
            (5, b"native reason", cugeo.raster.UnsupportedError, "native reason"),
            (6, b"native reason", cugeo.raster.CugeoRasterError, "native reason"),
        ):
            with self.subTest(code=code, message=message):
                fake = FakeLibrary(code, message)
                with mock.patch.object(layout_cuda, "_library", return_value=fake):
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        cugeo.raster.cuda.CudaLayoutCopy((2, 2, 3), np.uint8, context=7)
                self.assertIs(type(caught.exception), expected)
                self.assertEqual((caught.exception.code, str(caught.exception)), (code, text))

    def test_feature_off_constructor_reports_unsupported_before_loading_driver(self) -> None:
        if cugeo.raster.diagnostics.capabilities().get("cuda_layout_copy", False):
            self.skipTest("native artifact includes CUDA")
        with self.assertRaisesRegex(cugeo.raster.UnsupportedError, "without CUDA layout copy"):
            cugeo.raster.cuda.CudaLayoutCopy((2, 2, 3), np.uint8)
