# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge GPU coverage through the direct runner; exact GDAL 3.8.4 fixture bytes."""

from affine import Affine

import ctypes as ct
import gc
import os
from pathlib import Path
import sys
import signal
import threading
import weakref
import unittest

from cugeo.raster import _core
from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
from cugeo.raster.io.jpeg2000 import Jpeg2000Source


class Destination:
    def __init__(self, pointer):
        self.__cuda_array_interface__ = {
            "version": 3, "shape": (4, 98, 130), "typestr": "|u1",
            "data": (pointer, False), "strides": (1, 520, 4), "stream": None,
        }


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JPEG2000_RESOURCES_GPU") == "1",
                     "requires explicit GPU admission and the nvjpeg2k build")
class Jpeg2000ResourceGpuTests(unittest.TestCase):
    def test_one_shot_supplied_resources_preserve_pixels_policy_and_ownership(self):
        self._exercise("policy")

    def test_one_shot_retains_resource_owners_until_execution_close(self):
        self._exercise("oneshot")

    def test_early_prepared_close_retains_resource_owners_until_execution_close(self):
        self._exercise("prepared")

    def test_inherited_resources_reject_before_lifecycle_locks(self):
        self._exercise("fork")

    def test_snapshot_limits_preserve_scalar_and_affine_error_contracts(self):
        self._exercise("snapshot")

    def _exercise(self, mode):
        runtime = ct.CDLL("libcudart.so")
        driver = ct.CDLL("libcuda.so.1")
        signatures = {
            "cudaSetDevice": [ct.c_int],
            "cudaFree": [ct.c_void_p],
            "cudaMalloc": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cudaStreamCreateWithFlags": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cudaStreamDestroy": [ct.c_void_p],
            "cudaStreamSynchronize": [ct.c_void_p],
            "cudaMemcpy": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int],
            "cudaRuntimeGetVersion": [ct.POINTER(ct.c_int)],
        }
        for name, args in signatures.items():
            getattr(runtime, name).argtypes = args
            getattr(runtime, name).restype = ct.c_int
        driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        driver.cuCtxGetCurrent.restype = ct.c_int
        version = ct.c_int()
        self.assertEqual(runtime.cudaRuntimeGetVersion(ct.byref(version)), 0)
        if version.value < 13000:
            self.skipTest("Python pinned-host CUDA pools require CUDA 13 or newer")
        self.assertEqual(runtime.cudaSetDevice(0), 0)
        self.assertEqual(runtime.cudaFree(None), 0)
        context, stream, output = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
        self.assertEqual(driver.cuCtxGetCurrent(ct.byref(context)), 0)
        self.assertTrue(context.value)
        self.assertEqual(runtime.cudaStreamCreateWithFlags(ct.byref(stream), 1), 0)
        fixture = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        expected = fixture.with_suffix(".oracle.bip").read_bytes()
        try:
            self.assertEqual(runtime.cudaMalloc(ct.byref(output), len(expected)), 0)
            destination = Destination(output.value)
            policies = ((None, None), (64 << 20, None), (None, 4 << 20), (64 << 20, 4 << 20))
            for device_limit, pinned_limit in policies if mode == "policy" else ((None, None),):
                with self.subTest(device=device_limit, pinned=pinned_limit):
                    device = MemoryResource.cuda_async_pool(cuda_context=context.value,
                        device_ordinal=0, capacity_bytes=64 << 20, record_capacity=64)
                    pinned = None
                    execution = prepared = pool = None
                    try:
                        pinned = MemoryResource.cuda_async_pool(cuda_context=context.value,
                            device_ordinal=0, capacity_bytes=4 << 20, record_capacity=64,
                            residency="pinned-host")
                        pool = Jpeg2000Pool.create(context=context.value, device_resource=device,
                            pinned_resource=pinned, decoder_lanes=2)
                        with Jpeg2000Source(fixture) as source:
                            arguments = dict(context=context.value, stream=stream.value,
                                max_compressed_bytes=1 << 20,
                                device_scratch_bytes=device_limit, pinned_scratch_bytes=pinned_limit,
                                device_resource=device, pinned_resource=pinned, pool=pool)
                            if mode == "snapshot":
                                for resources in ({}, {"device_resource": device, "pinned_resource": pinned}):
                                    with self.assertRaises(_core.CugeoRasterError) as scalar:
                                        source.prepare_device(context=context.value, stream=stream.value,
                                                              max_compressed_bytes=1, pool=pool if resources else None, **resources)
                                    self.assertEqual(scalar.exception.code, 2)
                                del resources
                                with self.assertRaises(_core.CugeoRasterError) as affine:
                                    source.prepare_affine_device(context=context.value, stream=stream.value,
                                        max_compressed_bytes=1, destination_shape=(98, 130),
                                        destination_to_source=Affine.from_gdal(*(1, 0, 0, 0, 1, 0)))
                                self.assertEqual(affine.exception.code, 3)
                                continue
                            if mode == "fork":
                                self._fork_rejection(source, arguments, device, pinned)
                                continue
                            if mode == "prepared" or mode == "policy":
                                prepared = source.prepare_device(**arguments)
                                if mode == "policy":
                                    self._resource_receipt(prepared.explain(), device_limit, pinned_limit)
                                if mode == "prepared":
                                    execution = prepared.read_device_into(destination)
                                    prepared.close()
                                else:
                                    prepared.close()
                                    execution = source.read_device_into(destination, **arguments)
                            else:
                                execution = source.read_device_into(destination, **arguments)
                            del arguments
                        pool.close()
                        with self.assertRaises(_core.CugeoRasterError) as retained:
                            device.close()
                        self.assertEqual(retained.exception.code, 3)
                        owners = (weakref.ref(device), weakref.ref(pinned))
                        if mode != "policy":
                            del device, pinned
                            device = pinned = None
                            gc.collect()
                            self.assertTrue(all(owner() is not None for owner in owners),
                                "execution must retain resource owners after prepared close")
                        execution.wait()
                        actual = ct.create_string_buffer(len(expected))
                        self.assertEqual(runtime.cudaMemcpy(actual, output, len(expected), 2), 0)
                        self.assertEqual(actual.raw, expected)
                        facts = execution.explain()
                        self.assertEqual(facts["device_scratch_capacity_bytes"], 64 << 20)
                        self.assertEqual(facts["pinned_scratch_capacity_bytes"], 4 << 20)
                        self.assertEqual(facts["requested_device_scratch_capacity_bytes"], device_limit)
                        self.assertEqual(facts["requested_pinned_scratch_capacity_bytes"], pinned_limit)
                        self._resource_receipt(facts, device_limit, pinned_limit)
                        self.assertGreater(owners[0]().info().successful_allocations, 0)
                        self.assertGreater(owners[1]().info().successful_allocations, 0)
                        execution.close()
                        if mode != "policy":
                            gc.collect()
                            self.assertTrue(all(owner() is None for owner in owners),
                                "successful last close must release resource owners")
                    finally:
                        if execution is not None:
                            execution.close()
                        if prepared is not None:
                            prepared.close()
                        if pool is not None:
                            pool.close()
                        self.assertEqual(runtime.cudaStreamSynchronize(None), 0)
                        if pinned is not None:
                            pinned.close()
                        if device is not None:
                            device.close()
        finally:
            if output:
                self.assertEqual(runtime.cudaFree(output), 0)
            self.assertEqual(runtime.cudaStreamDestroy(stream), 0)

    def _resource_receipt(self, facts, device_limit, pinned_limit):
        # Receipts expose effective shared-provider facts, not per-query attribution.
        self.assertEqual(facts["allocator_api"], {
            "device": "memory-resource/cuda-async-pool",
            "pinned": "memory-resource/cuda-async-pool"})
        self.assertEqual(facts["scratch_accounting_scope"],
                         "shared-resource-cumulative-through-observation")
        self.assertEqual(facts["device_scratch_capacity_bytes"], 64 << 20)
        self.assertEqual(facts["pinned_scratch_capacity_bytes"], 4 << 20)
        self.assertEqual(facts["requested_device_scratch_capacity_bytes"], device_limit)
        self.assertEqual(facts["requested_pinned_scratch_capacity_bytes"], pinned_limit)

    def _fork_rejection(self, source, arguments, device, pinned):
        held, release = threading.Event(), threading.Event()
        def hold():
            with device._lifecycle_lock, pinned._lifecycle_lock:
                held.set()
                release.wait(10)
        holder = threading.Thread(target=hold)
        holder.start()
        held.wait()
        child = -1
        try:
            child = os.fork()
            if child == 0:
                signal.signal(signal.SIGALRM, lambda *_: os._exit(97))
                signal.alarm(5)
                try:
                    # The inherited wrappers must reject without any native call.
                    original = _core._lib
                    def forbidden():
                        os._exit(98)
                    _core._lib = forbidden
                    for action in (lambda: source.prepare_device(**arguments),
                                   device.info, pinned.info, device.rmm_info, device.close):
                        try:
                            action()
                        except _core.CugeoRasterError as error:
                            if error.code != 1:
                                os._exit(99)
                        else:
                            os._exit(100)
                    _core._lib = original
                    # Adoption queries the native authority, whose PID guard is CPU-only.
                    for owner in (device, pinned):
                        try:
                            adopted = MemoryResource(ct.c_void_p(owner._handle.value))
                        except _core.CugeoRasterError as error:
                            if error.code != 1:
                                os._exit(101)
                        else:
                            os._exit(102)
                    os._exit(0)
                except BaseException:
                    os._exit(103)
            self.assertGreater(child, 0)
        finally:
            release.set()
            holder.join()
        _, status = os.waitpid(child, 0)
        self.assertTrue(os.WIFEXITED(status))
        self.assertEqual(os.WEXITSTATUS(status), 0,
                         "inherited native provenance must reject before locks or CUDA")


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Jpeg2000ResourceGpuTests))
    if result.skipped:
        print("SKIP " + "; ".join(reason for _, reason in result.skipped))
        sys.exit(77)
    sys.exit(0 if result.wasSuccessful() else 1)
