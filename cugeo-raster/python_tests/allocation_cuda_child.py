# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated on-demand public allocation provider and late CUDA error controls."""

import gc
import json
from pathlib import Path
import sys

if sys.argv[1] == "no-cupy":
    import builtins
    ordinary_import = builtins.__import__
    def unavailable_cupy(name, *args, **kwargs):
        if name.split(".")[0] == "cupy":
            raise ModuleNotFoundError("controlled unavailable CuPy provider")
        return ordinary_import(name, *args, **kwargs)
    builtins.__import__ = unavailable_cupy
else:
    import cupy as cp
import numpy as np
import cugeo.proj
import cugeo.raster
from cugeo.proj import native_library_path
from cugeo.raster._ffi import arrays, cuda_driver
from cugeo.raster._ffi.facade import library
from cugeo.raster.warp import reproject

prefix = Path(sys.prefix).resolve()
assert all(Path(p).resolve().is_relative_to(prefix) for p in
    (cugeo.proj.__file__, cugeo.raster.__file__, native_library_path()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_tests.test_allocating_reproject_gpu import arguments, cases
from python_tests.cuda_stream_gate import StreamGate


def partial():
    resolved = library()
    original = resolved.cugeo_raster_reproject_cuda_enqueue
    checks = []
    for case in cases():
        if case["name"] not in ("planner-full-units", "utm-forward-allocated"):
            continue
        with cp.cuda.Stream(non_blocking=True) as stream:
            pool = cp.cuda.MemoryPool()
            source = cp.asarray(case["source"])
            stream.synchronize()
            def observe_return(*args):
                code = original(*args)
                checks.append((int(code), stream.done))
                return code
            resolved.cugeo_raster_reproject_cuda_enqueue = observe_return
            try:
                with cp.cuda.using_allocator(pool.malloc):
                    try:
                        reproject(source, **arguments(case), stream=stream,
                            return_status=True, return_receipt=True)
                    except cugeo.raster.CugeoRasterError as error:
                        assert error.code == 4, (error.code, str(error))
                    else:
                        raise AssertionError("partial provider failure returned a completed result")
                gc.collect()
                assert pool.used_bytes() == 0
                assert stream.done
                np.testing.assert_array_equal(cp.asnumpy(source), case["source"])
            finally:
                resolved.cugeo_raster_reproject_cuda_enqueue = original
            pool.free_all_blocks()
    assert checks and all(code == 4 and done for code, done in checks), checks
    print(json.dumps(dict(partial_native_returns=checks, completed_receipts=0)))


def late():
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    case = cases()[0]
    with cp.cuda.Stream(non_blocking=True) as producer, cp.cuda.Stream(non_blocking=True) as selected:
        with producer:
            source = cp.asarray(case["source"])
        producer.synchronize()
        with selected:
            warmup = reproject(source, **arguments(case), stream=selected,
                return_status=True, return_receipt=True)
            del warmup
        kernel = cp.RawKernel('extern "C" __global__ void fail_late(unsigned char fail) { if (fail) asm("trap;"); }', "fail_late")
        kernel((1,), (1,), (np.uint8(0),), stream=producer)
        producer.synchronize()
        gate = StreamGate(library(), cuda_driver.driver(), producer,
            context=cuda_driver.current_context(cuda_driver.driver), timeout=2)
        kernel((1,), (1,), (np.uint8(1),), stream=producer)
        class Foreign:
            @property
            def __cuda_array_interface__(self):
                return dict(source.__cuda_array_interface__, stream=producer.ptr)
        print("late CUDA failure queued", flush=True)
        with selected:
            result = reproject(Foreign(), **arguments(case), stream=selected,
                return_status=True, return_receipt=True)
        gate.close()
        raise AssertionError("failed queued work returned a completed receipt: " + str(result.receipt))


def exhausted_native_preparation():
    import ctypes as ct

    provider = ct.CDLL(None)
    provider.cugeo_allocation_live_prepared.argtypes = []
    provider.cugeo_allocation_live_prepared.restype = ct.c_size_t
    checked = 0
    for case in cases():
        if case["name"] not in ("planner-full-units", "utm-forward-allocated"):
            continue
        pool = cp.cuda.MemoryPool()
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(case["source"])
            stream.synchronize()
            with cp.cuda.using_allocator(pool.malloc):
                try:
                    reproject(source, **arguments(case), stream=stream,
                        return_status=True, return_receipt=True)
                except cugeo.raster.CugeoRasterError as error:
                    assert error.code == 8, (error.code, str(error))
                else:
                    raise AssertionError("provider resource error returned a completed result")
            gc.collect()
            assert stream.done and pool.used_bytes() == 0
            assert provider.cugeo_allocation_live_prepared() == 0
            np.testing.assert_array_equal(cp.asnumpy(source), case["source"])
            checked += 1
        pool.free_all_blocks()
    assert checked > 0
    print(json.dumps(dict(native_provider_refusals=checked, refusal_code=8,
        live_prepared=provider.cugeo_allocation_live_prepared(), completed_receipts=0)))


def without_cupy():
    import ctypes as ct
    from contextlib import closing
    import unittest
    from python_tests.test_reproject_cuda_runtime import _CudaArray, _CudaRuntime
    from python_tests.test_allocating_reproject import compare_grid

    case = next(c for c in cases() if c["name"] == "north-up-supplied")
    with closing(_CudaRuntime()) as runtime:
        with closing(_CudaArray(runtime, tuple(case["source_shape"][-2:]), np.uint16,
                source=case["source"][0])) as source:
            try:
                reproject(source, **arguments(case), stream=runtime.ptr)
            except cugeo.raster.UnsupportedError as error:
                assert error.code is None
            else:
                raise AssertionError("allocation silently supplied another provider")
            with closing(_CudaArray(runtime, tuple(case["expected_shape"][-2:]), np.uint16)) as out:
                result = reproject(source, out, **arguments(case), stream=runtime.ptr,
                    return_status=True, return_receipt=True)
                assert result.data is out
                np.testing.assert_array_equal(out.get(), case["pixels"][0])
                compare_grid(unittest.TestCase(), result.transform, case)
                for field, expected in ((result.status, case["status"]),
                                        (result.validity, case["validity"])):
                    interface = field.__cuda_array_interface__
                    values = np.empty(interface["shape"], np.dtype(interface["typestr"]))
                    runtime._check(runtime.lib.cudaMemcpy(ct.c_void_p(values.ctypes.data),
                        ct.c_void_p(interface["data"][0]), values.nbytes, 2), "download completed field")
                    np.testing.assert_array_equal(values, expected)
                assert result.receipt.retained_source_bytes is None
                assert result.receipt.retained_destination_bytes is None
    assert not any(n == "cupy" or n.startswith("cupy.") for n in sys.modules)
    print(json.dumps(dict(unavailable_cupy_refusal="UnsupportedError", native_code=None,
        caller_output_pixels=int(case["pixels"][0].size))))


if __name__ == "__main__":
    {"partial": partial, "late": late, "resource": exhausted_native_preparation,
     "no-cupy": without_cupy}[sys.argv[1]]()
