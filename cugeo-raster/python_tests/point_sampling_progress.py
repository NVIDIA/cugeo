# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real sampling with deterministic managed-retirement pauses."""

import json
from pathlib import Path
import sys
import threading
from unittest import mock

import numpy as np


def check(path, points, indexes, expected, context, capacity):
    import cupy as cp
    import cugeo.raster as raster
    from cugeo.raster._ffi import cuda_driver, retirement
    from cugeo.raster.io._point_sampling import _Execution

    entered = [threading.Event() for _ in range(capacity)]
    release = [threading.Event() for _ in range(capacity)]
    waiting = threading.Event()
    guard = threading.Lock()
    claimed = []
    close, wait_progress = _Execution.close, retirement._Pending.wait_progress

    def delayed_close(owner):
        with guard:
            index = len(claimed)
            claimed.append(owner)
        if index < capacity:
            entered[index].set()
            if not release[index].wait(10):
                raise RuntimeError("retirement pause not released")
        return close(owner)

    def observed_wait(owner, epoch):
        waiting.set()
        return wait_progress(owner, epoch)

    readers, outputs = [], []
    controller = threading.Thread(target=lambda: release[0].set() if waiting.wait(10) else None)
    with mock.patch.object(_Execution, "close", delayed_close), \
            mock.patch.object(retirement._Pending, "wait_progress", observed_wait):
        try:
            for index in range(capacity):
                reader = raster.open(path)
                readers.append(reader)
                with cp.cuda.Stream(non_blocking=True) as stream:
                    xy = cp.asarray(points)
                    outputs.append(reader.sample(xy, indexes=indexes, stream=stream))
                if not entered[index].wait(5):
                    raise AssertionError("managed retirement did not reach pause")
            controller.start()
            reader = raster.open(path)
            readers.append(reader)
            with cp.cuda.Stream(non_blocking=True) as stream:
                xy = cp.asarray(points)
                output = reader.sample(xy, indexes=indexes, stream=stream)
                stream.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(output), expected)
            if not waiting.is_set():
                raise AssertionError("constrained pool did not exercise managed progress")
        finally:
            waiting.set()
            for event in release:
                event.set()
            if controller.ident is not None:
                controller.join(5)
            for reader in readers:
                reader.close()
        for output in outputs:
            np.testing.assert_array_equal(cp.asnumpy(output), expected)

    publishing, publish, waiting = threading.Event(), threading.Event(), threading.Event()
    retire = retirement.retire_operation
    results, failures = [], []

    def pause_publication(*args, **kwargs):
        if threading.current_thread().name == "first-sampling":
            publishing.set()
            if not publish.wait(10):
                raise RuntimeError("publication pause not released")
        return retire(*args, **kwargs)

    def sample():
        try:
            with cuda_driver.CudaContext(context, cuda_driver.driver), \
                    cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as reader:
                xy = cp.asarray(points)
                output = reader.sample(xy, indexes=indexes, stream=stream)
                stream.synchronize()
                results.append(cp.asnumpy(output))
        except BaseException as error:
            failures.append(error)

    # One caller can fill both JPEG2000 banks with a multi-operation retirement
    # pause; the single-slot TIFF route isolates the pre-publication race.
    if capacity == 1:
        first = threading.Thread(target=sample, name="first-sampling")
        second = threading.Thread(target=sample, name="second-sampling")
        with mock.patch.object(retirement, "retire_operation", pause_publication), \
                mock.patch.object(retirement._Pending, "wait_progress", observed_wait):
            try:
                first.start()
                if not publishing.wait(5):
                    raise AssertionError("submission did not reach publication pause")
                second.start()
                if not waiting.wait(5):
                    raise AssertionError("other thread missed unpublished managed admission")
            finally:
                publish.set()
                first.join(10)
                if second.ident is not None:
                    second.join(10)
        if first.is_alive() or second.is_alive():
            raise AssertionError("threaded ordinary sampling did not finish")
        if failures:
            raise failures[0]
        for result in results:
            np.testing.assert_array_equal(result, expected)
        if len(results) != 2:
            raise AssertionError("threaded sampling did not produce both outputs")


def main():
    import cupy as cp
    import cugeo.raster as raster
    from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
    from cugeo.raster.io import nvtiff
    from cugeo.raster.io.jpeg2000 import _current_cuda_context

    root, kind = Path(sys.argv[1]), sys.argv[2]
    manifest = json.loads((root / "manifest.json").read_text())
    initialization = cp.empty(1, dtype=cp.uint8)
    context = _current_cuda_context()
    resources = [MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=cp.cuda.runtime.getDevice(),
        capacity_bytes=capacity, record_capacity=256, residency=residency)
        for residency, capacity in (("cuda-device", 512 << 20), ("pinned-host", 64 << 20))]
    if kind == "tiff":
        nvtiff.configure_default_pool(device_resource=resources[0], pinned_resource=resources[1], slots=1)
        names, capacity = ("strips", "tiles"), 1
        shutdown = nvtiff.shutdown_default_pool
    else:
        Jpeg2000Pool.configure_default(context=context, device_resource=resources[0],
            pinned_resource=resources[1], decoder_lanes=1)
        names, capacity = ("jp2_short",), 2
        shutdown = Jpeg2000Pool.shutdown_default
    try:
        for name in names:
            case = next(case for case in manifest["cases"] if case["name"] == name)
            prefix = case["inputs"][1]["prefix"]
            points = np.load(root / (prefix + "-xy.npy"), allow_pickle=False)[:1]
            expected = np.load(root / (prefix + "-expected.npy"), allow_pickle=False)[:1]
            check(root / case["path"], points, case["indexes"], expected, context, capacity)
    finally:
        shutdown()
        for resource in resources:
            resource.close()


if __name__ == "__main__":
    main()
