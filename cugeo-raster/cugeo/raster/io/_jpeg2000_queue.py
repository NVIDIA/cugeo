# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One host controller for bounded, independent prepared JPEG2000 reads."""

from __future__ import annotations


from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes as ct
import os
import threading
import time
from functools import wraps
from typing import Any, Callable, Iterable

from .. import _core
from .._ffi.lifecycle import require_creator_process


def decode_jobs(jobs: Iterable[Any], pending: list[Any],
                submit: Callable[[int, Any, bool], Any],
                completed: Callable[[Any, dict[str, Any]], None], *,
                observe: Callable[[Any], dict[str, Any]] | None = None,
                ready: Callable[[Any], bool] | None = None,
                close: Callable[[Any], None] | None = None,
                retain_tail: bool = False) -> tuple[tuple[Any, Any], ...]:
    """Reuse staging after observation; optionally transfer the submitted tail.

    Every job is submitted before return. A retained tail contains (job, owner)
    pairs still owned by pending; its controller must observe and close them.
    Failed cleanup keeps an owner in pending for the controller's close retry.
    """
    from ._reader_cuda import _wait_and_close_execution

    observe = _wait_and_close_execution if observe is None else observe
    ready = (lambda owner: owner.query()) if ready is None else ready
    close = (lambda owner: owner.close()) if close is None else close
    active: dict[int, Any] = {}

    def retire(index: int) -> None:
        receipt = observe(pending[index])
        pending[index] = None
        completed(active.pop(index), receipt)

    try:
        for job in jobs:
            while True:
                index = next((i for i, value in enumerate(pending) if value is None), None)
                if index is None:
                    index = next((i for i in active if ready(pending[i])), next(iter(active)))
                    retire(index)
                execution = submit(index, job, not active)
                if execution is not None:
                    pending[index] = execution
                    active[index] = job
                    break
                # A shared native pool can have fewer free states than this
                # controller has streams. Retire our claims before waiting.
                retire(next(iter(active)))
        if retain_tail:
            return tuple((active[index], pending[index]) for index in active)
        for index in list(active):
            retire(index)
        return ()
    except BaseException as error:
        for index, execution in enumerate(pending):
            if execution is not None:
                try:
                    close(execution)
                    pending[index] = None
                except BaseException as cleanup:
                    error.add_note(f"JPEG2000 execution cleanup failed: {cleanup}")
        raise


def accumulate(facts: dict[str, Any], receipt: dict[str, Any]) -> None:
    from ._jpeg2000_partition import _SHARED_SCRATCH_FIELDS, _TRANSFER_FIELDS

    for name in _SHARED_SCRATCH_FIELDS | _TRANSFER_FIELDS:
        value = receipt.get(name)
        if value is None or (name in facts and facts[name] is None):
            facts[name] = None
        elif name in _SHARED_SCRATCH_FIELDS:
            facts[name] = max(facts.get(name, 0), int(value))
        else:
            facts[name] = facts.get(name, 0) + int(value)


def _pending_serialized(method: Any) -> Any:
    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_creator_process(self._creator_pid, "dataset read")
        with self._lifecycle_lock:
            return method(self, *args, **kwargs)
    return call


class DatasetReadPending:
    """Submitted native-resolution band read retaining output and queue owners.

    ``complete`` returns the caller's output and its receipt.
    ``close`` observes completion before releasing owners. The borrowed CUDA
    context must outlive the queue's catalog, readers, and pending owners; the
    producer stream must outlive this pending owner. Errors surface
    through query, complete, and close; no cancellation is performed.
    """

    def __init__(self, future: Future, group: QueueGroup) -> None:
        self._lifecycle_lock = threading.RLock()
        self._future = future
        self._group = group
        self._creator_pid = os.getpid()

    @property
    def closed(self) -> bool:
        return self._group is None

    def _require_open(self) -> None:
        require_creator_process(self._creator_pid, "dataset read")
        if self.closed:
            raise ValueError("DatasetReadPending is closed")

    @_pending_serialized
    def query(self) -> bool:
        self._require_open()
        if not self._future.done():
            return False
        self._future.result()
        return True

    @_pending_serialized
    def complete(self) -> tuple[Any, Any]:
        self._require_open()
        return self._future.result()

    @_pending_serialized
    def close(self) -> None:
        require_creator_process(self._creator_pid, "dataset read")
        if self.closed:
            return
        failure = None
        try:
            self._future.result()
        except BaseException as error:
            failure = error
        try:
            self._group.release()
        except BaseException as cleanup:
            if failure is not None:
                failure.add_note(f"JPEG2000 queue close failed: {cleanup}")
                raise failure
            raise
        self._group = None
        self._future = None
        if failure is not None:
            raise failure

    def __enter__(self) -> DatasetReadPending:
        self._require_open()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        if getattr(self, "_group", None) is not None:
            try:
                self.close()
            except BaseException:
                if not self.closed:
                    _abort()


class QueueGroup:
    """Shared by a SAFE catalog, its band readers, and their pending reads."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._references = 1
        self._queues: dict[Any, Any] = {}
        self._creator_pid = os.getpid()

    def retain(self) -> QueueGroup:
        require_creator_process(self._creator_pid, "JPEG2000 queue")
        with self._lock:
            self._references += 1
        return self

    def release(self) -> None:
        require_creator_process(self._creator_pid, "JPEG2000 queue")
        with self._lock:
            if self._references == 1:
                for queue in self._queues.values():
                    queue.close()
                self._queues.clear()
            self._references -= 1

    def retire(self, source: Any) -> None:
        require_creator_process(self._creator_pid, "JPEG2000 queue")
        with self._lock:
            for queue in self._queues.values():
                queue.retire(source)

    def submit(self, source: Any, out: Any, stream: Any, slots: int | str,
               pool: Any, maximum: int, description: Any) -> DatasetReadPending | None:
        from . import jpeg2000
        from .._jpeg2000_pool import Jpeg2000Pool

        require_creator_process(self._creator_pid, "JPEG2000 queue")
        if pool is not None:
            if not isinstance(pool, Jpeg2000Pool):
                raise TypeError("pool must be a Jpeg2000Pool")
            pool._require_creator_process()
            with pool._lifecycle_lock:
                pool._require_open()
        context = jpeg2000._current_cuda_context()
        key = (context, pool, slots)
        with self._lock:
            for cached, owner in list(self._queues.items()):
                if cached[1] is not None and cached[1].closed and owner.idle():
                    owner.close()
                    del self._queues[cached]
            queue = self._queues.get(key)
            if queue is not None and queue._failed:
                queue.close()
                del self._queues[key]
                queue = None
            if queue is None:
                queue = _TileQueue(context, slots, pool, self)
                self._queues[key] = queue
            future = queue.submit(source, out, stream, maximum, description)
            if future is None:
                return None
            return DatasetReadPending(future, self.retain())

    def _publish(self, future: Future, result: Any = None,
                 error: BaseException | None = None) -> None:
        require_creator_process(self._creator_pid, "JPEG2000 queue")
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)


class _TileQueue:
    def __init__(self, context: int, slots: int | str, pool: Any,
                 group: QueueGroup) -> None:
        from .._jpeg2000_pool import Jpeg2000Pool, _pool_reference

        self.context = context
        self.requested_slots = slots
        self.pool = Jpeg2000Pool._lookup_default_wait() if pool is None else _pool_reference(pool)
        capacity = self.pool.info().state_capacity
        self.count = capacity if slots == "auto" else slots
        if not 1 <= self.count <= capacity:
            self.pool.close()
            raise ValueError("decoder_slots exceeds the selected pool's state capacity")
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cugeo-jpeg2000")
        self._streams: list[Any] = []
        self._fences: list[Any] = []
        self._prepared: dict[Any, list[Any]] = {}
        self._retired: set[Any] = set()
        self._cleanup_scheduled = False
        self._inbox: deque[Any] = deque()
        self._live: list[Any] = []
        self._pending: list[Any] = [None] * self.count
        self._conversion_scratch = [0] * self.count
        self._conversion_peak = 0
        self._conversion_allocations = 0
        self._running = False
        self._failed = False
        self._failure: BaseException | None = None
        self._group = group

    def idle(self) -> bool:
        with self._lock:
            return not self._live

    def _fail(self, error: BaseException) -> BaseException:
        with self._lock:
            if self._failure is not None:
                if error is not self._failure:
                    self._failure.add_note(f"JPEG2000 queue cleanup failed: {error}")
            else:
                if getattr(error, "code", None) is None:
                    from .._ffi.errors import ErrorCode
                    failure = _core.CugeoRasterError("JPEG2000 queue execution or cleanup failed")
                    failure.code = ErrorCode.INTERNAL_ERROR
                    failure.__cause__ = error
                    error = failure
                self._failure = error
            self._failed = True
            failures, seen = [error, self._failure], set()
            while failures:
                failure = failures.pop()
                if failure is not None and id(failure) not in seen:
                    seen.add(id(failure))
                    failures.extend((failure.__cause__, failure.__context__))
                    # Chained tracebacks can retain the worker's accepted requests.
                    failure.with_traceback(None)
            return self._failure

    def _drain_producers(self, request: Any) -> None:
        while request["fences"]:
            fence = request["fences"][0]
            fence.wait()
            fence.close()
            request["fences"].pop(0)
            self._fences.remove(fence)

    def submit(self, source: Any, out: Any, stream: Any, maximum: int,
               description: Any) -> Future | None:
        from . import jpeg2000
        from ._jpeg2000_partition import _native_tile_jobs
        from .._ffi.cuda_driver import RecordedCudaEvent

        started = time.perf_counter_ns()
        raster, interface = description
        stream_value, stream = _core._cuda_stream(stream, "asynchronous band read")
        with self._lock:
            if self._failed:
                raise self._failure
            if len(self._live) >= self.count:
                return None
        fences = []
        key = (source, maximum)
        try:
            while len(self._streams) < self.count:
                self._streams.append(jpeg2000._ManagedCudaStream(self.context))
            with self._lock:
                if key not in self._prepared:
                    self._prepared[key] = []
                preparations = self._prepared[key]
            while len(preparations) < self.count:
                prepared = source.prepare_device(
                    context=self.context, stream=self._streams[len(preparations)],
                    pool=self.pool, max_compressed_bytes=maximum)
                with self._lock:
                    preparations.append(prepared)
            producer = _core._cuda_array_producer_stream(interface, "out")
            for value in {stream_value, producer} - {None}:
                fence = RecordedCudaEvent(self.context, value, _core._lib)
                fences.append(fence)
                self._fences.append(fence)
        except BaseException as error:
            for fence in fences:
                try:
                    fence.close()
                    self._fences.remove(fence)
                except BaseException as cleanup:
                    self._fail(cleanup)
                    error.add_note(f"JPEG2000 producer cleanup failed: {cleanup}")
            with self._lock:
                if key in self._prepared and not self._prepared[key]:
                    del self._prepared[key]
            raise
        with self._lock:
            if self._failed:
                raise self._failure
            windows = _native_tile_jobs(source.info)
            request = dict(future=Future(), out=out, interface=interface, raster=raster,
                stream_owner=stream, prepared=preparations, fences=fences,
                jobs=iter(windows), remaining=len(windows), total=len(windows),
                facts={}, started=started,
                info=source.info)
            self._live.append(request)
            self._inbox.append(request)
            if not self._running:
                self._running = True
                try:
                    self._executor.submit(self._run)
                except BaseException as error:
                    self._fail(error)
                    self._live.remove(request)
                    self._inbox.remove(request)
                    self._running = False
                    raise
            return request["future"]

    def _finish(self, request: Any, receipt: dict[str, Any]) -> None:
        accumulate(request["facts"], receipt)
        for key in ("conversion_bytes", "decoded_bytes"):
            request["facts"][key] = request["facts"].get(key, 0) + receipt.get(key,
                receipt.get("logical_output_bytes", 0) if key == "decoded_bytes" else 0)
        request["facts"]["wait_count"] = request["facts"].get("wait_count", 0) + receipt.get("wait_count", 1)
        request["remaining"] -= 1
        if request["remaining"]:
            return
        from ._reader_cuda import _DeviceRoute, _device_read_receipt
        from ._types import OverviewPolicy, Resampling
        import numpy as np

        info = request["info"]
        facts = request["facts"]
        facts.update(window=(0, 0, info.width, info.height),
            partition_count=self.count, retained_compressed_bytes=receipt.get("retained_compressed_bytes"),
            storage_read_bytes=None, output_allocation_calls=0,
            intermediate_device_capacity_bytes=self._conversion_peak,
            intermediate_device_allocation_count=self._conversion_allocations,
            scratch_accounting_scope="shared-resource-cumulative-through-observation",
            allocator_calls_may_block_host=True, allocator_calls_may_synchronize_device=True)
        route = _DeviceRoute("direct-nvjpeg2000-queued", "nvjpeg2000", "native-jpeg2000",
            "direct-nvjpeg2000", True, 0, (info.height, info.width), False)
        result = _device_read_receipt(facts, route, request["raster"],
            tuple(request["interface"]["shape"]), np.dtype(request["interface"]["typestr"]).itemsize,
            (1,), facts["window"], 0, Resampling.nearest, OverviewPolicy.BASE,
            self.requested_slots, request["started"])
        with self._lock:
            self._live = [item for item in self._live if item is not request]
        self._group._publish(request["future"], (request["out"], result))
        self._retire_ready()

    def retire(self, source: Any) -> None:
        with self._lock:
            self._retired.add(source)
            if not self._running and not self._cleanup_scheduled:
                self._cleanup_scheduled = True
                self._executor.submit(self._cleanup)

    def _cleanup(self) -> None:
        try:
            with self._lock:
                self._retire_ready()
                self._cleanup_scheduled = False
        except BaseException as error:
            self._fail(error)
            raise

    def _retire_ready(self) -> None:
        from . import jpeg2000

        if self._failed or not self._retired:
            return
        with self._lock, jpeg2000._CudaContext(self.context):
            for key, preparations in list(self._prepared.items()):
                if key[0] in self._retired and not any(
                    request["prepared"] is preparations for request in self._live
                ):
                    for owner in preparations:
                        owner.close()
                    del self._prepared[key]
            self._retired.intersection_update(key[0] for key in self._prepared)

    def _run(self) -> None:
        from . import jpeg2000
        from ._jpeg2000_partition import _CudaPartitionView
        from ._reader_cuda import _wait_and_close_execution

        active: dict[int, Any] = {}
        current = None

        def retire(index: int) -> None:
            receipt = _wait_and_close_execution(self._pending[index])
            self._pending[index] = None
            self._conversion_scratch[index] = 0
            self._finish(active.pop(index), receipt)

        try:
            with jpeg2000._CudaContext(self.context):
                while True:
                    if current is None:
                        with self._lock:
                            current = self._inbox.popleft() if self._inbox else None
                            if current is None and not active:
                                self._running = False
                                return
                        if current is not None:
                            self._drain_producers(current)
                    if current is None:
                        retire(next(iter(active)))
                        continue
                    window = next(current["jobs"], None)
                    if window is None:
                        current = None
                        continue
                    while True:
                        index = next((i for i, value in enumerate(self._pending) if value is None), None)
                        if index is None:
                            index = next((i for i in active if self._pending[i].query()), next(iter(active)))
                            retire(index)
                        stream = self._streams[index]
                        view = _CudaPartitionView(current["out"], current["interface"], stream.ptr, window)
                        import numpy as np
                        conversion = np.dtype(current["interface"]["typestr"]) != np.dtype(current["info"].dtype.value)
                        target = view
                        if conversion:
                            import cupy as cp
                            from ._reader_cuda import _AllocatedReadOutput
                            with cp.cuda.ExternalStream(stream.ptr):
                                sampled = cp.empty((window[3], window[2]), dtype=current["info"].dtype.value)
                            self._conversion_allocations += 1
                            self._conversion_scratch[index] = sampled.data.mem.size
                            self._conversion_peak = max(self._conversion_peak, sum(self._conversion_scratch))
                            target = _AllocatedReadOutput(sampled, stream)
                        execution = current["prepared"][index].read_device_into(
                            target, window=_core.Window(*window), stream=stream, wait_for_slot=not active)
                        if execution is not None:
                            self._pending[index] = execution
                            if conversion:
                                from ._reader_cuda import _DeviceRoute
                                from ._pixels_cuda import finish_read
                                raw = _DeviceRoute("direct-nvjpeg2000-queued", "nvjpeg2000", "native-jpeg2000",
                                    "direct-nvjpeg2000", True, 0, (window[3], window[2]), False,
                                    execution=execution)
                                self._pending[index] = finish_read(raw, sampled, view, specs=(), mask_inputs=(),
                                    cover=None, native_host=0, indexes=(1,), fills=(), mode=0,
                                    stream=stream, producer_stream=stream, context=self.context,
                                    memory_budget_bytes=ct.c_size_t(-1).value)
                            active[index] = current
                            break
                        retire(next(iter(active)))
        except BaseException as error:
            error = self._fail(error)
            drained = True
            try:
                with jpeg2000._CudaContext(self.context):
                    for index, execution in enumerate(self._pending):
                        if execution is not None:
                            try:
                                execution.close()
                                self._pending[index] = None
                            except BaseException as cleanup:
                                drained = False
                                error.add_note(f"JPEG2000 queue cleanup failed: {cleanup}")
            except BaseException as cleanup:
                drained = False
                error.add_note(f"JPEG2000 queue context cleanup failed: {cleanup}")
            with self._lock:
                requests = list(self._live)
            for request in requests:
                try:
                    self._drain_producers(request)
                except BaseException as cleanup:
                    drained = False
                    error.add_note(f"JPEG2000 producer cleanup failed: {cleanup}")
            with self._lock:
                self._inbox.clear()
                self._running = False
                if drained:
                    self._live.clear()
            active.clear()
            current = execution = None
            error = error.with_traceback(None)
            for request in requests:
                self._group._publish(request["future"], error=error)

    def close(self) -> None:
        try:
            self._executor.shutdown(wait=True)
            self._close_resources()
        except BaseException as error:
            raise self._fail(error)

    def _close_resources(self) -> None:
        from . import jpeg2000

        with jpeg2000._CudaContext(self.context):
            for request in self._live:
                self._drain_producers(request)
            for fence in list(self._fences):
                fence.close()
                self._fences.remove(fence)
            for index, execution in enumerate(self._pending):
                if execution is not None:
                    execution.close()
                    self._pending[index] = None
            for preparations in self._prepared.values():
                for owner in preparations:
                    owner.close()
            for stream in self._streams:
                stream.close()
            self.pool.close()
            self._prepared.clear()
            self._streams.clear()
            self._retired.clear()
            self._live.clear()
