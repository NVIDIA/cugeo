# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared host memory and layout operation lifecycles."""

from __future__ import annotations

import ctypes as ct
import operator
import threading
from typing import Any

from .._ffi.errors import CugeoRasterError
from .._ffi.facade import check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _LayoutCopyReceiptV1,
    _PreparedLayoutCopyMemoryV1,
    _PreparedLayoutCopyOptionsV1,
    _PreparedLayoutCopyReceiptV1,
)
from .read_requests import _read_max_workers, _read_memory_budget
from .._core import (
    PreparedLayoutCopyMemory,
    PreparedLayoutCopyPolicy,
    PreparedLayoutCopyReceipt,
    PreparedLayoutCopyResult,
    PreparedLayoutCopyRoute,
    _error,
    _layout_copy_io_value,
    _layout_copy_receipt,
)


_PREPARED_LAYOUT_LIFECYCLE = HandleLifecycle("_prepared", locks=("_lock",))

def _prepared_layout_copy_policy(
    value: str | PreparedLayoutCopyPolicy,
) -> PreparedLayoutCopyPolicy:
    if isinstance(value, PreparedLayoutCopyPolicy):
        return value
    choices = {
        "auto": PreparedLayoutCopyPolicy.AUTO,
        "serial": PreparedLayoutCopyPolicy.SERIAL,
        "require-threaded": PreparedLayoutCopyPolicy.REQUIRE_THREADED,
        "threaded": PreparedLayoutCopyPolicy.REQUIRE_THREADED,
    }
    try:
        return choices[value]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "policy must be 'auto', 'serial', or 'require-threaded'"
        ) from error


def _prepared_layout_copy_options(
    policy: str | PreparedLayoutCopyPolicy,
    max_workers: int,
    parallel_threshold_bytes: int,
    memory_budget_bytes: int,
) -> _PreparedLayoutCopyOptionsV1:
    policy = _prepared_layout_copy_policy(policy)
    max_workers = _read_max_workers(max_workers)
    try:
        threshold = operator.index(parallel_threshold_bytes)
    except TypeError as error:
        raise TypeError("parallel_threshold_bytes must be an integer") from error
    if threshold < 0:
        raise ValueError("parallel_threshold_bytes must be nonnegative")
    if threshold > (1 << 64) - 1:
        raise OverflowError("parallel_threshold_bytes must fit uint64")
    budget = _read_memory_budget(memory_budget_bytes)
    return _PreparedLayoutCopyOptionsV1(
        ct.sizeof(_PreparedLayoutCopyOptionsV1),
        0,
        int(policy),
        max_workers,
        threshold,
        budget,
        (ct.c_uint64 * 4)(),
    )


def _prepared_layout_copy_memory_value(
    native: _PreparedLayoutCopyMemoryV1,
) -> PreparedLayoutCopyMemory:
    return PreparedLayoutCopyMemory(
        route=PreparedLayoutCopyRoute(int(native.route)),
        worker_count=int(native.worker_count),
        worker_thread_count=int(native.worker_thread_count),
        worker_stack_count=int(native.worker_stack_count),
        owner_control_requested_bytes=int(native.owner_control_requested_bytes),
        worker_stack_bytes=int(native.worker_stack_bytes),
        worker_handle_requested_bytes=int(native.worker_handle_requested_bytes),
        shared_control_requested_bytes=int(native.shared_control_requested_bytes),
        queue_requested_bytes=int(native.queue_requested_bytes),
        retained_allocation_count=int(native.retained_allocation_count),
        retained_heap_requested_bytes=int(native.retained_heap_requested_bytes),
        total_retained_host_requested_bytes=int(
            native.total_retained_host_requested_bytes
        ),
        minimum_memory_budget_bytes=int(native.minimum_memory_budget_bytes),
        required_alignment=int(native.required_alignment),
        memory_resource="requested-host-capacity-and-stack-reservations",
        requested_byte_accounting_is_exact=bool(
            native.requested_byte_accounting_is_exact
        ),
        allocator_bytes_are_exact=bool(native.allocator_bytes_are_exact),
        allocator_bytes_are_measured=bool(native.allocator_bytes_are_measured),
    )


class PreparedLayoutCopy:
    """Reusable, synchronously executed host layout-conversion owner.

    The constructor snapshots shape, dtype, stride class, layout, and residency
    from caller-owned template arrays but retains neither array. ``execute``
    accepts new arrays matching that exact snapshot and returns the caller's
    ``out`` object unchanged. Persistent workers are created once and joined by
    ``close``; no worker is spawned and no heap allocation occurs in execute.
    """

    def __init__(
        self,
        source: Any,
        out: Any,
        *,
        policy: str | PreparedLayoutCopyPolicy = PreparedLayoutCopyPolicy.AUTO,
        max_workers: int = 0,
        parallel_threshold_bytes: int = 4 * 1024 * 1024,
        memory_budget_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._lock = threading.RLock()
        self._prepared = ct.c_void_p()
        io = _layout_copy_io_value(source, out)
        native_options = _prepared_layout_copy_options(
            policy, max_workers, parallel_threshold_bytes, memory_budget_bytes
        )
        native_memory = _PreparedLayoutCopyMemoryV1()
        native_memory.abi_size = ct.sizeof(_PreparedLayoutCopyMemoryV1)
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_prepared_layout_copy_host_create_v1(
                    ct.byref(io),
                    ct.byref(native_options),
                    ct.byref(self._prepared),
                    ct.byref(native_memory),
                    ct.byref(error),
                ),
                error,
            )
            self.memory = _prepared_layout_copy_memory_value(native_memory)
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_prepared_layout_copy_host_close_v1,
                self._prepared,
                cleanup_error,
            )
            raise

    @staticmethod
    def memory_info(
        source: Any,
        out: Any,
        *,
        policy: str | PreparedLayoutCopyPolicy = PreparedLayoutCopyPolicy.AUTO,
        max_workers: int = 0,
        parallel_threshold_bytes: int = 4 * 1024 * 1024,
    ) -> PreparedLayoutCopyMemory:
        """Query the exact minimum requested-capacity budget without spawning."""
        io = _layout_copy_io_value(source, out)
        options = _prepared_layout_copy_options(
            policy,
            max_workers,
            parallel_threshold_bytes,
            (1 << 64) - 1,
        )
        native = _PreparedLayoutCopyMemoryV1()
        native.abi_size = ct.sizeof(_PreparedLayoutCopyMemoryV1)
        error = _error()
        _check(
            _lib().cugeo_raster_prepared_layout_copy_host_memory_v1(
                ct.byref(io), ct.byref(options), ct.byref(native), ct.byref(error)
            ),
            error,
        )
        return _prepared_layout_copy_memory_value(native)

    def execute(self, source: Any, out: Any) -> PreparedLayoutCopyResult:
        with self._lock:
            if not self._prepared:
                raise CugeoRasterError("prepared layout copy is closed")
            io = _layout_copy_io_value(
                source, out
            )
            native = _PreparedLayoutCopyReceiptV1()
            native.abi_size = ct.sizeof(_PreparedLayoutCopyReceiptV1)
            native.copy.abi_size = ct.sizeof(_LayoutCopyReceiptV1)
            error = _error()
            _check(
                _lib().cugeo_raster_prepared_layout_copy_host_execute_v1(
                    self._prepared, ct.byref(io), ct.byref(native), ct.byref(error)
                ),
                error,
            )
            receipt = PreparedLayoutCopyReceipt(
                copy=_layout_copy_receipt(native.copy),
                route=PreparedLayoutCopyRoute(int(native.route)),
                worker_count=int(native.worker_count),
                retained_host_requested_bytes=int(
                    native.retained_host_requested_bytes
                ),
                retained_host_high_water_bytes=int(
                    native.retained_host_high_water_bytes
                ),
                execution_allocation_count=int(native.execution_allocation_count),
                execution_allocated_bytes=int(native.execution_allocated_bytes),
                memory_resource="requested-host-capacity-and-stack-reservations",
                requested_byte_accounting_is_exact=bool(
                    native.requested_byte_accounting_is_exact
                ),
                allocator_bytes_are_exact=bool(native.allocator_bytes_are_exact),
                allocator_bytes_are_measured=bool(
                    native.allocator_bytes_are_measured
                ),
            )
            return PreparedLayoutCopyResult(out, receipt)

    def close(self) -> None:
        _PREPARED_LAYOUT_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_prepared_layout_copy_host_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "PreparedLayoutCopy":
        if not self._prepared:
            raise CugeoRasterError("prepared layout copy is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _PREPARED_LAYOUT_LIFECYCLE.finalize(self, _abort)



PreparedLayoutCopy.__module__ = "cugeo.raster._core"
