# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TIFF sources, read-many plans and read cancellation."""

from __future__ import annotations

import ctypes as ct
import operator
import os
import threading
from typing import Any, Sequence

from .._ffi.arrays import (
    _cuda_interface,
    _cuda_stream,
    _raster,
    _require_cuda_array_ready,
)
from .._ffi.errors import (
    UnsupportedError, native_failure, close_preserving_primary,
    operation_context, DatasetIOShapeError,
)
from .._ffi.facade import capabilities, check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _Error,
    _DTYPES,
    _NativeRasterV1,
    _ReadBatchPlanInfoV1,
    _ReadBatchReceiptV1,
    _ScalarReadReceipt,
    _ReadPolicyV1,
    _ReadRequestSpecV1,
    _ReadRequestV1,
    _ReadResultV1,
    _ReadWorkerDecisionV1,
    _Window,
)
from .._core import (
    ReadBackendPolicy,
    ReadBatch,
    ReadBatchCompletion,
    ReadBatchError,
    ReadBatchPlanInfo,
    ReadPolicy,
    ReadRequest,
    ReadWorkerDecision,
    RpcModel,
    Window,
    _error,
    _json_call,
)
from .codec_handles import NvImageCodecExecution, NvTiffExecution, NvTiffPrepared
from ..windows import _integer_window

from .read_requests import (
    _ReadSchema,
    _allocate_read_output,
    _allocated_read_schema,
    _as_window,
    _infer_read_layout,
    _native_read_raster,
    _normalize_read_requests,
    _planned_read_pointer,
    _planned_read_validator,
    _read_image_info,
    _read_layouts,
    _read_plan_info,
    _read_receipt,
    _read_result,
    _read_spec,
    _read_window_abi,
    _read_worker_decision,
    _resolve_read_policy,
)


_READ_PLAN_LIFECYCLE = HandleLifecycle("_handle", locks=("_execution_lock",))
_READ_CANCELLATION_LIFECYCLE = HandleLifecycle("_handle")
_RASTER_SOURCE_LIFECYCLE = HandleLifecycle("_source")


class ReadBatchPlan:
    """Immutable reusable plan whose executions are serialized per instance.

    The plan owns reusable native request/result/receipt storage. Use separate
    plans when caller-visible concurrency is required.
    """

    def __init__(
        self,
        handle: ct.c_void_p,
        source: "RasterSource",
        requests: tuple[ReadRequest, ...],
        schemas: tuple[_ReadSchema, ...],
        layouts: tuple[str, ...],
        allocation_layouts: tuple[str, ...] | None,
        info: ReadBatchPlanInfo,
        worker_decision: ReadWorkerDecision,
    ) -> None:
        self._execution_lock = threading.Lock()
        self._handle = handle
        self._source = source
        self._requests = requests
        self._schemas = schemas
        self._layouts = layouts
        self._allocation_layouts = allocation_layouts
        self.info = info
        self.worker_decision = worker_decision
        request_array = (_ReadRequestV1 * len(requests))()
        for native, request, schema in zip(request_array, requests, schemas):
            native.abi_size = ct.sizeof(_ReadRequestV1)
            native.request_id = request.request_id
            native.image_index = request.image
            native.window = _read_window_abi(request.window)
            destination = native.destination
            destination.abi_size = ct.sizeof(_NativeRasterV1)
            destination.sample_type = schema.sample_type
            destination.residency = 1
            destination.extent_bytes = schema.minimum_extent_bytes
            destination.width = schema.width
            destination.height = schema.height
            destination.bands = schema.bands
            destination.row_stride_bytes = schema.row_stride_bytes
            destination.pixel_stride_bytes = schema.pixel_stride_bytes
            destination.band_stride_bytes = schema.band_stride_bytes
        self._native_requests = request_array
        request_base = ct.addressof(request_array)
        self._destination_pointer_slots = tuple(
            ct.c_void_p.from_buffer(
                request_array,
                ct.addressof(native.destination)
                + _NativeRasterV1.data.offset
                - request_base,
            )
            for native in request_array
        )
        self._output_validators = tuple(
            _planned_read_validator(schema, layout)
            for schema, layout in zip(schemas, layouts)
        )
        self._native_results = (_ReadResultV1 * len(requests))()
        for result in self._native_results:
            result.abi_size = ct.sizeof(_ReadResultV1)
        self._native_result_template = bytes(self._native_results)
        self._native_receipt = _ReadBatchReceiptV1()
        self._native_receipt.abi_size = ct.sizeof(_ReadBatchReceiptV1)
        self._native_receipt_template = bytes(self._native_receipt)

    @property
    def requests(self) -> tuple[ReadRequest, ...]:
        return self._requests

    @property
    def layouts(self) -> tuple[str, ...]:
        """Per-request logical array presentations fixed by this plan."""
        return self._layouts

    @property
    def layout(self) -> str | tuple[str, ...]:
        """Common presentation, or the per-request tuple for a mixed plan."""
        first = self._layouts[0]
        return (
            first if all(layout == first for layout in self._layouts) else self._layouts
        )

    @property
    def closed(self) -> bool:
        return not bool(self._handle)

    def close(self) -> None:
        _READ_PLAN_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_read_batch_plan_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "ReadBatchPlan":
        if self.closed:
            raise ValueError("read batch plan is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _READ_PLAN_LIFECYCLE.finalize(self, _abort)


class ReadCancellation:
    """Thread-safe native cancellation signal checked between atomic sub-batches."""

    def __init__(self) -> None:
        self._handle = ct.c_void_p()
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_read_batch_cancellation_create_v1(
                    ct.byref(self._handle), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_read_batch_cancellation_close_v1,
                self._handle,
                cleanup_error,
            )
            raise

    @property
    def closed(self) -> bool:
        return not bool(self._handle)

    def cancel(self) -> None:
        if self.closed:
            raise ValueError("read cancellation is closed")
        error = _error()
        _check(
            _lib().cugeo_raster_read_batch_cancellation_cancel_v1(
                self._handle, ct.byref(error)
            ),
            error,
        )

    def close(self) -> None:
        _READ_CANCELLATION_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_read_batch_cancellation_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "ReadCancellation":
        if self.closed:
            raise ValueError("read cancellation is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _READ_CANCELLATION_LIFECYCLE.finalize(self, _abort)


class RasterSource:
    """Native TIFF/BigTIFF metadata, host windows, and optional GPU decode.

    ``memory_budget_bytes`` admits uncached native source metadata and typed
    queries, charging ``retained_input_bytes`` during those phases. Explicit
    diagnostic ``info``/``refresh_info`` JSON is outside that cap. Opaque
    provider, XML and transport storage is unobserved; see ``memory_info``.
    """

    def __init__(self, path: os.PathLike[str] | str, *, cache_bytes: int = 0,
                 memory_budget_bytes: int | None = None, retained_input_bytes: int = 0) -> None:
        self.path = os.fspath(path)
        try:
            cache_bytes = operator.index(cache_bytes)
        except TypeError as error:
            raise TypeError("cache_bytes must be an integer") from error
        if cache_bytes < 0:
            raise ValueError("cache_bytes must be nonnegative")
        self._source = ct.c_void_p()
        self._info = None
        library = _lib()
        error = _error()
        try:
            if memory_budget_bytes is None:
                if retained_input_bytes:
                    raise ValueError("retained_input_bytes requires memory_budget_bytes")
                code = library.cugeo_raster_dataset_open_cached_v1(
                    os.fsencode(self.path),
                    cache_bytes,
                    ct.byref(self._source),
                    ct.byref(error),
                )
            else:
                from .._grid import _count
                if cache_bytes:
                    raise ValueError("bounded metadata opening requires uncached TIFF")
                import codecs
                import sys
                from .._ffi.errors import ResourceLimitError
                budget = _count(memory_budget_bytes, "memory_budget_bytes")
                retained = _count(retained_input_bytes, "retained_input_bytes", zero=True)
                text_bytes = (len(self.path) if isinstance(self.path, bytes) else
                    sum(len(piece) for piece in codecs.iterencode(self.path, sys.getfilesystemencoding(), sys.getfilesystemencodeerrors())))
                transport = text_bytes+1+ct.sizeof(error)+ct.sizeof(self._source)
                if retained+transport > budget:
                    raise ResourceLimitError("source path transport exceeds capacity", code=8)
                code = library.cugeo_raster_dataset_open_bounded(
                    os.fsencode(self.path), budget, retained+transport,
                    ct.byref(self._source), ct.byref(error))
            _check(code, error)
            if memory_budget_bytes is None:
                self.refresh_info()
        except BaseException as primary:
            close_preserving_primary(self.close, primary)
            raise

    @property
    def info(self):
        if self._info is None:
            return self.refresh_info()
        return self._info

    @info.setter
    def info(self, value):
        self._info = value

    @property
    def memory_info(self):
        """Native source admission facts; None for external unadmitted metadata."""
        return _json_call(_lib().cugeo_raster_dataset_memory_info, self._source)

    def _file_input(self):
        from .._file_warp import _source_input
        return _source_input(self)

    def _file_facts(self):
        from .._file_warp import _source_facts
        return _source_facts(self)

    def reopen(self):
        """Return a validated native source/sidecar snapshot without closing this one."""
        if not self._source:
            raise ValueError("RasterSource is closed")
        library = _lib()
        library.cugeo_raster_dataset_reopen.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
        library.cugeo_raster_dataset_reopen.restype = ct.c_uint32
        result = type(self).__new__(type(self))
        result._source = ct.c_void_p()
        result.path = self.path
        result._info = None
        error = _error()
        _check(library.cugeo_raster_dataset_reopen(self._source, ct.byref(result._source), ct.byref(error)), error)
        if result.memory_info is None:
            result.refresh_info()
        return result

    def refresh_info(self) -> dict[str, Any]:
        """Refresh metadata and live chunk-cache counters from the native core."""
        self.info = _json_call(_lib().cugeo_raster_raster_source_explain, self._source)
        return self.info

    def rpc_model(self) -> RpcModel | None:
        """Create an independently owned RPC model from native TIFF metadata."""
        from ..io._metadata import _metadata
        value = _metadata(self).georeference.rpcs
        return None if value is None else RpcModel.from_geotiff(value)

    def plan_read(
        self,
        window: Window | None = None,
        *,
        image: int = 0,
    ) -> dict[str, Any]:
        """Explain native host I/O and decode work without reading pixels."""
        if image < 0:
            raise ValueError("image must be nonnegative")
        try:
            image_info = self.info["images"][image]
        except IndexError as error:
            raise ValueError("TIFF image index is unavailable") from error
        if window is None:
            window = Window(0, 0, image_info["width"], image_info["height"])
        normalized = _integer_window(window, width=image_info["width"], height=image_info["height"])
        x, y, width, height = (
            normalized.col_off,
            normalized.row_off,
            normalized.width,
            normalized.height,
        )
        c_window = _Window(ct.sizeof(_Window), 0, x, y, width, height)
        return _json_call(
            _lib().cugeo_raster_raster_source_plan_read,
            self._source,
            image,
            ct.byref(c_window),
        )

    def plan_reads(
        self,
        requests: Sequence[ReadRequest | Window],
        *,
        out: Sequence[Any] | None = None,
        out_dtype: Any | None = None,
        policy: ReadPolicy | None = None,
        memory_budget_bytes: int | None = None,
        backend: str | ReadBackendPolicy | None = None,
        allow_sub_batches: bool | None = None,
        max_workers: int | None = None,
    ) -> ReadBatchPlan:
        """Plan one native submission for many windows from this dataset.

        Rank-three arrays are CHW for every physical packing. Positive strides
        determine native row, pixel and band strides. Caller outputs retain
        identity; callers guarantee disjoint writable samples and outputs.
        """
        from ..io._dtype import normalize, admit
        out_dtype = normalize(out_dtype)
        if out is None and out_dtype is not None:
            admit(out_dtype)
        if not self._source:
            raise ValueError("RasterSource is closed")
        normalized = _normalize_read_requests(requests)
        images = tuple(_read_image_info(self, request) for request in normalized)
        selected_layouts = None
        if out is None:
            if selected_layouts is None:
                selected_layouts = ("bsq",) * len(normalized)
            schemas = tuple(
                _allocated_read_schema(image, request.window, selected_layout, out_dtype)
                for request, image, selected_layout in zip(
                    normalized, images, selected_layouts
                )
            )
            allocation_layouts = selected_layouts
        else:
            if isinstance(out, (str, bytes)):
                raise TypeError("out must contain one NumPy array per request")
            try:
                outputs = tuple(out)
            except TypeError as error:
                raise TypeError(
                    "out must contain one NumPy array per request"
                ) from error
            if len(outputs) != len(normalized):
                raise ValueError("out must contain one NumPy array per request")
            if selected_layouts is None:
                selected_layouts = tuple(
                    _infer_read_layout(output, image, request.window)
                    for request, image, output in zip(normalized, images, outputs)
                )
            schemas = tuple(
                _native_read_raster(output, image, request.window, selected_layout)[1]
                for request, image, output, selected_layout in zip(
                    normalized, images, outputs, selected_layouts
                )
            )
            allocation_layouts = None
        selected_policy = _resolve_read_policy(
            policy,
            memory_budget_bytes=memory_budget_bytes,
            backend=backend,
            allow_sub_batches=allow_sub_batches,
            max_workers=max_workers,
        )
        specifications = tuple(
            _read_spec(request, schema) for request, schema in zip(normalized, schemas)
        )
        specification_array = (_ReadRequestSpecV1 * len(specifications))(
            *specifications
        )
        native_policy = _ReadPolicyV1()
        native_policy.abi_size = ct.sizeof(_ReadPolicyV1)
        native_policy.backend = int(selected_policy.backend)
        native_policy.allow_sub_batches = int(selected_policy.allow_sub_batches)
        native_policy.max_workers = selected_policy.max_workers
        native_policy.memory_budget_bytes = selected_policy.memory_budget_bytes
        handle = ct.c_void_p()
        error = _error()
        library = _lib()
        try:
            _check(
                library.cugeo_raster_dataset_plan_reads_v1(
                    self._source,
                    specification_array,
                    len(specifications),
                    ct.byref(native_policy),
                    ct.byref(handle),
                    ct.byref(error),
                ),
                error,
            )
            native_info = _ReadBatchPlanInfoV1()
            native_info.abi_size = ct.sizeof(_ReadBatchPlanInfoV1)
            error = _error()
            _check(
                library.cugeo_raster_read_batch_plan_get_info_v1(
                    handle, ct.byref(native_info), ct.byref(error)
                ),
                error,
            )
            native_worker_decision = _ReadWorkerDecisionV1()
            native_worker_decision.abi_size = ct.sizeof(_ReadWorkerDecisionV1)
            error = _error()
            _check(
                library.cugeo_raster_read_batch_plan_worker_decision_v1(
                    handle, ct.byref(native_worker_decision), ct.byref(error)
                ),
                error,
            )
            return ReadBatchPlan(
                handle,
                self,
                normalized,
                schemas,
                selected_layouts,
                allocation_layouts,
                _read_plan_info(native_info),
                _read_worker_decision(native_worker_decision),
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_read_batch_plan_close_v1, handle, error
            )
            raise

    def read_many(
        self,
        requests: Sequence[ReadRequest | Window] | ReadBatchPlan,
        *,
        out: Sequence[Any] | None = None,
        out_dtype: Any | None = None,
        policy: ReadPolicy | None = None,
        memory_budget_bytes: int | None = None,
        backend: str | ReadBackendPolicy | None = None,
        allow_sub_batches: bool | None = None,
        max_workers: int | None = None,
        cancellation: ReadCancellation | None = None,
    ) -> ReadBatch:
        """Read many windows, allocating unless caller-owned ``out`` is supplied.

        Allocated arrays are CHW. Supplied outputs retain identity and each
        effective dtype; an existing plan reuses its stored types and strides.
        """
        from ..io._dtype import normalize, check_plan_conflict
        out_dtype = normalize(out_dtype)
        check_plan_conflict(requests, out_dtype)
        if out is not None:
            return self.read_many_into(
                requests,
                out,
                policy=policy,
                memory_budget_bytes=memory_budget_bytes,
                backend=backend,
                allow_sub_batches=allow_sub_batches,
                max_workers=max_workers,
                cancellation=cancellation,
            )
        owned_plan = not isinstance(requests, ReadBatchPlan)
        plan = (
            self.plan_reads(
                requests,
                out_dtype=out_dtype,
                policy=policy,
                memory_budget_bytes=memory_budget_bytes,
                backend=backend,
                allow_sub_batches=allow_sub_batches,
                max_workers=max_workers,
            )
            if owned_plan
            else requests
        )
        try:
            if not owned_plan and any(
                value is not None
                for value in (
                    policy,
                    memory_budget_bytes,
                    backend,
                    allow_sub_batches,
                    max_workers,
                )
            ):
                raise ValueError("a ReadBatchPlan already fixes its read policy")
            if plan._allocation_layouts is None:
                raise ValueError(
                    "this plan was created from caller-owned outputs; use read_many_into"
                )
            outputs = tuple(
                _allocate_read_output(schema, allocation_layout)
                for schema, allocation_layout in zip(
                    plan._schemas, plan._allocation_layouts
                )
            )
            return self._execute_read_batch(plan, outputs, cancellation)
        finally:
            if owned_plan:
                plan.close()

    def read_many_into(
        self,
        requests: Sequence[ReadRequest | Window] | ReadBatchPlan,
        outputs: Sequence[Any],
        *,
        policy: ReadPolicy | None = None,
        memory_budget_bytes: int | None = None,
        backend: str | ReadBackendPolicy | None = None,
        allow_sub_batches: bool | None = None,
        max_workers: int | None = None,
        cancellation: ReadCancellation | None = None,
    ) -> ReadBatch:
        """Read into reusable caller arrays with one native C submission.

        Arrays use CHW axes and their byte strides determine physical storage.
        An existing plan retains each output's validated storage descriptor.
        """
        if isinstance(outputs, (str, bytes)):
            raise TypeError("outputs must contain one NumPy array per request")
        try:
            output_tuple = tuple(outputs)
        except TypeError as error:
            raise TypeError(
                "outputs must contain one NumPy array per request"
            ) from error
        owned_plan = not isinstance(requests, ReadBatchPlan)
        plan = (
            self.plan_reads(
                requests,
                out=output_tuple,
                policy=policy,
                memory_budget_bytes=memory_budget_bytes,
                backend=backend,
                allow_sub_batches=allow_sub_batches,
                max_workers=max_workers,
            )
            if owned_plan
            else requests
        )
        try:
            if not owned_plan and any(
                value is not None
                for value in (
                    policy,
                    memory_budget_bytes,
                    backend,
                    allow_sub_batches,
                    max_workers,
                )
            ):
                raise ValueError("a ReadBatchPlan already fixes its read policy")
            return self._execute_read_batch(plan, output_tuple, cancellation)
        finally:
            if owned_plan:
                plan.close()

    def _execute_read_batch(
        self,
        plan: ReadBatchPlan,
        outputs: tuple[Any, ...],
        cancellation: ReadCancellation | None,
    ) -> ReadBatch:
        if plan._source is not self:
            raise ValueError("read batch plan belongs to another RasterSource")
        if len(outputs) != len(plan._requests):
            raise ValueError("outputs must contain one NumPy array per request")
        with plan._execution_lock:
            if not self._source:
                raise ValueError("RasterSource is closed")
            if plan.closed:
                raise ValueError("read batch plan is closed")
            for output, planned, validator, pointer_slot in zip(
                outputs,
                plan._schemas,
                plan._output_validators,
                plan._destination_pointer_slots,
            ):
                pointer_slot.value = _planned_read_pointer(output, planned, validator)
            if cancellation is not None:
                if not isinstance(cancellation, ReadCancellation):
                    raise TypeError("cancellation must be a ReadCancellation")
                if cancellation.closed:
                    raise ValueError("read cancellation is closed")
                cancellation_handle = cancellation._handle
            else:
                cancellation_handle = None
            ct.memmove(
                ct.addressof(plan._native_results),
                plan._native_result_template,
                ct.sizeof(plan._native_results),
            )
            ct.memmove(
                ct.addressof(plan._native_receipt),
                plan._native_receipt_template,
                ct.sizeof(plan._native_receipt),
            )
            error = _error()
            # This is the sole native execution transition for the complete batch.
            result = _lib().cugeo_raster_dataset_read_many_v1(
                self._source,
                plan._handle,
                plan._native_requests,
                len(plan._native_requests),
                plan._native_results,
                len(plan._native_results),
                cancellation_handle,
                ct.byref(plan._native_receipt),
                ct.byref(error),
            )
            if (
                result != 0
                and plan._native_receipt.completion == ReadBatchCompletion.FAILED
            ):
                batch = ReadBatch(
                    outputs,
                    tuple(_read_result(value) for value in plan._native_results),
                    _read_receipt(plan._native_receipt),
                )
                raise native_failure(
                    result, error, lambda message: ReadBatchError(message, batch)
                )
            with operation_context("dataset.read", buffer=DatasetIOShapeError):
                _check(result, error)
            results = tuple(_read_result(value) for value in plan._native_results)
            return ReadBatch(outputs, results, _read_receipt(plan._native_receipt))

    def _read_window_into(self, image, geometry, method, indexes, destination, *,
                          policy, memory_budget_bytes, backend, allow_sub_batches,
                          max_workers, cancellation):
        from .._resampling import imagery_id

        if not self._source:
            raise ValueError("RasterSource is closed")
        selected_policy = _resolve_read_policy(
            policy, memory_budget_bytes=memory_budget_bytes, backend=backend,
            allow_sub_batches=allow_sub_batches, max_workers=max_workers)
        native_policy = _ReadPolicyV1()
        native_policy.abi_size = ct.sizeof(native_policy)
        native_policy.backend = int(selected_policy.backend)
        native_policy.allow_sub_batches = selected_policy.allow_sub_batches
        native_policy.max_workers = selected_policy.max_workers
        native_policy.memory_budget_bytes = selected_policy.memory_budget_bytes
        handle = None
        if cancellation is not None:
            if not isinstance(cancellation, ReadCancellation):
                raise TypeError("cancellation must be a ReadCancellation")
            if cancellation.closed:
                raise ValueError("read cancellation is closed")
            handle = cancellation._handle
        from .read_requests import _native_read_descriptor
        native_destination = _native_read_descriptor(destination, len(indexes))
        selection = (ct.c_uint32 * len(indexes))(*indexes)
        receipt = _ScalarReadReceipt()
        receipt.abi_size = ct.sizeof(receipt)
        error = _error()
        code = _lib().cugeo_raster_dataset_read_window_host(
            self._source, image, ct.byref(geometry), imagery_id(method),
            selection, len(selection), ct.byref(native_destination), ct.byref(native_policy),
            handle, ct.byref(receipt), ct.byref(error))
        if code and receipt.completion in (ReadBatchCompletion.CANCELLED, ReadBatchCompletion.FAILED):
            batch = ReadBatch((destination,), (), _read_receipt(receipt.decode))
            raise native_failure(code, error, lambda message: ReadBatchError(message, batch))
        with operation_context("dataset.read", buffer=DatasetIOShapeError):
            _check(code, error)
        return receipt

    def read(
        self,
        window: Window | None = None,
        *,
        image: int = 0,
    ) -> Any:
        """Read a supported native TIFF image or window into host memory."""
        import numpy as np

        if image < 0:
            raise ValueError("image must be nonnegative")
        try:
            image_info = self.info["images"][image]
        except IndexError as error:
            raise ValueError("TIFF image index is unavailable") from error
        if image_info["dtype"] not in _DTYPES:
            raise UnsupportedError(
                f"native host reads do not support {image_info['dtype']} TIFF samples"
            )
        if window is None:
            window = Window(0, 0, image_info["width"], image_info["height"])
        normalized = _integer_window(window, width=image_info["width"], height=image_info["height"])
        width, height = normalized.width, normalized.height
        shape = (image_info["bands"], height, width)
        pixels = np.empty(shape, dtype=np.dtype(image_info["dtype"]))
        self.read_into(pixels, normalized, image=image)
        return pixels

    def read_into(
        self,
        destination: Any,
        window: Window | None = None,
        *,
        image: int = 0,
    ) -> Any:
        """Read into a caller-owned NumPy array, preserving positive strides."""
        if image < 0:
            raise ValueError("image must be nonnegative")
        try:
            image_info = self.info["images"][image]
        except IndexError as error:
            raise ValueError("TIFF image index is unavailable") from error
        if image_info["dtype"] not in _DTYPES:
            raise UnsupportedError(
                f"native host reads do not support {image_info['dtype']} TIFF samples"
            )
        if window is None:
            window = Window(0, 0, image_info["width"], image_info["height"])
        normalized = _integer_window(window, width=image_info["width"], height=image_info["height"])
        x, y, width, height = (
            normalized.col_off,
            normalized.row_off,
            normalized.width,
            normalized.height,
        )
        expected_shape = (
            (height, width)
            if image_info["bands"] == 1
            else (image_info["bands"], height, width)
        )
        if tuple(destination.shape) != expected_shape and not (image_info["bands"] == 1 and tuple(destination.shape) == (1, height, width)):
            raise ValueError(f"destination must have shape {expected_shape}")
        if str(destination.dtype) != image_info["dtype"]:
            raise ValueError(f"destination dtype must be {image_info['dtype']}")
        c_window = _Window(ct.sizeof(_Window), 0, x, y, width, height)
        raster = _raster(destination, writable=True)
        error = _error()
        _check(
            _lib().cugeo_raster_raster_source_read_host(
                self._source,
                image,
                ct.byref(c_window),
                ct.byref(raster),
                ct.byref(error),
            ),
            error,
        )
        return destination

    def read_device_into(
        self,
        destination: Any,
        *,
        stream: int | Any = None,
        extension_path: os.PathLike[str] | str | None = None,
        window: Window | None = None,
    ) -> "NvImageCodecExecution":
        """Decode a full image or ROI through a GPU-only nvImageCodec backend."""
        if not capabilities().get("nvimagecodec", False):
            raise UnsupportedError(
                "this cugeo-raster native library was built without nvImageCodec"
            )
        raster, interface = _cuda_interface(destination, writable=True)
        base = self.info["images"][0]
        c_window = None
        if window is not None:
            x, y, width, height = _integer_window(window, width=base["width"], height=base["height"]).flatten()
            if (raster.width, raster.height) != (width, height):
                raise ValueError(
                    "device destination dimensions must match the decode window"
                )
            c_window = _Window(ct.sizeof(_Window), 0, x, y, width, height)
        elif (raster.width, raster.height) != (base["width"], base["height"]):
            raise ValueError(
                "device destination dimensions must match the base TIFF image"
            )
        expected_dtype = _DTYPES.get(base["dtype"])
        if expected_dtype is None:
            raise UnsupportedError(
                f"nvImageCodec destination mapping does not support {base['dtype']} TIFF samples"
            )
        if raster.bands != base["bands"] or raster.dtype != expected_dtype:
            raise ValueError(
                "device destination bands or dtype does not match the TIFF"
            )
        if raster.bands > 1 and raster.band_stride_bytes != {1: 1, 2: 2, 3: 4}[raster.dtype]:
            raise UnsupportedError("nvImageCodec requires a packed interleaved destination")
        if raster.pixel_stride_bytes != raster.bands * {1: 1, 2: 2, 3: 4}[raster.dtype]:
            raise UnsupportedError("nvImageCodec requires a packed interleaved destination")
        stream_value, stream = _cuda_stream(stream, "nvImageCodec decode")
        _require_cuda_array_ready(interface, stream_value, "destination")
        execution_owner = NvImageCodecExecution(
            ct.c_void_p(), destination, (self, stream)
        )
        error = _error()
        cleanup_error = _error()
        extension_bytes = (
            None if extension_path is None else os.fsencode(extension_path)
        )
        library = _lib()
        try:
            if c_window is None:
                result = library.cugeo_raster_decode_nvimagecodec(
                    os.fsencode(self.path),
                    extension_bytes,
                    ct.byref(raster),
                    stream_value,
                    ct.byref(execution_owner._decode),
                    ct.byref(error),
                )
            else:
                result = library.cugeo_raster_decode_nvimagecodec_window(
                    os.fsencode(self.path),
                    extension_bytes,
                    ct.byref(c_window),
                    ct.byref(raster),
                    stream_value,
                    ct.byref(execution_owner._decode),
                    ct.byref(error),
                )
            with operation_context("dataset.read", buffer=DatasetIOShapeError):
                _check(result, error)
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_nvimagecodec_decode_close_v1,
                execution_owner._decode,
                cleanup_error,
            )
            raise

    def read_device_into_nvtiff(
        self,
        destination: Any,
        *,
        stream: int | Any = None,
        window: Window | None = None,
    ) -> "NvTiffExecution":
        """Decode a full TIFF image or ROI through direct GPU nvTIFF.

        Corrupt Deflate tiles may return success with undefined pixels.
        Use ``cugeo.raster.io.nvcomp.DeflateTiffReader`` for tile integrity checks.
        """
        if not capabilities().get("nvtiff", False):
            raise UnsupportedError(
                "this cugeo-raster native library was built without nvTIFF"
            )
        raster, interface = _cuda_interface(destination, writable=True)
        base = self.info["images"][0]
        c_window = None
        if window is not None:
            x, y, width, height = _integer_window(window, width=base["width"], height=base["height"]).flatten()
            if (raster.width, raster.height) != (width, height):
                raise ValueError(
                    "device destination dimensions must match the decode window"
                )
            c_window = _Window(ct.sizeof(_Window), 0, x, y, width, height)
        elif (raster.width, raster.height) != (base["width"], base["height"]):
            raise ValueError(
                "device destination dimensions must match the base TIFF image"
            )
        expected_dtype = _DTYPES.get(base["dtype"])
        if expected_dtype is None:
            raise UnsupportedError(
                f"nvTIFF destination mapping does not support {base['dtype']} TIFF samples"
            )
        if raster.bands != base["bands"] or raster.dtype != expected_dtype:
            raise ValueError(
                "device destination bands or dtype does not match the TIFF"
            )
        element = {1: 1, 2: 2, 3: 4}[raster.dtype]
        if (
            (raster.bands > 1 and raster.band_stride_bytes != element)
            or raster.pixel_stride_bytes != raster.bands * element
        ):
            raise UnsupportedError("nvTIFF requires a packed interleaved destination")
        stream_value, stream = _cuda_stream(stream, "nvTIFF decode")
        _require_cuda_array_ready(interface, stream_value, "destination")
        execution_owner = NvTiffExecution(ct.c_void_p(), destination, (self, stream))
        error = _error()
        cleanup_error = _error()
        library = _lib()
        try:
            if c_window is None:
                result = library.cugeo_raster_decode_nvtiff(
                    os.fsencode(self.path),
                    ct.byref(raster),
                    stream_value,
                    ct.byref(execution_owner._decode),
                    ct.byref(error),
                )
            else:
                result = library.cugeo_raster_decode_nvtiff_window(
                    os.fsencode(self.path),
                    ct.byref(c_window),
                    ct.byref(raster),
                    stream_value,
                    ct.byref(execution_owner._decode),
                    ct.byref(error),
                )
            with operation_context("dataset.read", buffer=DatasetIOShapeError):
                _check(result, error)
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_nvtiff_decode_close_v1,
                execution_owner._decode,
                cleanup_error,
            )
            raise

    def prepare_nvtiff(self, *, stream: int | Any = None) -> "NvTiffPrepared":
        """Bind source metadata and a caller stream to the shared nvTIFF pool."""
        if not capabilities().get("nvtiff", False):
            raise UnsupportedError(
                "this cugeo-raster native library was built without nvTIFF"
            )
        stream_value, stream = _cuda_stream(stream, "nvTIFF preparation")
        prepared_owner = NvTiffPrepared(ct.c_void_p(), self, stream_value, stream, self.info["images"][0])
        error = _error()
        library = _lib()
        try:
            _check(
                library.cugeo_raster_prepare_nvtiff(
                    os.fsencode(self.path),
                    stream_value,
                    ct.byref(prepared_owner._prepared),
                    ct.byref(error),
                ),
                error,
            )
            return prepared_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_nvtiff_prepared_close_v1,
                prepared_owner._prepared,
                error,
            )
            raise

    @property
    def closed(self) -> bool:
        return not bool(self._source)

    def close(self) -> None:
        _RASTER_SOURCE_LIFECYCLE.close(
            self, _lib().cugeo_raster_raster_source_close_v1, _error, _check
        )

    def __enter__(self) -> "RasterSource":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _RASTER_SOURCE_LIFECYCLE.finalize(self, _abort)


for _compatibility_class in (
    ReadBatchPlan,
    ReadCancellation,
    RasterSource,
    NvImageCodecExecution,
    NvTiffPrepared,
    NvTiffExecution,
):
    _compatibility_class.__module__ = "cugeo.raster._core"
del _compatibility_class
