# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared JPEG2000 device decodes and their executions."""

from __future__ import annotations

from .._affine import Affine, to_native

import ctypes as ct
import operator
import os
import threading
from functools import wraps
from typing import TYPE_CHECKING, Any

from .. import _core
from ..windows import _integer_window
from .._resampling import Resampling, admit, imagery_id
from .._ffi.lifecycle import HandleLifecycle, require_creator_process, _close_resources
from .._jpeg2000_pool import _pool_reference, _consume_availability
from . import jpeg2000
from ._types import DType

if TYPE_CHECKING:
    from .jpeg2000 import Jpeg2000Source


_JPEG2000_PREPARED_LIFECYCLE = HandleLifecycle(
    "_prepared", retained=(("_source", None), ("_stream_owner", None), ("_scratch_resources", None), ("_context_owner", None), ("_pool_owner", None))
)
_JPEG2000_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_execution",
    retained=(("destination", None), ("_prepared_owner", None), ("_stream_owner", None), ("_context_owner", None), ("_scratch_resources", None), ("_pool_owner", None)),
)
_JPEG2000_AFFINE_PREPARED_LIFECYCLE = HandleLifecycle(
    "_prepared", retained=(("_source", None), ("_stream_owner", None), ("_pool_owner", None), ("_context_owner", None))
)
_JPEG2000_AFFINE_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_execution",
    retained=(
        ("decode_scratch", None),
        ("sampled_scratch", None),
        ("destination", None),
        ("status", None),
        ("destination_validity", None),
        ("_prepared_owner", None),
        ("_stream_owner", None),
        ("_pool_owner", None),
        ("_context_owner", None),
    ),
)


def _serialized(method: Any) -> Any:
    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        require_creator_process(self._creator_pid, "JPEG2000 owner")
        with self._lifecycle_lock:
            return method(self, *args, **kwargs)
    return call


def _known_u64(native: Any, field: str, bit: int) -> int | None:
    return getattr(native, field) if native.known_flags & (1 << bit) else None


class _Jpeg2000PreparedReads:
    """Prepare methods of :class:`~cugeo.raster.io.jpeg2000.Jpeg2000Source`."""

    def prepare_device(
        self,
        *,
        context: int | Any,
        stream: int | Any = None,
        max_compressed_bytes: int,
        backend: str = "nvjpeg2k",
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        device_resource: Any = None,
        pinned_resource: Any = None,
        pool: Any = None,
        indexes: Any = None,
    ) -> "Jpeg2000Prepared":
        """Retain an immutable snapshot and shared Pool without reserving a Slot.

        Initial native admission waits outside lifecycle locks. Omitted scratch
        limits inherit pool policy; explicit conflicts are invalid argument 1.
        """
        result = self._prepare_device(context=context, stream=stream,
            max_compressed_bytes=max_compressed_bytes, backend=backend,
            device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
            device_resource=device_resource, pinned_resource=pinned_resource,
            pool=pool, indexes=indexes, wait_for_pool=True)
        assert result is not None
        return result

    def _prepare_device(
        self,
        *,
        context: int | Any,
        stream: int | Any,
        max_compressed_bytes: int,
        backend: str = "nvjpeg2k",
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        device_resource: Any = None,
        pinned_resource: Any = None,
        pool: Any,
        wait_for_pool: bool,
        indexes: Any = None,
    ) -> "Jpeg2000Prepared | None":
        """Retain an immutable snapshot and shared Pool without reserving a Slot.

        Omitted pool resolves the native current-context default. Optional scratch
        resources must be its actual pair. Omitted byte limits inherit immutable
        pool policy; conflicting overrides raise native InvalidArgument (code 1).
        Stream is a convenience default for each execution's caller stream.
        """
        self._require_creator_process()
        if self.closed:
            raise ValueError("Jpeg2000Source is closed")
        if backend != "nvjpeg2k":
            raise ValueError("backend must be 'nvjpeg2k'; this route never falls back")
        context_value = operator.index(getattr(context, "ptr", context))
        if context_value <= 0:
            raise ValueError("context must be a non-null CUDA context handle")
        stream_value, stream = _core._cuda_stream(stream, "JPEG2000 preparation")
        maximum = operator.index(max_compressed_bytes)
        if maximum <= 0:
            raise ValueError("max_compressed_bytes must be positive")
        capacities: list[tuple[int, int]] = []
        for name, value in (
            ("device_scratch_bytes", device_scratch_bytes),
            ("pinned_scratch_bytes", pinned_scratch_bytes),
        ):
            if value is None:
                capacities.append((0, 0))
            else:
                number = operator.index(value)
                if number <= 0:
                    raise ValueError(f"{name} must be positive when provided")
                capacities.append((1, number))
        from .._memory_resource import MemoryResource

        if (device_resource is None) != (pinned_resource is None):
            raise ValueError("device_resource and pinned_resource must be supplied together")
        if device_resource is not None and (
            not isinstance(device_resource, MemoryResource)
            or not isinstance(pinned_resource, MemoryResource)
        ):
            raise TypeError("scratch resources must be MemoryResource owners")
        if device_resource is not None:
            device_resource._require_creator_process()
            pinned_resource._require_creator_process()
            if not device_resource._handle or not pinned_resource._handle:
                raise ValueError("JPEG2000 scratch resource is closed")
        if pool is None and _core.capabilities()["nvjpeg2k"]:
            from .._jpeg2000_pool import Jpeg2000Pool
            pool = (Jpeg2000Pool._lookup_default_wait() if wait_for_pool
                    else Jpeg2000Pool.lookup_default())
            if pool is None:
                return None
        elif pool is not None:
            pool = _pool_reference(pool)
        options = _core._Jpeg2000PrepareOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.pool = None if pool is None else pool._handle
        options.backend_policy = 2
        options.device_scratch_kind, options.device_scratch_capacity_bytes = capacities[0]
        options.pinned_scratch_kind, options.pinned_scratch_capacity_bytes = capacities[1]
        options.context = context_value
        options.stream = stream_value
        options.max_compressed_bytes = maximum
        if indexes is not None:
            from ._presentation import _indexes
            selected, _ = _indexes(indexes, self.info.components)
            options.band_indexes = (ct.c_uint32 * len(selected))(*selected)
            options.band_index_count = len(selected)
        prepared = Jpeg2000Prepared(ct.c_void_p(), self, stream, stream_value)
        prepared._scratch_resources = (device_resource, pinned_resource)
        prepared._context_owner = context
        prepared._pool_owner = pool
        prepared._creator_pid = self._creator_pid
        try:
            receipt = _core._Jpeg2000PrepareReceiptV1()
            receipt.abi_size = ct.sizeof(receipt)
            error = _core._error()
            from ._nvtiff_convert import _locked

            resources = tuple(r for r in (device_resource, pinned_resource) if r is not None)
            with _locked(self, *((pool,) if pool is not None else ()), *resources):
                if pool is not None:
                    pool._require_open()
                if self.closed:
                    raise ValueError("Jpeg2000Source is closed")
                if any(not resource._handle for resource in resources):
                    raise ValueError("JPEG2000 scratch resource is closed")
                if resources:
                    facts = tuple(resource.info() for resource in resources)
                    prepared._resource_facts = {
                        "allocator_api": dict(zip(("device", "pinned"), (
                            "memory-resource/" + fact.kind.name.lower().replace("_", "-")
                            for fact in facts))),
                        "scratch_accounting_scope": "shared-resource-cumulative-through-observation",
                        "device_scratch_capacity_bytes": facts[0].hard_capacity_bytes,
                        "pinned_scratch_capacity_bytes": facts[1].hard_capacity_bytes,
                    }
                status = _core._lib().cugeo_raster_jpeg2000_prepare_device_v1(
                    self._source,
                    ct.byref(options),
                    None if device_resource is None else device_resource._handle,
                    None if pinned_resource is None else pinned_resource._handle,
                    ct.byref(prepared._prepared),
                    ct.byref(receipt),
                    ct.byref(error),
                )
            jpeg2000._check_with_rejection(status, error, receipt, "prepare")
            prepared._prepare_receipt = receipt
            return prepared
        except BaseException as primary:
            _close_resources((prepared, *((pool,) if pool is not None else ())), primary)
            raise

    def prepare_affine_device(
        self,
        *,
        destination_shape: tuple[int, int],
        destination_to_source: Affine,
        context: int | Any,
        stream: int | Any = None,
        max_compressed_bytes: int,
        resampling: Resampling = Resampling.nearest,
        source_nodata: float | None = None,
        output_fill: float = 0.0,
        discard_levels: int = 0,
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        pool: Any = None,
        indexes: Any = None,
    ) -> "Jpeg2000AffinePrepared":
        """Prepare direct decode followed by affine sampling on one stream.

        ``destination_to_source`` maps destination pixel-corner coordinates to
        the full-resolution source-local grid. Reduced-resolution selection is
        normalized natively before source-window planning.
        One-based ``indexes`` preserve order and repetition in the destination.
        """
        resampling = admit(resampling, "JPEG2000 affine preparation")
        height, width = self._sampling_shape(destination_shape)
        options = _core._Jpeg2000AffineOptionsV1()
        options.warp.abi_size = ct.sizeof(options.warp)
        options.warp.source_width = self.info.width
        options.warp.source_height = self.info.height
        options.warp.destination_width = width
        options.warp.destination_height = height
        options.warp.bands = self.info.components
        options.warp.dtype = {DType.UINT8: 1, DType.UINT16: 2}[self.info.dtype]
        options.warp.interpolation = imagery_id(resampling)
        options.warp.destination_to_source[:] = to_native(destination_to_source, "destination_to_source")
        options.warp.has_source_nodata = int(source_nodata is not None)
        options.warp.source_nodata = 0.0 if source_nodata is None else float(source_nodata)
        options.warp.output_fill = float(output_fill)
        return self._prepare_sampling_device(options, (height, width), context, stream,
            max_compressed_bytes, discard_levels, device_scratch_bytes, pinned_scratch_bytes,
            pool, indexes=indexes)

    def _prepare_window_device(
        self, *, geometry, destination_shape, context, stream, max_compressed_bytes,
        resampling, source_nodata, discard_levels, device_scratch_bytes=None,
        pinned_scratch_bytes=None, pool=None, destination_window=None, indexes=None,
    ):
        resampling = admit(resampling, "JPEG2000 window preparation")
        options = _core._Jpeg2000WindowOptions()
        options.geometry = geometry
        options.interpolation = imagery_id(resampling)
        options.has_source_nodata = int(source_nodata is not None)
        options.source_nodata = 0.0 if source_nodata is None else float(source_nodata)
        return self._prepare_sampling_device(options, self._sampling_shape(destination_shape),
            context, stream, max_compressed_bytes, discard_levels,
            device_scratch_bytes, pinned_scratch_bytes, pool, destination_window, indexes)

    @staticmethod
    def _sampling_shape(destination_shape):
        try:
            height, width = (operator.index(value) for value in destination_shape)
        except (TypeError, ValueError) as error:
            raise TypeError("destination_shape must contain height and width") from error
        if height <= 0 or width <= 0:
            raise ValueError("destination_shape dimensions must be positive")
        return height, width

    def _prepare_sampling_device(self, options, destination_shape, context, stream,
                                 max_compressed_bytes, discard_levels,
                                 device_scratch_bytes, pinned_scratch_bytes, pool,
                                 destination_window=None, indexes=None):
        self._require_creator_process()
        if self.closed:
            raise ValueError("Jpeg2000Source is closed")
        height, width = destination_shape
        context_value = operator.index(getattr(context, "ptr", context))
        if context_value <= 0:
            raise ValueError("context must be a non-null CUDA context handle")
        stream_value, stream = _core._cuda_stream(stream, "JPEG2000 affine preparation")
        maximum = operator.index(max_compressed_bytes)
        if maximum <= 0:
            raise ValueError("max_compressed_bytes must be positive")
        capacities: list[tuple[int, int]] = []
        for name, value in (
            ("device_scratch_bytes", device_scratch_bytes),
            ("pinned_scratch_bytes", pinned_scratch_bytes),
        ):
            if value is None:
                capacities.append((0, 0))
            else:
                number = operator.index(value)
                if number <= 0:
                    raise ValueError(f"{name} must be positive when provided")
                capacities.append((1, number))
        discard = operator.index(discard_levels)
        if discard < 0:
            raise ValueError("discard_levels must be nonnegative")
        options.abi_size = ct.sizeof(options)
        options.decoder.abi_size = ct.sizeof(options.decoder)
        options.decoder.backend_policy = 2
        options.decoder.device_scratch_kind = capacities[0][0]
        options.decoder.device_scratch_capacity_bytes = capacities[0][1]
        options.decoder.pinned_scratch_kind = capacities[1][0]
        options.decoder.pinned_scratch_capacity_bytes = capacities[1][1]
        options.decoder.context = context_value
        options.decoder.stream = stream_value
        options.decoder.max_compressed_bytes = maximum
        options.discard_levels = discard
        if indexes is not None:
            from ._presentation import _indexes
            selected, _ = _indexes(indexes, self.info.components)
            options.band_indexes = (ct.c_uint32 * len(selected))(*selected)
            options.band_index_count = len(selected)
        if pool is None and _core.capabilities()["nvjpeg2k"]:
            from .._jpeg2000_pool import Jpeg2000Pool
            pool = Jpeg2000Pool._lookup_default_wait()
        elif pool is not None:
            pool = _pool_reference(pool)
        options.decoder.pool = None if pool is None else pool._handle
        prepared = Jpeg2000AffinePrepared(
            ct.c_void_p(), self, stream, stream_value, (height, width)
        )
        prepared._pool_owner = pool
        prepared._context_owner = context
        prepared._creator_pid = self._creator_pid
        try:
            receipt = _core._Jpeg2000AffinePrepareReceiptV1()
            receipt.abi_size = ct.sizeof(receipt)
            error = _core._error()
            from ._nvtiff_convert import _locked
            with _locked(self, *((pool,) if pool is not None else ())):
                if pool is not None:
                    pool._require_open()
                if self.closed:
                    raise ValueError("Jpeg2000Source is closed")
                library = _core._lib()
                prepare = (library.cugeo_raster_jpeg2000_window_prepare_device
                           if isinstance(options, _core._Jpeg2000WindowOptions)
                           else library.cugeo_raster_jpeg2000_affine_prepare_device_v1)
                window_args = ()
                if isinstance(options, _core._Jpeg2000WindowOptions):
                    window_args = (None if destination_window is None else ct.byref(destination_window),)
                _core._check(
                    prepare(self._source, ct.byref(options), *window_args,
                        ct.byref(prepared._prepared), ct.byref(receipt), ct.byref(error)),
                    error,
                )
                native_shape = (int(receipt.destination_window.height), int(receipt.destination_window.width))
                if native_shape != (height, width):
                    raise ValueError("destination_shape does not match the native destination window")
            prepared._receipt = receipt
            return prepared
        except BaseException as primary:
            _close_resources((prepared, *((pool,) if pool is not None else ())), primary)
            raise


def _selection(discard_levels, window):
    discard = operator.index(discard_levels)
    if discard < 0:
        raise ValueError("discard_levels must be nonnegative")
    selection = _core._Jpeg2000SelectionV1()
    selection.abi_size = ct.sizeof(selection)
    selection.discard_levels = discard
    if window is not None:
        x, y, width, height = _integer_window(window).flatten()
        selection.has_window = 1
        selection.window_x, selection.window_y = x, y
        selection.window_width, selection.window_height = width, height
    return selection


class Jpeg2000Prepared:
    """Immutable source preparation over a shared Pool; one live execution."""

    def __init__(self, handle: ct.c_void_p, source: Jpeg2000Source,
                 stream_owner: Any, stream: int) -> None:
        self._prepared = handle
        self._lifecycle_lock = threading.RLock()
        self._creator_pid = os.getpid()
        self._pool_owner = None
        self._context_owner = None
        self._source = source
        self._stream_owner = stream_owner
        self.stream = stream
        self._prepare_receipt: Any = None
        self._resource_facts: dict[str, Any] = {"scratch_accounting_scope": "shared-resource-cumulative-through-observation"}
        self._scratch_resources: Any = None
        self._context_owner: Any = None

    @property
    def closed(self) -> bool:
        return not bool(self._prepared)

    @_serialized
    def explain(self) -> dict[str, Any]:
        native = _core._Jpeg2000PrepareReceiptV1()
        native.abi_size = ct.sizeof(native)
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_prepared_receipt_v1(
                self._prepared, ct.byref(native), ct.byref(error)
            ), error,
        )
        try:
            parser = {1: "native-jpeg2000"}[native.parser]
            container = {1: "jp2", 2: "j2k"}[native.container]
            metadata_authority = {0: "none", 1: "geojp2", 2: "gmljp2"}[
                native.metadata_authority
            ]
            codec = {1: "jpeg2000"}[native.codec]
            backend_policy = {
                1: "nvimagecodec",
                2: "direct-nvjpeg2000",
            }[native.backend_policy]
            source_dtype = {1: "uint8", 2: "uint16"}[native.source_dtype]
            device_scratch_kind = {
                0: "unknown",
                1: "explicit-capacity",
            }[native.requested_device_scratch_kind]
            pinned_scratch_kind = {
                0: "unknown",
                1: "explicit-capacity",
            }[native.requested_pinned_scratch_kind]
            first_rejection = jpeg2000.Jpeg2000RejectionReason(native.first_rejection)
        except KeyError as exc:
            raise _core.CugeoRasterError(
                "native JPEG2000 preparation receipt contains an unknown enum value"
            ) from exc
        except ValueError as exc:
            raise _core.CugeoRasterError(
                "native JPEG2000 preparation receipt contains an unknown rejection value"
            ) from exc
        return {
            "schema_version": native.schema_version,
            "parser": parser,
            "container": container,
            "metadata_authority": metadata_authority,
            "codec": codec,
            "backend_policy": backend_policy,
            "first_rejection": first_rejection.label,
            "fallback": bool(native.fallback),
            "context": native.context,
            "stream": native.stream,
            "source_x_origin": native.source_x_origin,
            "source_y_origin": native.source_y_origin,
            "source_x_limit": native.source_x_limit,
            "source_y_limit": native.source_y_limit,
            "source_width": native.source_width,
            "source_height": native.source_height,
            "source_components": native.source_components,
            "source_precision": native.source_precision,
            "source_dtype": source_dtype,
            "reference_grid_bounds": (
                native.source_x_origin,
                native.source_y_origin,
                native.source_x_limit,
                native.source_y_limit,
            ),
            "resolution_levels": native.resolution_levels,
            "requested_device_scratch_kind": device_scratch_kind,
            "requested_device_scratch_capacity_bytes": _known_u64(
                native, "requested_device_scratch_capacity_bytes", 0
            ),
            "requested_pinned_scratch_kind": pinned_scratch_kind,
            "requested_pinned_scratch_capacity_bytes": _known_u64(
                native, "requested_pinned_scratch_capacity_bytes", 1
            ),
            "source_file_bytes": native.source_file_bytes,
            "storage_read_bytes": _known_u64(native, "storage_read_bytes", 2),
            "retained_compressed_bytes": native.retained_compressed_bytes,
            "compressed_host_allocation_calls": native.compressed_host_allocation_calls,
            "cugeo_raster_retained_host_bytes": native.cugeo_raster_retained_host_bytes,
            "preparation_duration_ns": native.preparation_duration_ns,
            "known_flags": native.known_flags,
            "backend": backend_policy,
            "source_shape": (
                native.source_height,
                native.source_width,
                native.source_components,
            ),
            "compressed_snapshot_residency": "host",
            "compressed_snapshot_shared": native.compressed_host_allocation_calls == 0,
            "allocator_api": {
                "device": "shared-pool-resource",
                "pinned": "shared-pool-resource",
            },
            "allocator_calls_may_block_host": True,
            "allocator_calls_may_synchronize_device": True,
            "device_scratch_capacity_bytes": (
                _known_u64(native, "requested_device_scratch_capacity_bytes", 0)
            ),
            "pinned_scratch_capacity_bytes": (
                _known_u64(native, "requested_pinned_scratch_capacity_bytes", 1)
            ),
            "scratch_accounting_scope": "shared-resource-cumulative-through-observation",
            **self._resource_facts,
        }

    def read_device_into(
        self,
        destination: Any,
        *,
        discard_levels: int = 0,
        window: _core.Window | None = None,
        stream: Any = None,
        wait_for_slot: bool = False,
    ) -> "Jpeg2000Execution | None":
        require_creator_process(self._creator_pid, "JPEG2000 prepared owner")
        stream_owner = self._stream_owner if stream is None else stream
        stream_value = self.stream if stream is None else _core._cuda_stream(stream, "JPEG2000 execution")[0]
        if self.closed:
            raise ValueError("Jpeg2000Prepared is closed")
        selection = _selection(discard_levels, window)
        raster, interface = _core._cuda_interface(destination, writable=True)
        _core._require_cuda_array_ready(interface, stream_value, "destination")
        while True:
            available = ct.c_void_p()
            with self._lifecycle_lock:
                if self.closed:
                    raise ValueError("Jpeg2000Prepared is closed")
                execution = Jpeg2000Execution(ct.c_void_p(), destination, self, stream_owner)
                receipt = _core._Jpeg2000ExecutionReceiptV1()
                receipt.abi_size = ct.sizeof(receipt)
                error = _core._error()
                try:
                    code = _core._lib().cugeo_raster_jpeg2000_prepared_enqueue_v1(
                        self._prepared, stream_value, ct.byref(selection), ct.byref(raster),
                        ct.byref(execution._execution), ct.byref(available), ct.byref(receipt), ct.byref(error))
                    jpeg2000._check_with_rejection(code, error, receipt, "enqueue")
                    if execution._execution:
                        if available:
                            _core._abort_process()
                        execution._receipt = receipt
                        if raster.bands > 1 and raster.pixel_stride_bytes < raster.band_stride_bytes:
                            execution._output_layout = "bsq"
                        execution._prepare_facts = {**self.explain(), "stream": stream_value,
                                                    "preparation_stream": self.stream}
                        return execution
                except BaseException as primary:
                    if not _close_resources((execution,), primary):
                        # A failed submission cannot return a live execution owner.
                        _JPEG2000_EXECUTION_LIFECYCLE.finalize(execution, _core._abort_process)
                    raise
                execution.close()
            _consume_availability(available, wait_for_slot)
            if not wait_for_slot:
                return None

    @_serialized
    def close(self) -> None:
        _JPEG2000_PREPARED_LIFECYCLE.close(
            self, _core._lib().cugeo_raster_jpeg2000_prepared_close_v1,
            _core._error, _core._check,
        )

    def __enter__(self) -> "Jpeg2000Prepared":
        if self.closed:
            raise ValueError("Jpeg2000Prepared is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        _JPEG2000_PREPARED_LIFECYCLE.finalize(self, _abort)


class Jpeg2000Execution:
    """In-flight direct nvJPEG2000 decode retaining all caller-owned objects."""

    def __init__(self, handle: ct.c_void_p, destination: Any,
                 prepared: Jpeg2000Prepared, stream_owner: Any) -> None:
        self._execution = handle
        self._lifecycle_lock = threading.RLock()
        self._creator_pid = os.getpid()
        self._pool_owner = None
        self._context_owner = None
        self.destination = destination
        self._prepared_owner = prepared
        self._creator_pid = prepared._creator_pid
        self._pool_owner = prepared._pool_owner
        self._context_owner = prepared._context_owner
        self._context_owner = prepared._context_owner
        self._scratch_resources = prepared._scratch_resources
        self._stream_owner = stream_owner
        self._receipt: Any = None
        self._prepare_facts: dict[str, Any] = {}

    def _read_receipt(self) -> Any:
        native = _core._Jpeg2000ExecutionReceiptV1()
        native.abi_size = ct.sizeof(native)
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_execution_get_receipt_v1(
                self._execution, ct.byref(native), ct.byref(error)
            ), error,
        )
        return native

    @_serialized
    def explain(self) -> dict[str, Any]:
        native = self._read_receipt()
        try:
            backend_policy = {
                1: "nvimagecodec",
                2: "direct-nvjpeg2000",
            }[native.backend_policy]
            first_rejection = jpeg2000.Jpeg2000RejectionReason(native.first_rejection)
            device_completion = {
                0: "pending",
                1: "complete",
                2: "failed",
            }[native.device_completion]
        except KeyError as exc:
            raise _core.CugeoRasterError(
                "native JPEG2000 execution receipt contains an unknown enum value"
            ) from exc
        except ValueError as exc:
            raise _core.CugeoRasterError(
                "native JPEG2000 execution receipt contains an unknown rejection value"
            ) from exc
        output_layout = getattr(self, "_output_layout", "pitched-bip")
        return {
            **self._prepare_facts,
            "backend_policy": backend_policy,
            "first_rejection": first_rejection.label,
            "fallback": bool(native.fallback),
            "device_completion": device_completion,
            "discard_levels": native.discard_levels,
            "resolution_bounds": (
                native.resolution_x_origin,
                native.resolution_y_origin,
                native.resolution_x_limit,
                native.resolution_y_limit,
            ),
            "resolution_dimensions": (
                native.resolution_width,
                native.resolution_height,
            ),
            "source_window": (
                native.source_window_x,
                native.source_window_y,
                native.source_window_width,
                native.source_window_height,
            ),
            "output_residency": "cuda-device",
            "output_layout": output_layout,
            "logical_output_bytes": native.logical_output_bytes,
            "addressed_output_bytes": native.addressed_output_bytes,
            "caller_output_capacity_bytes": native.caller_output_capacity_bytes,
            "cugeo_raster_output_allocation_calls": native.cugeo_raster_output_allocation_calls,
            "device_scratch_capacity_bytes": _known_u64(
                native, "device_scratch_capacity_bytes", 0
            ),
            "device_scratch_high_water_bytes": _known_u64(
                native, "device_scratch_high_water_bytes", 1
            ),
            "device_scratch_allocation_calls": native.device_scratch_allocation_calls,
            "pinned_scratch_capacity_bytes": _known_u64(
                native, "pinned_scratch_capacity_bytes", 2
            ),
            "pinned_scratch_high_water_bytes": _known_u64(
                native, "pinned_scratch_high_water_bytes", 3
            ),
            "pinned_scratch_allocation_calls": native.pinned_scratch_allocation_calls,
            "foreign_device_capacity_bytes": _known_u64(
                native, "foreign_device_capacity_bytes", 4
            ),
            "foreign_device_high_water_bytes": _known_u64(
                native, "foreign_device_high_water_bytes", 5
            ),
            "foreign_pinned_capacity_bytes": _known_u64(
                native, "foreign_pinned_capacity_bytes", 6
            ),
            "foreign_pinned_high_water_bytes": _known_u64(
                native, "foreign_pinned_high_water_bytes", 7
            ),
            "compressed_h2d_bytes": _known_u64(native, "compressed_h2d_bytes", 8),
            "d2h_bytes": _known_u64(native, "d2h_bytes", 9),
            "d2d_bytes": _known_u64(native, "d2d_bytes", 10),
            "conversion_bytes": native.conversion_bytes,
            "intermediate_bytes": native.intermediate_bytes,
            "band_map_upload_bytes": native.band_map_upload_bytes,
            "host_controller_wait_ns": _known_u64(
                native, "host_controller_wait_ns", 11
            ),
            "host_submission_ns": native.host_submission_ns,
            "raw_processing_status": (
                native.raw_processing_status
                if native.known_flags & (1 << 12)
                else None
            ),
            "known_flags": native.known_flags,
            "host_submission": native.host_submission_ns,
            "device_scratch": {
                "capacity_bytes": _known_u64(
                    native, "device_scratch_capacity_bytes", 0
                ),
                "high_water_bytes": _known_u64(
                    native, "device_scratch_high_water_bytes", 1
                ),
            },
            "pinned_host_scratch": {
                "capacity_bytes": _known_u64(
                    native, "pinned_scratch_capacity_bytes", 2
                ),
                "high_water_bytes": _known_u64(
                    native, "pinned_scratch_high_water_bytes", 3
                ),
            },
            "foreign_device_memory": {
                "capacity_bytes": _known_u64(
                    native, "foreign_device_capacity_bytes", 4
                ),
                "high_water_bytes": _known_u64(
                    native, "foreign_device_high_water_bytes", 5
                ),
            },
            "foreign_pinned_memory": {
                "capacity_bytes": _known_u64(
                    native, "foreign_pinned_capacity_bytes", 6
                ),
                "high_water_bytes": _known_u64(
                    native, "foreign_pinned_high_water_bytes", 7
                ),
            },
            "host_controller_wait": _known_u64(
                native, "host_controller_wait_ns", 11
            ),
            "backend": backend_policy,
            "layout": output_layout,
            "resolution_shape": (
                native.resolution_height,
                native.resolution_width,
            ),
            "window": (
                native.source_window_x,
                native.source_window_y,
                native.source_window_width,
                native.source_window_height,
            ),
            "output_allocation_calls": native.cugeo_raster_output_allocation_calls,
            "enqueue_explicit_stream_synchronize": False,
            "allocator_calls_may_block_host": True,
            "allocator_calls_may_synchronize_device": True,
        }

    @_serialized
    def query(self) -> bool:
        return _JPEG2000_EXECUTION_LIFECYCLE.query(
            self, _core._lib().cugeo_raster_jpeg2000_execution_query_v1,
            _core._error, _core._check,
        )

    @_serialized
    def wait(self) -> Any:
        _JPEG2000_EXECUTION_LIFECYCLE.wait(
            self, _core._lib().cugeo_raster_jpeg2000_execution_wait_v1,
            _core._error, _core._check,
        )
        return self.destination

    @_serialized
    def close(self) -> None:
        _JPEG2000_EXECUTION_LIFECYCLE.close(
            self, _core._lib().cugeo_raster_jpeg2000_execution_close_v1,
            _core._error, _core._check,
        )

    def __enter__(self) -> "Jpeg2000Execution | None":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        _JPEG2000_EXECUTION_LIFECYCLE.finalize(self, _abort)


def _sampling_grid_facts(grid):
    from .._resampling import imagery_method

    facts = {"sampling_destination_to_source": tuple(grid.destination_to_source),
             "executed_sampling": imagery_method(grid.interpolation).name,
             "source_resolution_shape": (int(grid.source_height), int(grid.source_width))}
    if grid.has_geometry:
        geometry = grid.geometry
        facts.update(requested_window=tuple(geometry.requested),
                     effective_window=tuple(geometry.effective),
                     coverage_window=tuple(geometry.coverage),
                     destination_to_source=tuple(geometry.destination_to_source))
    return facts


class Jpeg2000AffinePrepared:
    """Reusable direct-decode plus affine resources bound to one CUDA stream."""

    def __init__(
        self,
        handle: ct.c_void_p,
        source: Jpeg2000Source,
        stream_owner: Any,
        stream: int,
        destination_shape: tuple[int, int],
    ) -> None:
        self._prepared = handle
        self._lifecycle_lock = threading.RLock()
        self._creator_pid = os.getpid()
        self._pool_owner = None
        self._context_owner = None
        self._source = source
        self._stream_owner = stream_owner
        self.stream = stream
        self.destination_shape = destination_shape
        self._receipt: Any = None

    @property
    def closed(self) -> bool:
        return not bool(self._prepared)

    @property
    def scratch_shape(self) -> tuple[int, ...]:
        native = self._receipt.scratch
        if not self._receipt.decode_required:
            return ()
        if native.bands == 1:
            return int(native.height), int(native.width)
        return int(native.bands), int(native.height), int(native.width)

    @property
    def scratch_dtype(self) -> str:
        return {1: "uint8", 2: "uint16"}[int(self._receipt.scratch.dtype)]

    @_serialized
    def explain(self) -> dict[str, Any]:
        native = self._receipt
        decoder = native.decoder
        return {
            "route": "direct-nvjpeg2000+cugeo-raster-cuda-affine",
            "backend": "direct-nvjpeg2000",
            "compute_backend": "cugeo-raster-cuda-affine",
            "fallback": False,
            "decode_required": bool(native.decode_required),
            "discard_levels": int(native.discard_levels),
            "context": int(decoder.context),
            "stream": int(decoder.stream),
            "storage_read_bytes": _known_u64(decoder, "storage_read_bytes", 2),
            "retained_compressed_bytes": int(decoder.retained_compressed_bytes),
            "compressed_host_allocation_calls": int(
                decoder.compressed_host_allocation_calls
            ),
            "decode_scratch_shape": self.scratch_shape,
            "decode_scratch_dtype": self.scratch_dtype,
            "decode_scratch_required_bytes": int(native.scratch.extent_bytes),
            "sampled_scratch_required_bytes": int(native.sampled_scratch.extent_bytes),
            "allocator_calls_may_block_host": bool(
                native.allocator_calls_may_block_host
            ),
            "allocator_calls_may_synchronize_device": bool(
                native.allocator_calls_may_synchronize_device
            ),
            "compressed_snapshot_residency": "host",
            "destination_window": (int(native.destination_window.x), int(native.destination_window.y),
                                   int(native.destination_window.width), int(native.destination_window.height)),
            **_sampling_grid_facts(native.sampling),
        }

    def enqueue(
        self,
        *,
        decode_scratch: Any | None,
        destination: Any,
        status: Any,
        destination_validity: Any | None = None,
        sampled_scratch: Any | None = None,
        stream: Any = None,
        wait_for_slot: bool = False,
    ) -> "Jpeg2000AffineExecution | None":
        require_creator_process(self._creator_pid, "JPEG2000 affine prepared owner")
        stream_owner = self._stream_owner if stream is None else stream
        stream_value = self.stream if stream is None else _core._cuda_stream(stream, "JPEG2000 affine execution")[0]
        if self.closed:
            raise ValueError("Jpeg2000AffinePrepared is closed")
        scratch_native = _core._Raster()
        scratch_native.abi_size = ct.sizeof(scratch_native)
        scratch_native.dtype = int(self._receipt.scratch.dtype)
        scratch_native.width = int(self._receipt.scratch.width)
        scratch_native.height = int(self._receipt.scratch.height)
        scratch_native.bands = int(self._receipt.scratch.bands)
        scratch_native.row_stride_bytes = int(self._receipt.scratch.row_stride_bytes)
        scratch_native.pixel_stride_bytes = int(
            self._receipt.scratch.pixel_stride_bytes
        )
        scratch_native.band_stride_bytes = int(self._receipt.scratch.band_stride_bytes)
        scratch_interface = None
        if self._receipt.decode_required:
            if decode_scratch is None:
                raise ValueError("decode_scratch is required by this preparation")
            scratch_native, scratch_interface = _core._cuda_interface(
                decode_scratch, writable=True
            )
            _core._require_cuda_array_ready(
                scratch_interface, stream_value, "JPEG2000 affine decode scratch"
            )
        elif decode_scratch is not None:
            raise ValueError("all-outside preparation does not accept decode_scratch")
        destination_native, destination_interface = _core._cuda_interface(
            destination, writable=True
        )
        _core._require_cuda_array_ready(
            destination_interface, stream_value, "JPEG2000 affine destination"
        )
        pixels = self.destination_shape[0] * self.destination_shape[1]
        status, status_pointer, status_bytes, status_interface = (
            _core._device_byte_buffer_info(status, pixels, "JPEG2000 affine status")
        )
        _core._require_cuda_array_ready(
            status_interface, stream_value, "JPEG2000 affine status"
        )
        validity_pointer = 0
        validity_bytes = 0
        if destination_validity is not None:
            (
                destination_validity,
                validity_pointer,
                validity_bytes,
                validity_interface,
            ) = _core._device_byte_buffer_info(
                destination_validity,
                (pixels + 7) // 8,
                "JPEG2000 affine destination validity",
            )
            _core._require_cuda_array_ready(
                validity_interface, stream_value, "JPEG2000 affine destination validity"
            )
        io = _core._DecodeSamplingIo()
        io.abi_size = ct.sizeof(io)
        io.decode_scratch = scratch_native
        io.destination = destination_native
        io.status = status_pointer
        io.status_bytes = status_bytes
        io.destination_validity = validity_pointer
        io.destination_validity_bytes = validity_bytes
        if self._receipt.sampled_scratch.extent_bytes:
            sampled_scratch, pointer, extent, interface = _core._device_byte_buffer_info(
                sampled_scratch, int(self._receipt.sampled_scratch.extent_bytes),
                "JPEG2000 affine sampled scratch",
            )
            _core._require_cuda_array_ready(interface, stream_value, "JPEG2000 affine sampled scratch")
            io.sampled_scratch = pointer
            io.sampled_scratch_bytes = extent
        elif sampled_scratch is not None:
            raise ValueError("this preparation does not accept sampled_scratch")
        while True:
            available = ct.c_void_p()
            with self._lifecycle_lock:
                if self.closed:
                    raise ValueError("Jpeg2000AffinePrepared is closed")
                prepare_facts = {**self.explain(), "stream": stream_value,
                                 "preparation_stream": self.stream}
                execution = Jpeg2000AffineExecution(ct.c_void_p(), decode_scratch, sampled_scratch,
                    destination, status, destination_validity, self, stream_owner)
                execution._prepare_facts = prepare_facts
                receipt = _core._Jpeg2000AffineExecutionReceiptV1()
                receipt.abi_size = ct.sizeof(receipt)
                error = _core._error()
                try:
                    _core._check(_core._lib().cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(
                        self._prepared, stream_value, ct.byref(io), ct.byref(execution._execution),
                        ct.byref(available), ct.byref(receipt), ct.byref(error)), error)
                    if execution._execution:
                        if available:
                            _core._abort_process()
                        execution._receipt = receipt
                        return execution
                except BaseException as primary:
                    if not _close_resources((execution,), primary):
                        # A failed submission cannot return a live execution owner.
                        _JPEG2000_AFFINE_EXECUTION_LIFECYCLE.finalize(execution, _core._abort_process)
                    raise
                execution.close()
            _consume_availability(available, wait_for_slot)
            if not wait_for_slot:
                return None

    @_serialized
    def close(self) -> None:
        _JPEG2000_AFFINE_PREPARED_LIFECYCLE.close(
            self,
            _core._lib().cugeo_raster_jpeg2000_affine_prepared_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "Jpeg2000AffinePrepared":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        _JPEG2000_AFFINE_PREPARED_LIFECYCLE.finalize(self, _abort)


class Jpeg2000AffineExecution:
    """One combined same-stream decode and affine completion owner."""

    def __init__(
        self,
        handle: ct.c_void_p,
        decode_scratch: Any,
        sampled_scratch: Any,
        destination: Any,
        status: Any,
        destination_validity: Any,
        prepared: Jpeg2000AffinePrepared,
        stream_owner: Any,
    ) -> None:
        self._execution = handle
        self._lifecycle_lock = threading.RLock()
        self._creator_pid = os.getpid()
        self._pool_owner = None
        self._context_owner = None
        self.decode_scratch = decode_scratch
        self.sampled_scratch = sampled_scratch
        self.destination = destination
        self.status = status
        self.destination_validity = destination_validity
        self._prepared_owner = prepared
        self._creator_pid = prepared._creator_pid
        self._pool_owner = prepared._pool_owner
        self._context_owner = prepared._context_owner
        self._stream_owner = stream_owner
        self._receipt: Any = None
        self._prepare_facts: dict[str, Any] = {}

    @property
    def closed(self) -> bool:
        return not bool(self._execution)

    def _new_receipt(self) -> Any:
        native = _core._Jpeg2000AffineExecutionReceiptV1()
        native.abi_size = ct.sizeof(native)
        return native

    def _refresh(self) -> Any:
        native = self._new_receipt()
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_affine_execution_get_receipt_v1(
                self._execution, ct.byref(native), ct.byref(error)
            ),
            error,
        )
        self._receipt = native
        return native

    @_serialized
    def explain(self) -> dict[str, Any]:
        native = self._refresh()
        decoder = native.decoder
        compute = _core._compute_receipt_value(native.compute)
        decoder_d2d = (
            _known_u64(decoder, "d2d_bytes", 10)
            if native.decode_required
            else 0
        )
        decode_window = (
            int(decoder.source_window_x),
            int(decoder.source_window_y),
            int(decoder.source_window_width),
            int(decoder.source_window_height),
        ) if native.decode_required else None
        return {
            **self._prepare_facts,
            "route": "direct-nvjpeg2000+cugeo-raster-cuda-affine",
            "backend": "direct-nvjpeg2000",
            "compute_backend": compute.backend,
            "fallback": bool(native.fallback),
            "device_completion": {0: "pending", 1: "complete", 2: "failed"}[
                int(native.completion)
            ],
            "decode_required": bool(native.decode_required),
            "discard_levels": int(native.discard_levels),
            "window": decode_window,
            "logical_output_bytes": int(native.gather_bytes or compute.output_bytes),
            "decoded_bytes": (
                int(decoder.logical_output_bytes) if native.decode_required else 0
            ),
            "addressed_output_bytes": int(native.destination_capacity_bytes),
            "caller_output_capacity_bytes": int(native.destination_capacity_bytes),
            "caller_output_allocation_calls": 0,
            "output_allocation_calls": 0,
            "decode_scratch_capacity_bytes": int(
                native.decode_scratch_capacity_bytes
            ),
            "sampled_scratch_capacity_bytes": int(native.sampled_scratch_capacity_bytes),
            "band_map_upload_bytes": int(native.band_map_upload_bytes),
            "status_capacity_bytes": int(native.status_capacity_bytes),
            "destination_validity_capacity_bytes": int(
                native.destination_validity_capacity_bytes
            ),
            "intermediate_device_capacity_bytes": (
                int(native.decode_scratch_capacity_bytes)
                + int(native.sampled_scratch_capacity_bytes)
                + int(native.status_capacity_bytes)
                + int(native.destination_validity_capacity_bytes)
            ),
            "device_scratch_capacity_bytes": _known_u64(
                decoder, "device_scratch_capacity_bytes", 0
            ) if native.decode_required else None,
            "device_scratch_high_water_bytes": _known_u64(
                decoder, "device_scratch_high_water_bytes", 1
            ) if native.decode_required else None,
            "device_scratch_allocation_calls": (
                int(decoder.device_scratch_allocation_calls)
                if native.decode_required else 0
            ),
            "pinned_scratch_capacity_bytes": _known_u64(
                decoder, "pinned_scratch_capacity_bytes", 2
            ) if native.decode_required else None,
            "pinned_scratch_high_water_bytes": _known_u64(
                decoder, "pinned_scratch_high_water_bytes", 3
            ) if native.decode_required else None,
            "pinned_scratch_allocation_calls": (
                int(decoder.pinned_scratch_allocation_calls)
                if native.decode_required else 0
            ),
            "foreign_device_capacity_bytes": _known_u64(
                decoder, "foreign_device_capacity_bytes", 4
            ) if native.decode_required else None,
            "foreign_device_high_water_bytes": _known_u64(
                decoder, "foreign_device_high_water_bytes", 5
            ) if native.decode_required else None,
            "foreign_pinned_capacity_bytes": _known_u64(
                decoder, "foreign_pinned_capacity_bytes", 6
            ) if native.decode_required else None,
            "foreign_pinned_high_water_bytes": _known_u64(
                decoder, "foreign_pinned_high_water_bytes", 7
            ) if native.decode_required else None,
            "compressed_h2d_bytes": _known_u64(decoder, "compressed_h2d_bytes", 8)
            if native.decode_required else 0,
            "d2h_bytes": _known_u64(decoder, "d2h_bytes", 9)
            if native.decode_required else 0,
            "d2d_bytes": (
                None if decoder_d2d is None else
                decoder_d2d + int(compute.device_to_device_transfer_bytes) + int(native.gather_bytes)
            ),
            "host_controller_wait_ns": _known_u64(
                decoder, "host_controller_wait_ns", 11
            ) if native.decode_required else 0,
            "host_submission_ns": int(decoder.host_submission_ns)
            if native.decode_required else int(compute.submission_time_ns or 0),
            "conversion_bytes": int(compute.layout_conversion_bytes) + int(native.gather_bytes),
            "decoded_pixel_host_round_trip_bytes": int(
                native.decoded_pixel_host_round_trip_bytes
            ),
            "public_wait_count": int(native.public_wait_count),
            "allocator_calls_may_block_host": bool(
                native.allocator_calls_may_block_host
            ),
            "allocator_calls_may_synchronize_device": bool(
                native.allocator_calls_may_synchronize_device
            ),
            "compute": compute,
            "destination_window": (int(native.destination_window.x), int(native.destination_window.y),
                                   int(native.destination_window.width), int(native.destination_window.height)),
            **_sampling_grid_facts(native.sampling),
        }

    @_serialized
    def query(self) -> bool:
        native = self._new_receipt()
        complete = ct.c_int()
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_affine_execution_query_v1(
                self._execution, ct.byref(complete), ct.byref(native), ct.byref(error)
            ),
            error,
        )
        self._receipt = native
        return bool(complete.value)

    @_serialized
    def wait(self) -> Any:
        native = self._new_receipt()
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_affine_execution_wait_v1(
                self._execution, ct.byref(native), ct.byref(error)
            ),
            error,
        )
        self._receipt = native
        return self.destination

    @_serialized
    def close(self) -> None:
        _JPEG2000_AFFINE_EXECUTION_LIFECYCLE.close(
            self,
            _core._lib().cugeo_raster_jpeg2000_affine_execution_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "Jpeg2000AffineExecution | None":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        _JPEG2000_AFFINE_EXECUTION_LIFECYCLE.finalize(self, _abort)


for _public_class in (
    Jpeg2000Prepared,
    Jpeg2000Execution,
    Jpeg2000AffinePrepared,
    Jpeg2000AffineExecution,
):
    _public_class.__module__ = "cugeo.raster.io.jpeg2000"
del _public_class
