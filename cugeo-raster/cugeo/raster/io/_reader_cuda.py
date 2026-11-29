# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary dataset reads into caller-owned CUDA Array Interface output.

A read validates HW/CHW output and orders writes on the selected stream. Plain
nvTIFF and composed nearest JP2 arrays retain resources through background
retirement. Completed receipts observe execution before closing its owners.
A JPEG2000 source may retain compatible managed partition workers.
"""

from __future__ import annotations

from .._affine import from_native

import operator
import time
from dataclasses import dataclass, field
from typing import Any

from .. import _core
from .._ffi.lifecycle import _close_resources
from ._abi import _FlatCudaByteAllocation
from ._presentation import (
    _jpeg2000_auto_discard_level,
    _jpeg2000_resolution_shape,
    _read_presentation_fields,
    _requested_output_bytes,
)
from ._types import (
    DatasetReadReceipt,
    DType,
    ImageInfo,
    Layout,
    OverviewPolicy,
    Resampling,
)

_JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES = 256 * 1024 * 1024


@dataclass
class _DeviceRoute:
    """Device work one route submitted and the receipt facts it fixed.

    ``execution`` is waited, explained and closed, then each of ``resources``
    is closed in order. A route without an execution finished before it
    returned, and ``diagnostics`` holds its receipt. ``completed_facts`` may
    gather retained stage receipts after completion and before any owner closes.
    ``on_close_failure`` retains the actual failed route for its source's retry;
    successful routes never notify it.
    """

    route: str
    codec: str
    default_parser: str
    expected_backend: str | None
    direct_jpeg2000: bool
    discard_levels: int
    source_resolution_shape: tuple[int, int]
    resampling_executed: bool
    execution: Any = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    resources: tuple[Any, ...] = ()
    completed_facts: Any = None
    on_close_failure: Any = None

    def query(self):
        return self.execution is None or self.execution.query()

    def wait(self):
        if self.execution is not None:
            self.execution.wait()

    def explain(self):
        facts = self.diagnostics if self.execution is None else self.execution.explain()
        return facts if self.completed_facts is None else self.completed_facts(facts)

    def close(self):
        _close_read(self.execution, self.resources)


@dataclass
class _ReadResources:
    prepared: Any = None
    allocations: list[Any] = field(default_factory=list)
    stream: Any = None

    def close(self) -> None:
        failure: BaseException | None = None
        prepared_closed = self.prepared is None
        if self.prepared is not None:
            try:
                self.prepared.close()
                prepared_closed = True
            except BaseException as error:
                failure = error
        try:
            _close_resources(self.allocations, failure)
        except BaseException as error:
            failure = error
        if prepared_closed and self.stream is not None:
            try:
                _close_resources((self.stream,), failure)
            except BaseException as error:
                failure = error
        if failure is not None:
            raise failure


class _AllocatedReadOutput:
    def __init__(self, array: Any, stream: Any) -> None:
        self.owner = array
        pointer, stream = _core._cuda_stream(stream, "file allocation")
        self.__cuda_array_interface__ = {
            **array.__cuda_array_interface__,
            "strides": array.strides,
            "stream": 1 if pointer == 0 else pointer,
        }


def _read_cuda(
    dataset: Any,
    source: Any,
    info: ImageInfo,
    indexes: tuple[int, ...],
    scalar_index: bool,
    window: _core.Window,
    out: Any,
    *,
    window_is_default: bool,
    requested_size: tuple[int, int] | None,
    geometry: Any,
    resampling: Resampling,
    overview_policy: OverviewPolicy,
    image: int,
    policy: _core.ReadPolicy | None,
    memory_budget_bytes: int | None,
    backend: str | _core.ReadBackendPolicy | None,
    allow_sub_batches: bool | None,
    max_workers: int | None,
    cancellation: _core.ReadCancellation | None,
    stream: int | Any | None,
    context: int | Any | None,
    max_compressed_bytes: int | None,
    device_scratch_bytes: int | None,
    pinned_scratch_bytes: int | None,
    decoder_partitions: int | str,
    discard_levels: int | None,
    jpeg2000_pool: Any | None,
    return_receipt: bool,
    started: int,
    allocated_output: bool = False,
    tiff_plan: Any = None,
) -> Any:
    import numpy as np
    from . import _masks_cuda as bridge
    try:
        decoder_output = _AllocatedReadOutput(out, stream) if allocated_output else out
        raster, interface = bridge._descriptor(decoder_output, writable=True)
        conversion = np.dtype(interface["typestr"]) != np.dtype(info.dtype.value)
        interface_shape = tuple(int(value) for value in interface["shape"])
        if any(value <= 0 for value in interface_shape):
            raise ValueError("CUDA out dimensions must be positive")
        if scalar_index:
            if len(interface_shape) != 2:
                raise ValueError(
                    "CUDA out for a scalar band index must have shape (height, width)"
                )
        elif len(interface_shape) != 3:
            raise ValueError(
                "CUDA out for an index sequence must have shape (bands, height, width)"
            )
        full_indexes = tuple(range(1, info.bands + 1))
        selected = None if indexes == full_indexes else indexes
        from .._ffi.arrays import _physical_layout
        physical_layout = _physical_layout(raster)
        composed = (dataset._format == "jpeg2000" and resampling is Resampling.nearest
                    and getattr(backend, "value", backend) in (None, "nvjpeg2k")
                    and (geometry.boundless or geometry.has_fill_value
                         or memory_budget_bytes is not None or conversion
                         or physical_layout not in ("bip", "bsq", "single-band")))
        tiff_composed = dataset._format == "tiff" and resampling is Resampling.nearest
        if tiff_plan is not None and not tiff_composed:
            raise ValueError("a retained TIFF plan requires ordinary nearest TIFF dispatch")
        if tiff_composed and getattr(backend, "value", backend) not in (None, "nvtiff"):
            raise ValueError("TIFF CUDA reads require backend='nvtiff'")
    except BaseException as primary:
        if tiff_plan is not None:
            _close_resources((tiff_plan,), primary)
        raise
    separate_output = allocated_output and policy is None and memory_budget_bytes is None
    if tiff_composed:
        from ._tiff_pixels_cuda import read_composed
        device, element_bytes = read_composed(
            dataset, source, info, indexes, out, interface, raster, window,
            requested_size=requested_size, geometry=geometry, image=image,
            policy=policy, allow_sub_batches=allow_sub_batches, max_workers=max_workers,
            cancellation=cancellation, memory_budget_bytes=memory_budget_bytes,
            overview_policy=overview_policy, stream=stream, context=context,
            max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
            discard_levels=discard_levels, pool=jpeg2000_pool, plan=tiff_plan, separate_output=separate_output)
    elif composed:
        from ._jpeg2000_pixels_cuda import read_composed
        device, element_bytes = read_composed(
            dataset, source, info, indexes, out, interface, raster, window,
            requested_size=requested_size, geometry=geometry, image=image,
            policy=policy, allow_sub_batches=allow_sub_batches, max_workers=max_workers,
            cancellation=cancellation, memory_budget_bytes=memory_budget_bytes,
            overview_policy=overview_policy, stream=stream, context=context,
            max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
            discard_levels=discard_levels, pool=jpeg2000_pool, separate_output=separate_output)
    else:
        if dataset._format == "tiff" and selected is not None:
            raise _core.UnsupportedError(
                "device reads require every band once in source order"
            )
        if image != 0:
            raise _core.UnsupportedError(
                "the ordinary device reader currently supports image 0 only"
            )
        output_size = (int(raster.height), int(raster.width))
        if requested_size is not None and output_size != requested_size:
            raise ValueError("CUDA out does not match out_shape")
        if raster.bands != len(indexes):
            raise ValueError(f"CUDA out must contain {len(indexes)} bands")
        source_output = decoder_output
        source_interface = interface
        if conversion:
            import cupy as cp
            from .jpeg2000 import _current_cuda_context
            from .._operations.read_requests import _resolve_read_policy
            from ._mask_views_cuda import _ArrayView, _resource_error
            conversion_context = _current_cuda_context() if context is None else context
            stream = _current_read_stream() if stream is None else stream
            conversion_budget = _resolve_read_policy(None,
                memory_budget_bytes=memory_budget_bytes, backend=None,
                allow_sub_batches=None, max_workers=None).memory_budget_bytes
            destination_view = _ArrayView(out, interface)
            backing = bridge._backing_ledger([(destination_view, raster)])
            conversion_budget += bridge._output_budget_credit(
                destination_view, raster, separate_output=separate_output)
            source_bytes = _requested_output_bytes((len(indexes), *output_size),
                np.dtype(info.dtype.value).itemsize)
            if backing.total + source_bytes > conversion_budget:
                _resource_error("CUDA read source scratch and output backing exceed budget")
            with cp.cuda.ExternalStream(_core._cuda_stream(stream, "read conversion")[0]):
                sampled = cp.empty((*output_size, len(indexes)), dtype=info.dtype.value).transpose(2, 0, 1)
            source_output = _AllocatedReadOutput(sampled, stream)
            source_raster, source_interface = _core._cuda_interface(source_output, writable=True)
            bridge.finish_host_bytes(sampled, None, None, destination_view,
                retained_device_bytes=bridge._retained_backing_bytes([
                    (sampled, bridge._descriptor(sampled, writable=False)[0]),
                    (destination_view, raster)]), memory_budget_bytes=conversion_budget)
        else:
            source_raster, _ = _core._cuda_interface(decoder_output, writable=True)
        element_bytes = (
            np.dtype(info.dtype.value).itemsize
            if dataset._format == "jpeg2000" and physical_layout in ("bip", "bsq", "single-band")
            else _packed_cuda_output(source_raster, info.dtype)
        )
        if any(
            value is not None
            for value in (
                policy,
                memory_budget_bytes if not conversion else None,
                allow_sub_batches,
                max_workers,
                cancellation,
            )
        ):
            raise ValueError(
                "host read policy, cancellation, and worker options do not apply "
                "to device decoders"
            )
        if stream is None:
            from .jpeg2000 import _current_cuda_context
            _current_cuda_context()
            stream = _current_read_stream()
        if dataset._format == "tiff":
            device = _tiff_route(
                source, info, window, source_output, source_interface, window_is_default=window_is_default,
                resampling=resampling, backend=backend, stream=stream, context=context,
                max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
                pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
                discard_levels=discard_levels,
                geometry=geometry, output_size=output_size,
            )
        else:
            source_nodata = info.band_info[0].nodata
            device = _jpeg2000_route(
                source, info, window, source_output, source_interface, output_size,
                window_is_default=window_is_default, resampling=resampling,
                overview_policy=overview_policy, backend=backend, stream=stream, context=context,
                max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
                pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
                discard_levels=discard_levels, pool=jpeg2000_pool,
                source_nodata=source_nodata,
                geometry=geometry, indexes=selected,
            )
        if conversion:
            from ._pixels_cuda import finish_read
            device = finish_read(device, sampled, destination_view, specs=[], mask_inputs=(),
                cover=None, native_host=device.diagnostics.get("retained_source_host_bytes", 0),
                indexes=tuple(range(1, len(indexes) + 1)), fills=(), mode=0,
                stream=stream, producer_stream=stream, context=conversion_context,
                memory_budget_bytes=conversion_budget, owners=(source, stream))
            element_bytes = np.dtype(interface["typestr"]).itemsize
    if not return_receipt and (device.codec == "nvtiff" or composed):
        _retire_device_read(device, dataset._read_retirements)
        return out
    diagnostics = _wait_and_close(device)
    diagnostics.setdefault("physical_output_layout", physical_layout)
    diagnostics.setdefault("requested_window", tuple(geometry.requested))
    diagnostics.setdefault("effective_window", tuple(geometry.effective))
    diagnostics.setdefault("coverage_window", tuple(geometry.coverage))
    diagnostics.setdefault("destination_to_source", tuple(geometry.destination_to_source))
    if (device.codec == "nvtiff" and not device.resampling_executed
            and "source_window" in diagnostics):
        diagnostics["decode_window"] = tuple(
            diagnostics.get("source_window") or (0, 0, info.width, info.height))

    if device.direct_jpeg2000:
        diagnostics["decode_window"] = diagnostics.get("window")
        diagnostics["window"] = tuple(geometry.effective)
        diagnostics["discard_levels"] = device.discard_levels
        diagnostics["source_resolution_shape"] = device.source_resolution_shape
        diagnostics["resampling_executed"] = device.resampling_executed

    if device.expected_backend is not None and diagnostics.get("fallback") is not False:
        raise _core.CugeoRasterError(
            "direct JPEG2000 receipt did not report fallback=false"
        )
    if (
        device.expected_backend is not None
        and diagnostics.get("device_completion") != "complete"
    ):
        raise _core.CugeoRasterError(
            "direct JPEG2000 receipt did not report completed device execution"
        )
    if device.expected_backend is None and diagnostics.get("fallback") not in (
        None,
        False,
    ):
        raise _core.CugeoRasterError(
            "explicit device read backend reported an unexpected fallback"
        )
    if (
        device.expected_backend is not None
        and diagnostics.get("backend") != device.expected_backend
    ):
        raise _core.CugeoRasterError(
            "explicit JPEG2000 backend receipt contradicts the requested route"
        )

    receipt = _device_read_receipt(
        diagnostics, device, raster, interface_shape, element_bytes, indexes,
        window, image, resampling, overview_policy, decoder_partitions, started,
        allocated_output=allocated_output)
    return (out, receipt) if return_receipt else out


def _packed_cuda_output(raster: Any, dtype: DType) -> int:
    expected_dtype = {
        DType.UINT8: 1,
        DType.UINT16: 2,
        DType.FLOAT32: 3,
    }.get(dtype)
    if expected_dtype is None or int(raster.dtype) != expected_dtype:
        raise _core.UnsupportedError(f"CUDA out dtype conversion from {dtype.value} is unavailable", context={"origin": "binding"})
    element_bytes = {1: 1, 2: 2, 3: 4}[int(raster.dtype)]
    if (
        int(raster.data) % element_bytes
        or any(
            int(stride) % element_bytes
            for stride in (
                raster.row_stride_bytes,
                raster.pixel_stride_bytes,
                raster.band_stride_bytes,
            )
        )
        or (raster.bands > 1 and int(raster.band_stride_bytes) != element_bytes)
        or int(raster.pixel_stride_bytes) != int(raster.bands) * element_bytes
        or int(raster.row_stride_bytes)
        < int(raster.width) * int(raster.pixel_stride_bytes)
    ):
        raise _core.UnsupportedError(
            "CUDA out requires packed-component pitched BIP storage"
        )
    return element_bytes


def _device_read_receipt(diagnostics: dict[str, Any], device: _DeviceRoute,
                         raster: Any, interface_shape: tuple[int, ...],
                         element_bytes: int, indexes: tuple[int, ...], window: Any,
                         image: int, resampling: Resampling,
                         overview_policy: OverviewPolicy,
                         decoder_partitions: int | str, started: int, *,
                         allocated_output: bool = False) -> DatasetReadReceipt:
    def diagnostic_int(name: str) -> int | None:
        value = diagnostics.get(name)
        return None if value is None else int(value)

    logical_bytes = _requested_output_bytes(
        (int(raster.height), int(raster.width), int(raster.bands)), element_bytes,
    )
    reported_window = diagnostics.get("window")
    if device.expected_backend is not None and reported_window is None:
        raise _core.CugeoRasterError(
            "direct JPEG2000 receipt omitted the selected-resolution window"
        )
    if reported_window is None:
        receipt_window = window.flatten()
    else:
        try:
            receipt_window = tuple(reported_window)
        except (TypeError, ValueError) as error:
            raise _core.CugeoRasterError(
                "device backend receipt contains an invalid source window"
            ) from error
        if len(receipt_window) != 4:
            raise _core.CugeoRasterError(
                "device backend receipt contains an invalid source window"
            )
    reported_logical = diagnostic_int("logical_output_bytes")
    if reported_logical is not None and reported_logical != logical_bytes:
        raise _core.CugeoRasterError(
            "device backend receipt contradicts the caller output shape"
        )
    for extent_name in ("addressed_output_bytes", "caller_output_capacity_bytes"):
        reported_extent = diagnostic_int(extent_name)
        if reported_extent is not None and reported_extent != int(
            raster.extent_bytes
        ):
            raise _core.CugeoRasterError(
                "device backend receipt contradicts the caller output extent"
            )
    for allocation_name in (
        "output_allocation_calls",
        "caller_output_allocation_calls",
    ):
        allocation_calls = diagnostic_int(allocation_name)
        if (
            device.expected_backend is not None
            and allocation_name == "output_allocation_calls"
        ):
            if allocation_calls != 0:
                raise _core.CugeoRasterError(
                    "direct JPEG2000 receipt did not prove caller-owned output"
                )
            continue
        if allocation_calls not in (None, 0):
            raise _core.CugeoRasterError(
                "device backend allocated a substituted output unexpectedly"
            )
    allocations = diagnostic_int("operation_allocation_count")
    receipt = DatasetReadReceipt(
        route=device.route,
        storage=str(diagnostics.get("storage", "file")),
        parser=str(
            diagnostics.get(
                "parser", diagnostics.get("container_parser", device.default_parser)
            )
        ),
        codec="none" if diagnostics.get("decode_required") is False else str(
            diagnostics.get(
                "backend",
                diagnostics.get("codec_backend", diagnostics.get("codec", device.codec)),
            )
        ),
        image_index=image,
        source_window=receipt_window,
        **_read_presentation_fields(indexes, interface_shape, diagnostics.get("physical_output_layout", Layout.BIP.value), element_bytes),
        output_residency="cuda-device",
        resampling=resampling.name,
        fallback=False,
        synchronized=True,
        wait_count=int(diagnostics.get("wait_count", 1)),
        storage_read_bytes=diagnostic_int("storage_read_bytes"),
        decoded_bytes=(
            diagnostic_int("decoded_bytes")
            if "decoded_bytes" in diagnostics
            else logical_bytes
        ),
        caller_output_bytes=0 if allocated_output else int(raster.extent_bytes),
        allocated_output_bytes=int(raster.extent_bytes) if allocated_output else 0,
        hidden_copy_bytes=diagnostic_int("conversion_bytes") or 0,
        host_to_device_bytes=(
            diagnostic_int("host_to_device_bytes")
            if "host_to_device_bytes" in diagnostics
            else (
                diagnostic_int("h2d_bytes")
                if "h2d_bytes" in diagnostics
                else diagnostic_int("compressed_h2d_bytes")
            )
        ),
        device_to_host_bytes=(
            diagnostic_int("device_to_host_bytes")
            if "device_to_host_bytes" in diagnostics
            else diagnostic_int("d2h_bytes")
        ),
        device_to_device_bytes=(
            diagnostic_int("device_to_device_bytes")
            if "device_to_device_bytes" in diagnostics
            else diagnostic_int("d2d_bytes")
        ),
        transient_host_bytes=diagnostic_int("transient_host_bytes"),
        retained_host_bytes=diagnostic_int("retained_host_bytes") if device.completed_facts is not None else diagnostic_int("retained_compressed_bytes"),
        device_scratch_capacity_bytes=diagnostic_int(
            "device_scratch_capacity_bytes"
        ),
        pinned_scratch_capacity_bytes=diagnostic_int(
            "pinned_scratch_capacity_bytes"
        ),
        device_scratch_high_water_bytes=diagnostic_int(
            "device_scratch_high_water_bytes"
        ),
        pinned_scratch_high_water_bytes=diagnostic_int(
            "pinned_scratch_high_water_bytes"
        ),
        foreign_device_capacity_bytes=diagnostic_int(
            "foreign_device_capacity_bytes"
        ),
        foreign_device_high_water_bytes=diagnostic_int(
            "foreign_device_high_water_bytes"
        ),
        foreign_pinned_capacity_bytes=diagnostic_int(
            "foreign_pinned_capacity_bytes"
        ),
        foreign_pinned_high_water_bytes=diagnostic_int(
            "foreign_pinned_high_water_bytes"
        ),
        operation_allocation_count=None if allocations is None else allocations + int(allocated_output),
        intermediate_device_capacity_bytes=(
            diagnostic_int("intermediate_device_capacity_bytes") or 0
        ),
        intermediate_device_allocation_count=(
            diagnostic_int("intermediate_device_allocation_count")
            if "intermediate_device_allocation_count" in diagnostics
            else (
                (1 if diagnostics.get("decode_required") else 0)
                + (
                    1
                    if device.route
                    == "direct-nvjpeg2000+cugeo-raster-cuda-affine-synchronous"
                    else 0
                )
            )
        ),
        decoded_pixel_host_round_trip_bytes=(
            diagnostic_int("decoded_pixel_host_round_trip_bytes") or 0
        ),
        device_allocator_calls_may_block_host=bool(
            allocated_output or diagnostics.get("allocator_calls_may_block_host", False)
        ),
        device_allocator_calls_may_synchronize_device=bool(
            allocated_output or diagnostics.get("allocator_calls_may_synchronize_device", False)
        ),
        host_controller_wait_ns=diagnostic_int("host_controller_wait_ns"),
        total_time_ns=time.perf_counter_ns() - started,
        memory_accounting=diagnostics.get("memory_accounting", (
            "known-fields-exact; "
            f"scratch-high-water={diagnostics.get('scratch_accounting_scope', 'operation')}; "
            "intermediate-device-capacity-and-allocation-count-exact; "
            "None-means-unexposed-foreign-fact"
        )),
        decoder_partitions_requested=(
            decoder_partitions
            if device.direct_jpeg2000
            else None
        ),
        decoder_partitions_effective=(0 if diagnostics.get("decode_required") is False
                                      else int(diagnostics.get("partition_count", 1))),
        overview_policy=overview_policy.value,
        source_resolution_level=device.discard_levels,
        source_resolution_shape=device.source_resolution_shape,
        resampling_executed=device.resampling_executed,
        requested_window=diagnostics.get("requested_window"),
        effective_window=diagnostics.get("effective_window"),
        coverage_window=diagnostics.get("coverage_window"),
        decode_window=diagnostics.get("decode_window"),
        destination_to_source=diagnostics.get("destination_to_source"),
        sampling_destination_to_source=diagnostics.get("sampling_destination_to_source"),
        executed_sampling=diagnostics.get("executed_sampling"),
    )
    return receipt


def _current_read_stream() -> Any:
    return _core._cuda_stream(None, "file read")[1]


def _retire_device_read(device: _DeviceRoute, retirements: list[Any]) -> None:
    from .._ffi.retirement import retire_operation

    scope = {"nvtiff": "tiff", "direct-nvjpeg2000": "jpeg2000"}.get(device.codec)
    retire_operation(lambda: _wait_and_close(device), retirements, scope=scope)


def _notify_close_failure(device: _DeviceRoute, primary: BaseException) -> None:
    if device.on_close_failure is not None:
        try:
            device.on_close_failure(device)
        except BaseException as notification:
            if notification is not primary:
                primary.add_note(f"device read failed-close notification also failed: {notification}")


def _wait_and_close(device: _DeviceRoute) -> dict[str, Any]:
    primary = None
    try:
        if device.execution is None:
            return device.diagnostics
        device.execution.wait()
        facts = device.execution.explain()
        return facts if device.completed_facts is None else device.completed_facts(facts)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            closed = _close_read(device.execution, device.resources, primary)
        except BaseException as cleanup:
            _notify_close_failure(device, cleanup)
            raise
        if not closed:
            _notify_close_failure(device, primary)


def _wait_and_close_execution(execution: Any, resources: tuple[Any, ...] = ()) -> dict[str, Any]:
    primary = None
    try:
        execution.wait()
        return execution.explain()
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_read(execution, resources, primary)


def _close_read(execution: Any, resources: Any,
                primary: BaseException | None = None) -> bool:
    if execution is not None and not _close_resources((execution,), primary):
        return False
    return _close_resources(resources, primary)


def _tiff_route(
    source: Any, info: ImageInfo, window: _core.Window, out: Any, interface: dict[str, Any],
    *, window_is_default: bool, resampling: Resampling,
    backend: str | _core.ReadBackendPolicy | None, stream: int | Any | None,
    context: int | Any | None, max_compressed_bytes: int | None,
    device_scratch_bytes: int | None, pinned_scratch_bytes: int | None,
    decoder_partitions: int | str, discard_levels: int | None,
    geometry: Any, output_size: tuple[int, int],
) -> _DeviceRoute:
    if decoder_partitions != "auto":
        raise ValueError("decoder_partitions currently applies only to JPEG2000")
    if stream is None:
        raise ValueError(
            "TIFF CUDA Array Interface reads require a selected CUDA stream"
        )
    stream_value, stream = _core._cuda_stream(stream, "dataset device read")
    _core._require_cuda_array_ready(interface, stream_value, "CUDA out")
    if (
        any(
            value is not None
            for value in (
                context,
                max_compressed_bytes,
                device_scratch_bytes,
                pinned_scratch_bytes,
            )
        )
        or discard_levels is not None
    ):
        raise ValueError(
            "JPEG2000 context, capacity, scratch, and discard_levels do not "
            "apply to TIFF"
        )
    if backend not in (None, "nvtiff"):
        raise ValueError("TIFF CUDA reads require backend='nvtiff'")
    sampled = (
        resampling is not Resampling.nearest or geometry.boundless or geometry.has_fill_value
        or tuple(geometry.requested) != tuple(geometry.effective)
        or any(value != int(value) for value in geometry.requested)
        or output_size != (window.height, window.width)
    )
    if sampled:
        execution, resources, native_host = _tiff_sampling_read(source, info, out, interface,
            geometry, output_size, resampling, stream)
        return _DeviceRoute(
            route="direct-nvtiff+cugeo-raster-cuda-sampling", codec="nvtiff",
            default_parser="native-tiff+nvtiff-validation", expected_backend=None,
            direct_jpeg2000=False, discard_levels=0,
            source_resolution_shape=(info.height, info.width), resampling_executed=True,
            execution=execution, resources=resources,
            diagnostics={"retained_source_host_bytes": native_host},
        )
    execution = source.read_device_into_nvtiff(
        out,
        stream=stream,
        window=None if window_is_default else window,
    )
    return _DeviceRoute(
        route="direct-nvtiff-synchronous",
        codec="nvtiff",
        default_parser="nvtiff",
        expected_backend=None,
        direct_jpeg2000=False,
        discard_levels=0,
        source_resolution_shape=(info.height, info.width),
        resampling_executed=False,
        execution=execution,
    )


def _tiff_sampling_read(source: Any, info: ImageInfo, out: Any, interface: Any,
                        geometry: Any, output_size: tuple[int, int],
                        method: Resampling, stream: Any) -> tuple[Any, tuple[Any, ...], int]:
    import numpy as np
    from .. import _read_geometry
    from ..windows import Window
    from .._layout_cuda import CudaLayoutCopy
    from ._tiff_sampling import _TiffWindowPrepared
    from ._tiff_pixels_cuda import _record_bytes

    resources = _ReadResources()
    execution = None
    _, stream = _core._cuda_stream(stream, "TIFF window sampling")
    from .jpeg2000 import _current_cuda_context
    context = _current_cuda_context()
    try:
        request = _read_geometry.request(Window(*geometry.requested), info, output_size,
            boundless=bool(geometry.boundless),
            fill_value=geometry.fill_value if geometry.has_fill_value else None)
        prepared = _TiffWindowPrepared(source, request, method, stream)
        resources.prepared = prepared
        native_host = _record_bytes((prepared.record_cost(),))
        scratch = None
        s = prepared._receipt.scratch
        if s.extent_bytes:
            dtype = np.dtype(info.dtype.value)
            plan = CudaLayoutCopy((s.bands, s.height, s.width), dtype, context=context)
            allocation_error = None
            try:
                scratch = plan.allocate_bip(row_pitch_alignment_bytes=dtype.itemsize, capacity_bytes=s.extent_bytes)
                resources.allocations.append(scratch)
            except BaseException as error:
                allocation_error = error
                raise
            finally:
                _close_resources((plan,), allocation_error)
        pixels = output_size[0] * output_size[1]
        plan = CudaLayoutCopy((1, pixels, 1), np.dtype("uint8"), context=context)
        allocation_error = None
        try:
            status = plan.allocate_bip(row_pitch_alignment_bytes=1, capacity_bytes=pixels)
            resources.allocations.insert(0, status)
        except BaseException as error:
            allocation_error = error
            raise
        finally:
            _close_resources((plan,), allocation_error)
        execution = prepared.enqueue(scratch, out, _FlatCudaByteAllocation(status, pixels))
        return execution, (resources,), native_host
    except BaseException as primary:
        _close_read(execution, (resources,), primary)
        raise


def _jpeg2000_route(
    source: Any, info: ImageInfo, window: _core.Window, out: Any, interface: dict[str, Any],
    output_size: tuple[int, int], *, window_is_default: bool, resampling: Resampling,
    overview_policy: OverviewPolicy, backend: str | _core.ReadBackendPolicy | None,
    stream: int | Any | None, context: int | Any | None,
    max_compressed_bytes: int | None, device_scratch_bytes: int | None,
    pinned_scratch_bytes: int | None, decoder_partitions: int | str, discard_levels: int | None,
    pool: Any | None,
    source_nodata: float | None,
    geometry: Any,
    composition: Any = None,
    indexes: tuple[int, ...] | None = None,
) -> _DeviceRoute:
    selected_backend = "nvjpeg2k" if backend is None else backend
    if selected_backend not in ("nvjpeg2k", "nvimagecodec"):
        raise ValueError(
            "JPEG2000 CUDA reads require backend='nvjpeg2k' or "
            "backend='nvimagecodec'"
        )
    if pool is not None and selected_backend != "nvjpeg2k":
        raise ValueError("jpeg2000_pool requires backend='nvjpeg2k'")
    route = _nvjpeg2k_route if selected_backend == "nvjpeg2k" else _nvimagecodec_route
    return route(
        source, info, window, out, interface, output_size,
        window_is_default=window_is_default, resampling=resampling,
        overview_policy=overview_policy, stream=stream, context=context,
        max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
        pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
        discard_levels=discard_levels,
        indexes=indexes,
        **({"pool": pool, "source_nodata": source_nodata, "geometry": geometry, "composition": composition}
           if selected_backend == "nvjpeg2k" else {}),
    )


def _nvimagecodec_route(
    source: Any, info: ImageInfo, window: _core.Window, out: Any, interface: dict[str, Any],
    output_size: tuple[int, int], *, window_is_default: bool, resampling: Resampling,
    overview_policy: OverviewPolicy, stream: int | Any | None, context: int | Any | None,
    max_compressed_bytes: int | None, device_scratch_bytes: int | None,
    pinned_scratch_bytes: int | None, decoder_partitions: int | str, discard_levels: int | None,
    indexes: tuple[int, ...] | None = None,
) -> _DeviceRoute:
    if decoder_partitions != "auto":
        raise ValueError(
            "decoder_partitions applies only to backend='nvjpeg2k'"
        )
    if stream is None:
        raise ValueError(
            "nvImageCodec reads require a selected CUDA stream"
        )
    stream_value = _core._cuda_stream(
        stream, "dataset device read"
    )[0]
    _core._require_cuda_array_ready(interface, stream_value, "CUDA out")
    if output_size != (window.height, window.width):
        raise _core.UnsupportedError(
            "nvImageCodec JPEG2000 device resampling is unsupported"
        )
    if (
        any(
            value is not None
            for value in (
                context,
                max_compressed_bytes,
                device_scratch_bytes,
                pinned_scratch_bytes,
            )
        )
        or discard_levels is not None
    ):
        raise ValueError(
            "direct nvJPEG2000 capacity, scratch, context, and resolution "
            "options do not apply to the nvImageCodec comparator"
        )
    from ._jpeg2000_masks import record_cost, record_payload_bytes
    native_host = record_payload_bytes((record_cost(source),))
    execution = source.read_device_into_nvimagecodec(
        out,
        stream=stream,
        window=None if window_is_default else window,
        indexes=indexes,
    )
    return _DeviceRoute(
        route="jpeg2000-source-device-synchronous",
        codec="nvimagecodec/nvjpeg2000",
        diagnostics={"retained_source_host_bytes": native_host},
        default_parser="cugeo-raster-jpeg2000",
        expected_backend=None,
        direct_jpeg2000=False,
        discard_levels=0,
        source_resolution_shape=(info.height, info.width),
        resampling_executed=False,
        execution=execution,
    )


def _nvjpeg2k_route(
    source: Any, info: ImageInfo, window: _core.Window, out: Any, interface: dict[str, Any],
    output_size: tuple[int, int], *, window_is_default: bool, resampling: Resampling,
    overview_policy: OverviewPolicy, stream: int | Any | None, context: int | Any | None,
    max_compressed_bytes: int | None, device_scratch_bytes: int | None,
    pinned_scratch_bytes: int | None, decoder_partitions: int | str, discard_levels: int | None,
    pool: Any | None,
    source_nodata: float | None,
    geometry: Any,
    composition: Any = None,
    indexes: tuple[int, ...] | None = None,
) -> _DeviceRoute:
    from .jpeg2000 import _current_cuda_context

    context_value = (
        _current_cuda_context()
        if context is None
        else operator.index(getattr(context, "ptr", context))
    )
    if context_value <= 0:
        raise ValueError(
            "direct nvJPEG2000 reads require a non-null CUDA context"
        )
    source._retry_failed_read_routes()
    if max_compressed_bytes is None:
        max_compressed_bytes = _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES
    from ..windows import Window
    window = Window(*geometry.effective)
    new_geometry = (
        geometry.boundless or geometry.has_fill_value
        or tuple(geometry.requested) != tuple(geometry.effective)
        or any(value != int(value) for value in geometry.requested)
    )
    if discard_levels is None:
        effective_discard_levels = (
            _jpeg2000_auto_discard_level(
                window.width,
                window.height,
                output_size[1],
                output_size[0],
                source.info.resolution_levels,
            )
            if overview_policy is OverviewPolicy.AUTO
            else 0
        )
    else:
        effective_discard_levels = operator.index(discard_levels)
        if effective_discard_levels < 0:
            raise ValueError("discard_levels must be nonnegative")
        if (
            overview_policy is OverviewPolicy.BASE
            and effective_discard_levels != 0
        ):
            raise ValueError(
                "overview_policy='base' conflicts with nonzero discard_levels"
            )
    if effective_discard_levels >= source.info.resolution_levels:
        raise ValueError(
            "discard_levels is outside the JPEG2000 resolution ladder"
        )
    source_resolution_shape = _jpeg2000_resolution_shape(
        info, effective_discard_levels
    )
    full_source_window = (
        window.col_off == 0
        and window.row_off == 0
        and window.width == info.width
        and window.height == info.height
    )
    direct_selected_resolution = (
        not new_geometry and full_source_window and output_size == source_resolution_shape
    )
    direct_native_window = (
        not new_geometry and effective_discard_levels == 0
        and output_size == (window.height, window.width)
    )
    needs_affine = not (
        direct_selected_resolution or direct_native_window
    )
    partitioned_native = (
        not new_geometry and not needs_affine
        and full_source_window
        and hasattr(source, "read_partitioned_device_into")
    )
    partitioned_affine = (
        ((not new_geometry and needs_affine and full_source_window
          and effective_discard_levels == 0)
         or (composition is not None and resampling is Resampling.nearest
             and not partitioned_native))
        and hasattr(source, "read_partitioned_affine_device_into")
    )
    resampling_executed = needs_affine or partitioned_affine
    if (
        decoder_partitions != "auto" and not (composition is not None and decoder_partitions == 1)
        and not partitioned_native
        and not partitioned_affine
    ):
        from ._masks import unsupported
        unsupported("explicit decoder_partitions require a full-source, "
                    "full-source selected-resolution read or base-resolution affine read")
    diagnostics: dict[str, Any] = {}
    resources: tuple[Any, ...] = ()
    if partitioned_native or partitioned_affine:
        partition_result = _partitioned_read(
            source, window, out, interface, output_size, resampling=resampling,
            stream=stream, context_value=context_value,
            max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes, decoder_partitions=decoder_partitions,
            effective_discard_levels=effective_discard_levels,
            partitioned_affine=partitioned_affine, pool=pool,
            source_nodata=None if resampling is Resampling.nearest else source_nodata,
            geometry=geometry,
            indexes=indexes,
            retained=(None if composition is None else composition[2](
                partitioned_affine, effective_discard_levels, source_resolution_shape)),
        )
        if composition is not None:
            return partition_result
        route, diagnostics = partition_result
        from ._jpeg2000_masks import record_cost, record_payload_bytes
        workers = source._partition_workers
        costs = [record_cost(source, owner) for owner in workers.prepared] if workers is not None else []
        diagnostics["retained_source_host_bytes"] = (
            record_payload_bytes(costs) - sum(cost.execution_payload_bytes for cost in costs)
            if costs else record_payload_bytes((record_cost(source),)))
        execution = None
    elif needs_affine or composition is not None:
        if composition is not None:
            out, interface = composition[0]()
        execution, resources, native_host = _affine_read(
            source, window, out, interface, output_size, resampling=resampling,
            stream=stream, context_value=context_value,
            max_compressed_bytes=max_compressed_bytes, device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes,
            effective_discard_levels=effective_discard_levels, pool=pool,
            source_nodata=source_nodata, geometry=geometry, indexes=indexes,
        )
        diagnostics["retained_source_host_bytes"] = native_host
        route = "direct-nvjpeg2000+cugeo-raster-cuda-affine-synchronous"
    else:
        if stream is None:
            raise ValueError(
                "this JPEG2000 read requires a selected CUDA stream"
            )
        stream_value = _core._cuda_stream(
            stream, "dataset device read"
        )[0]
        _core._require_cuda_array_ready(interface, stream_value, "CUDA out")
        execution = source.read_device_into(
            out,
            context=context_value,
            stream=stream_value,
            max_compressed_bytes=max_compressed_bytes,
            backend="nvjpeg2k",
            device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes,
            discard_levels=effective_discard_levels,
            window=None if window_is_default else window,
            pool=pool, wait_for_slot=True, indexes=indexes,
        )
        try:
            from ._jpeg2000_masks import record_cost, record_payload_bytes
            diagnostics["retained_source_host_bytes"] = record_payload_bytes((record_cost(source),))
        except BaseException as primary:
            _close_read(execution, resources, primary)
            raise
        route = "jpeg2000-source-device-synchronous"
    result = _DeviceRoute(
        route=route,
        codec="direct-nvjpeg2000",
        default_parser="cugeo-raster-jpeg2000",
        expected_backend="direct-nvjpeg2000",
        direct_jpeg2000=True,
        discard_levels=effective_discard_levels,
        source_resolution_shape=source_resolution_shape,
        resampling_executed=resampling_executed,
        execution=execution,
        diagnostics=diagnostics,
        resources=resources,
    )
    return result if composition is None else composition[1](result)


def _partitioned_read(
    source: Any, window: _core.Window, out: Any, interface: dict[str, Any],
    output_size: tuple[int, int], *, resampling: Resampling, stream: int | Any | None,
    context_value: int, max_compressed_bytes: int, device_scratch_bytes: int | None,
    pinned_scratch_bytes: int | None,
    decoder_partitions: int | str,
    effective_discard_levels: int,
    partitioned_affine: bool,
    pool: Any | None,
    source_nodata: float | None,
    geometry: Any,
    retained: Any = None,
    indexes: tuple[int, ...] | None = None,
) -> Any:
    if stream is None:
        producer_stream = _core._cuda_array_producer_stream(
            interface, "CUDA out"
        )
    else:
        producer_stream = _core._cuda_stream(
            stream, "dataset device read"
        )[0]
        if retained is None:
            _core._require_cuda_array_ready(
                interface, producer_stream, "CUDA out"
            )
    if partitioned_affine:
        transform = from_native(tuple(geometry.destination_to_source))
        from .. import _read_geometry
        from ..windows import Window
        read_request = _read_geometry.request(
            Window(*geometry.requested), source.info, output_size,
            boundless=bool(geometry.boundless),
            fill_value=geometry.fill_value if geometry.has_fill_value else None)
        diagnostics = source.read_partitioned_affine_device_into(
            out,
            destination_shape=output_size,
            destination_to_source=transform,
            resampling=resampling,
            source_nodata=source_nodata,
            context=context_value,
            producer_stream=producer_stream,
            partitions=decoder_partitions,
            max_compressed_bytes=operator.index(
                max_compressed_bytes
            ),
            device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes,
            pool=pool,
            **({"_retained": retained} if retained is not None else {}),
            _read_geometry=read_request,
            discard_levels=effective_discard_levels,
            indexes=indexes,
        )
        route = (
            "direct-nvjpeg2000+cugeo-raster-cuda-affine-"
            "partitioned-synchronous"
        )
    else:
        diagnostics = source.read_partitioned_device_into(
            out,
            context=context_value,
            producer_stream=producer_stream,
            partitions=decoder_partitions,
            max_compressed_bytes=operator.index(
                max_compressed_bytes
            ),
            device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes,
            pool=pool,
            **({"_retained": retained} if retained is not None else {}),
            discard_levels=effective_discard_levels,
            indexes=indexes,
        )
        route = (
            "direct-nvjpeg2000-resolution-partitioned-synchronous"
            if effective_discard_levels
            else "direct-nvjpeg2000-partitioned-synchronous"
        )
    return (route, diagnostics) if retained is None else diagnostics


def _affine_read(
    source: Any, window: _core.Window, out: Any, interface: dict[str, Any],
    output_size: tuple[int, int], *, resampling: Resampling, stream: int | Any | None,
    context_value: int, max_compressed_bytes: int, device_scratch_bytes: int | None,
    pinned_scratch_bytes: int | None,
    effective_discard_levels: int,
    pool: Any | None,
    source_nodata: float | None,
    geometry: Any,
    indexes: tuple[int, ...] | None = None,
) -> tuple[Any, tuple[Any, ...], int]:
    stream_value = _core._cuda_stream(
        stream, "dataset device read")[0]
    _core._require_cuda_array_ready(interface, stream_value, "CUDA out")
    stream_owner = stream
    import numpy as np

    from .._layout_cuda import CudaLayoutCopy

    resources = _ReadResources()
    execution = None
    try:
        from .. import _read_geometry
        from ..windows import Window
        read_request = _read_geometry.request(
            Window(*geometry.requested), source.info, output_size,
            boundless=bool(geometry.boundless),
            fill_value=geometry.fill_value if geometry.has_fill_value else None,
        )
        prepared = source._prepare_window_device(
            destination_shape=output_size, geometry=read_request,
            context=context_value, stream=stream_owner,
            max_compressed_bytes=max_compressed_bytes, resampling=resampling,
            source_nodata=source_nodata, discard_levels=effective_discard_levels,
            device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes, pool=pool, indexes=indexes,
        )
        resources.prepared = prepared
        from ._jpeg2000_masks import record_cost, record_payload_bytes
        native_host = record_payload_bytes((record_cost(source, prepared),))
        decode_scratch_owner = None
        if prepared.scratch_shape:
            scratch_shape = ((1, *prepared.scratch_shape)
                             if len(prepared.scratch_shape) == 2 else prepared.scratch_shape)
            scratch_dtype = np.dtype(prepared.scratch_dtype)
            scratch_plan = CudaLayoutCopy(scratch_shape, scratch_dtype, context=context_value)
            allocation_error = None
            try:
                decode_scratch_owner = scratch_plan.allocate_bip(
                    row_pitch_alignment_bytes=scratch_dtype.itemsize,
                    capacity_bytes=int(prepared._receipt.scratch.extent_bytes),
                )
                resources.allocations.append(decode_scratch_owner)
            except BaseException as error:
                allocation_error = error
                raise
            finally:
                _close_resources((scratch_plan,), allocation_error)
        def allocate_bytes(size):
            plan = CudaLayoutCopy((1, size, 1), np.dtype("uint8"), context=context_value)
            primary = None
            try:
                owner = plan.allocate_bip(row_pitch_alignment_bytes=1, capacity_bytes=size)
                resources.allocations.insert(0, owner)
            except BaseException as error:
                primary = error
                raise
            finally:
                _close_resources((plan,), primary)
            return _FlatCudaByteAllocation(owner, size)

        status_pixels = output_size[0] * output_size[1]
        affine_status = allocate_bytes(status_pixels)
        sampled_bytes = prepared._receipt.sampled_scratch.extent_bytes
        execution = prepared.enqueue(
            decode_scratch=decode_scratch_owner, destination=out,
            status=affine_status, stream=stream_owner, wait_for_slot=True,
            sampled_scratch=allocate_bytes(sampled_bytes) if sampled_bytes else None,
        )
        return execution, (resources,), native_host
    except BaseException as primary:
        _close_read(execution, (resources,), primary)
        raise
