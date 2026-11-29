# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native nvTIFF decode/sampling ownership for ordinary scalar reads."""

from __future__ import annotations

import ctypes as ct
import os
from typing import Any

from .. import _core
from .._ffi.errors import DatasetIOShapeError, operation_context
from .._ffi.lifecycle import HandleLifecycle, require_creator_process, _close_resources
from .._ffi.structures import _DecodeSamplingIo, _NvTiffWindowReceipt, _NvTiffRecordCost

_PREPARED = HandleLifecycle("_handle", retained=(("_owners", None),))
_EXECUTION = HandleLifecycle("_handle", retained=(("_owners", None),))


def _receipt() -> Any:
    value = _NvTiffWindowReceipt()
    value.abi_size = ct.sizeof(value)
    return value


class _TiffWindowPrepared:
    def __init__(self, source: Any, geometry: Any, method: Any, stream: Any, *, image: int = 0,
                 ordinary_read: bool = False, device_resource: Any = None,
                 pinned_resource: Any = None) -> None:
        from .._resampling import imagery_id

        self._handle = ct.c_void_p()
        self.stream, stream = _core._cuda_stream(stream, "TIFF window sampling")
        self._owners = (source, stream, device_resource, pinned_resource)
        self._creator_pid = os.getpid()
        self._receipt = _receipt()
        error = _core._error()
        _core._check(_core._lib().cugeo_raster_nvtiff_window_prepare(
            source._source, image, ct.byref(geometry), imagery_id(method),
            self.stream, int(ordinary_read),
            None if device_resource is None else device_resource._handle,
            None if pinned_resource is None else pinned_resource._handle,
            ct.byref(self._handle), ct.byref(self._receipt), ct.byref(error)), error)

    def record_cost(self) -> Any:
        require_creator_process(self._creator_pid, "TIFF sampling preparation")
        value = _NvTiffRecordCost()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(_core._lib().cugeo_raster_nvtiff_window_record_cost(
            self._handle, ct.byref(value), ct.byref(error)), error)
        return value

    def enqueue(self, scratch: Any, destination: Any, status: Any,
                validity: Any = None) -> Any:
        require_creator_process(self._creator_pid, "TIFF sampling preparation")
        if not self._handle:
            raise ValueError("TIFF sampling preparation is closed")
        io = _DecodeSamplingIo()
        io.abi_size = ct.sizeof(io)
        io.decode_scratch = self._receipt.scratch
        for name, array in (("decode_scratch", scratch), ("destination", destination)):
            if array is not None:
                native, interface = _core._cuda_interface(array, writable=True)
                _core._require_cuda_array_ready(interface, self.stream, name)
                setattr(io, name, native)
        pixels = io.destination.width * io.destination.height
        status, io.status, io.status_bytes, interface = _core._device_byte_buffer_info(
            status, pixels, "TIFF sampling status")
        _core._require_cuda_array_ready(interface, self.stream, "status")
        if validity is not None:
            validity, io.destination_validity, io.destination_validity_bytes, interface = (
                _core._device_byte_buffer_info(validity, (pixels + 7) // 8, "TIFF validity"))
            _core._require_cuda_array_ready(interface, self.stream, "validity")
        execution = _TiffWindowExecution((self, self._owners, scratch, destination, status, validity))
        error = _core._error()
        try:
            with operation_context("dataset.read", buffer=DatasetIOShapeError):
                _core._check(_core._lib().cugeo_raster_nvtiff_window_enqueue(
                    self._handle, ct.byref(io), ct.byref(execution._handle),
                    ct.byref(execution._receipt), ct.byref(error)), error)
        except BaseException as primary:
            if not _close_resources((execution,), primary):
                _EXECUTION.finalize(execution, _core._abort_process)
            raise
        return execution

    def close(self) -> None:
        require_creator_process(self._creator_pid, "TIFF sampling preparation")
        _PREPARED.close(self, _core._lib().cugeo_raster_nvtiff_window_prepared_close,
                        _core._error, _core._check)

    def __del__(self, abort: Any = _core._abort_process) -> None:
        _PREPARED.finalize(self, abort)


class _TiffWindowExecution:
    def __init__(self, owners: Any) -> None:
        self._handle = ct.c_void_p()
        self._owners = owners
        self._creator_pid = os.getpid()
        self._receipt = _receipt()

    def query(self) -> bool:
        require_creator_process(self._creator_pid, "TIFF sampling execution")
        complete = ct.c_int32()
        error = _core._error()
        _core._check(_core._lib().cugeo_raster_nvtiff_window_query(
            self._handle, ct.byref(complete), ct.byref(self._receipt), ct.byref(error)), error)
        return bool(complete.value)

    def wait(self) -> None:
        require_creator_process(self._creator_pid, "TIFF sampling execution")
        error = _core._error()
        _core._check(_core._lib().cugeo_raster_nvtiff_window_wait(
            self._handle, ct.byref(self._receipt), ct.byref(error)), error)

    def explain(self) -> dict[str, Any]:
        value = self._receipt
        geometry = value.sampling.geometry
        scratch = value.scratch
        return {
            "backend": "nvtiff", "container_parser": "native-tiff+nvtiff-validation",
            "storage": "file", "fallback": False,
            "device_completion": ("pending", "complete", "failed")[value.completion],
            "requested_window": tuple(geometry.requested),
            "effective_window": tuple(geometry.effective),
            "coverage_window": tuple(geometry.coverage),
            "destination_to_source": tuple(geometry.destination_to_source),
            "sampling_destination_to_source": tuple(value.sampling.destination_to_source),
            "window": tuple(geometry.effective),
            "decode_window": tuple(value.decode_window) if value.decode_required else None,
            "decode_required": bool(value.decode_required),
            "decoder_partitions_effective": int(bool(value.decode_required)),
            "executed_sampling": {1: "nearest", 2: "bilinear"}[value.sampling.interpolation],
            "source_resolution_shape": (value.sampling.source_height, value.sampling.source_width),
            "device_scratch_capacity_bytes": scratch.extent_bytes,
            "intermediate_device_capacity_bytes": scratch.extent_bytes + value.status_capacity_bytes,
            "intermediate_device_allocation_count": 1 + int(bool(value.decode_required)),
            "decoded_bytes": scratch.extent_bytes,
            "wait_count": value.public_wait_count,
            "context": value.context, "stream": value.stream,
            "conversion_bytes": 0,
            "allocator_calls_may_block_host": bool(value.decode_required),
            "allocator_calls_may_synchronize_device": bool(value.decode_required),
        }

    def close(self) -> None:
        require_creator_process(self._creator_pid, "TIFF sampling execution")
        _EXECUTION.close(self, _core._lib().cugeo_raster_nvtiff_window_close,
                         _core._error, _core._check)

    def __del__(self, abort: Any = _core._abort_process) -> None:
        _EXECUTION.finalize(self, abort)
