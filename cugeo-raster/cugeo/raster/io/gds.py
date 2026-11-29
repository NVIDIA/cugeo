# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit native cuFile transport for one uncompressed TIFF tile.

At initial open, the TIFF owner fstat-binds its buffered parser description to
a separately retained O_DIRECT description. The native entry point duplicates
that transport descriptor, revalidates its identity, rejects cuFile
compatibility mode, and performs one synchronous ``cuFileRead`` directly into
caller-owned CUDA memory. There is no GDAL, POSIX, or KvikIO fallback.
"""

from __future__ import annotations

import ctypes as ct
import operator
import time
from dataclasses import dataclass
from typing import Any

from .. import _core
from .._ffi.structures import _GdsReadReceiptV1


_PAGE_BYTES = 4096
_POST_SUBMISSION_DESTINATION = (
    "destination may be partially or completely modified; discard or reinitialize it"
)


@dataclass(frozen=True, slots=True)
class GdsReadReceipt:
    schema_version: int
    backend: str
    storage: str
    container_parser: str
    codec: str
    fallback: bool
    output_residency: str
    output_layout: str
    source_window: tuple[int, int, int, int]
    image_index: int
    chunk_index: int
    file_offset: int
    storage_read_bytes: int
    logical_output_bytes: int
    caller_output_capacity_bytes: int
    caller_output_allocation_calls: int
    host_to_device_bytes: int
    device_to_host_bytes: int
    device_to_device_bytes: int
    conversion_bytes: int
    compatibility_mode: str
    cufile_driver_version: tuple[int, int]
    cufile_driver_control_flags: int
    cufile_allow_compat_mode: bool
    cufile_force_compat_mode: bool
    cufile_prefer_io_uring: bool
    cufile_driver_lifetime: str
    fork_policy: str
    route: str
    route_total_reads_delta: int
    route_read_bytes_delta: int
    route_nvfs_reads_delta: int
    route_p2p_reads_delta: int
    route_posix_reads_delta: int
    route_error_reads_delta: int
    route_unaligned_reads_delta: int
    route_dynamic_reads_delta: int
    route_sparse_regions_delta: int
    route_inline_regions_delta: int
    global_read_ok_delta: int
    global_read_error_delta: int
    global_read_bytes_delta: int
    destination_gpu_uuid: str
    source_open_flags: int
    source_o_direct: bool
    descriptor_identity: tuple[int, int]
    destination_buffer_registered: bool
    destination_device: int
    destination_context: int
    context_switched: bool
    cuda_array_interface_stream: int | None
    alignment_bytes: int
    operation: str
    device_complete: bool
    host_blocking_waits: int
    execution_time_ns: int
    foreign_host_memory_bytes: int | None
    foreign_device_memory_bytes: int | None


@dataclass(frozen=True, slots=True)
class GdsReadResult:
    output: Any
    receipt: GdsReadReceipt


def _window(value):
    from ..windows import _integer_window
    return _integer_window(value).flatten()


def _native_function() -> Any:
    return _core._lib().cugeo_raster_dataset_read_gds_tile_v1


def read_tile_into(
    dataset: Any,
    destination: Any,
    *,
    window: Any,
    image: int = 0,
) -> GdsReadResult:
    """Synchronously read one eligible TIFF tile into caller-owned CUDA memory.

    The only supported sample types are native-endian UInt8, UInt16, and
    Float32. Proven preflight rejections leave ``destination`` unchanged. Once
    cuFile submission occurs, any returned error means ``destination`` may be
    partially or completely modified; the caller must discard or reinitialize
    it, and no success receipt is valid on that path. Failure to prove buffer
    deregistration or restoration of the caller's prior CUDA context aborts
    the process rather than returning ownership or control under the wrong
    context.
    """
    image_index = operator.index(image)
    if image_index < 0:
        raise ValueError("image must be nonnegative")
    selected = _window(window)
    info = dataset._image_info(image_index)
    x, y, width, height = selected
    if not info.block_width or not info.block_height:
        raise _core.UnsupportedError("GDS requires tiled TIFF storage")
    if (width, height) != (info.block_width, info.block_height):
        raise _core.UnsupportedError("GDS window must be exactly one complete tile")
    if x % info.block_width or y % info.block_height:
        raise _core.UnsupportedError("GDS window must start on a tile boundary")
    block_x, block_y = x // info.block_width, y // info.block_height

    raster, interface = _core._cuda_interface(destination, writable=True)
    if _core._cuda_array_producer_stream(interface, "GDS destination") is not None:
        raise _core.UnsupportedError(
            "GDS destination must publish a null CUDA Array Interface stream; "
            "quiesce all access before submission"
        )
    receipt = _GdsReadReceiptV1()
    receipt.abi_size = ct.sizeof(_GdsReadReceiptV1)
    error = _core._error()
    source = dataset._require_open()
    started = time.perf_counter_ns()
    result = _native_function()(
        source._source,
        image_index,
        block_x,
        block_y,
        ct.byref(raster),
        ct.byref(receipt),
        ct.byref(error),
    )
    elapsed = time.perf_counter_ns() - started
    _core._check(result, error)
    if receipt.backend != 1:
        raise _core.CugeoRasterError(
            f"native GDS receipt reported an unknown backend; {_POST_SUBMISSION_DESTINATION}"
        )
    if receipt.fallback or not receipt.device_complete:
        raise _core.CugeoRasterError(
            f"native GDS receipt did not prove a direct device read; {_POST_SUBMISSION_DESTINATION}"
        )
    if receipt.host_blocking_waits != 1:
        raise _core.CugeoRasterError(
            "native GDS receipt did not report its synchronous host wait; "
            f"{_POST_SUBMISSION_DESTINATION}"
        )
    if receipt.cufile_driver_control_flags & (1 << 1):
        raise _core.CugeoRasterError(
            "native GDS receipt reported cuFile compatibility mode enabled; "
            f"{_POST_SUBMISSION_DESTINATION}"
        )
    if (
        receipt.cufile_allow_compat_mode
        or receipt.cufile_force_compat_mode
        or receipt.cufile_prefer_io_uring
    ):
        raise _core.CugeoRasterError(
            f"native GDS receipt reported POSIX routing enabled; {_POST_SUBMISSION_DESTINATION}"
        )
    if not receipt.destination_buffer_registered:
        raise _core.CugeoRasterError(
            f"native GDS receipt did not prove buffer registration; {_POST_SUBMISSION_DESTINATION}"
        )
    direct_routes = receipt.route_nvfs_reads_delta + receipt.route_p2p_reads_delta
    if (
        receipt.route_total_reads_delta != 1
        or receipt.route_read_bytes_delta != receipt.storage_read_bytes
        or direct_routes != 1
        or receipt.route_posix_reads_delta != 0
        or receipt.route_error_reads_delta != 0
        or receipt.route_unaligned_reads_delta != 0
        or receipt.route_dynamic_reads_delta != 0
        or receipt.route_sparse_regions_delta != 0
        or receipt.route_inline_regions_delta != 0
        or receipt.global_read_ok_delta != 1
        or receipt.global_read_error_delta != 0
        or receipt.global_read_bytes_delta != receipt.storage_read_bytes
    ):
        raise _core.CugeoRasterError(
            f"native GDS receipt lacks exact direct-route proof; {_POST_SUBMISSION_DESTINATION}"
        )
    if not receipt.source_open_flags & 0o40000:
        raise _core.CugeoRasterError(
            "native GDS receipt did not prove an O_DIRECT source descriptor; "
            f"{_POST_SUBMISSION_DESTINATION}"
        )

    typed = GdsReadReceipt(
        schema_version=1,
        backend="direct-cufile-gds",
        storage="parser-retained-o-direct-file-descriptor",
        container_parser="cugeo-raster-native-tiff",
        codec="none",
        fallback=False,
        output_residency="cuda-device",
        output_layout="packed-bip",
        source_window=selected,
        image_index=int(receipt.image_index),
        chunk_index=int(receipt.chunk_index),
        file_offset=int(receipt.file_offset),
        storage_read_bytes=int(receipt.storage_read_bytes),
        logical_output_bytes=int(receipt.logical_output_bytes),
        caller_output_capacity_bytes=int(receipt.caller_output_capacity_bytes),
        caller_output_allocation_calls=0,
        host_to_device_bytes=0,
        device_to_host_bytes=0,
        device_to_device_bytes=0,
        conversion_bytes=0,
        compatibility_mode="driver-verified-off",
        cufile_driver_version=(
            int(receipt.cufile_driver_major),
            int(receipt.cufile_driver_minor),
        ),
        cufile_driver_control_flags=int(receipt.cufile_driver_control_flags),
        cufile_allow_compat_mode=False,
        cufile_force_compat_mode=False,
        cufile_prefer_io_uring=False,
        cufile_driver_lifetime=(
            "shared-process-lifetime"
            if receipt.cufile_driver_shared
            else "cugeo-raster-open-process-lifetime"
        ),
        fork_policy=(
            "reject-cugeo-raster-prefork-state;"
            "caller-excludes-external-prefork-cufile"
        ),
        route="nvfs" if receipt.route_nvfs_reads_delta else "p2p",
        route_total_reads_delta=int(receipt.route_total_reads_delta),
        route_read_bytes_delta=int(receipt.route_read_bytes_delta),
        route_nvfs_reads_delta=int(receipt.route_nvfs_reads_delta),
        route_p2p_reads_delta=int(receipt.route_p2p_reads_delta),
        route_posix_reads_delta=int(receipt.route_posix_reads_delta),
        route_error_reads_delta=int(receipt.route_error_reads_delta),
        route_unaligned_reads_delta=int(receipt.route_unaligned_reads_delta),
        route_dynamic_reads_delta=int(receipt.route_dynamic_reads_delta),
        route_sparse_regions_delta=int(receipt.route_sparse_regions_delta),
        route_inline_regions_delta=int(receipt.route_inline_regions_delta),
        global_read_ok_delta=int(receipt.global_read_ok_delta),
        global_read_error_delta=int(receipt.global_read_error_delta),
        global_read_bytes_delta=int(receipt.global_read_bytes_delta),
        destination_gpu_uuid=bytes(receipt.destination_gpu_uuid).hex(),
        source_open_flags=int(receipt.source_open_flags),
        source_o_direct=True,
        descriptor_identity=(int(receipt.source_device), int(receipt.source_inode)),
        destination_buffer_registered=True,
        destination_device=int(receipt.destination_device),
        destination_context=int(receipt.destination_context),
        context_switched=bool(receipt.context_switched),
        cuda_array_interface_stream=None,
        alignment_bytes=_PAGE_BYTES,
        operation="cuFileRead",
        device_complete=True,
        host_blocking_waits=1,
        execution_time_ns=elapsed,
        foreign_host_memory_bytes=None,
        foreign_device_memory_bytes=None,
    )
    return GdsReadResult(destination, typed)


__all__ = ["GdsReadReceipt", "GdsReadResult", "read_tile_into"]
