# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes mirrors, symbol binding and handle lifecycles of the nvTIFF device-read C ABI."""

from __future__ import annotations

import ctypes as ct
from typing import Any

from .. import _core
from .._ffi.lifecycle import HandleLifecycle
from .._memory_resource import _MemoryResourceInfoV1


_DEVICE_PLAN_LIFECYCLE = HandleLifecycle("_handle", locks=("_lifecycle_lock",))
_DEVICE_POOL_LIFECYCLE = HandleLifecycle(
    "_handle",
    retained=(
        ("_plan", None),
        ("_members", ()),
        ("_stream_owner", ()),
        ("_device_resource", ()),
        ("_pinned_resource", ()),
        ("_admission", None),
    ),
    locks=("_lifecycle_lock",),
)
_DEVICE_PREPARED_LIFECYCLE = HandleLifecycle(
    "_handle",
    retained=(
        ("_plan", None),
        ("_stream_owner", None),
        ("_device_resource", None),
        ("_pinned_resource", None),
        ("_admission", None),
    ),
    locks=("_lifecycle_lock",),
)
_DEVICE_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_handle",
    retained=(
        ("_prepared", None),
        ("_plan", None),
        ("_stream_owner", None),
        ("_device_resource", None),
        ("_pinned_resource", None),
        ("_admission", None),
        ("_destinations", ()),
    ),
    locks=("_lifecycle_lock",),
)


class _BackendPolicyV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("allow_fallback", ct.c_uint32),
        ("allow_subbatches", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class _DestinationSpecV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("bands", ct.c_uint64),
        ("dtype", ct.c_uint32),
        ("residency", ct.c_uint32),
        ("row_stride_bytes", ct.c_uint64),
        ("pixel_stride_bytes", ct.c_uint64),
        ("band_stride_bytes", ct.c_uint64),
        ("extent_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _RequestSpecV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("request_id", ct.c_uint64),
        ("image_index", ct.c_uint64),
        ("source_window", _core._Window),
        ("destination", _DestinationSpecV1),
        ("reserved", ct.c_uint64 * 4),
    ]


class _RequestV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("request_id", ct.c_uint64),
        ("image_index", ct.c_uint64),
        ("source_window", _core._Window),
        ("destination", _core._Raster),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ResultV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("request_id", ct.c_uint64),
        ("request_index", ct.c_uint64),
        ("source_window", _core._Window),
        ("status", ct.c_uint32),
        ("raw_backend_status_known", ct.c_uint32),
        ("raw_backend_status", ct.c_int32),
        ("reserved0", ct.c_uint32),
        ("output_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PlanInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend_policy", ct.c_uint32),
        ("planned_backend", ct.c_uint32),
        ("output_residency", ct.c_uint32),
        ("output_layout_detail", ct.c_uint32),
        ("has_fallback", ct.c_uint32),
        ("caller_output_charged_to_admission", ct.c_uint32),
        ("request_count", ct.c_uint64),
        ("logical_output_bytes", ct.c_uint64),
        ("addressed_output_bytes", ct.c_uint64),
        ("caller_output_capacity_bytes", ct.c_uint64),
        ("caller_output_allocation_calls", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("plan_construction_time_ns", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PrepareOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("device_resource", ct.c_void_p),
        ("pinned_resource", ct.c_void_p),
        ("admission", ct.c_void_p),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PrepareReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("output_residency", ct.c_uint32),
        ("output_layout_detail", ct.c_uint32),
        ("has_fallback", ct.c_uint32),
        ("caller_output_charged_to_admission", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("context", ct.c_uint64),
        ("stream", ct.c_uint64),
        ("request_count", ct.c_uint64),
        ("logical_output_bytes", ct.c_uint64),
        ("addressed_output_bytes", ct.c_uint64),
        ("caller_output_capacity_bytes", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("admission_bytes", ct.c_uint64),
        ("admission_alignment_bytes", ct.c_uint64),
        ("plan_construction_time_ns", ct.c_uint64),
        ("backend_prepare_time_ns", ct.c_uint64),
        ("device_resource", _MemoryResourceInfoV1),
        ("pinned_resource", _MemoryResourceInfoV1),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PoolMemberV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("stream", ct.c_uint64),
        ("device_resource", ct.c_void_p),
        ("pinned_resource", ct.c_void_p),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PoolOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("selection_policy", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("members", ct.POINTER(_PoolMemberV1)),
        ("member_count", ct.c_uint64),
        ("admission", ct.c_void_p),
        ("retained_capacity_limit_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PoolInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("selection_policy", ct.c_uint32),
        ("default_selection", ct.c_uint32),
        ("retained_capacity_accounting_is_exact", ct.c_uint32),
        ("prepared_retained_accounting_is_exact", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("context", ct.c_uint64),
        ("device_ordinal", ct.c_int32),
        ("reserved1", ct.c_uint32),
        ("decoder_count", ct.c_uint64),
        ("available_decoders", ct.c_uint64),
        ("live_executions", ct.c_uint64),
        ("live_executions_high_water", ct.c_uint64),
        ("retained_capacity_limit_bytes", ct.c_uint64),
        ("retained_capacity_bytes", ct.c_uint64),
        ("prepared_retained_bytes", ct.c_uint64),
        ("preparation_time_ns", ct.c_uint64),
        ("submission_requests", ct.c_uint64),
        ("acquired_submissions", ct.c_uint64),
        ("would_block_submissions", ct.c_uint64),
        ("admission_capacity_bytes", ct.c_uint64),
        ("admission_current_bytes", ct.c_uint64),
        ("admission_peak_bytes", ct.c_uint64),
        ("admission_would_block", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PoolReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("selection_policy", ct.c_uint32),
        ("default_selection", ct.c_uint32),
        ("decoder_index", ct.c_uint64),
        ("decoder_count", ct.c_uint64),
        ("stream", ct.c_uint64),
        ("retained_capacity_limit_bytes", ct.c_uint64),
        ("retained_capacity_bytes", ct.c_uint64),
        ("prepared_retained_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("output_residency", ct.c_uint32),
        ("output_layout_detail", ct.c_uint32),
        ("has_fallback", ct.c_uint32),
        ("device_complete", ct.c_uint32),
        ("caller_output_charged_to_admission", ct.c_uint32),
        ("context", ct.c_uint64),
        ("stream", ct.c_uint64),
        ("request_count", ct.c_uint64),
        ("support_probe_calls", ct.c_uint64),
        ("decode_calls", ct.c_uint64),
        ("subbatch_count", ct.c_uint64),
        ("logical_output_bytes", ct.c_uint64),
        ("addressed_output_bytes", ct.c_uint64),
        ("caller_output_capacity_bytes", ct.c_uint64),
        ("caller_output_allocation_calls", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("admission_bytes", ct.c_uint64),
        ("admission_alignment_bytes", ct.c_uint64),
        ("plan_construction_time_ns", ct.c_uint64),
        ("backend_prepare_time_ns", ct.c_uint64),
        ("host_submission_time_ns", ct.c_uint64),
        ("support_probe_time_ns_known", ct.c_uint32),
        ("device_execution_time_ns_known", ct.c_uint32),
        ("enqueue_to_wait_time_ns_known", ct.c_uint32),
        ("h2d_bytes_known", ct.c_uint32),
        ("d2h_bytes_known", ct.c_uint32),
        ("d2d_bytes_known", ct.c_uint32),
        ("storage_read_bytes_known", ct.c_uint32),
        ("foreign_device_bytes_known", ct.c_uint32),
        ("foreign_pinned_bytes_known", ct.c_uint32),
        ("allocator_bypass_count_known", ct.c_uint32),
        ("device_resource_known", ct.c_uint32),
        ("pinned_resource_known", ct.c_uint32),
        ("support_probe_time_ns", ct.c_uint64),
        ("device_execution_time_ns", ct.c_uint64),
        ("enqueue_to_wait_time_ns", ct.c_uint64),
        ("h2d_bytes", ct.c_uint64),
        ("d2h_bytes", ct.c_uint64),
        ("d2d_bytes", ct.c_uint64),
        ("storage_read_bytes", ct.c_uint64),
        ("foreign_device_bytes", ct.c_uint64),
        ("foreign_pinned_bytes", ct.c_uint64),
        ("allocator_bypass_count", ct.c_uint64),
        ("device_resource", _MemoryResourceInfoV1),
        ("pinned_resource", _MemoryResourceInfoV1),
        ("reserved", ct.c_uint64 * 4),
    ]


if ct.sizeof(ct.c_size_t) == 8:
    _EXPECTED_SIZES = {
        _BackendPolicyV1: 56,
        _DestinationSpecV1: 104,
        _RequestSpecV1: 200,
        _RequestV1: 168,
        _ResultV1: 120,
        _PlanInfoV1: 120,
        _PrepareOptionsV1: 64,
        _PrepareReceiptV1: 616,
        _PoolMemberV1: 64,
        _PoolOptionsV1: 80,
        _PoolInfoV1: 200,
        _PoolReceiptV1: 96,
        _ReceiptV1: 784,
    }
    for _descriptor, _expected in _EXPECTED_SIZES.items():
        if ct.sizeof(_descriptor) != _expected:
            raise ImportError(
                f"{_descriptor.__name__} has size {ct.sizeof(_descriptor)}, "
                f"expected {_expected}"
            )


_SYMBOLS = (
    "cugeo_raster_dataset_plan_device_reads_v1",
    "cugeo_raster_device_read_plan_get_info_v1",
    "cugeo_raster_device_read_plan_explain_v1",
    "cugeo_raster_device_read_plan_close_v1",
    "cugeo_raster_device_read_plan_release",
    "cugeo_raster_device_read_plan_prepare_v1",
    "cugeo_raster_device_read_prepared_enqueue_v1",
    "cugeo_raster_device_read_prepared_close_v1",
    "cugeo_raster_device_read_prepared_release",
    "cugeo_raster_device_read_plan_prepare_pool_v1",
    "cugeo_raster_device_read_pool_get_info_v1",
    "cugeo_raster_device_read_pool_explain_v1",
    "cugeo_raster_device_read_pool_enqueue_v1",
    "cugeo_raster_device_read_pool_close_v1",
    "cugeo_raster_device_read_pool_release",
    "cugeo_raster_device_read_execution_query_v1",
    "cugeo_raster_device_read_execution_wait_v1",
    "cugeo_raster_device_read_execution_explain_v1",
    "cugeo_raster_device_read_execution_chronology_v1",
    "cugeo_raster_device_read_execution_pool_receipt_v1",
    "cugeo_raster_device_read_execution_close_v1",
    "cugeo_raster_device_read_execution_release",
)


def _library() -> Any:
    library = _core._lib()
    missing = [name for name in _SYMBOLS if not hasattr(library, name)]
    if missing:
        raise _core.UnsupportedError(
            "native library does not expose the device-read v1 lifecycle"
        )
    if getattr(library, "_cugeo_raster_device_read_v1_bound", False) is True:
        return library
    pointer = ct.c_void_p
    error = ct.POINTER(_core._Error)
    library.cugeo_raster_dataset_plan_device_reads_v1.argtypes = [
        pointer,
        ct.POINTER(_RequestSpecV1),
        ct.c_size_t,
        ct.POINTER(_BackendPolicyV1),
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_dataset_plan_device_reads_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_plan_get_info_v1.argtypes = [
        pointer,
        ct.POINTER(_PlanInfoV1),
        error,
    ]
    library.cugeo_raster_device_read_plan_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_plan_explain_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_char),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_device_read_plan_explain_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_plan_close_v1.argtypes = [ct.POINTER(pointer), error]
    library.cugeo_raster_device_read_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_plan_release.argtypes = [pointer]
    library.cugeo_raster_device_read_plan_release.restype = None
    library.cugeo_raster_device_read_plan_prepare_v1.argtypes = [
        pointer,
        ct.c_size_t,
        ct.POINTER(_PrepareOptionsV1),
        ct.POINTER(pointer),
        ct.POINTER(_PrepareReceiptV1),
        error,
    ]
    library.cugeo_raster_device_read_plan_prepare_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_prepared_enqueue_v1.argtypes = [
        pointer,
        ct.POINTER(_RequestV1),
        ct.c_size_t,
        ct.POINTER(_ResultV1),
        ct.c_size_t,
        ct.POINTER(_ReceiptV1),
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_device_read_prepared_enqueue_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_prepared_close_v1.argtypes = [
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_device_read_prepared_close_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_prepared_release.argtypes = [pointer]
    library.cugeo_raster_device_read_prepared_release.restype = None
    library.cugeo_raster_device_read_plan_prepare_pool_v1.argtypes = [
        pointer,
        ct.POINTER(_PoolOptionsV1),
        ct.POINTER(pointer),
        ct.POINTER(_PoolInfoV1),
        error,
    ]
    library.cugeo_raster_device_read_plan_prepare_pool_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_pool_get_info_v1.argtypes = [
        pointer,
        ct.POINTER(_PoolInfoV1),
        error,
    ]
    library.cugeo_raster_device_read_pool_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_pool_explain_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_char),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_device_read_pool_explain_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_pool_enqueue_v1.argtypes = [
        pointer,
        ct.POINTER(_RequestV1),
        ct.c_size_t,
        ct.POINTER(_ResultV1),
        ct.c_size_t,
        ct.POINTER(_ReceiptV1),
        ct.POINTER(_PoolReceiptV1),
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_device_read_pool_enqueue_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_pool_close_v1.argtypes = [ct.POINTER(pointer), error]
    library.cugeo_raster_device_read_pool_close_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_pool_release.argtypes = [pointer]
    library.cugeo_raster_device_read_pool_release.restype = None
    library.cugeo_raster_device_read_execution_query_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_uint32),
        error,
    ]
    library.cugeo_raster_device_read_execution_query_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_execution_wait_v1.argtypes = [
        pointer,
        ct.POINTER(_ResultV1),
        ct.c_size_t,
        ct.POINTER(_ReceiptV1),
        error,
    ]
    library.cugeo_raster_device_read_execution_wait_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_execution_explain_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_char),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_device_read_execution_explain_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_execution_chronology_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_char),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_device_read_execution_chronology_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_execution_pool_receipt_v1.argtypes = [
        pointer,
        ct.POINTER(_PoolReceiptV1),
        error,
    ]
    library.cugeo_raster_device_read_execution_pool_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_execution_close_v1.argtypes = [
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_device_read_execution_close_v1.restype = ct.c_uint32
    library.cugeo_raster_device_read_execution_release.argtypes = [pointer]
    library.cugeo_raster_device_read_execution_release.restype = None
    library._cugeo_raster_device_read_v1_bound = True
    return library
