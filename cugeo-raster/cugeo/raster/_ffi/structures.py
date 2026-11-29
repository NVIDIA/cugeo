# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes records shared by every cugeo-raster Python operation."""

from __future__ import annotations

import ctypes as ct


class _RpcUncertaintyOptions(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("reserved", ct.c_uint32),
                ("frame_anchor", ct.c_double * 3), ("observation_epoch", ct.c_double),
                ("step_metres", ct.c_double)]

class _Error(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("code", ct.c_uint32),
        ("message", ct.c_char * 512),
    ]


class _WarpOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("source_width", ct.c_size_t),
        ("source_height", ct.c_size_t),
        ("destination_width", ct.c_size_t),
        ("destination_height", ct.c_size_t),
        ("bands", ct.c_size_t),
        ("dtype", ct.c_uint32),
        ("interpolation", ct.c_uint32),
        ("destination_to_source", ct.c_double * 6),
        ("has_source_nodata", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("source_nodata", ct.c_double),
        ("output_fill", ct.c_double),
        ("nodata_policy", ct.c_uint32),
        ("invalid_output_policy", ct.c_uint32),
    ]


class _Raster(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("dtype", ct.c_uint32),
        ("data", ct.c_void_p),
        ("extent_bytes", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("bands", ct.c_size_t),
        ("row_stride_bytes", ct.c_size_t),
        ("pixel_stride_bytes", ct.c_size_t),
        ("band_stride_bytes", ct.c_size_t),
    ]


class _Jpeg2000InfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("container", ct.c_uint32),
        ("metadata_authority", ct.c_uint32),
        ("dtype", ct.c_uint32),
        ("precision", ct.c_uint32),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("components", ct.c_uint64),
        ("codec", ct.c_uint32),
        ("resolution_levels", ct.c_uint32),
        ("tile_width", ct.c_uint64),
        ("tile_height", ct.c_uint64),
        ("tile_x_origin", ct.c_uint64),
        ("tile_y_origin", ct.c_uint64),
        ("tiles_x", ct.c_uint64),
        ("tiles_y", ct.c_uint64),
    ]


class _Jpeg2000GeoreferenceV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("has_transform", ct.c_uint32),
        ("crs_kind", ct.c_uint32),
        ("pixel_interpretation", ct.c_uint32),
        ("geotiff_raster_type", ct.c_uint32),
        ("has_epsg", ct.c_uint32),
        ("epsg", ct.c_uint32),
        ("has_nodata", ct.c_uint32),
        ("has_rpc", ct.c_uint32),
        ("transform", ct.c_double * 6),
        ("nodata", ct.c_double),
        ("crs_text_bytes", ct.c_uint64),
        ("geo_key_count", ct.c_uint64),
        ("geo_double_count", ct.c_uint64),
        ("rpc_coefficient_count", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _GdsReadReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("dtype", ct.c_uint32),
        ("image_index", ct.c_uint64),
        ("chunk_index", ct.c_uint64),
        ("block_x", ct.c_uint64),
        ("block_y", ct.c_uint64),
        ("file_offset", ct.c_uint64),
        ("storage_read_bytes", ct.c_uint64),
        ("logical_output_bytes", ct.c_uint64),
        ("caller_output_capacity_bytes", ct.c_uint64),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("bands", ct.c_uint64),
        ("cufile_driver_major", ct.c_uint32),
        ("cufile_driver_minor", ct.c_uint32),
        ("cufile_driver_control_flags", ct.c_uint32),
        ("device_complete", ct.c_uint32),
        ("host_blocking_waits", ct.c_uint32),
        ("fallback", ct.c_uint32),
        ("source_open_flags", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("source_device", ct.c_uint64),
        ("source_inode", ct.c_uint64),
        ("cufile_allow_compat_mode", ct.c_uint32),
        ("cufile_force_compat_mode", ct.c_uint32),
        ("cufile_prefer_io_uring", ct.c_uint32),
        ("destination_buffer_registered", ct.c_uint32),
        ("cufile_driver_shared", ct.c_uint32),
        ("destination_device", ct.c_int32),
        ("context_switched", ct.c_uint32),
        ("reserved1", ct.c_uint32),
        ("destination_context", ct.c_uint64),
        ("route_total_reads_delta", ct.c_uint64),
        ("route_read_bytes_delta", ct.c_uint64),
        ("route_nvfs_reads_delta", ct.c_uint64),
        ("route_p2p_reads_delta", ct.c_uint64),
        ("route_posix_reads_delta", ct.c_uint64),
        ("route_error_reads_delta", ct.c_uint64),
        ("route_unaligned_reads_delta", ct.c_uint64),
        ("route_dynamic_reads_delta", ct.c_uint64),
        ("route_sparse_regions_delta", ct.c_uint64),
        ("route_inline_regions_delta", ct.c_uint64),
        ("global_read_ok_delta", ct.c_uint64),
        ("global_read_error_delta", ct.c_uint64),
        ("global_read_bytes_delta", ct.c_uint64),
        ("destination_gpu_uuid", ct.c_uint8 * 16),
        ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000PrepareOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("backend_policy", ct.c_uint32), ("device_scratch_kind", ct.c_uint32),
        ("pinned_scratch_kind", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("context", ct.c_size_t), ("stream", ct.c_size_t),
        ("max_compressed_bytes", ct.c_uint64),
        ("device_scratch_capacity_bytes", ct.c_uint64),
        ("pinned_scratch_capacity_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
        ("pool", ct.c_void_p),
        ("band_indexes", ct.POINTER(ct.c_uint32)), ("band_index_count", ct.c_size_t),
    ]


class _Jpeg2000SelectionV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("discard_levels", ct.c_uint32), ("has_window", ct.c_uint32),
        ("window_x", ct.c_uint64), ("window_y", ct.c_uint64),
        ("window_width", ct.c_uint64), ("window_height", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000PrepareReceiptV1(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32) for name in (
            "abi_size", "flags", "schema_version", "parser", "container",
            "metadata_authority", "codec", "backend_policy", "first_rejection",
            "fallback", "source_components", "source_precision", "source_dtype",
            "resolution_levels", "requested_device_scratch_kind",
            "requested_pinned_scratch_kind",
        )
    ] + [
        ("context", ct.c_size_t), ("stream", ct.c_size_t),
    ] + [
        (name, ct.c_uint64) for name in (
            "source_x_origin", "source_y_origin", "source_x_limit", "source_y_limit",
            "source_width", "source_height", "requested_device_scratch_capacity_bytes",
            "requested_pinned_scratch_capacity_bytes", "source_file_bytes",
            "storage_read_bytes", "retained_compressed_bytes",
            "compressed_host_allocation_calls", "cugeo_raster_retained_host_bytes",
            "preparation_duration_ns", "known_flags",
        )
    ] + [("reserved", ct.c_uint64 * 4)]


class _Jpeg2000ExecutionReceiptV1(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32) for name in (
            "abi_size", "flags", "backend_policy", "first_rejection", "fallback",
            "device_completion", "discard_levels", "reserved0",
        )
    ] + [
        (name, ct.c_uint64) for name in (
            "resolution_x_origin", "resolution_y_origin", "resolution_x_limit",
            "resolution_y_limit", "resolution_width", "resolution_height",
            "source_window_x", "source_window_y", "source_window_width",
            "source_window_height", "logical_output_bytes", "addressed_output_bytes",
            "caller_output_capacity_bytes", "cugeo_raster_output_allocation_calls",
            "device_scratch_capacity_bytes", "device_scratch_high_water_bytes",
            "device_scratch_allocation_calls", "pinned_scratch_capacity_bytes",
            "pinned_scratch_high_water_bytes", "pinned_scratch_allocation_calls",
            "foreign_device_capacity_bytes", "foreign_device_high_water_bytes",
            "foreign_pinned_capacity_bytes", "foreign_pinned_high_water_bytes",
            "compressed_h2d_bytes", "d2h_bytes", "d2d_bytes", "conversion_bytes",
            "intermediate_bytes", "band_map_upload_bytes",
            "host_controller_wait_ns", "host_submission_ns",
        )
    ] + [
        ("raw_processing_status", ct.c_uint32), ("reserved1", ct.c_uint32),
        ("known_flags", ct.c_uint64), ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000BatchOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("context", ct.c_size_t),
        ("stream", ct.c_size_t),
        ("max_compressed_bytes", ct.c_uint64),
        ("device_scratch_kind", ct.c_uint32),
        ("pinned_scratch_kind", ct.c_uint32),
        ("decoder_lanes", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("device_scratch_capacity_bytes", ct.c_uint64),
        ("pinned_scratch_capacity_bytes", ct.c_uint64),
        ("arena_capacity_bytes", ct.c_uint64),
        ("native_capacity_bytes", ct.c_uint64),
        ("band_indexes", ct.POINTER(ct.c_uint32)),
        ("band_index_count", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000BatchOutputV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("dtype", ct.c_uint32),
        ("layout", ct.c_uint32),
        ("data", ct.c_void_p),
        ("request_count", ct.c_uint64),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("bands", ct.c_uint64),
        ("batch_stride_bytes", ct.c_uint64),
        ("row_stride_bytes", ct.c_uint64),
        ("pixel_stride_bytes", ct.c_uint64),
        ("band_stride_bytes", ct.c_uint64),
        ("extent_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000BatchReceiptV1(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in (
            "abi_size",
            "flags",
            "schema_version",
            "route",
            "decoder_lanes",
            "wave_count",
            "blocking_wait_count",
            "fallback",
        )
    ] + [
        (name, ct.c_uint64)
        for name in (
            "request_count",
            "decode_count",
            "reused_request_count",
            "arena_bytes",
            "output_bytes",
            "device_to_device_bytes",
            "host_to_device_bytes",
            "retained_compressed_bytes",
            "storage_read_bytes",
            "device_scratch_high_water_bytes",
            "pinned_scratch_high_water_bytes",
            "duration_ns",
            "known_flags",
        )
    ] + [("reserved", ct.c_uint64 * 4)] + [
        ("decoder_reused", ct.c_uint32),
        ("lanes_reused", ct.c_uint32),
        ("device_allocation_calls", ct.c_uint64),
        ("pinned_allocation_calls", ct.c_uint64),
        ("native_capacity_bytes", ct.c_uint64),
        ("native_retained_bytes", ct.c_uint64),
        ("native_peak_bytes", ct.c_uint64),
        ("mapping_bytes", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("requested_bytes", ct.c_uint64),
        ("decoded_bytes", ct.c_uint64),
    ]


if ct.sizeof(_Jpeg2000InfoV1) != 104:
    raise ImportError("_Jpeg2000InfoV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000GeoreferenceV1) != 160:
    raise ImportError("_Jpeg2000GeoreferenceV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000PrepareOptionsV1) != 120:
    raise ImportError("_Jpeg2000PrepareOptionsV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000SelectionV1) != 80:
    raise ImportError("_Jpeg2000SelectionV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000PrepareReceiptV1) != 232:
    raise ImportError("_Jpeg2000PrepareReceiptV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000ExecutionReceiptV1) != 336:
    raise ImportError("_Jpeg2000ExecutionReceiptV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000BatchOptionsV1) != 128:
    raise ImportError("_Jpeg2000BatchOptionsV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000BatchOutputV1) != 128:
    raise ImportError("_Jpeg2000BatchOutputV1 ABI size mismatch")
if ct.sizeof(_Jpeg2000BatchReceiptV1) != 248:
    raise ImportError("_Jpeg2000BatchReceiptV1 ABI size mismatch")
if ct.sizeof(_GdsReadReceiptV1) != 344:
    raise ImportError("_GdsReadReceiptV1 ABI size mismatch")


class _LayoutCopyIoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("source_residency", ct.c_uint32),
        ("destination_residency", ct.c_uint32),
        ("source", _Raster),
        ("destination", _Raster),
        ("reserved", ct.c_uint64 * 4),
    ]


class _LayoutCopyReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("source_layout", ct.c_uint32),
        ("destination_layout", ct.c_uint32),
        ("source_residency", ct.c_uint32),
        ("destination_residency", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("path", ct.c_uint32),
        ("logical_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("copy_bytes", ct.c_uint64),
        ("allocation_count", ct.c_uint64),
        ("allocated_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("device_to_device_copy_bytes", ct.c_uint64),
        ("execution_time_ns", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ComputeReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("source_layout", ct.c_uint32),
        ("destination_layout", ct.c_uint32),
        ("route", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("timing_boundary", ct.c_uint32),
        ("has_execution_time", ct.c_uint32),
        ("logical_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("copy_bytes", ct.c_uint64),
        ("layout_conversion_bytes", ct.c_uint64),
        ("allocation_count", ct.c_uint64),
        ("allocated_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("device_to_device_transfer_bytes", ct.c_uint64),
        ("preparation_time_ns", ct.c_uint64),
        ("submission_time_ns", ct.c_uint64),
        ("execution_time_ns", ct.c_uint64),
        ("total_time_ns", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadGeometryRequest(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("window", ct.c_double * 4),
        ("image_width", ct.c_size_t), ("image_height", ct.c_size_t),
        ("output_height", ct.c_size_t), ("output_width", ct.c_size_t),
        ("boundless", ct.c_uint32), ("has_fill_value", ct.c_uint32),
        ("fill_value", ct.c_double), ("reserved", ct.c_uint64 * 2),
    ]


class _ReadGeometry(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("requested", ct.c_double * 4), ("effective", ct.c_double * 4),
        ("coverage", ct.c_double * 4),
        ("output_height", ct.c_size_t), ("output_width", ct.c_size_t),
        ("destination_to_source", ct.c_double * 6),
        ("has_source_map", ct.c_uint32), ("boundless", ct.c_uint32),
        ("has_fill_value", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("fill_value", ct.c_double), ("reserved", ct.c_uint64 * 2),
    ]


class _Jpeg2000WindowOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("decoder", _Jpeg2000PrepareOptionsV1), ("geometry", _ReadGeometryRequest),
        ("interpolation", ct.c_uint32), ("discard_levels", ct.c_uint32),
        ("has_source_nodata", ct.c_uint32), ("reserved", ct.c_uint32),
        ("source_nodata", ct.c_double),
        ("band_indexes", ct.POINTER(ct.c_uint32)), ("band_index_count", ct.c_size_t),
    ]


class _ReadSampleValues(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("has_source_nodata", ct.c_uint32),
        ("source_nodata", ct.c_double), ("output_fill", ct.c_double),
    ]


class _ReadSamplingGrid(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("has_geometry", ct.c_uint32),
        ("geometry", _ReadGeometry),
        ("source_width", ct.c_size_t), ("source_height", ct.c_size_t),
        ("destination_to_source", ct.c_double * 6),
        ("interpolation", ct.c_uint32), ("reserved", ct.c_uint32),
    ]


class _Jpeg2000AffineOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("decoder", _Jpeg2000PrepareOptionsV1),
        ("warp", _WarpOptions),
        ("discard_levels", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
        ("band_indexes", ct.POINTER(ct.c_uint32)), ("band_index_count", ct.c_size_t),
    ]


class _DecodeSamplingIo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("decode_scratch", _Raster),
        ("destination", _Raster),
        ("status", ct.c_void_p),
        ("status_bytes", ct.c_size_t),
        ("destination_validity", ct.c_void_p),
        ("destination_validity_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
        ("sampled_scratch", ct.c_void_p),
        ("sampled_scratch_bytes", ct.c_size_t),
    ]


class _NvTiffRecordCost(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("prepared_identity", ct.c_size_t), ("sampling_plan_identity", ct.c_size_t),
                ("prepared_bytes", ct.c_uint64), ("sampling_plan_bytes", ct.c_uint64),
                ("execution_bytes", ct.c_uint64)]


class _NvTiffWindowReceipt(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("completion", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("sampling", _ReadSamplingGrid), ("scratch", _Raster),
        ("decode_window", ct.c_size_t * 4),
        ("context", ct.c_size_t), ("stream", ct.c_size_t),
        ("decode_required", ct.c_uint32), ("has_compute", ct.c_uint32),
        ("compute", _ComputeReceiptV1),
        ("destination_capacity_bytes", ct.c_uint64),
        ("status_capacity_bytes", ct.c_uint64),
        ("public_wait_count", ct.c_uint64), ("reserved", ct.c_uint64 * 4),
    ]


class _Window(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("x", ct.c_size_t),
        ("y", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
    ]


class _Jpeg2000AffinePrepareReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("decode_required", ct.c_uint32),
        ("discard_levels", ct.c_uint32),
        ("allocator_calls_may_block_host", ct.c_uint32),
        ("allocator_calls_may_synchronize_device", ct.c_uint32),
        ("decoder", _Jpeg2000PrepareReceiptV1),
        ("scratch", _Raster),
        ("sampled_scratch", _Raster),
        ("sampling", _ReadSamplingGrid),
        ("destination_window", _Window),
        ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000AffineExecutionReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("completion", ct.c_uint32),
        ("fallback", ct.c_uint32),
        ("decode_required", ct.c_uint32),
        ("discard_levels", ct.c_uint32),
        ("allocator_calls_may_block_host", ct.c_uint32),
        ("allocator_calls_may_synchronize_device", ct.c_uint32),
        ("decoder", _Jpeg2000ExecutionReceiptV1),
        ("compute", _ComputeReceiptV1),
        ("decode_scratch_capacity_bytes", ct.c_uint64),
        ("destination_capacity_bytes", ct.c_uint64),
        ("status_capacity_bytes", ct.c_uint64),
        ("destination_validity_capacity_bytes", ct.c_uint64),
        ("decoded_pixel_host_round_trip_bytes", ct.c_uint64),
        ("public_wait_count", ct.c_uint64),
        ("sampling", _ReadSamplingGrid),
        ("destination_window", _Window),
        ("reserved", ct.c_uint64 * 4),
        ("sampled_scratch_capacity_bytes", ct.c_uint64),
        ("band_map_upload_bytes", ct.c_uint64),
        ("gather_bytes", ct.c_uint64),
    ]


class _PreparedLayoutCopyOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("policy", ct.c_uint32),
        ("max_workers", ct.c_uint32),
        ("parallel_threshold_bytes", ct.c_uint64),
        ("memory_budget_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PreparedLayoutCopyMemoryV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("route", ct.c_uint32),
        ("worker_count", ct.c_uint32),
        ("worker_thread_count", ct.c_uint32),
        ("worker_stack_count", ct.c_uint32),
        ("memory_resource", ct.c_uint32),
        ("requested_byte_accounting_is_exact", ct.c_uint32),
        ("allocator_bytes_are_exact", ct.c_uint32),
        ("allocator_bytes_are_measured", ct.c_uint32),
        ("owner_control_requested_bytes", ct.c_uint64),
        ("worker_stack_bytes", ct.c_uint64),
        ("worker_handle_requested_bytes", ct.c_uint64),
        ("shared_control_requested_bytes", ct.c_uint64),
        ("queue_requested_bytes", ct.c_uint64),
        ("retained_allocation_count", ct.c_uint64),
        ("retained_heap_requested_bytes", ct.c_uint64),
        ("total_retained_host_requested_bytes", ct.c_uint64),
        ("minimum_memory_budget_bytes", ct.c_uint64),
        ("required_alignment", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PreparedLayoutCopyReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("route", ct.c_uint32),
        ("worker_count", ct.c_uint32),
        ("copy", _LayoutCopyReceiptV1),
        ("retained_host_requested_bytes", ct.c_uint64),
        ("retained_host_high_water_bytes", ct.c_uint64),
        ("execution_allocation_count", ct.c_uint64),
        ("execution_allocated_bytes", ct.c_uint64),
        ("memory_resource", ct.c_uint32),
        ("requested_byte_accounting_is_exact", ct.c_uint32),
        ("allocator_bytes_are_exact", ct.c_uint32),
        ("allocator_bytes_are_measured", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class _NativeRasterV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("sample_type", ct.c_uint32),
        ("residency", ct.c_uint32),
        ("data", ct.c_void_p),
        ("extent_bytes", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("bands", ct.c_size_t),
        ("row_stride_bytes", ct.c_size_t),
        ("pixel_stride_bytes", ct.c_size_t),
        ("band_stride_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _WriterValue(ct.Structure):
    _fields_ = [
        ("kind", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("integer", ct.c_int64),
        ("number", ct.c_double),
        ("text", ct.c_char_p),
    ]


class _WriterOption(ct.Structure):
    _fields_ = [
        ("key", ct.c_char_p),
        ("values", ct.POINTER(_WriterValue)),
        ("value_count", ct.c_uint64),
    ]


class _WriterSessionOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("admission", ct.c_void_p),
        ("staging_buffer_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _WriterProfileInfo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("driver", ct.c_uint32),
        ("sample_type", ct.c_uint32),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("band_count", ct.c_uint64),
        ("is_open", ct.c_uint32),
        ("transform_present", ct.c_uint32),
        ("crs_kind", ct.c_uint32),
        ("epsg", ct.c_uint32),
        ("pixel_interpretation", ct.c_uint32),
        ("nodata_status", ct.c_uint32),
        ("compression", ct.c_uint32),
        ("block_layout", ct.c_uint32),
        ("tiff_variant", ct.c_uint32),
        ("overview_resampling", ct.c_uint32),
        ("overview_factor_count", ct.c_uint64),
        ("rpc_coefficient_count", ct.c_uint64),
        ("block_width", ct.c_uint64),
        ("block_height", ct.c_uint64),
        ("rows_per_strip", ct.c_uint64),
        ("transform", ct.c_double * 6),
        ("nodata", ct.c_double),
        ("reserved", ct.c_uint64 * 4),
    ]


class _WriterBudget(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("resource_capacity_bytes", ct.c_uint64),
        ("resource_record_capacity", ct.c_uint64),
        ("admission_control_known_bytes", ct.c_uint64),
        ("admission_peak_bytes", ct.c_uint64),
        ("codec_workspace_reservation_peak_bytes", ct.c_uint64),
        ("codec_stack_record_peak_bytes", ct.c_uint64),
        ("backend_resource_control_peak_bytes", ct.c_uint64),
        ("backend_device_capacity_bytes", ct.c_uint64),
        ("backend_device_peak_bytes", ct.c_uint64),
        ("borrowed_host_backing_peak_bytes", ct.c_uint64),
        ("borrowed_device_backing_peak_bytes", ct.c_uint64),
        ("sample_disk_bytes", ct.c_uint64),
        ("sample_allocated_bytes", ct.c_uint64),
        ("mask_disk_bytes", ct.c_uint64),
        ("mask_allocated_bytes", ct.c_uint64),
        ("mask_resource_control_peak_bytes", ct.c_uint64),
        ("mask_device_capacity_bytes", ct.c_uint64),
        ("mask_pinned_capacity_bytes", ct.c_uint64),
        ("output_disk_available", ct.c_uint32),
        ("encoded_spool_available", ct.c_uint32),
        ("output_disk_bytes", ct.c_uint64),
        ("output_allocated_bytes", ct.c_uint64),
        ("encoded_spool_bytes", ct.c_uint64),
        ("encoded_spool_allocated_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]

class _WriteBandMetadataV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("color_interpretation", ct.c_uint32),
        ("extra_sample_status", ct.c_uint32),
        ("extra_sample", ct.c_uint32),
        ("scale_status", ct.c_uint32),
        ("offset_status", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("scale", ct.c_double),
        ("offset", ct.c_double),
        ("description", ct.c_char_p),
        ("unit", ct.c_char_p),
        ("reserved", ct.c_uint64 * 2),
    ]


class _RasterWriteProfileV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("driver", ct.c_uint32),
        ("sample_type", ct.c_uint32),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("band_count", ct.c_uint64),
        ("band_metadata", ct.POINTER(_WriteBandMetadataV1)),
        ("transform_present", ct.c_uint32),
        ("crs", ct.c_char_p),
        ("pixel_interpretation", ct.c_uint32),
        ("nodata_status", ct.c_uint32),
        ("compression", ct.c_uint32),
        ("block_layout", ct.c_uint32),
        ("tiff_variant", ct.c_uint32),
        ("block_width", ct.c_uint64),
        ("block_height", ct.c_uint64),
        ("rows_per_strip", ct.c_uint64),
        ("transform", ct.c_double * 6),
        ("nodata", ct.c_double),
        ("rpc_coefficients", ct.POINTER(ct.c_double)),
        ("rpc_coefficient_count", ct.c_uint64),
        ("overview_factors", ct.POINTER(ct.c_uint64)),
        ("overview_factor_count", ct.c_uint64),
        ("overview_resampling", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("metadata", ct.c_void_p),
        ("reserved", ct.c_uint64 * 4),
    ]


class _RasterWriteReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("driver", ct.c_uint32),
        ("tiff_variant", ct.c_uint32),
        ("compression", ct.c_uint32),
        ("block_layout", ct.c_uint32),
        ("reopened", ct.c_uint32),
        ("atomically_published", ct.c_uint32),
        ("logical_bytes", ct.c_uint64),
        ("encoded_payload_bytes", ct.c_uint64),
        ("metadata_bytes", ct.c_uint64),
        ("file_bytes", ct.c_uint64),
        ("chunk_count", ct.c_uint64),
        ("mask_payload_bytes", ct.c_uint64),
        ("mask_chunk_count", ct.c_uint64),
        ("mask_device_to_host_bytes", ct.c_uint64),
        ("mask_completion_host_waits", ct.c_uint64),
        ("mask_resource_host_waits", ct.c_uint64),
        ("peak_host_staging_bytes", ct.c_uint64),
        ("layout_conversion_bytes", ct.c_uint64),
        ("host_to_device_bytes", ct.c_uint64),
        ("device_to_host_bytes", ct.c_uint64),
        ("device_to_device_bytes", ct.c_uint64),
        ("overview_count", ct.c_uint64),
        ("overview_resampling", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("codec_setup_ns", ct.c_uint64),
        ("codec_encode_ns", ct.c_uint64),
        ("codec_finalize_ns", ct.c_uint64),
        ("encoded_write_ns", ct.c_uint64),
        ("codec_cleanup_ns", ct.c_uint64),
        ("staging_parse_ns", ct.c_uint64),
        ("container_assembly_ns", ct.c_uint64),
        ("file_sync_ns", ct.c_uint64),
        ("verification_ns", ct.c_uint64),
        ("publication_ns", ct.c_uint64),
        ("budget", _WriterBudget),
        ("reserved", ct.c_uint64 * 2),
    ]


if ct.sizeof(ct.c_size_t) == 8:
    for _write_type, _write_size in (
        (_WriteBandMetadataV1, 80),
        (_RasterWriteProfileV1, 248),
        (_RasterWriteReceiptV1, 488),
    ):
        if ct.sizeof(_write_type) != _write_size:
            raise ImportError(
                f"{_write_type.__name__} has size {ct.sizeof(_write_type)}, "
                f"expected {_write_size}"
            )
    del _write_type, _write_size


class _WarpIo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("source", _Raster),
        ("destination", _Raster),
        ("source_validity", ct.POINTER(ct.c_uint8)),
        ("source_validity_bytes", ct.c_size_t),
        ("destination_validity", ct.POINTER(ct.c_uint8)),
        ("destination_validity_bytes", ct.c_size_t),
        ("status", ct.POINTER(ct.c_uint8)),
        ("status_bytes", ct.c_size_t),
        ("destination_x", ct.c_size_t),
        ("destination_y", ct.c_size_t),
    ]


class _ReadPolicyV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("allow_sub_batches", ct.c_uint32),
        ("max_workers", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("memory_budget_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadRequestSpecV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("request_id", ct.c_uint64),
        ("image_index", ct.c_uint64),
        ("window", _Window),
        ("destination_sample_type", ct.c_uint32),
        ("destination_residency", ct.c_uint32),
        ("destination_width", ct.c_uint64),
        ("destination_height", ct.c_uint64),
        ("destination_bands", ct.c_uint64),
        ("destination_row_stride_bytes", ct.c_uint64),
        ("destination_pixel_stride_bytes", ct.c_uint64),
        ("destination_band_stride_bytes", ct.c_uint64),
        ("minimum_extent_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadRequestV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("request_id", ct.c_uint64),
        ("image_index", ct.c_uint64),
        ("window", _Window),
        ("destination", _NativeRasterV1),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadBatchPlanInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("plan_id", ct.c_uint64),
        ("request_count", ct.c_uint64),
        ("backend_policy", ct.c_uint32),
        ("planned_backend", ct.c_uint32),
        ("planned_io_strategy", ct.c_uint32),
        ("allow_sub_batches", ct.c_uint32),
        ("max_workers", ct.c_uint32),
        ("worker_count", ct.c_uint32),
        ("memory_budget_bytes", ct.c_uint64),
        ("payload_arena_required_bytes", ct.c_uint64),
        ("payload_arena_alignment_bytes", ct.c_uint64),
        ("peak_encoded_staging_bytes", ct.c_uint64),
        ("peak_endian_conversion_scratch_bytes", ct.c_uint64),
        ("schedule_bytes", ct.c_uint64),
        ("workspace_io_scratch_bytes", ct.c_uint64),
        ("worker_stack_count", ct.c_uint64),
        ("worker_stack_bytes", ct.c_uint64),
        ("worker_queue_requested_bytes", ct.c_uint64),
        ("worker_queue_capacity", ct.c_uint64),
        ("total_retained_host_requested_bytes", ct.c_uint64),
        ("retained_allocation_count", ct.c_uint64),
        ("retained_heap_memory_resource", ct.c_uint32),
        ("worker_stack_memory_resource", ct.c_uint32),
        ("requested_byte_accounting_is_exact", ct.c_uint32),
        ("allocator_bytes_are_exact", ct.c_uint32),
        ("allocator_bytes_are_measured", ct.c_uint32),
        ("reserved_memory0", ct.c_uint32),
        ("chunk_cache_capacity_bytes", ct.c_uint64),
        ("chunk_cache_resident_bytes", ct.c_uint64),
        ("chunk_cache_high_water_bytes", ct.c_uint64),
        ("device_bytes", ct.c_uint64),
        ("pinned_host_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("codec_scratch_bytes", ct.c_uint64),
        ("planned_subbatch_count", ct.c_uint64),
        ("unique_blocks", ct.c_uint64),
        ("duplicate_blocks", ct.c_uint64),
        ("requested_bytes", ct.c_uint64),
        ("stored_bytes", ct.c_uint64),
        ("decoded_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("minimum_required_bytes", ct.c_uint64),
        ("peak_planned_live_bytes", ct.c_uint64),
        ("has_read_amplification", ct.c_uint32),
        ("reserved1", ct.c_uint32),
        ("read_amplification", ct.c_double),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadResultV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("request_id", ct.c_uint64),
        ("status", ct.c_uint32),
        ("actual_backend", ct.c_uint32),
        ("actual_io_strategy", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("selected_blocks", ct.c_uint64),
        ("requested_bytes", ct.c_uint64),
        ("stored_bytes", ct.c_uint64),
        ("decoded_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadWorkerDecisionV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("selection", ct.c_uint32),
        ("worker_count", ct.c_uint32),
        ("output_bytes", ct.c_uint64),
        ("automatic_threshold_bytes", ct.c_uint64),
        ("candidate_jobs", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReadBatchReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("plan_id", ct.c_uint64),
        ("completion", ct.c_uint32),
        ("actual_backend", ct.c_uint32),
        ("actual_io_strategy", ct.c_uint32),
        ("worker_count", ct.c_uint32),
        ("request_count", ct.c_uint64),
        ("completed_requests", ct.c_uint64),
        ("completed_prefix", ct.c_uint64),
        ("cancelled_requests", ct.c_uint64),
        ("failed_requests", ct.c_uint64),
        ("system_calls", ct.c_uint64),
        ("storage_read_time_ns", ct.c_uint64),
        ("decode_endian_predictor_time_ns", ct.c_uint64),
        ("scatter_conversion_time_ns", ct.c_uint64),
        ("unique_blocks", ct.c_uint64),
        ("duplicate_blocks", ct.c_uint64),
        ("requested_bytes", ct.c_uint64),
        ("stored_bytes", ct.c_uint64),
        ("decoded_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("conversion_bytes", ct.c_uint64),
        ("cache_hits", ct.c_uint64),
        ("subbatch_count", ct.c_uint64),
        ("peak_planned_live_bytes", ct.c_uint64),
        ("active_payload_high_water_bytes", ct.c_uint64),
        ("transient_host_high_water_bytes", ct.c_uint64),
        ("retained_plan_requested_bytes", ct.c_uint64),
        ("execution_allocation_count", ct.c_uint64),
        ("execution_allocation_bytes", ct.c_uint64),
        ("execution_memory_resource", ct.c_uint32),
        ("execution_requested_byte_accounting_is_exact", ct.c_uint32),
        ("execution_allocator_bytes_are_exact", ct.c_uint32),
        ("execution_allocator_bytes_are_measured", ct.c_uint32),
        ("physical_storage_range_count", ct.c_uint64),
        ("device_bytes", ct.c_uint64),
        ("pinned_host_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("codec_scratch_bytes", ct.c_uint64),
        ("has_read_amplification", ct.c_uint32),
        ("reserved1", ct.c_uint32),
        ("read_amplification", ct.c_double),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ScalarReadReceipt(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("geometry", _ReadGeometry), ("decode_window", _Window),
        ("has_decode", ct.c_uint32), ("sampling_executed", ct.c_uint32),
        ("completion", ct.c_uint32), ("executed_interpolation", ct.c_uint32),
        ("staging_bytes", ct.c_uint64), ("selection_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("decode", _ReadBatchReceiptV1), ("reserved", ct.c_uint64 * 2),
    ]


class _GridOverride(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("kind", ct.c_uint32),
                ("resolution", ct.c_double * 2), ("width", ct.c_size_t),
                ("height", ct.c_size_t)]


class _Grid(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("transform", ct.c_double * 6),
    ]


class _FileWarpOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("memory_budget_bytes", ct.c_size_t),
        ("preferred_width", ct.c_size_t),
        ("preferred_height", ct.c_size_t),
        ("minimum_width", ct.c_size_t),
        ("minimum_height", ct.c_size_t),
        ("retained_auxiliary_bytes", ct.c_size_t),
        ("retained_creation_bytes", ct.c_size_t),
    ]


class _ReprojectOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("source_crs", ct.c_char_p),
        ("destination_crs", ct.c_char_p),
        ("dtype", ct.c_uint32),
        ("interpolation", ct.c_uint32),
        ("has_source_nodata", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("bands", ct.c_size_t),
        ("source_nodata", ct.c_double),
        ("output_fill", ct.c_double),
        ("source_grid", _Grid),
        ("destination_grid", _Grid),
        ("nodata_policy", ct.c_uint32),
        ("invalid_output_policy", ct.c_uint32),
    ]


class _RpcModelV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("values", ct.c_double * 92),
        ("reserved", ct.c_uint64 * 4),
    ]


class _TerrainOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("transform", ct.c_double * 6),
        ("crs", ct.c_char_p),
        ("interpolation", ct.c_uint32),
        ("dtype", ct.c_uint32),
        ("has_nodata", ct.c_uint32),
        ("units", ct.c_uint32),
        ("vertical_reference", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("reserved1", ct.c_uint32),
        ("scale", ct.c_double),
        ("offset", ct.c_double),
        ("nodata", ct.c_double),
        ("reserved", ct.c_uint64 * 4),
    ]


class _OrthorectOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("source_width", ct.c_size_t),
        ("source_height", ct.c_size_t),
        ("source_bands", ct.c_size_t),
        ("source_dtype", ct.c_uint32),
        ("interpolation", ct.c_uint32),
        ("destination_width", ct.c_size_t),
        ("destination_height", ct.c_size_t),
        ("destination_transform", ct.c_double * 6),
        ("destination_crs", ct.c_char_p),
        ("has_source_nodata", ct.c_uint32),
        ("source_nodata", ct.c_double),
        ("output_fill", ct.c_double),
        ("terrain_grid_directory", ct.c_char_p),
        ("terrain_coordinate_epoch", ct.c_double),
        ("terrain_vertical_crs", ct.c_char_p),
        ("has_terrain_coordinate_epoch", ct.c_uint32),
        ("reserved", ct.c_uint64 * 1),
    ]


class _TerrainIoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("data", ct.c_void_p),
        ("extent_bytes", ct.c_size_t),
        ("origin_x", ct.c_size_t),
        ("origin_y", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("row_stride_bytes", ct.c_size_t),
        ("pixel_stride_bytes", ct.c_size_t),
        ("dtype", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("validity", ct.POINTER(ct.c_uint8)),
        ("validity_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _OrthorectTileV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("x", ct.c_size_t),
        ("y", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _GeometryResultV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("tile_x", ct.c_size_t),
        ("tile_y", ct.c_size_t),
        ("tile_width", ct.c_size_t),
        ("tile_height", ct.c_size_t),
        ("has_source_window", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("source_x", ct.c_size_t),
        ("source_y", ct.c_size_t),
        ("source_width", ct.c_size_t),
        ("source_height", ct.c_size_t),
        ("eligible_pixels", ct.c_uint64),
        ("rejected_pixels", ct.c_uint64),
        ("horizontal_coordinate_failures", ct.c_uint64),
        ("terrain_coordinate_failures", ct.c_uint64),
        ("terrain_coverage_failures", ct.c_uint64),
        ("terrain_nodata_failures", ct.c_uint64),
        ("terrain_vertical_failures", ct.c_uint64),
        ("sensor_footprint_failures", ct.c_uint64),
        ("sensor_numerical_failures", ct.c_uint64),
        ("source_coverage_failures", ct.c_uint64),
        ("source_nodata_failures", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _OrthorectResultV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("tile_x", ct.c_size_t),
        ("tile_y", ct.c_size_t),
        ("tile_width", ct.c_size_t),
        ("tile_height", ct.c_size_t),
        ("has_source_window", ct.c_uint32),
        ("has_source_origin", ct.c_uint32),
        ("source_x", ct.c_size_t),
        ("source_y", ct.c_size_t),
        ("source_width", ct.c_size_t),
        ("source_height", ct.c_size_t),
        ("source_origin_x", ct.c_size_t),
        ("source_origin_y", ct.c_size_t),
        ("valid_pixels", ct.c_uint64),
        ("horizontal_coordinate_failures", ct.c_uint64),
        ("terrain_coordinate_failures", ct.c_uint64),
        ("terrain_coverage_failures", ct.c_uint64),
        ("terrain_nodata_failures", ct.c_uint64),
        ("terrain_vertical_failures", ct.c_uint64),
        ("sensor_footprint_failures", ct.c_uint64),
        ("sensor_numerical_failures", ct.c_uint64),
        ("source_coverage_failures", ct.c_uint64),
        ("source_nodata_failures", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _OrthorectIoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("has_source", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("source", _Raster),
        ("source_origin_x", ct.c_size_t),
        ("source_origin_y", ct.c_size_t),
        ("destination", _Raster),
        ("source_validity", ct.POINTER(ct.c_uint8)),
        ("source_validity_bytes", ct.c_size_t),
        ("destination_validity", ct.POINTER(ct.c_uint8)),
        ("destination_validity_bytes", ct.c_size_t),
        ("status", ct.POINTER(ct.c_uint8)),
        ("status_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _OrthorectFileOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("image_index", ct.c_size_t),
        ("dem_image_index", ct.c_size_t),
        ("preferred_width", ct.c_size_t),
        ("preferred_height", ct.c_size_t),
        ("minimum_width", ct.c_size_t),
        ("minimum_height", ct.c_size_t),
        ("budget_bytes", ct.c_size_t),
        ("dem_decoder", ct.c_uint32),
        ("image_decoder", ct.c_uint32),
        ("geometry_backend", ct.c_uint32),
        ("sampler_backend", ct.c_uint32),
        ("allocator", ct.c_uint32),
        ("buffers", ct.c_uint32),
        ("reserved", ct.c_uint64 * 5),
    ]


class _OrthorectFileOutputV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("destination", _Raster),
        ("destination_validity", ct.POINTER(ct.c_uint8)),
        ("destination_validity_bytes", ct.c_size_t),
        ("status", ct.POINTER(ct.c_uint8)),
        ("status_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _OrthorectCudaFileArenaV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("terrain", ct.c_void_p),
        ("terrain_extent_bytes", ct.c_size_t),
        ("scratch", ct.c_void_p),
        ("scratch_extent_bytes", ct.c_size_t),
        ("image", ct.c_void_p),
        ("image_extent_bytes", ct.c_size_t),
        ("image_row_stride_bytes", ct.c_size_t),
        ("image_pixel_stride_bytes", ct.c_size_t),
        ("image_band_stride_bytes", ct.c_size_t),
        ("status", ct.POINTER(ct.c_uint8)),
        ("status_extent_bytes", ct.c_size_t),
        ("validity", ct.POINTER(ct.c_uint8)),
        ("validity_extent_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReducerOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("kind", ct.c_uint32),
        ("bands", ct.c_uint32),
        ("dtype", ct.c_uint32),
        ("key_dtype", ct.c_uint32),
        ("accumulation_precision", ct.c_uint32),
        ("output_precision", ct.c_uint32),
        ("variance_mode", ct.c_uint32),
        ("key_direction", ct.c_uint32),
        ("tie_time", ct.c_uint32),
        ("tie_ordinal", ct.c_uint32),
        ("qa_direction", ct.c_uint32),
        ("score_direction", ct.c_uint32),
        ("metric_direction", ct.c_uint32),
        ("has_target_timestamp", ct.c_uint32),
        ("quantile", ct.c_double),
        ("target_timestamp", ct.c_int64),
        ("fill", ct.c_double),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CompositeOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("output_width", ct.c_size_t),
        ("output_height", ct.c_size_t),
        ("output_bands", ct.c_size_t),
        ("output_dtype", ct.c_uint32),
        ("candidate_dtype", ct.c_uint32),
        ("candidate_bands", ct.c_size_t),
        ("output_transform", ct.c_double * 6),
        ("has_output_epsg", ct.c_uint32),
        ("output_epsg", ct.c_uint32),
        ("scene_order", ct.c_uint32),
        ("duplicate_scenes", ct.c_uint32),
        ("upstream_failures", ct.c_uint32),
        ("products", ct.c_uint32),
        ("has_max_workspace_bytes", ct.c_uint32),
        ("max_workspace_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CompositeTileV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("x", ct.c_size_t),
        ("y", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CompositeCandidateV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("values", _Raster),
        ("validity", ct.POINTER(ct.c_uint8)),
        ("validity_bytes", ct.c_size_t),
        ("status", ct.POINTER(ct.c_uint8)),
        ("status_bytes", ct.c_size_t),
        ("key", ct.POINTER(ct.c_double)),
        ("key_bytes", ct.c_size_t),
        ("qa_class", ct.POINTER(ct.c_uint32)),
        ("qa_class_bytes", ct.c_size_t),
        ("score", ct.POINTER(ct.c_double)),
        ("score_bytes", ct.c_size_t),
        ("metric", ct.POINTER(ct.c_double)),
        ("metric_bytes", ct.c_size_t),
        ("scene_id", ct.c_uint64),
        ("timestamp", ct.c_int64),
        ("scene_ordinal", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CompositeOutputV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("destination", _Raster),
        ("validity", ct.POINTER(ct.c_uint8)),
        ("validity_bytes", ct.c_size_t),
        ("status", ct.POINTER(ct.c_uint8)),
        ("status_bytes", ct.c_size_t),
        ("count", ct.POINTER(ct.c_uint64)),
        ("count_bytes", ct.c_size_t),
        ("scene_id", ct.POINTER(ct.c_uint64)),
        ("scene_id_bytes", ct.c_size_t),
        ("timestamp", ct.POINTER(ct.c_int64)),
        ("timestamp_bytes", ct.c_size_t),
        ("scene_ordinal", ct.POINTER(ct.c_uint64)),
        ("scene_ordinal_bytes", ct.c_size_t),
        ("selected_key", ct.POINTER(ct.c_double)),
        ("selected_key_bytes", ct.c_size_t),
        ("uncertainty", _Raster),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CompositeComputeReceiptV2(ct.Structure):
    """Frozen authoritative typed receipt shared by host and CUDA compute."""

    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("schema_version", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("phase", ct.c_uint32),
        ("cuda_backend_built", ct.c_uint32),
        ("source_present", ct.c_uint32),
        ("destination_present", ct.c_uint32),
        ("completion_observed", ct.c_uint32),
        ("semantic_conversion_bytes_exact", ct.c_uint32),
        ("memory_scope", ct.c_uint32),
        ("library_allocation_count_exact", ct.c_uint32),
        ("library_allocated_bytes_exact", ct.c_uint32),
        ("active_memory_high_water_exact", ct.c_uint32),
        ("source_layout", ct.c_uint32),
        ("source_route", ct.c_uint32),
        ("destination_layout", ct.c_uint32),
        ("destination_route", ct.c_uint32),
        ("candidate_dtype", ct.c_uint32),
        ("output_dtype", ct.c_uint32),
        ("bands", ct.c_uint64),
        ("passes", ct.c_uint64),
        ("source_element_bytes", ct.c_uint64),
        ("source_row_stride_bytes", ct.c_uint64),
        ("source_pixel_stride_bytes", ct.c_uint64),
        ("source_band_stride_bytes", ct.c_uint64),
        ("source_logical_bytes", ct.c_uint64),
        ("source_addressed_bytes", ct.c_uint64),
        ("destination_element_bytes", ct.c_uint64),
        ("destination_row_stride_bytes", ct.c_uint64),
        ("destination_pixel_stride_bytes", ct.c_uint64),
        ("destination_band_stride_bytes", ct.c_uint64),
        ("destination_logical_bytes", ct.c_uint64),
        ("destination_addressed_bytes", ct.c_uint64),
        ("f64_source_submissions", ct.c_uint64),
        ("single_band_submissions", ct.c_uint64),
        ("bip_submissions", ct.c_uint64),
        ("bsq_submissions", ct.c_uint64),
        ("bil_submissions", ct.c_uint64),
        ("general_submissions", ct.c_uint64),
        ("layout_conversion_bytes", ct.c_uint64),
        ("copy_bytes", ct.c_uint64),
        ("native_to_f64_input_bytes", ct.c_uint64),
        ("native_to_f64_output_bytes", ct.c_uint64),
        ("accumulator_to_native_input_bytes", ct.c_uint64),
        ("accumulator_to_native_output_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("device_to_device_copy_bytes", ct.c_uint64),
        ("caller_state_bytes", ct.c_uint64),
        ("caller_state_extent_bytes", ct.c_uint64),
        ("caller_scratch_bytes", ct.c_uint64),
        ("caller_scratch_extent_bytes", ct.c_uint64),
        ("library_allocation_count", ct.c_uint64),
        ("library_allocated_bytes", ct.c_uint64),
        ("active_memory_high_water_bytes", ct.c_uint64),
        ("cuda_event_count", ct.c_uint64),
        ("enqueue_time_ns", ct.c_uint64),
        ("completion_time_ns", ct.c_uint64),
        ("reserved", ct.c_uint64 * 8),
    ]


_DTYPES: dict[str, int] = {"uint8": 1, "uint16": 2, "float32": 3}
_LAYOUT_PRESENTATIONS = {"bip", "bil", "bsq"}
_LAYOUT_DETAILS = {
    1: "tightly-packed-bip",
    2: "pitched-bip",
    3: "tightly-packed-bil",
    4: "pitched-bil",
    5: "tightly-packed-bsq",
    6: "pitched-bsq",
    7: "single-band-packed",
    8: "general-strided",
}
_LAYOUT_COPY_PATHS = {
    1: "host-direct-copy",
    2: "host-bip-to-bsq-c3",
    3: "host-bip-to-bsq-c4",
    4: "host-bip-to-bsq-c8",
    5: "host-bip-to-bsq-generic",
    6: "host-bsq-to-bip-c3",
    7: "host-bsq-to-bip-c4",
    8: "host-bsq-to-bip-c8",
    9: "host-bsq-to-bip-generic",
    10: "host-generic-strided",
}
_COMPUTE_ROUTES = {
    1: "single-band-direct",
    2: "bip-direct",
    3: "bsq-direct",
    4: "generic-direct",
    5: "identity-copy",
}
_COMPUTE_BACKENDS = {
    1: "host-generic-strided",
    2: "cuda-generic-strided",
    3: "cuda-memcpy2d",
    4: "cuda-pitched-bip-specialized",
    5: "cuda-u16-bip-pixel-double",
    6: "cuda-u16-bip-quarter-float",
    7: "npp-u16-bip-nearest",
}
_COMPUTE_TIMING_BOUNDARIES = {
    1: "host-sampling-complete",
    2: "cuda-submission-only",
}
_COMPOSITE_DTYPES: dict[str, int] = {**_DTYPES, "float64": 4}
_COMPOSITE_DTYPE_NAMES = {1: "U8", 2: "U16", 3: "F32", 4: "F64"}
_COMPOSITE_BACKENDS = {0: "deferred", 1: "host", 2: "cuda"}
_COMPOSITE_PHASES = {1: "plan", 2: "session", 3: "execution"}
_COMPOSITE_MEMORY_SCOPES = {
    0: "none",
    1: "pixel-dependent-state",
    2: "device-pixel-state-and-scratch",
    3: "pixel-state-and-f64-c-abi-staging",
}
_COMPOSITE_ROUTES = {
    1: "host-f64-generic",
    2: "host-single-band-generic",
    3: "host-recognized-bip-generic",
    4: "host-recognized-bsq-generic",
    5: "host-general-strided-generic",
    6: "cuda-single-band-specialized",
    7: "cuda-recognized-bip-specialized",
    8: "cuda-recognized-bsq-specialized",
    9: "cuda-recognized-bip-generic",
    10: "cuda-recognized-bsq-generic",
    11: "cuda-general-strided-generic",
    12: "cuda-single-band-generic",
}
if ct.sizeof(ct.c_size_t) == 8 and ct.sizeof(_CompositeComputeReceiptV2) != 456:
    raise ImportError(
        "_CompositeComputeReceiptV2 has size "
        f"{ct.sizeof(_CompositeComputeReceiptV2)}, expected 456"
    )
_NATIVE_SAMPLE_TYPES: dict[str, int] = {
    "uint8": 1,
    "uint16": 2,
    "int16": 3,
    "int32": 4,
    "float32": 5,
    "float64": 6,
}
_READ_DEFAULT_MEMORY_BUDGET_BYTES = 64 * 1024 * 1024
_TERRAIN_DTYPES = {"int16": 1, "int32": 2, "float32": 3, "float64": 4}
_VERTICAL_REFERENCE = {"wgs84_ellipsoid": 1, "orthometric": 2}



class _ValidityIo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("direction", ct.c_uint32),
        ("residency", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("booleans", ct.POINTER(ct.c_uint8)),
        ("extent_bytes", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("row_stride_bytes", ct.c_size_t),
        ("pixel_stride_bytes", ct.c_size_t),
        ("bitmap", ct.POINTER(ct.c_uint8)),
        ("bitmap_bytes", ct.c_size_t),
        ("cuda_context", ct.c_size_t),
        ("stream", ct.c_size_t),
    ]


for _name, _value in tuple(globals().items()):
    if isinstance(_value, type) and issubclass(_value, ct.Structure):
        _value.__module__ = "cugeo.raster._core"
del _name, _value


class _GeolocationField(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("dtype", ct.c_uint32),
        ("residency", ct.c_uint32), ("reserved", ct.c_uint32),
        ("data", ct.c_void_p), ("extent_bytes", ct.c_size_t),
        ("width", ct.c_size_t), ("height", ct.c_size_t),
        ("row_stride_bytes", ct.c_size_t), ("column_stride_bytes", ct.c_size_t),
    ]


class _GeolocationOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("form", ct.c_uint32),
        ("source_width", ct.c_size_t), ("source_height", ct.c_size_t),
        ("x", _GeolocationField), ("y", _GeolocationField),
        ("crs", ct.c_char_p), ("offsets", ct.c_double * 2),
        ("steps", ct.c_double * 2), ("convention", ct.c_uint32),
        ("has_x_nodata", ct.c_uint32), ("x_nodata", ct.c_double),
        ("host_memory_budget_bytes", ct.c_size_t), ("retained_input_bytes", ct.c_size_t),
    ]


class _GeolocationPlanOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("dtype", ct.c_uint32),
        ("bands", ct.c_size_t), ("destination", _Grid),
        ("destination_crs", ct.c_char_p), ("interpolation", ct.c_uint32),
        ("nodata_policy", ct.c_uint32), ("invalid_output_policy", ct.c_uint32),
        ("has_source_nodata", ct.c_uint32), ("source_nodata", ct.c_double),
        ("output_fill", ct.c_double),
        ("host_memory_budget_bytes", ct.c_size_t), ("retained_input_bytes", ct.c_size_t),
    ]


class _GeolocationPlanningOptions(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("budget_scope", ct.c_uint32),
        ("budget_bytes", ct.c_size_t), ("retained_input_bytes", ct.c_size_t),
        ("retained_output_bytes", ct.c_size_t), ("retained_output_known", ct.c_uint32),
        ("reserved", ct.c_uint32)]


class _GeolocationPlanningReceipt(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("reserved", ct.c_uint32),
        ("allocation_count", ct.c_uint64),
        ("allocated_bytes", ct.c_uint64),
        ("host_to_device_bytes", ct.c_uint64),
        ("device_to_host_bytes", ct.c_uint64),
        ("wait_count", ct.c_uint64),
        ("kernel_launches", ct.c_uint64),
        ("forward_rows", ct.c_uint64),
        ("inverse_rows", ct.c_uint64),
        ("host_coordinate_rows", ct.c_uint64),
        ("host_coordinate_calls", ct.c_uint64),
        ("workspace_bytes", ct.c_uint64),
        ("workers", ct.c_uint64),
        ("host_report_bytes", ct.c_uint64),
        ("retained_coordinate_bytes", ct.c_uint64),
        ("borrowed_coordinate_span_bytes", ct.c_uint64),
        ("metadata_reduction_bytes", ct.c_uint64),
        ("query_capacity", ct.c_uint64),
        ("seed_bytes", ct.c_uint64),
        ("seed_construction_peak_bytes", ct.c_uint64),
        ("peak_allocated_bytes", ct.c_uint64),
        ("seed_sort_calls", ct.c_uint64),
        ("seed_wave_samples", ct.c_uint64),
        ("seed_resource_failures", ct.c_uint64),

        ("compiled_seed_local_bytes_for_wave", ct.c_uint64),
        ("compiled_inverse_local_bytes_for_wave", ct.c_uint64),
        ("budget_scope", ct.c_uint32), ("work_counts_complete", ct.c_uint32),
        ("budget_bytes", ct.c_uint64), ("known_peak_bytes", ct.c_uint64),
        ("control_bytes", ct.c_uint64), ("retained_input_bytes", ct.c_uint64),
        ("retained_output_bytes", ct.c_uint64), ("retained_output_known", ct.c_uint64),
        ("preparation_attempts", ct.c_uint64), ("resource_retries", ct.c_uint64),
        ("admission_requests", ct.c_uint64), ("admission_acquired", ct.c_uint64),
    ]


class _FileSource(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("kind", ct.c_uint32), ("handle", ct.c_void_p)]


class _FileSourceFacts(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("width", ct.c_size_t), ("height", ct.c_size_t), ("bands", ct.c_size_t),
        ("sample_type", ct.c_uint32), ("has_nodata", ct.c_uint32), ("nodata", ct.c_double),
        ("has_transform", ct.c_uint32), ("reserved", ct.c_uint32),
        ("transform", ct.c_double*6), ("retained_bytes", ct.c_size_t), ("opening_peak_bytes", ct.c_size_t),
        ("budget_bytes", ct.c_size_t), ("retained_input_bytes", ct.c_size_t),
        ("crs_bytes", ct.c_size_t), ("query_peak_bytes", ct.c_size_t)]
