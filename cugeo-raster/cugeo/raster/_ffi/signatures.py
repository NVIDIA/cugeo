# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One authoritative ctypes signature configuration pass."""

from __future__ import annotations

import ctypes as ct

from .structures import (
    _RpcUncertaintyOptions,
    _FileWarpOptions,
    _Error,
    _GeolocationField, _GeolocationOptions, _GeolocationPlanOptions, _GeolocationPlanningReceipt, _GeolocationPlanningOptions,
    _NativeRasterV1,
    _ReadGeometry,
    _ReadGeometryRequest,
    _ReadSampleValues,
    _ScalarReadReceipt,
    _WarpOptions,
    _ValidityIo,
    _Raster,
    _Jpeg2000InfoV1,
    _Jpeg2000GeoreferenceV1,
    _GdsReadReceiptV1,
    _Jpeg2000PrepareOptionsV1,
    _Jpeg2000SelectionV1,
    _Jpeg2000PrepareReceiptV1,
    _Jpeg2000ExecutionReceiptV1,
    _Jpeg2000BatchOptionsV1,
    _Jpeg2000BatchOutputV1,
    _Jpeg2000BatchReceiptV1,
    _Jpeg2000AffineOptionsV1,
    _Jpeg2000WindowOptions,
    _DecodeSamplingIo,
    _NvTiffWindowReceipt, _NvTiffRecordCost,
    _Jpeg2000AffinePrepareReceiptV1,
    _Jpeg2000AffineExecutionReceiptV1,
    _LayoutCopyIoV1,
    _LayoutCopyReceiptV1,
    _ComputeReceiptV1,
    _PreparedLayoutCopyOptionsV1,
    _PreparedLayoutCopyMemoryV1,
    _PreparedLayoutCopyReceiptV1,
    _NativeRasterV1,
    _WarpIo,
    _Window,
    _ReadPolicyV1,
    _ReadRequestSpecV1,
    _ReadRequestV1,
    _ReadBatchPlanInfoV1,
    _ReadResultV1,
    _ReadWorkerDecisionV1,
    _ReadBatchReceiptV1,
    _Grid,
    _GridOverride,
    _ReprojectOptions,
    _RpcModelV1,
    _TerrainOptionsV1,
    _OrthorectOptionsV1,
    _TerrainIoV1,
    _OrthorectTileV1,
    _GeometryResultV1,
    _OrthorectResultV1,
    _OrthorectIoV1,
    _OrthorectFileOptionsV1,
    _OrthorectFileOutputV1,
    _OrthorectCudaFileArenaV1,
    _ReducerOptionsV1,
    _CompositeOptionsV1,
    _CompositeTileV1,
    _CompositeCandidateV1,
    _CompositeOutputV1,
    _CompositeComputeReceiptV2,
    _FileSource,
)


def configure_signatures(library: ct.CDLL) -> None:
    library.cugeo_raster_geolocation_file_warp_cuda.argtypes = [ct.c_void_p, ct.POINTER(_FileSource),
        ct.c_size_t, ct.POINTER(ct.c_uint32), ct.c_size_t, ct.POINTER(_FileWarpOptions),
        ct.POINTER(_WarpIo), ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
        ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_file_warp_cuda.restype = ct.c_uint32
    library.cugeo_raster_rpc_point_status_name.argtypes = [ct.c_uint8]
    library.cugeo_raster_rpc_point_status_name.restype = ct.c_char_p
    library.cugeo_raster_rpc_transformer_cuda.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_size_t,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint8),
        ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_transformer_cuda.restype = ct.c_uint32
    library.cugeo_raster_rpc_execution_query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_execution_query.restype = ct.c_uint32
    library.cugeo_raster_rpc_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    library.cugeo_raster_rpc_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_rpc_execution_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_execution_close.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_uncertainty_host.argtypes = [ct.c_void_p, ct.POINTER(_RpcUncertaintyOptions), ct.c_size_t,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_double), ct.c_size_t,
        ct.POINTER(ct.c_uint32), ct.c_size_t, ct.POINTER(_Error)]
    library.cugeo_raster_sensor_model_uncertainty_host.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_uncertainty_cuda.argtypes = [ct.c_void_p, ct.POINTER(_RpcUncertaintyOptions), ct.c_size_t,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_double), ct.c_size_t,
        ct.POINTER(ct.c_uint32), ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_sensor_model_uncertainty_cuda.restype = ct.c_uint32
    library.cugeo_raster_rpc_uncertainty_execution_query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_uncertainty_execution_query.restype = ct.c_uint32
    library.cugeo_raster_rpc_uncertainty_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    library.cugeo_raster_rpc_uncertainty_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_rpc_uncertainty_execution_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_uncertainty_execution_close.restype = ct.c_uint32
    library.cugeo_raster_rpc_transformer_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_double), ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_transformer_create.restype = ct.c_uint32
    library.cugeo_raster_rpc_transformer_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_transformer_close.restype = ct.c_uint32
    library.cugeo_raster_rpc_transformer_host.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_size_t,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint8), ct.POINTER(_Error)]
    library.cugeo_raster_rpc_transformer_host.restype = ct.c_uint32
    library.cugeo_raster_geolocation_grid_create.argtypes = [ct.POINTER(_GeolocationOptions), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_grid_create.restype = ct.c_uint32
    library.cugeo_raster_geolocation_grid_metadata.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_grid_metadata.restype = ct.c_uint32
    library.cugeo_raster_geolocation_grid_suggested_output.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(_GridOverride), ct.c_size_t, ct.c_size_t, ct.POINTER(_GeolocationPlanningOptions), ct.POINTER(ct.c_size_t), ct.c_size_t, ct.POINTER(_Grid), ct.POINTER(_GeolocationPlanningReceipt), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_grid_suggested_output.restype = ct.c_uint32
    library.cugeo_raster_geolocation_plan_create.argtypes = [ct.c_void_p, ct.POINTER(_GeolocationPlanOptions), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_plan_create.restype = ct.c_uint32
    library.cugeo_raster_geolocation_prepare_cuda.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_prepare_cuda.restype = ct.c_uint32
    library.cugeo_raster_geolocation_prepared_memory.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_prepared_memory.restype = ct.c_uint32
    library.cugeo_raster_geolocation_enqueue_cuda.argtypes = [ct.c_void_p, ct.POINTER(_WarpIo), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_enqueue_cuda.restype = ct.c_uint32
    library.cugeo_raster_geolocation_execution_query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int32), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_execution_query.restype = ct.c_uint32
    library.cugeo_raster_geolocation_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_geolocation_execution_receipt.argtypes = [ct.c_void_p, ct.POINTER(_ComputeReceiptV1), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_execution_receipt.restype = ct.c_uint32
    library.cugeo_raster_geolocation_grid_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_grid_close.restype = ct.c_uint32
    library.cugeo_raster_geolocation_plan_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_plan_close.restype = ct.c_uint32
    library.cugeo_raster_geolocation_prepared_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_prepared_close.restype = ct.c_uint32
    library.cugeo_raster_geolocation_execution_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_geolocation_execution_close.restype = ct.c_uint32
    library.cugeo_raster_affine_xy.argtypes = [
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ct.c_size_t, ct.c_double, ct.c_double,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(_Error),
    ]
    library.cugeo_raster_affine_xy.restype = ct.c_uint32
    library.cugeo_raster_affine_rowcol.argtypes = [
        ct.POINTER(ct.c_double), ct.c_double, ct.c_double, ct.c_uint32,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(_Error),
    ]
    library.cugeo_raster_affine_rowcol.restype = ct.c_uint32
    library.cugeo_raster_affine_rowcol_batch.argtypes = [
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ct.c_size_t, ct.c_uint32,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(_Error),
    ]
    library.cugeo_raster_affine_rowcol_batch.restype = ct.c_uint32
    library.cugeo_raster_affine_bounds.argtypes = [
        ct.POINTER(ct.c_double), ct.c_double, ct.c_double, ct.POINTER(ct.c_double),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_affine_bounds.restype = ct.c_uint32
    library.cugeo_raster_writer_session_write_mask.argtypes = [
        ct.c_void_p, ct.POINTER(_NativeRasterV1), ct.c_uint64,
        ct.POINTER(_ReadGeometryRequest), ct.c_size_t, ct.POINTER(_Error),
    ]
    library.cugeo_raster_writer_session_write_mask.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_auto_discard_level.argtypes = [
        ct.c_double, ct.c_double, ct.c_size_t, ct.c_size_t,
        ct.c_uint32, ct.POINTER(ct.c_uint32), ct.POINTER(_Error),
    ]
    library.cugeo_raster_jpeg2000_auto_discard_level.restype = ct.c_uint32
    library.cugeo_raster_normalize_read_sample_values.argtypes = [
        ct.c_uint32, ct.c_uint32, ct.c_double, ct.POINTER(_ReadSampleValues), ct.POINTER(_Error),
    ]
    library.cugeo_raster_normalize_read_sample_values.restype = ct.c_uint32
    library.cugeo_raster_normalize_read_geometry.argtypes = [
        ct.POINTER(_ReadGeometryRequest), ct.POINTER(_ReadGeometry), ct.POINTER(_Error),
    ]
    library.cugeo_raster_normalize_read_geometry.restype = ct.c_uint32
    library.cugeo_raster_dataset_read_window_host.argtypes = [
        ct.c_void_p, ct.c_uint64, ct.POINTER(_ReadGeometryRequest), ct.c_uint32,
        ct.POINTER(ct.c_uint32), ct.c_uint64, ct.POINTER(_NativeRasterV1),
        ct.POINTER(_ReadPolicyV1), ct.c_void_p, ct.POINTER(_ScalarReadReceipt),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_read_window_host.restype = ct.c_uint32
    library.cugeo_raster_validity_convert.argtypes = [ct.POINTER(_ValidityIo), ct.POINTER(_Error)]
    library.cugeo_raster_validity_convert.restype = ct.c_uint32
    library.cugeo_raster_version.restype = ct.c_char_p
    library.cugeo_raster_capabilities.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_capabilities.restype = ct.c_uint32
    library.cugeo_raster_rpc_metadata_from_gdal.argtypes = [
        ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p), ct.c_size_t,
        ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error),
    ]
    library.cugeo_raster_rpc_metadata_from_gdal.restype = ct.c_uint32
    library.cugeo_raster_rpc_parse_gdal_field.argtypes = [
        ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_double), ct.c_size_t,
        ct.POINTER(ct.c_size_t), ct.POINTER(_Error),
    ]
    library.cugeo_raster_rpc_parse_gdal_field.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_create_rpc.argtypes = [
        ct.POINTER(_RpcModelV1),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_sensor_model_create_rpc.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_rpc_values.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_sensor_model_rpc_values.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_sensor_model_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_sensor_model_close_v1.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_sensor_model_explain.restype = ct.c_uint32
    library.cugeo_raster_sensor_model_ground_to_pixel.argtypes = [
        ct.c_void_p,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_uint32),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_sensor_model_ground_to_pixel.restype = ct.c_uint32
    library.cugeo_raster_terrain_plan_create_raster.argtypes = [
        ct.POINTER(_TerrainOptionsV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_terrain_plan_create_raster.restype = ct.c_uint32
    library.cugeo_raster_terrain_plan_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_terrain_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_terrain_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_terrain_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_terrain_plan_explain.restype = ct.c_uint32
    library.cugeo_raster_orthorect_plan_create.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_OrthorectOptionsV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_plan_create.restype = ct.c_uint32
    library.cugeo_raster_orthorect_plan_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_plan_explain.restype = ct.c_uint32
    library.cugeo_raster_orthorect_plan_scratch_bytes.argtypes = [
        ct.c_void_p,
        ct.POINTER(_OrthorectTileV1),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_plan_scratch_bytes.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(_TerrainIoV1),
        ct.POINTER(_OrthorectTileV1),
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_GeometryResultV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_geometry_host.restype = ct.c_uint32
    library.cugeo_raster_orthorect_sample_host.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_OrthorectIoV1),
        ct.POINTER(_OrthorectResultV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_sample_host.restype = ct.c_uint32
    library.cugeo_raster_orthorect_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(_TerrainIoV1),
        ct.POINTER(_OrthorectIoV1),
        ct.POINTER(_OrthorectResultV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_host.restype = ct.c_uint32
    library.cugeo_raster_orthorect_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_prepare_cuda.restype = ct.c_uint32
    library.cugeo_raster_orthorect_prepared_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_prepared_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_prepared_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_cuda_scratch_bytes.argtypes = [
        ct.c_void_p,
        ct.POINTER(_OrthorectTileV1),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_cuda_scratch_bytes.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_cuda_enqueue.argtypes = [
        ct.c_void_p,
        ct.POINTER(_TerrainIoV1),
        ct.POINTER(_OrthorectTileV1),
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_uint8),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_geometry_cuda_enqueue.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_geometry_query.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_wait.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_geometry_wait.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_result.argtypes = [
        ct.c_void_p,
        ct.POINTER(_GeometryResultV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_geometry_result.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_geometry_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_geometry_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_sample_cuda_enqueue.argtypes = [
        ct.c_void_p,
        ct.POINTER(_OrthorectIoV1),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_sample_cuda_enqueue.restype = ct.c_uint32
    library.cugeo_raster_orthorect_execution_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_execution_query.restype = ct.c_uint32
    library.cugeo_raster_orthorect_execution_wait.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_orthorect_execution_result.argtypes = [
        ct.c_void_p,
        ct.POINTER(_OrthorectResultV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_execution_result.restype = ct.c_uint32
    library.cugeo_raster_orthorect_execution_compute_receipt_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_ComputeReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_execution_compute_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_cuda_result_transfer_bytes.argtypes = [
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_cuda_result_transfer_bytes.restype = ct.c_uint32
    library.cugeo_raster_orthorect_execution_release.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_execution_release.restype = ct.c_uint32
    library.cugeo_raster_orthorect_execution_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_execution_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_plan_open.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_char_p,
        ct.POINTER(_OrthorectFileOptionsV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_plan_open.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_plan_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_file_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_plan_explain.restype = ct.c_uint32
    library.cugeo_raster_orthorect_host_buffers_create.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_host_buffers_create.restype = ct.c_uint32
    library.cugeo_raster_orthorect_host_buffers_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_host_buffers_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_host_buffers_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_host_buffers_retained_bytes.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_host_buffers_retained_bytes.restype = ct.c_uint32
    library.cugeo_raster_orthorect_cancellation_create.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_cancellation_create.restype = ct.c_uint32
    library.cugeo_raster_orthorect_cancellation_cancel.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_cancellation_cancel.restype = None
    library.cugeo_raster_orthorect_cancellation_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_cancellation_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_cancellation_close_v1.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_execute_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(_OrthorectFileOutputV1),
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_execute_host.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_execute_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_OrthorectCudaFileArenaV1),
        ct.POINTER(_OrthorectFileOutputV1),
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_execute_cuda.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_execution_receipt.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_execution_receipt.restype = ct.c_uint32
    library.cugeo_raster_orthorect_file_execution_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_orthorect_file_execution_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_orthorect_file_execution_close_v1.restype = ct.c_uint32
    library.cugeo_raster_reducer_create.argtypes = [
        ct.POINTER(_ReducerOptionsV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reducer_create.restype = ct.c_uint32
    library.cugeo_raster_reducer_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_reducer_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reducer_close_v1.restype = ct.c_uint32
    library.cugeo_raster_reducer_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reducer_explain.restype = ct.c_uint32
    library.cugeo_raster_composite_plan_create.argtypes = [
        ct.POINTER(_CompositeOptionsV1),
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_plan_create.restype = ct.c_uint32
    library.cugeo_raster_composite_plan_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_composite_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_composite_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_plan_explain.restype = ct.c_uint32
    library.cugeo_raster_composite_plan_compute_receipt_v2.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CompositeComputeReceiptV2),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_plan_compute_receipt_v2.restype = ct.c_uint32
    library.cugeo_raster_composite_plan_state_bytes.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CompositeTileV1),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_plan_state_bytes.restype = ct.c_uint32
    library.cugeo_raster_composite_plan_tiles.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_plan_tiles.restype = ct.c_uint32
    library.cugeo_raster_composite_host_begin.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CompositeTileV1),
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_begin.restype = ct.c_uint32
    library.cugeo_raster_composite_host_accumulate.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CompositeCandidateV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_accumulate.restype = ct.c_uint32
    library.cugeo_raster_composite_host_next_pass.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_next_pass.restype = ct.c_uint32
    library.cugeo_raster_composite_host_finalize.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CompositeOutputV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_finalize.restype = ct.c_uint32
    library.cugeo_raster_composite_host_receipt.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_receipt.restype = ct.c_uint32
    library.cugeo_raster_composite_host_compute_receipt_v2.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CompositeComputeReceiptV2),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_compute_receipt_v2.restype = ct.c_uint32
    library.cugeo_raster_composite_host_session_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_composite_host_session_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_composite_host_session_close_v1.restype = ct.c_uint32
    library.cugeo_raster_plan_create.argtypes = [
        ct.POINTER(_WarpOptions),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_plan_create.restype = ct.c_uint32
    library.cugeo_raster_plan_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_plan_explain.restype = ct.c_uint32
    library.cugeo_raster_plan_tiles.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_plan_tiles.restype = ct.c_uint32
    library.cugeo_raster_warp_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(_WarpIo),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_warp_host.restype = ct.c_uint32
    library.cugeo_raster_warp_host_with_receipt_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_WarpIo),
        ct.POINTER(_ComputeReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_warp_host_with_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_copy_host_v1.argtypes = [
        ct.POINTER(_LayoutCopyIoV1),
        ct.POINTER(_LayoutCopyReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_layout_copy_host_v1.restype = ct.c_uint32
    library.cugeo_raster_prepared_layout_copy_host_memory_v1.argtypes = [
        ct.POINTER(_LayoutCopyIoV1),
        ct.POINTER(_PreparedLayoutCopyOptionsV1),
        ct.POINTER(_PreparedLayoutCopyMemoryV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_prepared_layout_copy_host_memory_v1.restype = ct.c_uint32
    library.cugeo_raster_prepared_layout_copy_host_create_v1.argtypes = [
        ct.POINTER(_LayoutCopyIoV1),
        ct.POINTER(_PreparedLayoutCopyOptionsV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_PreparedLayoutCopyMemoryV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_prepared_layout_copy_host_create_v1.restype = ct.c_uint32
    library.cugeo_raster_prepared_layout_copy_host_execute_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_LayoutCopyIoV1),
        ct.POINTER(_PreparedLayoutCopyReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_prepared_layout_copy_host_execute_v1.restype = ct.c_uint32
    library.cugeo_raster_prepared_layout_copy_host_release_v1.argtypes = [ct.c_void_p]
    library.cugeo_raster_prepared_layout_copy_host_release_v1.restype = None
    library.cugeo_raster_prepared_layout_copy_host_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_prepared_layout_copy_host_close_v1.restype = ct.c_uint32
    library.cugeo_raster_suggested_output.argtypes = [
        ct.POINTER(_Grid), ct.c_uint32, ct.c_char_p, ct.c_char_p, ct.POINTER(_GridOverride),
        ct.POINTER(_Grid), ct.POINTER(_Error)
    ]
    library.cugeo_raster_suggested_output.restype = ct.c_uint32
    library.cugeo_raster_calculate_default_transform.argtypes = [
        ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_double), ct.c_char_p, ct.c_char_p,
        ct.POINTER(_GridOverride), ct.POINTER(_Grid), ct.POINTER(_Error)
    ]
    library.cugeo_raster_calculate_default_transform.restype = ct.c_uint32
    library.cugeo_raster_file_warp_create.argtypes = [
        ct.c_void_p, ct.POINTER(_FileSource), ct.c_size_t, ct.POINTER(ct.c_uint32), ct.c_size_t,
        ct.POINTER(_FileWarpOptions), ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
    ]
    library.cugeo_raster_file_warp_create.restype = ct.c_uint32
    library.cugeo_raster_file_warp_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_close.restype = ct.c_uint32
    library.cugeo_raster_file_warp_host.argtypes = [ct.c_void_p, ct.POINTER(_WarpIo),
        ct.c_uint32, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_host.restype = ct.c_uint32
    library.cugeo_raster_file_warp_cuda.argtypes = [ct.c_void_p, ct.POINTER(_WarpIo),
        ct.c_uint32, ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_cuda.restype = ct.c_uint32
    library.cugeo_raster_file_warp_execution_query.argtypes = [ct.c_void_p,
        ct.POINTER(ct.c_uint32), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_execution_query.restype = ct.c_uint32
    library.cugeo_raster_file_warp_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_file_warp_execution_receipt.argtypes = [ct.c_void_p,
        ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_execution_receipt.restype = ct.c_uint32
    library.cugeo_raster_file_warp_execution_compute.argtypes = [ct.c_void_p,
        ct.POINTER(_ComputeReceiptV1), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_execution_compute.restype = ct.c_uint32
    library.cugeo_raster_file_warp_execution_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_file_warp_execution_close.restype = ct.c_uint32
    library.cugeo_raster_rpc_reproject_plan_create.argtypes = [
        ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_uint32,
        ct.POINTER(_Grid), ct.c_char_p, ct.c_uint32, ct.c_uint32,
        ct.c_double, ct.c_double, ct.c_uint32, ct.c_uint32,
        ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
    ]
    library.cugeo_raster_rpc_reproject_plan_create.restype = ct.c_uint32
    library.cugeo_raster_rpc_suggested_output.argtypes = [
        ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_char_p,
        ct.POINTER(_GridOverride), ct.POINTER(_Grid), ct.POINTER(_Error)
    ]
    library.cugeo_raster_rpc_suggested_output.restype = ct.c_uint32
    library.cugeo_raster_aligned_target.argtypes = [
        ct.POINTER(_Grid), ct.c_double, ct.c_double, ct.POINTER(_Grid), ct.POINTER(_Error)
    ]
    library.cugeo_raster_aligned_target.restype = ct.c_uint32
    library.cugeo_raster_transform_bounds.argtypes = [
        ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_double), ct.c_size_t,
        ct.POINTER(ct.c_double), ct.POINTER(_Error)
    ]
    library.cugeo_raster_transform_bounds.restype = ct.c_uint32
    library.cugeo_raster_reproject_plan_create.argtypes = [
        ct.POINTER(_ReprojectOptions),
        ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_plan_create.restype = ct.c_uint32
    library.cugeo_raster_reproject_plan_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_reproject_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_reproject_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_plan_explain.restype = ct.c_uint32
    library.cugeo_raster_reproject_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(_WarpIo),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_host.restype = ct.c_uint32
    library.cugeo_raster_reproject_host_with_receipt_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_WarpIo),
        ct.POINTER(_ComputeReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_host_with_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_reproject_prepared_explain.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error)]
    library.cugeo_raster_reproject_prepared_explain.restype = ct.c_uint32
    library.cugeo_raster_reproject_plan_cuda_scratch_bytes.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_plan_cuda_scratch_bytes.restype = ct.c_uint32
    library.cugeo_raster_reproject_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_prepare_cuda.restype = ct.c_uint32
    library.cugeo_raster_reproject_prepared_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_reproject_prepared_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_prepared_close_v1.restype = ct.c_uint32
    library.cugeo_raster_reproject_cuda_enqueue.argtypes = [
        ct.c_void_p,
        ct.POINTER(_WarpIo),
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_cuda_enqueue.restype = ct.c_uint32
    library.cugeo_raster_reproject_execution_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_execution_query.restype = ct.c_uint32
    library.cugeo_raster_reproject_execution_wait.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_reproject_execution_receipt_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_ComputeReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_execution_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_reproject_execution_memory.argtypes = [ct.c_void_p,
        ct.c_char_p,ct.c_size_t,ct.POINTER(ct.c_size_t),ct.POINTER(_Error)]
    library.cugeo_raster_reproject_execution_memory.restype = ct.c_uint32
    library.cugeo_raster_reproject_execution_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_reproject_execution_close_v1.restype = ct.c_uint32
    library.cugeo_raster_reproject_execution_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_dataset_open_cached_v1.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_open_cached_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_open_bounded.argtypes = [
        ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_open_bounded.restype = ct.c_uint32
    from .structures import _FileSourceFacts
    library.cugeo_raster_file_source_get_facts.argtypes = [ct.POINTER(_FileSource), ct.POINTER(_FileSourceFacts), ct.c_void_p, ct.c_size_t, ct.POINTER(_Error)]
    library.cugeo_raster_file_source_get_facts.restype = ct.c_uint32
    library.cugeo_raster_dataset_memory_info.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_memory_info.restype = ct.c_uint32
    library.cugeo_raster_raster_source_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_raster_source_close_v1.restype = ct.c_uint32
    library.cugeo_raster_raster_source_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_raster_source_explain.restype = ct.c_uint32
    library.cugeo_raster_raster_source_plan_read.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(_Window),
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_raster_source_plan_read.restype = ct.c_uint32
    library.cugeo_raster_raster_source_read_host.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(_Window),
        ct.POINTER(_Raster),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_raster_source_read_host.restype = ct.c_uint32
    library.cugeo_raster_dataset_read_gds_tile_v1.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.c_uint64,
        ct.c_uint64,
        ct.POINTER(_Raster),
        ct.POINTER(_GdsReadReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_read_gds_tile_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_plan_reads_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_ReadRequestSpecV1),
        ct.c_uint64,
        ct.POINTER(_ReadPolicyV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_plan_reads_v1.restype = ct.c_uint32
    library.cugeo_raster_read_batch_plan_get_info_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_ReadBatchPlanInfoV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_read_batch_plan_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_read_batch_plan_worker_decision_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_ReadWorkerDecisionV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_read_batch_plan_worker_decision_v1.restype = ct.c_uint32
    library.cugeo_raster_read_batch_plan_release_v1.argtypes = [ct.c_void_p]
    library.cugeo_raster_read_batch_plan_release_v1.restype = None
    library.cugeo_raster_read_batch_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_read_batch_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_read_batch_cancellation_create_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_read_batch_cancellation_create_v1.restype = ct.c_uint32
    library.cugeo_raster_read_batch_cancellation_cancel_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_read_batch_cancellation_cancel_v1.restype = ct.c_uint32
    library.cugeo_raster_read_batch_cancellation_release_v1.argtypes = [ct.c_void_p]
    library.cugeo_raster_read_batch_cancellation_release_v1.restype = None
    library.cugeo_raster_read_batch_cancellation_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_read_batch_cancellation_close_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_read_many_v1.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_ReadRequestV1),
        ct.c_uint64,
        ct.POINTER(_ReadResultV1),
        ct.c_uint64,
        ct.c_void_p,
        ct.POINTER(_ReadBatchReceiptV1),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_read_many_v1.restype = ct.c_uint32
    if hasattr(library, "cugeo_raster_prepare_cuda"):
        library.cugeo_raster_prepare_cuda.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_prepare_cuda.restype = ct.c_uint32
        library.cugeo_raster_prepared_release.argtypes = [ct.c_void_p]
        library.cugeo_raster_prepared_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_prepared_close_v1.restype = ct.c_uint32
        library.cugeo_raster_warp_cuda_enqueue.argtypes = [
            ct.c_void_p,
            ct.POINTER(_WarpIo),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_warp_cuda_enqueue.restype = ct.c_uint32
        library.cugeo_raster_execution_query.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_int),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_execution_query.restype = ct.c_uint32
        library.cugeo_raster_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
        library.cugeo_raster_execution_wait.restype = ct.c_uint32
        library.cugeo_raster_execution_receipt_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(_ComputeReceiptV1),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_execution_receipt_v1.restype = ct.c_uint32
        library.cugeo_raster_execution_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_execution_close_v1.restype = ct.c_uint32
        library.cugeo_raster_execution_release.argtypes = [ct.c_void_p]
    if hasattr(library, "cugeo_raster_jpeg2000_source_open_v1"):
        library.cugeo_raster_jpeg2000_source_open_v1.argtypes = [
            ct.c_char_p,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_open_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_info_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Jpeg2000InfoV1),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_info_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_get_block_shape.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_uint64),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_get_block_shape.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_get_band_extra_sample.argtypes = [
            ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_get_band_extra_sample.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_georeference_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Jpeg2000GeoreferenceV1),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_georeference_v1.restype = ct.c_uint32
        if hasattr(library, "cugeo_raster_jpeg2000_source_get_band_info_v1"):
            library.cugeo_raster_jpeg2000_source_get_band_info_v1.argtypes = [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.POINTER(ct.c_size_t),
                ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_source_get_band_info_v1.restype = ct.c_uint32
        if hasattr(library, "cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1"):
            library.cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_double),
                ct.c_size_t,
                ct.POINTER(ct.c_size_t),
                ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_read_device_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Window),
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_uint32),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_read_device_v1.restype = ct.c_uint32
        if hasattr(library, "cugeo_raster_jpeg2000_source_read_many_device_v1"):
            library.cugeo_raster_jpeg2000_source_read_many_device_v1.argtypes = [
                ct.c_void_p,
                ct.POINTER(_Window),
                ct.c_size_t,
                ct.POINTER(_Jpeg2000BatchOutputV1),
                ct.POINTER(_Jpeg2000BatchOptionsV1), ct.c_void_p, ct.c_void_p,
                ct.POINTER(_Jpeg2000BatchReceiptV1),
                ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_source_read_many_device_v1.restype = ct.c_uint32
        if hasattr(library, "cugeo_raster_jpeg2000_source_submit_many_device_v1"):
            library.cugeo_raster_jpeg2000_source_submit_many_device_v1.argtypes = [
                ct.c_void_p, ct.POINTER(_Window), ct.c_size_t,
                ct.POINTER(_Jpeg2000BatchOutputV1), ct.POINTER(_Jpeg2000BatchOptionsV1), ct.c_void_p, ct.c_void_p,
                ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_source_submit_many_device_v1.restype = ct.c_uint32
            library.cugeo_raster_jpeg2000_batch_availability_wait_v1.argtypes = [
                ct.c_void_p, ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_batch_availability_wait_v1.restype = ct.c_uint32
            library.cugeo_raster_jpeg2000_batch_availability_close_v1.argtypes = [
                ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_batch_availability_close_v1.restype = ct.c_uint32
            library.cugeo_raster_jpeg2000_batch_complete_v1.argtypes = [
                ct.c_void_p, ct.POINTER(_Jpeg2000BatchReceiptV1), ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_batch_complete_v1.restype = ct.c_uint32
            library.cugeo_raster_jpeg2000_batch_close_v1.argtypes = [
                ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
            ]
            library.cugeo_raster_jpeg2000_batch_close_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_source_close_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_source_release.argtypes = [ct.c_void_p]
        library.cugeo_raster_jpeg2000_source_release.restype = None
        library.cugeo_raster_jpeg2000_prepare_device_v1.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000PrepareOptionsV1), ct.c_void_p, ct.c_void_p,
            ct.POINTER(ct.c_void_p), ct.POINTER(_Jpeg2000PrepareReceiptV1),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_prepare_device_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_prepared_receipt_v1.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000PrepareReceiptV1), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_prepared_receipt_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_prepared_enqueue_v1.argtypes = [
            ct.c_void_p, ct.c_size_t, ct.POINTER(_Jpeg2000SelectionV1), ct.POINTER(_Raster), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.POINTER(_Jpeg2000ExecutionReceiptV1), ct.POINTER(_Error)
        ]
        library.cugeo_raster_jpeg2000_prepared_enqueue_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_prepared_close_v1.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
        library.cugeo_raster_jpeg2000_prepared_close_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_prepared_release.argtypes = [ct.c_void_p]
        library.cugeo_raster_jpeg2000_execution_query_v1.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(_Error)]
        library.cugeo_raster_jpeg2000_execution_query_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_execution_wait_v1.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
        library.cugeo_raster_jpeg2000_execution_wait_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_execution_get_receipt_v1.argtypes = [ct.c_void_p, ct.POINTER(_Jpeg2000ExecutionReceiptV1), ct.POINTER(_Error)]
        library.cugeo_raster_jpeg2000_execution_get_receipt_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_execution_close_v1.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
        library.cugeo_raster_jpeg2000_execution_close_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_execution_release.argtypes = [ct.c_void_p]
        library.cugeo_raster_jpeg2000_affine_prepare_device_v1.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000AffineOptionsV1),
            ct.POINTER(ct.c_void_p), ct.POINTER(_Jpeg2000AffinePrepareReceiptV1),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_prepare_device_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_window_prepare_device.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000WindowOptions), ct.POINTER(_Window),
            ct.POINTER(ct.c_void_p), ct.POINTER(_Jpeg2000AffinePrepareReceiptV1),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_window_prepare_device.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_prepared_receipt_v1.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000AffinePrepareReceiptV1), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_prepared_receipt_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_prepared_enqueue_v1.argtypes = [
            ct.c_void_p, ct.c_size_t, ct.POINTER(_DecodeSamplingIo), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.POINTER(_Jpeg2000AffineExecutionReceiptV1), ct.POINTER(_Error)
        ]
        library.cugeo_raster_jpeg2000_affine_prepared_enqueue_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_execution_query_v1.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_int),
            ct.POINTER(_Jpeg2000AffineExecutionReceiptV1), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_execution_query_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_execution_wait_v1.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000AffineExecutionReceiptV1), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_execution_wait_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_execution_get_receipt_v1.argtypes = [
            ct.c_void_p, ct.POINTER(_Jpeg2000AffineExecutionReceiptV1), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_execution_get_receipt_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_prepared_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_prepared_close_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_prepared_release.argtypes = [ct.c_void_p]
        library.cugeo_raster_jpeg2000_affine_execution_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p), ct.POINTER(_Error),
        ]
        library.cugeo_raster_jpeg2000_affine_execution_close_v1.restype = ct.c_uint32
        library.cugeo_raster_jpeg2000_affine_execution_release.argtypes = [ct.c_void_p]
    if hasattr(library, "cugeo_raster_decode_nvimagecodec"):
        library.cugeo_raster_decode_nvimagecodec.argtypes = [
            ct.c_char_p,
            ct.c_char_p,
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_decode_nvimagecodec.restype = ct.c_uint32
        library.cugeo_raster_decode_nvimagecodec_window.argtypes = [
            ct.c_char_p,
            ct.c_char_p,
            ct.POINTER(_Window),
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_decode_nvimagecodec_window.restype = ct.c_uint32
        library.cugeo_raster_nvimagecodec_decode_explain.argtypes = [
            ct.c_void_p,
            ct.c_char_p,
            ct.c_size_t,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvimagecodec_decode_explain.restype = ct.c_uint32
        library.cugeo_raster_nvimagecodec_decode_query.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_int),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvimagecodec_decode_query.restype = ct.c_uint32
        library.cugeo_raster_nvimagecodec_decode_wait.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvimagecodec_decode_wait.restype = ct.c_uint32
        library.cugeo_raster_nvimagecodec_decode_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvimagecodec_decode_close_v1.restype = ct.c_uint32
        library.cugeo_raster_nvimagecodec_decode_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_nvtiff_prepared_record_cost.argtypes = [
        ct.c_void_p, ct.POINTER(_NvTiffRecordCost), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_prepared_record_cost.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_record_cost.argtypes = [
        ct.c_void_p, ct.POINTER(_NvTiffRecordCost), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_record_cost.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_prepare.argtypes = [
        ct.c_void_p, ct.c_size_t, ct.POINTER(_ReadGeometryRequest), ct.c_uint32,
        ct.c_size_t, ct.c_uint32, ct.c_void_p, ct.c_void_p,
        ct.POINTER(ct.c_void_p), ct.POINTER(_NvTiffWindowReceipt), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_prepare.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_enqueue.argtypes = [
        ct.c_void_p, ct.POINTER(_DecodeSamplingIo), ct.POINTER(ct.c_void_p),
        ct.POINTER(_NvTiffWindowReceipt), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_enqueue.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_query.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_int32), ct.POINTER(_NvTiffWindowReceipt), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_query.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_wait.argtypes = [
        ct.c_void_p, ct.POINTER(_NvTiffWindowReceipt), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_wait.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_prepared_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_prepared_close.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_window_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_window_close.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_pool_configure_v1.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(_Error)]
    library.cugeo_raster_device_read_pool_configure_default_v1.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    library.cugeo_raster_device_read_pool_configure_default_v1.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_pool_configure_v1.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_pool_trim_v1.argtypes = [ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_pool_trim_v1.restype = ct.c_uint32
    library.cugeo_raster_nvtiff_pool_shutdown_v1.argtypes = [ct.POINTER(_Error)]
    library.cugeo_raster_nvtiff_pool_shutdown_v1.restype = ct.c_uint32
    if hasattr(library, "cugeo_raster_decode_nvtiff"):
        library.cugeo_raster_prepare_nvtiff.argtypes = [
            ct.c_char_p,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_prepare_nvtiff.restype = ct.c_uint32
        library.cugeo_raster_nvtiff_prepared_release.argtypes = [ct.c_void_p]
        library.cugeo_raster_nvtiff_prepared_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvtiff_prepared_close_v1.restype = ct.c_uint32
        library.cugeo_raster_decode_nvtiff_prepared.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_decode_nvtiff_prepared.restype = ct.c_uint32
        library.cugeo_raster_decode_nvtiff_prepared_window.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Window),
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_decode_nvtiff_prepared_window.restype = ct.c_uint32
        library.cugeo_raster_decode_nvtiff.argtypes = [
            ct.c_char_p,
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_decode_nvtiff.restype = ct.c_uint32
        library.cugeo_raster_decode_nvtiff_window.argtypes = [
            ct.c_char_p,
            ct.POINTER(_Window),
            ct.POINTER(_Raster),
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_decode_nvtiff_window.restype = ct.c_uint32
        library.cugeo_raster_nvtiff_decode_explain.argtypes = [
            ct.c_void_p,
            ct.c_char_p,
            ct.c_size_t,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvtiff_decode_explain.restype = ct.c_uint32
        library.cugeo_raster_nvtiff_decode_query.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_int),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvtiff_decode_query.restype = ct.c_uint32
        library.cugeo_raster_nvtiff_decode_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
        library.cugeo_raster_nvtiff_decode_wait.restype = ct.c_uint32
        library.cugeo_raster_nvtiff_decode_close_v1.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        ]
        library.cugeo_raster_nvtiff_decode_close_v1.restype = ct.c_uint32
        library.cugeo_raster_nvtiff_decode_release.argtypes = [ct.c_void_p]
