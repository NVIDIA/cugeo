// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_RASTER_H
#define CUGEO_RASTER_RASTER_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

/* Writable samples occupy disjoint byte ranges. Keep inputs and outputs
 * disjoint where the operation requires it, including in-flight work.
 * Injectivity and aliasing violations leave results and diagnostics unspecified.
 * Positive aligned strides, checked forward extents, current context,
 * ownership, completion and codec integrity remain required.
 * Callers retain all borrowed storage and streams through completion. */

/* ABI v1 is supported only on LP64 targets: pointers, size_t, unsigned long,
 * and uintptr_t are all 64 bits. This intentionally excludes 32-bit and LLP64
 * targets until a separately reviewed ABI is defined for them. */
#if UINTPTR_MAX != UINT64_MAX || SIZE_MAX != UINT64_MAX || ULONG_MAX != UINT64_MAX
#error "cugeo-raster ABI v1 requires an LP64 target"
#endif

#if defined(_WIN32)
#if defined(CUGEO_RASTER_BUILDING_LIBRARY)
#define CUGEO_RASTER_API __declspec(dllexport)
#else
#define CUGEO_RASTER_API __declspec(dllimport)
#endif
#define CUGEO_RASTER_CALL __cdecl
#define CUGEO_RASTER_DEPRECATED(message) __declspec(deprecated(message))
#elif defined(__GNUC__) || defined(__clang__)
#define CUGEO_RASTER_API __attribute__((visibility("default")))
#define CUGEO_RASTER_CALL
#define CUGEO_RASTER_DEPRECATED(message) __attribute__((deprecated(message)))
#else
#define CUGEO_RASTER_API
#define CUGEO_RASTER_CALL
#define CUGEO_RASTER_DEPRECATED(message)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CUGEO_RASTER_ABI_VERSION 8u
#define CUGEO_RASTER_ERROR_MESSAGE_CAPACITY 512u

typedef struct cugeo_raster_plan cugeo_raster_plan;
typedef struct cugeo_raster_point_sample_execution cugeo_raster_point_sample_execution;
typedef struct cugeo_raster_metadata cugeo_raster_metadata;
typedef struct cugeo_raster_raster_source cugeo_raster_raster_source;
/* Both names spell one owner: cugeo_raster_dataset_open_v1 creates it and
 * cugeo_raster_dataset_release_v1 or cugeo_raster_raster_source_close_v1
 * releases it. */
typedef cugeo_raster_raster_source cugeo_raster_dataset;
typedef struct cugeo_raster_read_batch_plan cugeo_raster_read_batch_plan;
typedef struct cugeo_raster_read_batch_cancellation cugeo_raster_read_batch_cancellation;
typedef struct cugeo_raster_raster_write_plan cugeo_raster_raster_write_plan;
typedef struct cugeo_raster_writer_session cugeo_raster_writer_session;
typedef struct cugeo_raster_prepared_layout_copy_host cugeo_raster_prepared_layout_copy_host;
typedef struct cugeo_raster_prepared cugeo_raster_prepared;
typedef struct cugeo_raster_execution cugeo_raster_execution;
typedef struct cugeo_raster_nvimagecodec_decode cugeo_raster_nvimagecodec_decode;
typedef struct cugeo_raster_jpeg2000_source cugeo_raster_jpeg2000_source;
typedef struct cugeo_raster_sentinel2_product cugeo_raster_sentinel2_product;
typedef struct cugeo_raster_sentinel2_reader cugeo_raster_sentinel2_reader;
typedef struct cugeo_raster_sentinel2_subdataset cugeo_raster_sentinel2_subdataset;
typedef struct cugeo_raster_deflate_tiff_reader cugeo_raster_deflate_tiff_reader;
typedef struct cugeo_raster_deflate_tiff_pending cugeo_raster_deflate_tiff_pending;
typedef struct cugeo_raster_jpeg2000_prepared cugeo_raster_jpeg2000_prepared;
typedef struct cugeo_raster_jpeg2000_execution cugeo_raster_jpeg2000_execution;
typedef struct cugeo_raster_jpeg2000_batch cugeo_raster_jpeg2000_batch;
typedef struct cugeo_raster_jpeg2000_batch_availability cugeo_raster_jpeg2000_batch_availability;
typedef struct cugeo_raster_jpeg2000_pool cugeo_raster_jpeg2000_pool;
typedef struct cugeo_raster_jpeg2000_affine_prepared cugeo_raster_jpeg2000_affine_prepared;
typedef struct cugeo_raster_jpeg2000_affine_execution cugeo_raster_jpeg2000_affine_execution;
typedef struct cugeo_raster_nvtiff_window_prepared cugeo_raster_nvtiff_window_prepared;
typedef struct cugeo_raster_nvtiff_window_execution cugeo_raster_nvtiff_window_execution;
typedef struct cugeo_raster_nvtiff_decode cugeo_raster_nvtiff_decode;
typedef struct cugeo_raster_nvtiff_prepared cugeo_raster_nvtiff_prepared;
typedef struct cugeo_raster_reproject_plan cugeo_raster_reproject_plan;
typedef struct cugeo_raster_reproject_prepared cugeo_raster_reproject_prepared;
typedef struct cugeo_raster_reproject_execution cugeo_raster_reproject_execution;
typedef struct cugeo_raster_sensor_model cugeo_raster_sensor_model;
typedef struct cugeo_raster_terrain_plan cugeo_raster_terrain_plan;
typedef struct cugeo_raster_orthorect_plan cugeo_raster_orthorect_plan;
typedef struct cugeo_raster_orthorect_prepared cugeo_raster_orthorect_prepared;
typedef struct cugeo_raster_orthorect_geometry cugeo_raster_orthorect_geometry;
typedef struct cugeo_raster_orthorect_execution cugeo_raster_orthorect_execution;
typedef struct cugeo_raster_orthorect_file_plan cugeo_raster_orthorect_file_plan;
typedef struct cugeo_raster_orthorect_file_execution cugeo_raster_orthorect_file_execution;
typedef struct cugeo_raster_orthorect_cancellation cugeo_raster_orthorect_cancellation;
typedef struct cugeo_raster_orthorect_host_buffers cugeo_raster_orthorect_host_buffers;
typedef struct cugeo_raster_reducer cugeo_raster_reducer;
typedef struct cugeo_raster_composite_plan cugeo_raster_composite_plan;
typedef struct cugeo_raster_composite_host_session cugeo_raster_composite_host_session;
/* Opaque CUDA temporal-composite owners. */
typedef struct cugeo_raster_composite_prepared cugeo_raster_composite_prepared;
typedef struct cugeo_raster_composite_cuda_session cugeo_raster_composite_cuda_session;
typedef struct cugeo_raster_composite_execution cugeo_raster_composite_execution;
/* Opaque owners for explicit positive-stride CUDA layout copying. */
typedef struct cugeo_raster_layout_cuda_prepared cugeo_raster_layout_cuda_prepared;
typedef struct cugeo_raster_layout_cuda_execution cugeo_raster_layout_cuda_execution;
typedef struct cugeo_raster_cuda_bip_allocation cugeo_raster_cuda_bip_allocation;
typedef struct cugeo_raster_sample_minimum_prepared cugeo_raster_sample_minimum_prepared;
typedef struct cugeo_raster_sample_minimum_execution cugeo_raster_sample_minimum_execution;
/* Opaque owners for bounded stream-ordered resources and scheduler leases. */
typedef struct cugeo_raster_memory_resource cugeo_raster_memory_resource;
typedef struct cugeo_raster_memory_admission cugeo_raster_memory_admission;
typedef struct cugeo_raster_memory_lease cugeo_raster_memory_lease;
/* Backend-neutral prepared device-read owners. No nvTIFF/nvImageCodec native
 * type crosses this ABI boundary. */
typedef struct cugeo_raster_device_read_plan cugeo_raster_device_read_plan;
typedef struct cugeo_raster_device_read_prepared cugeo_raster_device_read_prepared;
typedef struct cugeo_raster_device_read_pool cugeo_raster_device_read_pool;
typedef struct cugeo_raster_device_read_execution cugeo_raster_device_read_execution;

typedef enum cugeo_raster_error_code {
  CUGEO_RASTER_SUCCESS = 0,
  CUGEO_RASTER_INVALID_ARGUMENT = 1,
  CUGEO_RASTER_UNSUPPORTED = 2,
  CUGEO_RASTER_BUFFER_ERROR = 3,
  CUGEO_RASTER_IO_ERROR = 4,
  CUGEO_RASTER_CUDA_UNAVAILABLE = 5,
  CUGEO_RASTER_CUDA_ERROR = 6,
  CUGEO_RASTER_WOULD_BLOCK = 7,
  CUGEO_RASTER_RESOURCE_LIMIT = 8,
  CUGEO_RASTER_INTERNAL_ERROR = 255
} cugeo_raster_error_code;

typedef enum cugeo_raster_dtype {
  CUGEO_RASTER_UINT8 = 1,
  CUGEO_RASTER_UINT16 = 2,
  CUGEO_RASTER_FLOAT32 = 3,
  /* Composite result storage only. Warp and candidate schemas remain limited
   * to the three pixel-contract-v1 input dtypes above. */
  CUGEO_RASTER_FLOAT64 = 4
} cugeo_raster_dtype;

typedef enum cugeo_raster_reducer_kind {
  CUGEO_RASTER_REDUCER_FIRST_VALID = 1,
  CUGEO_RASTER_REDUCER_LAST_VALID = 2,
  CUGEO_RASTER_REDUCER_PER_BAND_MIN = 3,
  CUGEO_RASTER_REDUCER_PER_BAND_MAX = 4,
  CUGEO_RASTER_REDUCER_SUM = 5,
  CUGEO_RASTER_REDUCER_COUNT = 6,
  CUGEO_RASTER_REDUCER_MEAN = 7,
  CUGEO_RASTER_REDUCER_VARIANCE = 8,
  CUGEO_RASTER_REDUCER_STANDARD_DEVIATION = 9,
  CUGEO_RASTER_REDUCER_ARGMIN = 10,
  CUGEO_RASTER_REDUCER_ARGMAX = 11,
  CUGEO_RASTER_REDUCER_BEST_PIXEL = 12,
  CUGEO_RASTER_REDUCER_MAXIMUM_INDEX = 13,
  CUGEO_RASTER_REDUCER_EXACT_QUANTILE = 14,
  CUGEO_RASTER_REDUCER_MEDOID = 15,
  CUGEO_RASTER_REDUCER_GAP_FILL = 16
} cugeo_raster_reducer_kind;

typedef enum cugeo_raster_key_direction {
  CUGEO_RASTER_KEY_MINIMIZE = 1,
  CUGEO_RASTER_KEY_MAXIMIZE = 2
} cugeo_raster_key_direction;

typedef enum cugeo_raster_time_preference {
  CUGEO_RASTER_TIME_EARLIER = 1,
  CUGEO_RASTER_TIME_LATER = 2,
  CUGEO_RASTER_TIME_IGNORE = 3
} cugeo_raster_time_preference;

typedef enum cugeo_raster_ordinal_preference {
  CUGEO_RASTER_ORDINAL_LOWER = 1,
  CUGEO_RASTER_ORDINAL_HIGHER = 2
} cugeo_raster_ordinal_preference;

typedef enum cugeo_raster_accumulation_precision {
  CUGEO_RASTER_ACCUMULATION_CHECKED_U64 = 1,
  CUGEO_RASTER_ACCUMULATION_FLOAT64 = 2
} cugeo_raster_accumulation_precision;

typedef enum cugeo_raster_output_precision {
  CUGEO_RASTER_OUTPUT_NATIVE = 1,
  CUGEO_RASTER_OUTPUT_FLOAT64 = 2
} cugeo_raster_output_precision;

typedef enum cugeo_raster_variance_mode {
  CUGEO_RASTER_VARIANCE_POPULATION = 1,
  CUGEO_RASTER_VARIANCE_SAMPLE = 2
} cugeo_raster_variance_mode;

typedef enum cugeo_raster_scene_order_policy {
  CUGEO_RASTER_SCENE_ORDER_CALLER = 1,
  CUGEO_RASTER_SCENE_ORDER_STRICT_ORDINAL = 2
} cugeo_raster_scene_order_policy;

typedef enum cugeo_raster_duplicate_scene_policy {
  CUGEO_RASTER_DUPLICATE_SCENES_ALLOW = 1,
  CUGEO_RASTER_DUPLICATE_SCENES_REJECT = 2
} cugeo_raster_duplicate_scene_policy;

typedef enum cugeo_raster_upstream_failure_policy {
  CUGEO_RASTER_UPSTREAM_FAILURE_COLLAPSE = 1,
  CUGEO_RASTER_UPSTREAM_FAILURE_RETAIN = 2
} cugeo_raster_upstream_failure_policy;

typedef enum cugeo_raster_candidate_status {
  CUGEO_RASTER_CANDIDATE_VALID = 0,
  CUGEO_RASTER_CANDIDATE_MASKED = 1,
  CUGEO_RASTER_CANDIDATE_OUTSIDE_SOURCE = 2,
  CUGEO_RASTER_CANDIDATE_SOURCE_NODATA = 3,
  CUGEO_RASTER_CANDIDATE_COORDINATE_FAILURE = 4,
  CUGEO_RASTER_CANDIDATE_TERRAIN_FAILURE = 5,
  CUGEO_RASTER_CANDIDATE_SENSOR_FAILURE = 6,
  CUGEO_RASTER_CANDIDATE_SOURCE_FAILURE = 7
} cugeo_raster_candidate_status;

typedef enum cugeo_raster_composite_pixel_status {
  CUGEO_RASTER_COMPOSITE_VALID = 0,
  CUGEO_RASTER_COMPOSITE_NO_OBSERVATIONS = 1,
  CUGEO_RASTER_COMPOSITE_NUMERICAL_FAILURE = 2,
  CUGEO_RASTER_COMPOSITE_MASKED = 16,
  CUGEO_RASTER_COMPOSITE_OUTSIDE_SOURCE = 17,
  CUGEO_RASTER_COMPOSITE_SOURCE_NODATA = 18,
  CUGEO_RASTER_COMPOSITE_COORDINATE_FAILURE = 19,
  CUGEO_RASTER_COMPOSITE_TERRAIN_FAILURE = 20,
  CUGEO_RASTER_COMPOSITE_SENSOR_FAILURE = 21,
  CUGEO_RASTER_COMPOSITE_SOURCE_FAILURE = 22
} cugeo_raster_composite_pixel_status;

enum {
  CUGEO_RASTER_COMPOSITE_PRODUCT_SCENE_ID = 1u << 0,
  CUGEO_RASTER_COMPOSITE_PRODUCT_TIMESTAMP = 1u << 1,
  CUGEO_RASTER_COMPOSITE_PRODUCT_SCENE_ORDINAL = 1u << 2,
  CUGEO_RASTER_COMPOSITE_PRODUCT_SELECTED_KEY = 1u << 3,
  CUGEO_RASTER_COMPOSITE_PRODUCT_UNCERTAINTY = 1u << 4
};

typedef enum cugeo_raster_interpolation {
  CUGEO_RASTER_NEAREST = 1,
  CUGEO_RASTER_BILINEAR = 2
} cugeo_raster_interpolation;

typedef enum cugeo_raster_jpeg2000_container_kind {
  CUGEO_RASTER_JPEG2000_CONTAINER_JP2 = 1,
  CUGEO_RASTER_JPEG2000_CONTAINER_J2K = 2
} cugeo_raster_jpeg2000_container_kind;

typedef enum cugeo_raster_jpeg2000_metadata_authority {
  CUGEO_RASTER_JPEG2000_METADATA_NONE = 0,
  CUGEO_RASTER_JPEG2000_METADATA_GEOJP2 = 1,
  CUGEO_RASTER_JPEG2000_METADATA_GMLJP2 = 2
} cugeo_raster_jpeg2000_metadata_authority;

typedef enum cugeo_raster_jpeg2000_codec {
  CUGEO_RASTER_JPEG2000_CODEC_JPEG2000 = 1
} cugeo_raster_jpeg2000_codec;

typedef enum cugeo_raster_jpeg2000_backend_policy_v1 {
  CUGEO_RASTER_JPEG2000_BACKEND_NVIMAGECODEC = 1,
  CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000 = 2
} cugeo_raster_jpeg2000_backend_policy_v1;

typedef enum cugeo_raster_jpeg2000_rejection_reason_v1 {
  CUGEO_RASTER_JPEG2000_REJECTION_NONE = 0,
  CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_UNAVAILABLE = 1,
  CUGEO_RASTER_JPEG2000_REJECTION_RESOLUTION_UNSUPPORTED = 10,
  CUGEO_RASTER_JPEG2000_REJECTION_WINDOW_OUT_OF_BOUNDS = 11,
  CUGEO_RASTER_JPEG2000_REJECTION_DESTINATION_MISMATCH = 12,
  CUGEO_RASTER_JPEG2000_REJECTION_LAYOUT_UNSUPPORTED = 13,
  CUGEO_RASTER_JPEG2000_REJECTION_COMPRESSED_FILE_TOO_LARGE = 14,
  CUGEO_RASTER_JPEG2000_REJECTION_SCRATCH_BOUND_UNAVAILABLE = 15,
  CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_REJECTED = 16
} cugeo_raster_jpeg2000_rejection_reason_v1;

typedef enum cugeo_raster_jpeg2000_scratch_kind_v1 {
  CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN = 0,
  CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY = 1
} cugeo_raster_jpeg2000_scratch_kind_v1;

typedef enum cugeo_raster_jpeg2000_parser_v1 {
  CUGEO_RASTER_JPEG2000_PARSER_NATIVE = 1
} cugeo_raster_jpeg2000_parser_v1;

typedef enum cugeo_raster_jpeg2000_device_completion_v1 {
  CUGEO_RASTER_JPEG2000_DEVICE_PENDING = 0,
  CUGEO_RASTER_JPEG2000_DEVICE_COMPLETE = 1,
  CUGEO_RASTER_JPEG2000_DEVICE_FAILED = 2
} cugeo_raster_jpeg2000_device_completion_v1;

typedef enum cugeo_raster_jpeg2000_batch_layout_v1 {
  CUGEO_RASTER_JPEG2000_BATCH_BIP = 1,
  CUGEO_RASTER_JPEG2000_BATCH_BSQ = 2,
} cugeo_raster_jpeg2000_batch_layout_v1;

typedef enum cugeo_raster_jpeg2000_batch_route_v1 {
  CUGEO_RASTER_JPEG2000_BATCH_TILE_REUSE = 1,
  CUGEO_RASTER_JPEG2000_BATCH_INDEPENDENT_ROI = 2,
  CUGEO_RASTER_JPEG2000_BATCH_MIXED = 3,
} cugeo_raster_jpeg2000_batch_route_v1;

typedef enum cugeo_raster_jpeg2000_batch_known_v1 {
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_REUSED_REQUESTS = 1u << 0,
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_DECODED_BYTES = 1u << 1,
  /* arena_bytes and mapping_bytes */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_ARENA = 1u << 2,
  /* device_to_device_bytes, host_to_device_bytes, storage_read_bytes and conversion_bytes */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_TRANSFERS = 1u << 3,
  /* retained_compressed_bytes */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_COMPRESSED_BYTES = 1u << 4,
  /* decoder_reused and lanes_reused */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_REUSE = 1u << 5,
  /* device_scratch_high_water_bytes and pinned_scratch_high_water_bytes */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_SCRATCH = 1u << 6,
  /* device_allocation_calls and pinned_allocation_calls */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_ALLOCATIONS = 1u << 7,
  /* native_capacity_bytes, native_retained_bytes and native_peak_bytes */
  CUGEO_RASTER_JPEG2000_BATCH_KNOWN_NATIVE = 1u << 8,
} cugeo_raster_jpeg2000_batch_known_v1;

typedef enum cugeo_raster_pixel_status {
  CUGEO_RASTER_PIXEL_VALID = 0,
  CUGEO_RASTER_PIXEL_OUTSIDE_SOURCE = 1,
  CUGEO_RASTER_PIXEL_SOURCE_NODATA = 2,
  CUGEO_RASTER_PIXEL_COORDINATE_FAILURE = 3,
  CUGEO_RASTER_PIXEL_TERRAIN_FAILURE = 4,
  CUGEO_RASTER_PIXEL_SENSOR_FAILURE = 5
} cugeo_raster_pixel_status;

typedef enum cugeo_raster_terrain_dtype {
  CUGEO_RASTER_TERRAIN_INT16 = 1,
  CUGEO_RASTER_TERRAIN_INT32 = 2,
  CUGEO_RASTER_TERRAIN_FLOAT32 = 3,
  CUGEO_RASTER_TERRAIN_FLOAT64 = 4
} cugeo_raster_terrain_dtype;

typedef enum cugeo_raster_terrain_unit {
  CUGEO_RASTER_TERRAIN_UNIT_UNKNOWN = 0,
  CUGEO_RASTER_TERRAIN_UNIT_METRE = 1,
  CUGEO_RASTER_TERRAIN_UNIT_FOOT = 2
} cugeo_raster_terrain_unit;

typedef enum cugeo_raster_terrain_vertical_reference {
  CUGEO_RASTER_TERRAIN_VERTICAL_UNKNOWN = 0,
  CUGEO_RASTER_TERRAIN_VERTICAL_WGS84_ELLIPSOID = 1,
  CUGEO_RASTER_TERRAIN_VERTICAL_ORTHOMETRIC = 2
} cugeo_raster_terrain_vertical_reference;

typedef enum cugeo_raster_file_decoder_backend {
  CUGEO_RASTER_FILE_DECODER_NATIVE_TIFF = 1,
  CUGEO_RASTER_FILE_DECODER_NVTIFF = 2,
  CUGEO_RASTER_FILE_DECODER_NVIMAGECODEC = 3
} cugeo_raster_file_decoder_backend;

typedef enum cugeo_raster_orthorect_compute_backend {
  CUGEO_RASTER_ORTHORECT_COMPUTE_HOST = 1,
  CUGEO_RASTER_ORTHORECT_COMPUTE_CUDA = 2
} cugeo_raster_orthorect_compute_backend;

typedef enum cugeo_raster_orthorect_allocator {
  CUGEO_RASTER_ORTHORECT_ALLOCATOR_RUST_GLOBAL = 1,
  CUGEO_RASTER_ORTHORECT_ALLOCATOR_CALLER_DEVICE = 2
} cugeo_raster_orthorect_allocator;

typedef enum cugeo_raster_orthorect_buffer_policy {
  CUGEO_RASTER_ORTHORECT_BUFFERS_LIBRARY_REUSABLE = 1,
  CUGEO_RASTER_ORTHORECT_BUFFERS_CALLER_REUSABLE = 2
} cugeo_raster_orthorect_buffer_policy;

typedef enum cugeo_raster_sensor_result {
  CUGEO_RASTER_SENSOR_RESULT_SUCCESS = 0,
  CUGEO_RASTER_SENSOR_RESULT_OUTSIDE_FOOTPRINT = 1,
  CUGEO_RASTER_SENSOR_RESULT_NUMERICAL_FAILURE = 2
} cugeo_raster_sensor_result;

/* Typed native-dataset vocabulary. Zero is reserved for absent/uninitialized
 * output. OTHER/UNSUPPORTED values preserve their original TIFF/GeoTIFF code
 * in the corresponding record rather than guessing a meaning. */
typedef enum cugeo_raster_container_format {
  CUGEO_RASTER_CONTAINER_UNKNOWN = 0,
  CUGEO_RASTER_CONTAINER_CLASSIC_TIFF = 1,
  CUGEO_RASTER_CONTAINER_BIG_TIFF = 2
} cugeo_raster_container_format;

typedef enum cugeo_raster_byte_order {
  CUGEO_RASTER_BYTE_ORDER_UNKNOWN = 0,
  CUGEO_RASTER_BYTE_ORDER_LITTLE = 1,
  CUGEO_RASTER_BYTE_ORDER_BIG = 2
} cugeo_raster_byte_order;

typedef enum cugeo_raster_image_role {
  CUGEO_RASTER_IMAGE_ROLE_UNKNOWN = 0,
  CUGEO_RASTER_IMAGE_ROLE_BASE = 1,
  CUGEO_RASTER_IMAGE_ROLE_OVERVIEW = 2,
  CUGEO_RASTER_IMAGE_ROLE_MASK = 3,
  CUGEO_RASTER_IMAGE_ROLE_IMAGE = 4
} cugeo_raster_image_role;

typedef enum cugeo_raster_native_sample_type {
  CUGEO_RASTER_SAMPLE_UNKNOWN = 0,
  CUGEO_RASTER_SAMPLE_UINT8 = 1,
  CUGEO_RASTER_SAMPLE_UINT16 = 2,
  CUGEO_RASTER_SAMPLE_INT16 = 3,
  CUGEO_RASTER_SAMPLE_INT32 = 4,
  CUGEO_RASTER_SAMPLE_FLOAT32 = 5,
  CUGEO_RASTER_SAMPLE_FLOAT64 = 6,
  CUGEO_RASTER_SAMPLE_UNSUPPORTED = 255
} cugeo_raster_native_sample_type;

/* Preferred ABI-v1 spelling for native TIFF scalar samples. The older
 * cugeo_raster_native_sample_type typedef remains source-compatible. */
typedef cugeo_raster_native_sample_type cugeo_raster_sample_type_v1;

typedef enum cugeo_raster_planar_configuration {
  CUGEO_RASTER_PLANAR_UNKNOWN = 0,
  CUGEO_RASTER_PLANAR_CONTIGUOUS = 1,
  CUGEO_RASTER_PLANAR_SEPARATE = 2,
  CUGEO_RASTER_PLANAR_OTHER = 255
} cugeo_raster_planar_configuration;

typedef enum cugeo_raster_compression {
  CUGEO_RASTER_COMPRESSION_UNKNOWN = 0,
  CUGEO_RASTER_COMPRESSION_NONE = 1,
  CUGEO_RASTER_COMPRESSION_LZW = 2,
  CUGEO_RASTER_COMPRESSION_JPEG = 3,
  CUGEO_RASTER_COMPRESSION_DEFLATE = 4,
  CUGEO_RASTER_COMPRESSION_JPEG2000 = 5,
  CUGEO_RASTER_COMPRESSION_ZSTD = 6,
  CUGEO_RASTER_COMPRESSION_OTHER = 255
} cugeo_raster_compression;

typedef enum cugeo_raster_photometric {
  CUGEO_RASTER_PHOTOMETRIC_UNKNOWN = 0,
  CUGEO_RASTER_PHOTOMETRIC_WHITE_IS_ZERO = 1,
  CUGEO_RASTER_PHOTOMETRIC_BLACK_IS_ZERO = 2,
  CUGEO_RASTER_PHOTOMETRIC_RGB = 3,
  CUGEO_RASTER_PHOTOMETRIC_PALETTE = 4,
  CUGEO_RASTER_PHOTOMETRIC_MASK = 5,
  CUGEO_RASTER_PHOTOMETRIC_SEPARATED = 6,
  CUGEO_RASTER_PHOTOMETRIC_YCBCR = 7,
  CUGEO_RASTER_PHOTOMETRIC_CIELAB = 8,
  CUGEO_RASTER_PHOTOMETRIC_ICCLAB = 9,
  CUGEO_RASTER_PHOTOMETRIC_ITULAB = 10,
  CUGEO_RASTER_PHOTOMETRIC_CFA = 11,
  CUGEO_RASTER_PHOTOMETRIC_LOGL = 12,
  CUGEO_RASTER_PHOTOMETRIC_LOGLUV = 13,
  CUGEO_RASTER_PHOTOMETRIC_OTHER = 255
} cugeo_raster_photometric;

typedef enum cugeo_raster_block_layout {
  CUGEO_RASTER_BLOCK_LAYOUT_UNKNOWN = 0,
  CUGEO_RASTER_BLOCK_LAYOUT_STRIPS = 1,
  CUGEO_RASTER_BLOCK_LAYOUT_TILES = 2
} cugeo_raster_block_layout;

typedef enum cugeo_raster_raster_write_driver {
  CUGEO_RASTER_WRITE_DRIVER_GEOTIFF = 1,
  CUGEO_RASTER_WRITE_DRIVER_COG = 2,
  CUGEO_RASTER_WRITE_DRIVER_JP2 = 3
} cugeo_raster_raster_write_driver;

typedef enum cugeo_raster_raster_write_backend {
  CUGEO_RASTER_WRITE_BACKEND_PORTABLE_HOST = 1,
  CUGEO_RASTER_WRITE_BACKEND_NVTIFF = 2,
  CUGEO_RASTER_WRITE_BACKEND_NVJPEG2000 = 3
} cugeo_raster_raster_write_backend;

typedef enum cugeo_raster_tiff_write_variant {
  CUGEO_RASTER_TIFF_WRITE_VARIANT_AUTO = 0,
  CUGEO_RASTER_TIFF_WRITE_VARIANT_CLASSIC = 1,
  CUGEO_RASTER_TIFF_WRITE_VARIANT_BIG = 2
} cugeo_raster_tiff_write_variant;

typedef enum cugeo_raster_overview_resampling {
  CUGEO_RASTER_OVERVIEW_RESAMPLING_NEAREST = 1
} cugeo_raster_overview_resampling;

typedef enum cugeo_raster_pixel_interpretation {
  CUGEO_RASTER_PIXEL_INTERPRETATION_ABSENT = 0,
  CUGEO_RASTER_PIXEL_INTERPRETATION_AREA = 1,
  CUGEO_RASTER_PIXEL_INTERPRETATION_POINT = 2,
  CUGEO_RASTER_PIXEL_INTERPRETATION_UNSUPPORTED = 255
} cugeo_raster_pixel_interpretation;

typedef enum cugeo_raster_crs_kind {
  CUGEO_RASTER_CRS_NONE = 0,
  CUGEO_RASTER_CRS_GEOGRAPHIC_EPSG = 1,
  CUGEO_RASTER_CRS_PROJECTED_EPSG = 2,
  CUGEO_RASTER_CRS_USER_DEFINED = 3,
  CUGEO_RASTER_CRS_UNSUPPORTED = 255
} cugeo_raster_crs_kind;

typedef enum cugeo_raster_io_backend {
  CUGEO_RASTER_IO_BACKEND_UNAVAILABLE = 0,
  CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF = 1,
  CUGEO_RASTER_IO_BACKEND_NVTIFF = 2,
  CUGEO_RASTER_IO_BACKEND_NVIMAGECODEC = 3
} cugeo_raster_io_backend;

typedef enum cugeo_raster_residency {
  CUGEO_RASTER_RESIDENCY_UNKNOWN = 0,
  CUGEO_RASTER_RESIDENCY_HOST = 1,
  CUGEO_RASTER_RESIDENCY_PINNED_HOST = 2,
  CUGEO_RASTER_RESIDENCY_CUDA_DEVICE = 3
} cugeo_raster_residency;

typedef enum cugeo_raster_memory_resource_kind {
  CUGEO_RASTER_MEMORY_RESOURCE_PREALLOCATED = 1,
  CUGEO_RASTER_MEMORY_RESOURCE_CUDA_ASYNC_POOL = 2,
  CUGEO_RASTER_MEMORY_RESOURCE_CALLBACK = 3
} cugeo_raster_memory_resource_kind;

typedef enum cugeo_raster_memory_admission_status {
  CUGEO_RASTER_MEMORY_ADMISSION_ACQUIRED = 1,
  CUGEO_RASTER_MEMORY_ADMISSION_WOULD_BLOCK = 2
} cugeo_raster_memory_admission_status;

/* ABI v1 intentionally requires a forced backend. Automatic selection,
 * fallback, and subbatching are not accepted by the v1 policy record. */
typedef enum cugeo_raster_device_read_backend {
  CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF = 1,
  CUGEO_RASTER_DEVICE_READ_BACKEND_NVIMAGECODEC = 2
} cugeo_raster_device_read_backend;

typedef enum cugeo_raster_device_read_status {
  CUGEO_RASTER_DEVICE_READ_PENDING = 0,
  CUGEO_RASTER_DEVICE_READ_SUBMITTED = 1,
  CUGEO_RASTER_DEVICE_READ_COMPLETED = 2,
  CUGEO_RASTER_DEVICE_READ_CANCELLED_BEFORE_SUBMIT = 3,
  CUGEO_RASTER_DEVICE_READ_UNSUPPORTED = 4,
  CUGEO_RASTER_DEVICE_READ_BATCH_INCOMPATIBLE = 5,
  CUGEO_RASTER_DEVICE_READ_CAPACITY_EXHAUSTED = 6,
  CUGEO_RASTER_DEVICE_READ_WOULD_BLOCK = 7,
  CUGEO_RASTER_DEVICE_READ_BACKEND_REJECTED = 8,
  CUGEO_RASTER_DEVICE_READ_DECODE_FAILED = 9
} cugeo_raster_device_read_status;

/* Deliberately explicit: no default pool size or selector is shipped until a
 * correctness-qualified throughput-per-retained-GiB baseline supports one. */
typedef enum cugeo_raster_device_read_pool_policy {
  CUGEO_RASTER_DEVICE_READ_POOL_EXPLICIT_ROUND_ROBIN = 1
} cugeo_raster_device_read_pool_policy;

typedef enum cugeo_raster_layout_class {
  CUGEO_RASTER_LAYOUT_UNKNOWN = 0,
  CUGEO_RASTER_LAYOUT_BIP = 1,
  CUGEO_RASTER_LAYOUT_BIL = 2,
  CUGEO_RASTER_LAYOUT_BSQ = 3,
  CUGEO_RASTER_LAYOUT_STRIDED = 4
} cugeo_raster_layout_class;

typedef enum cugeo_raster_layout_detail {
  CUGEO_RASTER_LAYOUT_DETAIL_UNKNOWN = 0,
  CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIP = 1,
  CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BIP = 2,
  CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIL = 3,
  CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BIL = 4,
  CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BSQ = 5,
  CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BSQ = 6,
  CUGEO_RASTER_LAYOUT_DETAIL_SINGLE_BAND_PACKED = 7,
  CUGEO_RASTER_LAYOUT_DETAIL_GENERAL_STRIDED = 8
} cugeo_raster_layout_detail;

typedef enum cugeo_raster_composite_compute_backend {
  CUGEO_RASTER_COMPOSITE_COMPUTE_BACKEND_DEFERRED = 0,
  CUGEO_RASTER_COMPOSITE_COMPUTE_BACKEND_HOST = 1,
  CUGEO_RASTER_COMPOSITE_COMPUTE_BACKEND_CUDA = 2
} cugeo_raster_composite_compute_backend;

typedef enum cugeo_raster_composite_compute_phase {
  CUGEO_RASTER_COMPOSITE_COMPUTE_PHASE_PLAN = 1,
  CUGEO_RASTER_COMPOSITE_COMPUTE_PHASE_SESSION = 2,
  CUGEO_RASTER_COMPOSITE_COMPUTE_PHASE_EXECUTION = 3
} cugeo_raster_composite_compute_phase;

/* Values 6 and 8 are retained compatibility values and are not emitted by
 * current dispatch. Only value 7 names a distinct specialized memory kernel;
 * single-band and BSQ inputs report their corresponding generic route. */
typedef enum cugeo_raster_composite_compute_route {
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_DEFERRED = 0,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_HOST_F64_GENERIC = 1,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_HOST_SINGLE_BAND_GENERIC = 2,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_HOST_BIP_GENERIC = 3,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_HOST_BSQ_GENERIC = 4,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_HOST_GENERAL_GENERIC = 5,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_SINGLE_BAND_SPECIALIZED = 6,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_BIP_SPECIALIZED = 7,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_BSQ_SPECIALIZED = 8,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_BIP_GENERIC = 9,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_BSQ_GENERIC = 10,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_GENERAL_GENERIC = 11,
  CUGEO_RASTER_COMPOSITE_COMPUTE_ROUTE_CUDA_SINGLE_BAND_GENERIC = 12
} cugeo_raster_composite_compute_route;

typedef enum cugeo_raster_composite_memory_scope {
  CUGEO_RASTER_COMPOSITE_MEMORY_SCOPE_NONE = 0,
  CUGEO_RASTER_COMPOSITE_MEMORY_SCOPE_PIXEL_STATE = 1,
  CUGEO_RASTER_COMPOSITE_MEMORY_SCOPE_DEVICE_STATE_AND_SCRATCH = 2,
  CUGEO_RASTER_COMPOSITE_MEMORY_SCOPE_PIXEL_STATE_AND_F64_C_ABI_STAGING = 3
} cugeo_raster_composite_memory_scope;

typedef enum cugeo_raster_layout_copy_backend {
  CUGEO_RASTER_LAYOUT_COPY_BACKEND_HOST = 1,
  CUGEO_RASTER_LAYOUT_COPY_BACKEND_CUDA = 2
} cugeo_raster_layout_copy_backend;

typedef enum cugeo_raster_layout_copy_path {
  CUGEO_RASTER_LAYOUT_COPY_PATH_DIRECT = 1,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BIP_TO_BSQ_C3 = 2,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BIP_TO_BSQ_C4 = 3,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BIP_TO_BSQ_C8 = 4,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BIP_TO_BSQ_GENERIC = 5,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BSQ_TO_BIP_C3 = 6,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BSQ_TO_BIP_C4 = 7,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BSQ_TO_BIP_C8 = 8,
  CUGEO_RASTER_LAYOUT_COPY_PATH_BSQ_TO_BIP_GENERIC = 9,
  CUGEO_RASTER_LAYOUT_COPY_PATH_GENERIC_STRIDED = 10
} cugeo_raster_layout_copy_path;

typedef enum cugeo_raster_layout_cuda_path {
  CUGEO_RASTER_LAYOUT_CUDA_PATH_DIRECT_BIP = 101,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_DIRECT_BSQ = 102,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_DIRECT_SINGLE_BAND = 103,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BIP_TO_BSQ_C3 = 105,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BIP_TO_BSQ_C4 = 106,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BIP_TO_BSQ_C8 = 107,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BIP_TO_BSQ_GENERIC = 108,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BSQ_TO_BIP_C3 = 110,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BSQ_TO_BIP_C4 = 111,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BSQ_TO_BIP_C8 = 112,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_BSQ_TO_BIP_GENERIC = 113,
  CUGEO_RASTER_LAYOUT_CUDA_PATH_GENERIC_STRIDED = 114
} cugeo_raster_layout_cuda_path;

typedef enum cugeo_raster_layout_cuda_memory_resource {
  CUGEO_RASTER_LAYOUT_CUDA_MEMORY_NONE = 0,
  CUGEO_RASTER_LAYOUT_CUDA_MEMORY_CUDA_RUNTIME = 1
} cugeo_raster_layout_cuda_memory_resource;

/* Bound compute routes are derived only from validated strides. Host compute
 * may report recognized single-band, BIP, or BSQ routes while retaining its
 * generic implementation. CUDA reports BIP only for its distinct memory
 * kernel and reports other sampled layouts as generic; inspect the backend as
 * well. */
typedef enum cugeo_raster_compute_route {
  CUGEO_RASTER_COMPUTE_ROUTE_SINGLE_BAND = 1,
  CUGEO_RASTER_COMPUTE_ROUTE_BIP = 2,
  CUGEO_RASTER_COMPUTE_ROUTE_BSQ = 3,
  CUGEO_RASTER_COMPUTE_ROUTE_GENERIC = 4,
  CUGEO_RASTER_COMPUTE_ROUTE_IDENTITY_COPY = 5
} cugeo_raster_compute_route;

typedef enum cugeo_raster_compute_backend {
  CUGEO_RASTER_COMPUTE_BACKEND_HOST_GENERIC = 1,
  CUGEO_RASTER_COMPUTE_BACKEND_CUDA_GENERIC = 2,
  CUGEO_RASTER_COMPUTE_BACKEND_CUDA_MEMCPY2D = 3,
  CUGEO_RASTER_COMPUTE_BACKEND_CUDA_BIP_SPECIALIZED = 4,
  CUGEO_RASTER_COMPUTE_BACKEND_CUDA_U16_BIP_PIXEL_DOUBLE = 5,
  CUGEO_RASTER_COMPUTE_BACKEND_CUDA_U16_BIP_QUARTER_FLOAT = 6,
  CUGEO_RASTER_COMPUTE_BACKEND_NPP_U16_BIP_NEAREST = 7
} cugeo_raster_compute_backend;

typedef enum cugeo_raster_compute_timing_boundary {
  CUGEO_RASTER_COMPUTE_TIMING_HOST_SAMPLING = 1,
  CUGEO_RASTER_COMPUTE_TIMING_CUDA_SUBMISSION = 2
} cugeo_raster_compute_timing_boundary;

typedef enum cugeo_raster_prepared_layout_copy_policy {
  CUGEO_RASTER_PREPARED_LAYOUT_COPY_AUTO = 1,
  CUGEO_RASTER_PREPARED_LAYOUT_COPY_SERIAL = 2,
  CUGEO_RASTER_PREPARED_LAYOUT_COPY_REQUIRE_THREADED = 3
} cugeo_raster_prepared_layout_copy_policy;

typedef enum cugeo_raster_prepared_layout_copy_route {
  CUGEO_RASTER_PREPARED_LAYOUT_COPY_ROUTE_SERIAL = 1,
  CUGEO_RASTER_PREPARED_LAYOUT_COPY_ROUTE_PERSISTENT_WORKERS = 2
} cugeo_raster_prepared_layout_copy_route;

typedef enum cugeo_raster_prepared_layout_copy_memory_resource {
  CUGEO_RASTER_PREPARED_LAYOUT_COPY_MEMORY_REQUESTED_HOST = 1
} cugeo_raster_prepared_layout_copy_memory_resource;

typedef enum cugeo_raster_io_strategy {
  CUGEO_RASTER_IO_STRATEGY_UNKNOWN = 0,
  CUGEO_RASTER_IO_STRATEGY_UNAVAILABLE = 1,
  CUGEO_RASTER_IO_STRATEGY_DIRECT_PREAD = 2,
  CUGEO_RASTER_IO_STRATEGY_DIRECT_PREADV_SCATTER = 3,
  CUGEO_RASTER_IO_STRATEGY_BOUNDED_ROW_STAGING = 4,
  CUGEO_RASTER_IO_STRATEGY_BOUNDED_CHUNK_CACHE = 5,
  CUGEO_RASTER_IO_STRATEGY_BOUNDED_CACHE_AND_ROW_STAGING = 6,
  CUGEO_RASTER_IO_STRATEGY_BOUNDED_CHUNK_STAGING = 7
} cugeo_raster_io_strategy;

typedef enum cugeo_raster_color_interpretation {
  CUGEO_RASTER_COLOR_UNKNOWN = 0,
  CUGEO_RASTER_COLOR_GRAY = 1,
  CUGEO_RASTER_COLOR_RED = 2,
  CUGEO_RASTER_COLOR_GREEN = 3,
  CUGEO_RASTER_COLOR_BLUE = 4,
  CUGEO_RASTER_COLOR_ALPHA = 5,
  CUGEO_RASTER_COLOR_PALETTE = 6,
  CUGEO_RASTER_COLOR_UNDEFINED = 7
} cugeo_raster_color_interpretation;

typedef enum cugeo_raster_metadata_value_status {
  CUGEO_RASTER_METADATA_ABSENT = 0,
  CUGEO_RASTER_METADATA_PRESENT = 1,
  CUGEO_RASTER_METADATA_UNSUPPORTED = 2,
  CUGEO_RASTER_METADATA_UNAVAILABLE = 3
} cugeo_raster_metadata_value_status;

/* Same-dataset native host batch policy and completion vocabulary. AUTO is
 * restricted to qualified routes and never silently falls back; Phase 2
 * qualifies only the native TIFF backend. */
typedef enum cugeo_raster_read_backend_policy {
  CUGEO_RASTER_READ_BACKEND_AUTO = 1,
  CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF = 2
} cugeo_raster_read_backend_policy;

typedef enum cugeo_raster_read_worker_selection {
  CUGEO_RASTER_READ_WORKERS_EXPLICIT = 1,
  CUGEO_RASTER_READ_WORKERS_AUTOMATIC_SMALL_OUTPUT = 2,
  CUGEO_RASTER_READ_WORKERS_AUTOMATIC_LARGE_OUTPUT = 3
} cugeo_raster_read_worker_selection;

typedef enum cugeo_raster_read_request_status {
  /* PENDING also identifies requests not submitted after a prior atomic
   * sub-batch failed. */
  CUGEO_RASTER_READ_PENDING = 0,
  CUGEO_RASTER_READ_COMPLETED = 1,
  CUGEO_RASTER_READ_CANCELLED = 2,
  CUGEO_RASTER_READ_FAILED = 3
} cugeo_raster_read_request_status;

typedef enum cugeo_raster_read_batch_completion {
  CUGEO_RASTER_READ_BATCH_COMPLETE = 1,
  CUGEO_RASTER_READ_BATCH_CANCELLED = 2,
  CUGEO_RASTER_READ_BATCH_FAILED = 3
} cugeo_raster_read_batch_completion;

typedef enum cugeo_raster_read_batch_memory_resource {
  CUGEO_RASTER_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR = 1,
  CUGEO_RASTER_READ_BATCH_MEMORY_SYSTEM_THREAD_STACK = 2
} cugeo_raster_read_batch_memory_resource;

#define CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES UINT64_C(67108864)

enum {
  CUGEO_RASTER_IMAGE_REDUCED_RESOLUTION = 1u << 0,
  CUGEO_RASTER_IMAGE_MASK = 1u << 1,
  CUGEO_RASTER_IMAGE_TILED = 1u << 2,
  CUGEO_RASTER_IMAGE_HOST_READ_SUPPORTED = 1u << 3
};

enum {
  CUGEO_RASTER_CONVERSION_ENDIAN = 1u << 0,
  CUGEO_RASTER_CONVERSION_PREDICTOR = 1u << 1,
  CUGEO_RASTER_CONVERSION_LAYOUT = 1u << 2,
  CUGEO_RASTER_CONVERSION_DTYPE = 1u << 3,
  CUGEO_RASTER_CONVERSION_COLOR = 1u << 4,
  CUGEO_RASTER_CONVERSION_RADIOMETRIC = 1u << 5
};

typedef struct cugeo_raster_error {
  uint32_t abi_size;
  uint32_t code;
  char message[CUGEO_RASTER_ERROR_MESSAGE_CAPACITY];
} cugeo_raster_error;

/* Immutable context/device/residency/allocator, alignment, logical capacity and
 * fixed allocation-record capacity. The context must remain alive through all
 * retained users. Native calls reject creator-PID and current-context/device
 * drift before locking or CUDA work. Allocation/free receive their actual
 * operation stream, including SDK initialization streams and stream 0.
 * Raw stream liveness is a caller precondition, never probed by CUDA queries.
 * No constructor installs a process-global/default resource. flags/reserved
 * are zero in ABI v1. */
typedef struct cugeo_raster_memory_resource_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t kind;
  uint32_t residency;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t reserved0;
  size_t guaranteed_alignment_bytes;
  size_t hard_capacity_bytes;
  size_t record_capacity;
  uint64_t reserved[4];
} cugeo_raster_memory_resource_options_v1;

typedef void(CUGEO_RASTER_CALL *cugeo_raster_memory_owner_callback_v1)(void *owner);
typedef cugeo_raster_error_code(CUGEO_RASTER_CALL *cugeo_raster_memory_allocate_callback_v1)(
    void *owner, uintptr_t cuda_context, int32_t device_ordinal,
    uint32_t residency, size_t bytes, size_t alignment_bytes,
    uintptr_t stream, void **output);
typedef cugeo_raster_error_code(CUGEO_RASTER_CALL *cugeo_raster_memory_free_callback_v1)(
    void *owner, uintptr_t cuda_context, int32_t device_ordinal,
    uint32_t residency, void *pointer, size_t bytes, size_t alignment_bytes,
    uintptr_t stream);

/* Stable callbacks target C/C++. All are mandatory, thread-safe, must not
 * throw or unwind, and must not re-enter the same resource. allocate/free are
 * invoked with the resource's exact stored context current and the actual
 * operation stream, including stream 0. allocate must set output
 * non-null only when returning CUGEO_RASTER_SUCCESS; free is stream ordered. Any
 * non-success is an adapter/backend rejection. RESOURCE_LIMIT identifies
 * backing allocation exhaustion, not the resource's logical hard capacity.
 * Python bindings intentionally do not expose this descriptor. */
typedef struct cugeo_raster_memory_callbacks_v1 {
  uint32_t abi_size;
  uint32_t flags;
  void *owner;
  cugeo_raster_memory_owner_callback_v1 retain;
  cugeo_raster_memory_owner_callback_v1 release;
  cugeo_raster_memory_allocate_callback_v1 allocate;
  cugeo_raster_memory_free_callback_v1 free;
  uint64_t reserved[4];
} cugeo_raster_memory_callbacks_v1;

/* One caller allocation used as a bounded suballocation arena. Retain and
 * release are called exactly once around the native resource lifetime. The
 * pointer, owner, and callbacks are mandatory. */
typedef struct cugeo_raster_preallocated_memory_v1 {
  uint32_t abi_size;
  uint32_t flags;
  void *data;
  size_t extent_bytes;
  size_t allocation_alignment_bytes;
  void *owner;
  cugeo_raster_memory_owner_callback_v1 retain;
  cugeo_raster_memory_owner_callback_v1 release;
  uint64_t reserved[4];
} cugeo_raster_preallocated_memory_v1;

/* Exact logical requested-byte accounting. requested_bytes includes rejected
 * native allocation attempts after process/context validation. current_bytes
 * retains pending and quarantined stream-ordered frees.
 * creator_pid is the native creator process, unchanged by wrapper adoption.
 * freed_bytes advances only after event reconciliation.
 * These counters do not claim CUDA pool reserved bytes, allocator metadata,
 * opaque codec allocations, or OS memory. */
typedef struct cugeo_raster_memory_resource_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t kind;
  uint32_t residency;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t closed;
  uint64_t creator_pid;
  uint64_t guaranteed_alignment_bytes;
  uint64_t hard_capacity_bytes;
  uint64_t record_capacity;
  uint64_t allocation_requests;
  uint64_t successful_allocations;
  uint64_t allocation_failures;
  uint64_t requested_bytes;
  uint64_t current_bytes;
  uint64_t peak_bytes;
  uint64_t largest_request_bytes;
  uint64_t free_requests;
  uint64_t successful_frees;
  uint64_t free_failures;
  uint64_t freed_bytes;
  uint64_t capacity_failures;
  uint64_t tracker_failures;
  uint64_t invalid_free_count;
  uint64_t pending_free_count;
  uint64_t live_allocation_count;
  uint32_t requested_byte_accounting_is_exact;
  uint32_t reserved0;
  uint64_t reserved[4];
} cugeo_raster_memory_resource_info_v1;

/* Separately gated native RMM 26.8 factory options. The generic resource's
 * hard_capacity_bytes is the exact logical allocation cap. The private RMM
 * pool uses a separately bounded physical maximum of twice that value, giving
 * it one logical-cap of allocator-growth and fragmentation slack. Both logical
 * capacity and initial pool size must be 256-byte multiples. */
typedef struct cugeo_raster_rmm_resource_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t initial_pool_size_bytes;
  uint64_t reserved[4];
} cugeo_raster_rmm_resource_options_v1;

/* RMM build provenance and private-pool retention. Logical request/current/
 * peak counters remain in cugeo_raster_memory_resource_info_v1.
 * maximum_pool_size_bytes is the configured finite retained-pool ceiling, not
 * a logical allocation cap. current_pool_size_bytes includes retained free
 * blocks. Neither field measures total allocator metadata, upstream, driver,
 * or device-memory usage. */
typedef struct cugeo_raster_rmm_resource_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t version_major;
  uint32_t version_minor;
  uint32_t version_patch;
  uint32_t cccl_version;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t reserved0;
  uint64_t initial_pool_size_bytes;
  uint64_t maximum_pool_size_bytes;
  uint64_t current_pool_size_bytes;
  uint64_t allocation_calls;
  uint64_t deallocation_calls;
  uint64_t allocation_failures;
  char git_commit[41];
  char license[16];
  uint64_t reserved[4];
} cugeo_raster_rmm_resource_info_v1;

/* Dependency-light scheduler admission is deliberately separate from codec
 * resources: it reserves the peak of simultaneously live work and never
 * waits. The fixed record table is allocated during create. */
typedef struct cugeo_raster_memory_admission_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t capacity_bytes;
  uint64_t record_capacity;
  uint64_t reserved[4];
} cugeo_raster_memory_admission_options_v1;

typedef struct cugeo_raster_memory_admission_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t capacity_bytes;
  uint64_t record_capacity;
  /* Includes contract-valid attempts that return WOULD_BLOCK. */
  uint64_t requested_bytes;
  uint64_t current_bytes;
  uint64_t peak_bytes;
  uint64_t requests;
  uint64_t acquired;
  uint64_t would_block;
  uint64_t tracker_failures;
  uint64_t live_leases;
  uint32_t requested_byte_accounting_is_exact;
  uint32_t reserved0;
  uint64_t reserved[4];
} cugeo_raster_memory_admission_info_v1;

typedef struct cugeo_raster_memory_lease_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t bytes;
  uint64_t alignment_bytes;
  uint64_t reserved[4];
} cugeo_raster_memory_lease_info_v1;

/* Scalar source nodata invalidates any matching band (default) or all bands.
 * An explicit clear source-validity bit is invalid under either policy. */
typedef enum cugeo_raster_nodata_policy {
  CUGEO_RASTER_NODATA_ANY_BAND = 0,
  CUGEO_RASTER_NODATA_ALL_BANDS = 1
} cugeo_raster_nodata_policy;

/* Both policies update status and destination validity for invalid output. */
typedef enum cugeo_raster_invalid_output_policy {
  CUGEO_RASTER_INVALID_OUTPUT_FILL = 0,
  CUGEO_RASTER_INVALID_OUTPUT_PRESERVE = 1
} cugeo_raster_invalid_output_policy;

typedef enum cugeo_raster_validity_direction {
  CUGEO_RASTER_VALIDITY_PACK = 0,
  CUGEO_RASTER_VALIDITY_UNPACK = 1
} cugeo_raster_validity_direction;

/* Pack reads HW boolean bytes (zero false, nonzero true) and writes bitmap.
 * Unpack reads bitmap and writes canonical 0/1 boolean bytes.
 * Strides are positive bytes; writable logical samples must be disjoint.
 * Disjointness is a caller obligation without runtime overlap proofs. Pack
 * admits read-only aliases among boolean samples.
 * bitmap is row-major LSB-first and needs ceil(width*height/8) bytes.
 * Initialize the final partial bitmap byte before packing; its unused high
 * bits are preserved. Both buffers are
 * caller-owned, nonoverlapping, and in residency (HOST/PINNED_HOST/CUDA_DEVICE).
 * Host requires zero context/stream and completes synchronously. CUDA requires
 * the explicit current context; work is queued on stream, including CUDA
 * default-stream handles.
 * Retain buffers/context/stream until that stream completes. No allocation,
 * scratch, transfer, image conversion or synchronization is performed. */
typedef struct cugeo_raster_validity_io {
  uint32_t abi_size;
  uint32_t direction;
  uint32_t residency;
  uint32_t reserved;
  uint8_t *booleans;
  size_t extent_bytes;
  size_t width;
  size_t height;
  size_t row_stride_bytes;
  size_t pixel_stride_bytes;
  uint8_t *bitmap;
  size_t bitmap_bytes;
  uintptr_t cuda_context;
  uintptr_t stream;
} cugeo_raster_validity_io;

/* destination_to_source maps destination pixel-corner coordinates to source
 * pixel-corner coordinates. Pixel values are evaluated at (column + 0.5,
 * row + 0.5). Bilinear requires a valid mapped pixel and normalizes surviving
 * nonzero-weight neighbors at physical edges and nodata holes. Integer
 * interpolation rounds ties to even. */
typedef struct cugeo_raster_warp_options {
  uint32_t abi_size;
  size_t source_width;
  size_t source_height;
  size_t destination_width;
  size_t destination_height;
  size_t bands;
  uint32_t dtype;
  uint32_t interpolation;
  double destination_to_source[6];
  uint32_t has_source_nodata;
  uint32_t reserved;
  double source_nodata;
  double output_fill;
  uint32_t nodata_policy;
  uint32_t invalid_output_policy;
} cugeo_raster_warp_options;

/* data is the logical (row=0, column=0, band=0) origin. extent_bytes is the
 * forward-accessible byte extent from that pointer; it may therefore describe
 * an interior positive-stride view rather than the allocator's full block.
 * ABI v1 accepts positive byte strides only. */
typedef struct cugeo_raster_raster {
  uint32_t abi_size;
  uint32_t dtype;
  void *data;
  size_t extent_bytes;
  size_t width;
  size_t height;
  size_t bands;
  size_t row_stride_bytes;
  size_t pixel_stride_bytes;
  size_t band_stride_bytes;
} cugeo_raster_raster;

/* Source-clarity aliases. These are exactly the existing ABI-v1 layouts; they
 * do not add flags/reserved storage or change validation. */
typedef cugeo_raster_raster cugeo_raster_raster_v1;

/* Synchronous unchanged-dtype host layout copy. Strides remain authoritative;
 * source/destination must have identical logical shape and dtype, HOST or
 * PINNED_HOST residency, positive validated strides, and non-overlapping
 * forward extents. All fields and both complete raster views are validated
 * before the first destination byte is touched. */
typedef struct cugeo_raster_layout_copy_io_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t source_residency;
  uint32_t destination_residency;
  cugeo_raster_raster_v1 source;
  cugeo_raster_raster_v1 destination;
  uint64_t reserved[4];
} cugeo_raster_layout_copy_io_v1;

/* conversion_bytes is zero only for a layout-equivalent direct copy. The host
 * implementation performs no allocation and all host/device transfer fields
 * are zero. On entry abi_size must be exact and flags/reserved must be zero;
 * the record is replaced only after a successful copy. */
typedef struct cugeo_raster_layout_copy_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t source_layout;
  uint32_t destination_layout;
  uint32_t source_residency;
  uint32_t destination_residency;
  uint32_t backend;
  uint32_t path;
  uint64_t logical_bytes;
  uint64_t output_bytes;
  uint64_t conversion_bytes;
  uint64_t copy_bytes;
  uint64_t allocation_count;
  uint64_t allocated_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t device_to_device_copy_bytes;
  uint64_t execution_time_ns;
  uint64_t reserved[4];
} cugeo_raster_layout_copy_receipt_v1;

/* A foreign CUDA owner lease. Both callbacks and owner are mandatory. The
 * library calls retain exactly once before enqueue and release exactly once
 * only after completion has been proven. Both callbacks run with the prepared
 * CUDA context current. Callbacks must not unwind across C. */
typedef void(CUGEO_RASTER_CALL *cugeo_raster_cuda_owner_callback_v1)(void *owner);
typedef struct cugeo_raster_cuda_owner_v1 {
  uint32_t abi_size;
  uint32_t flags;
  void *owner;
  cugeo_raster_cuda_owner_callback_v1 retain;
  cugeo_raster_cuda_owner_callback_v1 release;
  uint64_t reserved[4];
} cugeo_raster_cuda_owner_v1;

typedef enum cugeo_raster_sample_minimum_backend {
  CUGEO_RASTER_SAMPLE_MINIMUM_CUDA_U16_C3_FOUR_SCENE = 1
} cugeo_raster_sample_minimum_backend;

/* Exact four-scene UInt16/C3 affine sample-to-minimum semantics. */
typedef struct cugeo_raster_sample_minimum_spec_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t destination_width;
  size_t destination_height;
  uint32_t interpolation;
  uint32_t reserved0;
  double destination_to_source[24];
  uint64_t reserved[4];
} cugeo_raster_sample_minimum_spec_v1;

typedef struct cugeo_raster_sample_minimum_io_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_raster sources[4];
  cugeo_raster_cuda_owner_v1 source_owners[4];
  cugeo_raster_raster destination;
  cugeo_raster_cuda_owner_v1 destination_owner;
  uint8_t *status;
  size_t status_bytes;
  cugeo_raster_cuda_owner_v1 status_owner;
  uint64_t reserved[4];
} cugeo_raster_sample_minimum_io_v1;

typedef struct cugeo_raster_sample_minimum_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t scene_count;
  uint32_t kernel_launches;
  uint32_t device_complete;
  uint32_t fallback;
  uint32_t reserved0;
  uint64_t source_addressed_bytes;
  uint64_t output_logical_bytes;
  uint64_t output_addressed_bytes;
  uint64_t status_bytes;
  uint64_t intermediate_bytes;
  uint64_t scratch_bytes;
  uint64_t known_peak_bytes;
  uint64_t foreign_device_bytes;
  uint64_t foreign_pinned_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t device_to_device_transfer_bytes;
  uint64_t operation_allocation_count;
  uint64_t host_submission_time_ns;
  uint64_t reserved[4];
} cugeo_raster_sample_minimum_receipt_v1;

typedef struct cugeo_raster_layout_cuda_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t cuda_context;
  size_t width;
  size_t height;
  size_t source_bands;
  uint32_t dtype;
  uint32_t reserved0;
  /* Optional one-based indexes copied by prepare. Null with count zero selects all bands. */
  const uint32_t *band_indexes;
  size_t band_index_count;
  uint64_t reserved[4];
} cugeo_raster_layout_cuda_options_v1;

/* The raster descriptors must both have CUDA_DEVICE residency by operation
 * contract, matching spatial dimensions and dtype, authoritative BIP or BSQ strides, sufficient
 * forward extents, and disjoint allocations. Owners prevent reuse/free until
 * the execution is explicitly completed and destroyed. */
typedef struct cugeo_raster_layout_cuda_io_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_raster_v1 source;
  cugeo_raster_raster_v1 destination;
  cugeo_raster_cuda_owner_v1 source_owner;
  cugeo_raster_cuda_owner_v1 destination_owner;
  uint64_t reserved[4];
} cugeo_raster_layout_cuda_io_v1;

/* device_execution_time_ns is CUDA-event elapsed time around only the queued
 * copy/conversion. It is zero until query reports complete or wait succeeds.
 * enqueue_time_ns is caller-thread monotonic time around native submission.
 * Pitched padding is excluded from output/copy/conversion/D2D byte counts. */
typedef struct cugeo_raster_layout_cuda_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t source_layout;
  uint32_t destination_layout;
  uint32_t source_residency;
  uint32_t destination_residency;
  uint32_t backend;
  uint32_t path;
  uint32_t device_complete;
  uint32_t memory_resource;
  uint64_t logical_bytes;
  uint64_t output_bytes;
  uint64_t copy_bytes;
  uint64_t layout_conversion_bytes;
  uint64_t allocation_count;
  uint64_t allocated_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t device_to_device_copy_bytes;
  uint64_t enqueue_time_ns;
  uint64_t device_execution_time_ns;
  uint64_t reserved[4];
} cugeo_raster_layout_cuda_receipt_v1;

/* Bit 0 charges the owner control reservation as well as requested device
 * storage against capacity_bytes. Other allocator/driver storage is opaque. */
typedef enum cugeo_raster_cuda_bip_allocation_flags {
  CUGEO_RASTER_CUDA_BIP_CAPACITY_INCLUDES_CONTROL = 1
} cugeo_raster_cuda_bip_allocation_flags;

typedef struct cugeo_raster_cuda_bip_allocation_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t cuda_context;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t dtype;
  uint32_t reserved0;
  size_t row_pitch_alignment_bytes;
  size_t capacity_bytes;
  uint64_t reserved[4];
} cugeo_raster_cuda_bip_allocation_options_v1;

typedef struct cugeo_raster_cuda_bip_allocation_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t cuda_context;
  int32_t device_ordinal;
  uint32_t reserved0;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t dtype;
  uint32_t layout;
  uintptr_t device_pointer;
  size_t row_pitch_bytes;
  size_t row_pitch_alignment_bytes;
  size_t minimum_extent_bytes;
  size_t requested_bytes;
  size_t capacity_bytes;
  size_t allocation_high_water_bytes;
  uint32_t allocation_count;
  uint32_t memory_resource;
  size_t control_budget_bytes;
  uint64_t reserved[4];
} cugeo_raster_cuda_bip_allocation_info_v1;

/* Reusable conversion policy. max_workers=0 selects the measured default of
 * four participating threads (the synchronous caller plus three persistent
 * workers), capped by available parallelism and height. AUTO uses workers
 * only for recognized BIP/BSQ conversion routes at or above the threshold and
 * only when four workers are available. REQUIRE_THREADED never falls back. */
typedef struct cugeo_raster_prepared_layout_copy_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t policy;
  uint32_t max_workers;
  uint64_t parallel_threshold_bytes;
  uint64_t memory_budget_bytes;
  uint64_t reserved[4];
} cugeo_raster_prepared_layout_copy_options_v1;

/* Exact requested-capacity accounting. Allocator size classes, allocator
 * metadata, OS thread-control blocks/guard pages, and committed stack pages
 * are intentionally not claimed measured. worker_count includes the caller;
 * worker_thread_count and worker_stack_count count persistent threads only.
 * The generation work slot is embedded in shared control, so queue bytes are
 * zero. The C opaque owner is one of retained_allocation_count. */
typedef struct cugeo_raster_prepared_layout_copy_memory_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t route;
  uint32_t worker_count;
  uint32_t worker_thread_count;
  uint32_t worker_stack_count;
  uint32_t memory_resource;
  uint32_t requested_byte_accounting_is_exact;
  uint32_t allocator_bytes_are_exact;
  uint32_t allocator_bytes_are_measured;
  uint64_t owner_control_requested_bytes;
  uint64_t worker_stack_bytes;
  uint64_t worker_handle_requested_bytes;
  uint64_t shared_control_requested_bytes;
  uint64_t queue_requested_bytes;
  uint64_t retained_allocation_count;
  uint64_t retained_heap_requested_bytes;
  uint64_t total_retained_host_requested_bytes;
  uint64_t minimum_memory_budget_bytes;
  uint64_t required_alignment;
  uint64_t reserved[4];
} cugeo_raster_prepared_layout_copy_memory_v1;

/* Prepared execution is synchronous and borrows both raster extents for its
 * entire duration. execution_allocation_count/bytes are zero. The retained
 * high water is the exact requested owner/control/stack reservation, not a
 * measurement of allocator or OS committed bytes. */
typedef struct cugeo_raster_prepared_layout_copy_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t route;
  uint32_t worker_count;
  cugeo_raster_layout_copy_receipt_v1 copy;
  uint64_t retained_host_requested_bytes;
  uint64_t retained_host_high_water_bytes;
  uint64_t execution_allocation_count;
  uint64_t execution_allocated_bytes;
  uint32_t memory_resource;
  uint32_t requested_byte_accounting_is_exact;
  uint32_t allocator_bytes_are_exact;
  uint32_t allocator_bytes_are_measured;
  uint64_t reserved[4];
} cugeo_raster_prepared_layout_copy_receipt_v1;

/* Caller-owned host source or destination for exact native raster samples. data and
 * extent_bytes use the same logical-origin/forward-extent contract above. Unlike the
 * legacy cugeo_raster_raster_v1 imagery contract, sample_type represents all six
 * scalar types supported by the native TIFF reader. Native host reads require
 * HOST residency. Raster-write plans additionally accept CUDA_DEVICE for
 * explicitly eligible codec lanes. All strides are positive, sample-aligned,
 * with disjoint writable samples guaranteed by the caller. */
typedef struct cugeo_raster_native_raster_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t sample_type;
  uint32_t residency;
  void *data;
  size_t extent_bytes;
  size_t width;
  size_t height;
  size_t bands;
  size_t row_stride_bytes;
  size_t pixel_stride_bytes;
  size_t band_stride_bytes;
  uint64_t reserved[4];
} cugeo_raster_native_raster_v1;

/* One source-order band's semantic metadata for raster output. Metadata
 * status values use cugeo_raster_metadata_status. ExtraSamples is present only
 * for TIFF extra bands: 0=undefined, 1=associated alpha, 2=unassociated
 * alpha. Unsupported status is rejected rather than dropped. */
/* Primitive creation values: NONE=0, BOOLEAN=1, INTEGER=2, NUMBER=3,
 * TEXT=4. Only the selected payload is populated; unused payloads and
 * reserved fields are zero. Option values are borrowed during creation. */
typedef struct cugeo_raster_writer_value {
  uint32_t kind;
  uint32_t reserved;
  int64_t integer;
  double number;
  const char * text;
} cugeo_raster_writer_value;

/* descriptions/units are source-order TEXT/NONE sequences. metadata is a
 * flattened sequence of (scope, domain, key, value): NONE scope selects the
 * dataset; INTEGER scope selects a zero-based band. Domain/value are TEXT;
 * key is TEXT for key/value metadata or NONE for one raw XML document. */
typedef struct cugeo_raster_writer_option {
  const char * key;
  const cugeo_raster_writer_value * values;
  uint64_t value_count;
} cugeo_raster_writer_option;

typedef struct cugeo_raster_writer_session_options {
  uint32_t abi_size;
  uint32_t flags;
  const cugeo_raster_memory_admission * admission;
  uint64_t staging_buffer_bytes;
  uint64_t reserved[4];
} cugeo_raster_writer_session_options;

typedef struct cugeo_raster_writer_profile_info {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t driver;
  uint32_t sample_type;
  uint64_t width;
  uint64_t height;
  uint64_t band_count;
  uint32_t is_open;
  uint32_t transform_present;
  uint32_t crs_kind;
  uint32_t epsg;
  uint32_t pixel_interpretation;
  uint32_t nodata_status;
  uint32_t compression;
  uint32_t block_layout;
  uint32_t tiff_variant;
  uint32_t overview_resampling;
  uint64_t overview_factor_count;
  uint64_t rpc_coefficient_count;
  uint64_t block_width;
  uint64_t block_height;
  uint64_t rows_per_strip;
  double transform[6];
  double nodata;
  uint64_t reserved[4];
} cugeo_raster_writer_profile_info;

typedef struct cugeo_raster_writer_budget {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t resource_capacity_bytes;
  uint64_t resource_record_capacity;
  uint64_t admission_control_known_bytes;
  uint64_t admission_peak_bytes;
  uint64_t codec_workspace_reservation_peak_bytes;
  uint64_t codec_stack_record_peak_bytes;
  uint64_t backend_resource_control_peak_bytes;
  uint64_t backend_device_capacity_bytes;
  uint64_t backend_device_peak_bytes;
  uint64_t borrowed_host_backing_peak_bytes;
  uint64_t borrowed_device_backing_peak_bytes;
  uint64_t sample_disk_bytes;
  uint64_t sample_allocated_bytes;
  uint64_t mask_disk_bytes;
  uint64_t mask_allocated_bytes;
  uint64_t mask_resource_control_peak_bytes;
  uint64_t mask_device_capacity_bytes;
  uint64_t mask_pinned_capacity_bytes;
  uint32_t output_disk_available;
  uint32_t encoded_spool_available;
  uint64_t output_disk_bytes;
  uint64_t output_allocated_bytes;
  uint64_t encoded_spool_bytes;
  uint64_t encoded_spool_allocated_bytes;
  uint64_t reserved[4];
} cugeo_raster_writer_budget;
/* description/unit are borrowed UTF-8 creation inputs, copied before acceptance.
 * NULL/empty means absent. Band-query output leaves these input pointers NULL. */
typedef struct cugeo_raster_write_band_metadata_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t color_interpretation;
  uint32_t extra_sample_status;
  uint32_t extra_sample;
  uint32_t scale_status;
  uint32_t offset_status;
  uint32_t reserved0;
  double scale;
  double offset;
  const char *description;
  const char *unit;
  uint64_t reserved[2];
} cugeo_raster_write_band_metadata_v1;

/* Values are copied during plan creation. band_metadata, crs,
 * rpc_coefficients, overview_factors and metadata are borrowed only for that
 * call. A georeferenced profile sets transform_present=1 and supplies a pixel-corner
 * transform, a NUL-terminated UTF-8 full CRS definition, and AREA or POINT
 * interpretation. The native owner validates full equivalence to representable
 * two-dimensional EPSG GeoKeys; unsupported meaning returns UNSUPPORTED
 * before publication. Geographic axis order alone may differ. Absent optional
 * values require zero storage. COG requires tiled storage, a strictly
 * increasing nonempty overview-factor list, and explicit NEAREST resampling;
 * its owned pyramid is generated before publication. JP2 uses GeoJP2 plus a
 * versioned cugeo-raster UUID payload for metadata GeoJP2 cannot represent. */
typedef struct cugeo_raster_raster_write_profile_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t driver;
  uint32_t sample_type;
  uint64_t width;
  uint64_t height;
  uint64_t band_count;
  const cugeo_raster_write_band_metadata_v1 *band_metadata;
  uint32_t transform_present;
  const char *crs;
  uint32_t pixel_interpretation;
  uint32_t nodata_status;
  uint32_t compression;
  uint32_t block_layout;
  uint32_t tiff_variant;
  uint64_t block_width;
  uint64_t block_height;
  uint64_t rows_per_strip;
  double transform[6];
  double nodata;
  const double *rpc_coefficients;
  uint64_t rpc_coefficient_count;
  const uint64_t *overview_factors;
  uint64_t overview_factor_count;
  uint32_t overview_resampling;
  uint32_t reserved0;
  /* Borrowed for the creation call; NULL omits the catalog. Non-NULL requires
   * Present discovery and a catalog band count equal to band_count. Present
   * catalog descriptions/units are adopted into the matching band records;
   * conflicting explicit band text is INVALID_ARGUMENT. Nested values are
   * copied and admitted before acceptance. */
  const cugeo_raster_metadata *metadata;
  uint64_t reserved[4];
} cugeo_raster_raster_write_profile_v1;

typedef struct cugeo_raster_raster_write_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t driver;
  uint32_t tiff_variant;
  uint32_t compression;
  uint32_t block_layout;
  uint32_t reopened;
  uint32_t atomically_published;
  uint64_t logical_bytes;
  uint64_t encoded_payload_bytes;
  uint64_t metadata_bytes;
  uint64_t file_bytes;
  uint64_t chunk_count;
  uint64_t mask_payload_bytes;
  uint64_t mask_chunk_count;
  uint64_t mask_device_to_host_bytes;
  uint64_t mask_completion_host_waits;
  uint64_t mask_resource_host_waits;
  uint64_t peak_host_staging_bytes;
  uint64_t layout_conversion_bytes;
  uint64_t host_to_device_bytes;
  uint64_t device_to_host_bytes;
  uint64_t device_to_device_bytes;
  uint64_t overview_count;
  uint32_t overview_resampling;
  uint32_t backend;
  uint64_t codec_setup_ns;
  uint64_t codec_encode_ns;
  uint64_t codec_finalize_ns;
  uint64_t encoded_write_ns;
  uint64_t codec_cleanup_ns;
  uint64_t staging_parse_ns;
  uint64_t container_assembly_ns;
  uint64_t file_sync_ns;
  uint64_t verification_ns;
  uint64_t publication_ns;
  cugeo_raster_writer_budget budget;
  uint64_t reserved[2];
} cugeo_raster_raster_write_receipt_v1;

/* Validity bitmaps are Arrow-compatible, least-significant-bit first. Status
 * has one byte per destination pixel. A tile's destination_x/y locate it in
 * the full destination grid and therefore preserve whole/tiled agreement. */
typedef struct cugeo_raster_warp_io {
  uint32_t abi_size;
  uint32_t reserved;
  cugeo_raster_raster source;
  cugeo_raster_raster destination;
  const uint8_t *source_validity;
  size_t source_validity_bytes;
  uint8_t *destination_validity;
  size_t destination_validity_bytes;
  uint8_t *status;
  size_t status_bytes;
  size_t destination_x;
  size_t destination_y;
} cugeo_raster_warp_io;

/* Additive execution receipt for affine-family sampling. source_layout is
 * UNKNOWN only for a geometry tile with no source ROI. CUDA execution_time_ns
 * is unavailable because enqueue does not synchronize or add timing events;
 * has_execution_time is therefore zero and submission_time_ns is the measured
 * host enqueue boundary. Direct sampling always reports
 * layout_conversion_bytes=0. allocated_bytes counts operation-owned requested
 * payload bytes, excluding allocator metadata and caller-owned buffers. For an
 * orthorect execution, device_to_host_transfer_bytes remains zero until query
 * or wait schedules the result readback; release without a result read leaves
 * it zero. On entry abi_size must be exact and flags/reserved must be zero; the
 * record is replaced only after successful execution or query. */
typedef struct cugeo_raster_compute_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t source_layout;
  uint32_t destination_layout;
  uint32_t route;
  uint32_t backend;
  uint32_t timing_boundary;
  uint32_t has_execution_time;
  uint64_t logical_bytes;
  uint64_t output_bytes;
  uint64_t copy_bytes;
  uint64_t layout_conversion_bytes;
  uint64_t allocation_count;
  uint64_t allocated_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t device_to_device_transfer_bytes;
  uint64_t preparation_time_ns;
  uint64_t submission_time_ns;
  uint64_t execution_time_ns;
  uint64_t total_time_ns;
  uint64_t reserved[4];
} cugeo_raster_compute_receipt_v1;

/** Binary64 selected-image geometry; window order is col,row,width,height.
 * Zero output_height AND output_width derives sizes; otherwise both are positive.
 * flags/reserved must be zero, booleans 0 or 1, abi_size exactly sizeof(record).
 * fill_value is carried to execution; geometry does not convert sample dtypes. */
typedef struct cugeo_raster_read_geometry_request {
  uint32_t abi_size;
  uint32_t flags;
  double window[4];
  size_t image_width;
  size_t image_height;
  size_t output_height;
  size_t output_width;
  uint32_t boundless;
  uint32_t has_fill_value;
  double fill_value;
  uint64_t reserved[2];
} cugeo_raster_read_geometry_request;

/** Footprints use col,row,width,height. Map is destination-to-source in
 * native/GDAL order. Empty output has has_source_map=0 and zero coefficients.
 * Initialize abi_size, zero all other fields before calling normalization. */
typedef struct cugeo_raster_read_geometry {
  uint32_t abi_size;
  uint32_t flags;
  double requested[4];
  double effective[4];
  double coverage[4];
  size_t output_height;
  size_t output_width;
  double destination_to_source[6];
  uint32_t has_source_map;
  uint32_t boundless;
  uint32_t has_fill_value;
  uint32_t reserved0;
  double fill_value;
  uint64_t reserved[2];
} cugeo_raster_read_geometry;

/** Normalize geometry without decode/allocation. No pointers are retained.
 * Returns INVALID_ARGUMENT for malformed geometry/records, RESOURCE_LIMIT for
 * output area overflow, UNSUPPORTED for empty-to-nonempty sampling.
 * Valid output records are cleared before fallible input validation. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_normalize_read_geometry(
    const cugeo_raster_read_geometry_request *request,
    cugeo_raster_read_geometry *output, cugeo_raster_error *error);

typedef struct cugeo_raster_window {
  uint32_t abi_size;
  uint32_t reserved;
  size_t x;
  size_t y;
  size_t width;
  size_t height;
} cugeo_raster_window;

typedef cugeo_raster_window cugeo_raster_window_v1;

/* Pointer-free, immutable planning records for ordered multi-region reads.
 * flags/reserved are zero. ABI v1 accepts only explicit CUDA-device pitched
 * BIP destinations; extent_bytes is the caller allocation's declared
 * capacity, not merely the last addressed byte. */
typedef struct cugeo_raster_device_read_backend_policy_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t allow_fallback;
  uint32_t allow_subbatches;
  uint32_t reserved0;
  uint64_t reserved[4];
} cugeo_raster_device_read_backend_policy_v1;

typedef struct cugeo_raster_device_read_destination_spec_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t width;
  uint64_t height;
  uint64_t bands;
  uint32_t dtype;
  uint32_t residency;
  uint64_t row_stride_bytes;
  uint64_t pixel_stride_bytes;
  uint64_t band_stride_bytes;
  uint64_t extent_bytes;
  uint64_t reserved[4];
} cugeo_raster_device_read_destination_spec_v1;

typedef struct cugeo_raster_device_read_request_spec_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_id;
  uint64_t image_index;
  cugeo_raster_window_v1 source_window;
  cugeo_raster_device_read_destination_spec_v1 destination;
  uint64_t reserved[4];
} cugeo_raster_device_read_request_spec_v1;

/* The request embeds the ordinary raster descriptor. Its pointer is treated
 * as CUDA-device memory in the prepared context. The C caller retains every
 * destination allocation and the selected stream externally through
 * successful execution close/release. The API copies this descriptor and
 * never retains this request-array pointer. Destination allocation ranges in
 * one request array must be pairwise disjoint. */
typedef struct cugeo_raster_device_read_request_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_id;
  uint64_t image_index;
  cugeo_raster_window_v1 source_window;
  cugeo_raster_raster destination;
  uint64_t reserved[4];
} cugeo_raster_device_read_request_v1;

typedef struct cugeo_raster_device_read_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_id;
  uint64_t request_index;
  cugeo_raster_window_v1 source_window;
  uint32_t status;
  uint32_t raw_backend_status_known;
  int32_t raw_backend_status;
  uint32_t reserved0;
  uint64_t output_bytes;
  uint64_t reserved[4];
} cugeo_raster_device_read_result_v1;

typedef struct cugeo_raster_device_read_plan_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend_policy;
  uint32_t planned_backend;
  uint32_t output_residency;
  uint32_t output_layout_detail;
  uint32_t has_fallback;
  uint32_t caller_output_charged_to_admission;
  uint64_t request_count;
  uint64_t logical_output_bytes;
  uint64_t addressed_output_bytes;
  uint64_t caller_output_capacity_bytes;
  uint64_t caller_output_allocation_calls;
  uint64_t conversion_bytes;
  uint64_t plan_construction_time_ns;
  uint64_t reserved[4];
} cugeo_raster_device_read_plan_info_v1;

/* Preparation retains all three owners and binds execution to the explicit
 * caller stream. nvTIFF SDK work and allocator callbacks use a decoder-owned
 * work stream. Decode submission orders decode work after prior caller work
 * and before subsequent caller work. Resources remain independently hard
 * capped. The admission reservation is acquired only by enqueue and equals
 * both resource hard capacities plus the full caller_output_capacity_bytes;
 * the two ledgers are not double charged. */
typedef struct cugeo_raster_device_read_prepare_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  const cugeo_raster_memory_resource *device_resource;
  const cugeo_raster_memory_resource *pinned_resource;
  const cugeo_raster_memory_admission *admission;
  uint64_t reserved[4];
} cugeo_raster_device_read_prepare_options_v1;

typedef struct cugeo_raster_device_read_prepare_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t output_residency;
  uint32_t output_layout_detail;
  uint32_t has_fallback;
  uint32_t caller_output_charged_to_admission;
  uint32_t reserved0;
  uint64_t context;
  uint64_t stream;
  uint64_t request_count;
  uint64_t logical_output_bytes;
  uint64_t addressed_output_bytes;
  uint64_t caller_output_capacity_bytes;
  uint64_t conversion_bytes;
  uint64_t admission_bytes;
  uint64_t admission_alignment_bytes;
  uint64_t plan_construction_time_ns;
  uint64_t backend_prepare_time_ns;
  cugeo_raster_memory_resource_info_v1 device_resource;
  cugeo_raster_memory_resource_info_v1 pinned_resource;
  uint64_t reserved[4];
} cugeo_raster_device_read_prepare_receipt_v1;

/* One pool member binds exactly one decoder, one distinct stream,
 * and distinct resource owners. All owners are retained natively by preparation. */
typedef struct cugeo_raster_device_read_pool_member_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t stream;
  const cugeo_raster_memory_resource *device_resource;
  const cugeo_raster_memory_resource *pinned_resource;
  uint64_t reserved[4];
} cugeo_raster_device_read_pool_member_v1;

typedef struct cugeo_raster_device_read_pool_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t selection_policy;
  uint32_t reserved0;
  const cugeo_raster_device_read_pool_member_v1 *members;
  uint64_t member_count;
  const cugeo_raster_memory_admission *admission;
  uint64_t retained_capacity_limit_bytes;
  uint64_t reserved[4];
} cugeo_raster_device_read_pool_options_v1;

/* retained_capacity_bytes is the exact sum of member resource hard caps.
 * prepared_retained_bytes is the exact sum of resource current bytes after
 * decoder creation. Neither includes allocator/driver overhead. */
typedef struct cugeo_raster_device_read_pool_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t selection_policy;
  uint32_t default_selection;
  uint32_t retained_capacity_accounting_is_exact;
  uint32_t prepared_retained_accounting_is_exact;
  uint32_t reserved0;
  uint64_t context;
  int32_t device_ordinal;
  uint32_t reserved1;
  uint64_t decoder_count;
  uint64_t available_decoders;
  uint64_t live_executions;
  uint64_t live_executions_high_water;
  uint64_t retained_capacity_limit_bytes;
  uint64_t retained_capacity_bytes;
  uint64_t prepared_retained_bytes;
  uint64_t preparation_time_ns;
  uint64_t submission_requests;
  uint64_t acquired_submissions;
  uint64_t would_block_submissions;
  uint64_t admission_capacity_bytes;
  uint64_t admission_current_bytes;
  uint64_t admission_peak_bytes;
  uint64_t admission_would_block;
  uint64_t reserved[4];
} cugeo_raster_device_read_pool_info_v1;

typedef struct cugeo_raster_device_read_pool_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t selection_policy;
  uint32_t default_selection;
  uint64_t decoder_index;
  uint64_t decoder_count;
  uint64_t stream;
  uint64_t retained_capacity_limit_bytes;
  uint64_t retained_capacity_bytes;
  uint64_t prepared_retained_bytes;
  uint64_t reserved[4];
} cugeo_raster_device_read_pool_receipt_v1;

/* A value is meaningful only when its adjacent *_known field is one. Unknown
 * foreign/storage traffic is never presented as measured zero. Generic
 * resource snapshots use their own exact logical requested-byte semantics.
 * host_submission_time_ns is a backend-disclosed host boundary and must not be
 * compared across different backends without inspecting their explain JSON. */
typedef struct cugeo_raster_device_read_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t output_residency;
  uint32_t output_layout_detail;
  uint32_t has_fallback;
  uint32_t device_complete;
  uint32_t caller_output_charged_to_admission;
  uint64_t context;
  uint64_t stream;
  uint64_t request_count;
  uint64_t support_probe_calls;
  uint64_t decode_calls;
  uint64_t subbatch_count;
  uint64_t logical_output_bytes;
  uint64_t addressed_output_bytes;
  uint64_t caller_output_capacity_bytes;
  uint64_t caller_output_allocation_calls;
  uint64_t conversion_bytes;
  uint64_t admission_bytes;
  uint64_t admission_alignment_bytes;
  uint64_t plan_construction_time_ns;
  uint64_t backend_prepare_time_ns;
  uint64_t host_submission_time_ns;
  uint32_t support_probe_time_ns_known;
  uint32_t device_execution_time_ns_known;
  uint32_t enqueue_to_wait_time_ns_known;
  uint32_t h2d_bytes_known;
  uint32_t d2h_bytes_known;
  uint32_t d2d_bytes_known;
  uint32_t storage_read_bytes_known;
  uint32_t foreign_device_bytes_known;
  uint32_t foreign_pinned_bytes_known;
  uint32_t allocator_bypass_count_known;
  uint32_t device_resource_known;
  uint32_t pinned_resource_known;
  uint64_t support_probe_time_ns;
  uint64_t device_execution_time_ns;
  uint64_t enqueue_to_wait_time_ns;
  uint64_t h2d_bytes;
  uint64_t d2h_bytes;
  uint64_t d2d_bytes;
  uint64_t storage_read_bytes;
  uint64_t foreign_device_bytes;
  uint64_t foreign_pinned_bytes;
  uint64_t allocator_bypass_count;
  cugeo_raster_memory_resource_info_v1 device_resource;
  cugeo_raster_memory_resource_info_v1 pinned_resource;
  uint64_t reserved[4];
} cugeo_raster_device_read_receipt_v1;

/* Output-only dataset metadata records. On entry, abi_size must equal sizeof
 * the record and flags/reserved must be zero. Once the exact size is
 * established, failures initialize all semantic fields and restore abi_size;
 * a size mismatch leaves the record untouched because its writable extent is
 * unknown. Band/chunk arrays require every populated element to carry the
 * exact abi_size with zero flags/reserved; the whole array is preflighted and
 * left untouched on validation failure. Counts are element counts except
 * *_bytes, which include a trailing NUL for string copy-out calls. */
typedef struct cugeo_raster_dataset_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t container;
  uint32_t byte_order;
  uint64_t file_size_bytes;
  uint64_t image_count;
  uint64_t path_bytes;
  uint64_t geo_key_count;
  uint64_t geo_double_count;
  uint64_t geo_ascii_bytes;
  uint64_t reserved[4];
} cugeo_raster_dataset_info_v1;

typedef struct cugeo_raster_image_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t image_index;
  uint32_t role;
  uint32_t sample_type;
  uint64_t width;
  uint64_t height;
  uint64_t bands;
  uint64_t ifd_offset;
  uint32_t compression;
  uint32_t tiff_compression;
  uint32_t photometric;
  uint32_t tiff_photometric;
  uint32_t planar_configuration;
  uint32_t tiff_planar_configuration;
  uint32_t orientation;
  uint32_t predictor;
  uint32_t properties;
  uint32_t block_layout;
  uint64_t block_width;
  uint64_t block_height;
  uint64_t rows_per_strip;
  uint64_t chunk_count;
  uint64_t sub_ifd_count;
  uint64_t overview_count;
  uint64_t band_metadata_count;
  uint64_t extra_sample_count;
  uint64_t reserved[4];
} cugeo_raster_image_info_v1;

/* One embedded domain. band_index=-1 selects dataset scope; nonnegative
 * indexes select zero-based native bands. kind is KEY_VALUE or XML. Availability
 * uses metadata_value_status; listed is independent of query availability. */
typedef enum cugeo_raster_metadata_origin {
  CUGEO_RASTER_METADATA_EMBEDDED = 0,
  CUGEO_RASTER_METADATA_ENCODING = 1,
  CUGEO_RASTER_METADATA_SAFE_PRODUCT = 2,
  CUGEO_RASTER_METADATA_RPC = 3
} cugeo_raster_metadata_origin;

typedef enum cugeo_raster_metadata_domain_kind {
  CUGEO_RASTER_METADATA_KEY_VALUE = 0,
  CUGEO_RASTER_METADATA_XML = 1
} cugeo_raster_metadata_domain_kind;

typedef enum cugeo_raster_metadata_item_field {
  CUGEO_RASTER_METADATA_ITEM_KEY = 0,
  CUGEO_RASTER_METADATA_ITEM_VALUE = 1,
  CUGEO_RASTER_METADATA_ITEM_RAW = 2
} cugeo_raster_metadata_item_field;

typedef enum cugeo_raster_metadata_band_field {
  CUGEO_RASTER_METADATA_DESCRIPTION = 0,
  CUGEO_RASTER_METADATA_UNIT = 1
} cugeo_raster_metadata_band_field;

typedef struct cugeo_raster_metadata_domain_v1 {
  uint32_t abi_size;
  uint32_t flags;
  int64_t band_index;
  uint32_t kind;
  uint32_t availability;
  uint32_t listed;
  uint32_t origin;
  uint64_t item_count;
  uint64_t reserved[4];
} cugeo_raster_metadata_domain_v1;

typedef struct cugeo_raster_band_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t band_index;
  uint32_t sample_type;
  uint32_t bits_per_sample;
  uint32_t tiff_sample_format;
  uint32_t color_interpretation;
  uint32_t tiff_extra_sample;
  uint32_t has_nodata;
  uint32_t scale_status;
  uint32_t offset_status;
  double nodata;
  double scale;
  double offset;
  uint64_t reserved[4];
} cugeo_raster_band_info_v1;

/* Success-only proof for the explicit synchronous direct-cuFile tile read.
 * backend=1 means the native adapter registered the parser-retained O_DIRECT
 * opaque file descriptor, registered the caller's CUDA allocation, observed
 * all compatibility/POSIX route controls disabled, and completed exactly one
 * nvfs or p2p read according to before/after level-3 cuFile counters.
 * source_open_flags records F_GETFL and includes O_DIRECT. */
typedef struct cugeo_raster_gds_read_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t dtype;
  uint64_t image_index;
  uint64_t chunk_index;
  uint64_t block_x;
  uint64_t block_y;
  uint64_t file_offset;
  uint64_t storage_read_bytes;
  uint64_t logical_output_bytes;
  uint64_t caller_output_capacity_bytes;
  uint64_t width;
  uint64_t height;
  uint64_t bands;
  uint32_t cufile_driver_major;
  uint32_t cufile_driver_minor;
  uint32_t cufile_driver_control_flags;
  uint32_t device_complete;
  uint32_t host_blocking_waits;
  uint32_t fallback;
  uint32_t source_open_flags;
  uint32_t reserved0;
  uint64_t source_device;
  uint64_t source_inode;
  uint32_t cufile_allow_compat_mode;
  uint32_t cufile_force_compat_mode;
  uint32_t cufile_prefer_io_uring;
  uint32_t destination_buffer_registered;
  uint32_t cufile_driver_shared;
  int32_t destination_device;
  uint32_t context_switched;
  uint32_t reserved1;
  uint64_t destination_context;
  uint64_t route_total_reads_delta;
  uint64_t route_read_bytes_delta;
  uint64_t route_nvfs_reads_delta;
  uint64_t route_p2p_reads_delta;
  uint64_t route_posix_reads_delta;
  uint64_t route_error_reads_delta;
  uint64_t route_unaligned_reads_delta;
  uint64_t route_dynamic_reads_delta;
  uint64_t route_sparse_regions_delta;
  uint64_t route_inline_regions_delta;
  uint64_t global_read_ok_delta;
  uint64_t global_read_error_delta;
  uint64_t global_read_bytes_delta;
  uint8_t destination_gpu_uuid[16];
  uint64_t reserved[4];
} cugeo_raster_gds_read_receipt_v1;

typedef struct cugeo_raster_georeference_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t has_transform;
  uint32_t crs_kind;
  uint32_t pixel_interpretation;
  uint32_t geotiff_raster_type;
  uint32_t has_epsg;
  uint32_t epsg;
  uint32_t has_nodata;
  uint32_t has_rpc;
  double transform[6];
  double nodata;
  uint64_t crs_text_bytes; /* Raw CRS citation bytes including NUL; zero if absent. */
  uint64_t geo_key_count;
  uint64_t geo_double_count;
  uint64_t rpc_coefficient_count;
  uint64_t reserved[4];
} cugeo_raster_georeference_v1;

typedef struct cugeo_raster_jpeg2000_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t container;
  uint32_t metadata_authority;
  uint32_t dtype;
  uint32_t precision;
  uint64_t width;
  uint64_t height;
  uint64_t components;
  uint32_t codec;
  uint32_t resolution_levels;
  uint64_t tile_width;
  uint64_t tile_height;
  uint64_t tile_x_origin;
  uint64_t tile_y_origin;
  uint64_t tiles_x;
  uint64_t tiles_y;
} cugeo_raster_jpeg2000_info_v1;

typedef enum cugeo_raster_sentinel2_level_v1 {
  CUGEO_RASTER_SENTINEL2_LEVEL_L1C = 1,
  CUGEO_RASTER_SENTINEL2_LEVEL_L2A = 2,
  CUGEO_RASTER_SENTINEL2_LEVEL_L1B = 3
} cugeo_raster_sentinel2_level_v1;

/** Catalog CRS payload is valid only when has_epsg is 1. */
typedef struct cugeo_raster_sentinel2_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t level;
  uint32_t has_epsg;
  uint32_t epsg;
  uint32_t baseline_major;
  uint32_t baseline_minor;
  uint64_t band_count;
  uint64_t missing_band_count;
} cugeo_raster_sentinel2_info_v1;

typedef struct cugeo_raster_sentinel2_band_descriptor_v1 {
  uint32_t abi_size;
  uint32_t flags;
  char name[4];
  uint32_t band_id;
  uint32_t resolution_metres;
  uint32_t present;
} cugeo_raster_sentinel2_band_descriptor_v1;

typedef enum cugeo_raster_sentinel2_source_offset_state {
  CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_ABSENT = 0,
  CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NUMERIC = 1,
  CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NOT_APPLICABLE = 2
} cugeo_raster_sentinel2_source_offset_state;

typedef enum cugeo_raster_sentinel2_subdataset_selector {
  CUGEO_RASTER_SENTINEL2_SUBDATASET_10M = 1,
  CUGEO_RASTER_SENTINEL2_SUBDATASET_20M = 2,
  CUGEO_RASTER_SENTINEL2_SUBDATASET_60M = 3,
  CUGEO_RASTER_SENTINEL2_SUBDATASET_TCI = 4,
} cugeo_raster_sentinel2_subdataset_selector;

typedef struct cugeo_raster_sentinel2_subdataset_id_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t level;
  uint32_t selector;
  uint32_t epsg;
  uint32_t reserved0;
} cugeo_raster_sentinel2_subdataset_id_v1;

typedef struct cugeo_raster_sentinel2_subdataset_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t level;
  uint32_t epsg;
  uint32_t resolution_metres;
  uint32_t has_transform;
  uint64_t band_count;
  uint64_t width;
  uint64_t height;
  double transform[6];
  /* One-based red, green and blue indexes. Zero marks an absent role. */
  uint32_t rgb_indexes[3];
  /* Native sample representation, a cugeo_raster_sample_type_v1 value. */
  uint32_t sample_type;
} cugeo_raster_sentinel2_subdataset_info_v1;

typedef enum cugeo_raster_sentinel2_asset_kind {
  CUGEO_RASTER_SENTINEL2_ASSET_TCI = 1,
  CUGEO_RASTER_SENTINEL2_ASSET_SCL = 2,
  CUGEO_RASTER_SENTINEL2_ASSET_CLOUD_PROBABILITY = 3,
  CUGEO_RASTER_SENTINEL2_ASSET_SNOW_PROBABILITY = 4,
  CUGEO_RASTER_SENTINEL2_ASSET_AOT = 5,
  CUGEO_RASTER_SENTINEL2_ASSET_WVP = 6,
} cugeo_raster_sentinel2_asset_kind;

typedef struct cugeo_raster_sentinel2_asset_descriptor_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t kind;
  uint32_t resolution_metres;
  uint32_t present;
  uint32_t reserved0;
} cugeo_raster_sentinel2_asset_descriptor_v1;

typedef struct cugeo_raster_sentinel2_asset_metadata_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t kind;
  uint32_t resolution_metres;
  uint32_t epsg;
  uint32_t has_transform;
  uint64_t width;
  uint64_t height;
  double transform[6];
  uint32_t has_nodata;
  uint32_t has_quantification;
  double nodata;
  double quantification;
} cugeo_raster_sentinel2_asset_metadata_v1;

/** Raw DN metadata. has_epsg, has_transform and has_quantification govern
 * their respective payloads independently (0 absent, 1 present).
 * transform uses GDAL affine order; quantification is the source DN divisor.
 * source_offset_value is valid only for NUMERIC.
 * has_conversion governs scale and offset together; when set both are finite
 * and describe ordinary-sample reflectance = DN * scale + offset.
 * Unavailable payloads have no numeric interpretation. */
typedef struct cugeo_raster_sentinel2_band_metadata_v1 {
  uint32_t abi_size;
  uint32_t flags;
  char name[4];
  /* Physical PSD band index, or UINT32_MAX for an auxiliary component. */
  uint32_t band_id;
  uint32_t resolution_metres;
  uint32_t epsg;
  uint32_t has_nodata;
  uint32_t has_saturated;
  uint32_t source_offset_state;
  uint32_t has_conversion;
  uint32_t has_epsg;
  uint32_t has_transform;
  uint32_t has_quantification;
  uint32_t pixel_interpretation; /**< 0 absent, 1 area, 2 point; no affine implied. */
  uint64_t width;
  uint64_t height;
  double transform[6];
  double quantification;
  double source_offset_value;
  double scale;
  double offset;
  double nodata;
  double saturated;
} cugeo_raster_sentinel2_band_metadata_v1;

typedef struct cugeo_raster_jpeg2000_prepare_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend_policy;
  uint32_t device_scratch_kind;
  uint32_t pinned_scratch_kind;
  uint32_t reserved0;
  uintptr_t context;
  uintptr_t stream;
  uint64_t max_compressed_bytes;
  uint64_t device_scratch_capacity_bytes;
  uint64_t pinned_scratch_capacity_bytes;
  uint64_t reserved[4];
  const cugeo_raster_jpeg2000_pool *pool;
  /* Copied at prepare. NULL and zero select all source components. */
  const uint32_t *band_indexes;
  size_t band_index_count;
} cugeo_raster_jpeg2000_prepare_options_v1;

typedef struct cugeo_raster_jpeg2000_selection_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t discard_levels;
  uint32_t has_window;
  uint64_t window_x;
  uint64_t window_y;
  uint64_t window_width;
  uint64_t window_height;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_selection_v1;

typedef struct cugeo_raster_jpeg2000_prepare_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t schema_version;
  uint32_t parser;
  uint32_t container;
  uint32_t metadata_authority;
  uint32_t codec;
  uint32_t backend_policy;
  uint32_t first_rejection;
  uint32_t fallback;
  uint32_t source_components;
  uint32_t source_precision;
  uint32_t source_dtype;
  uint32_t resolution_levels;
  uint32_t requested_device_scratch_kind;
  uint32_t requested_pinned_scratch_kind;
  uintptr_t context;
  uintptr_t stream;
  uint64_t source_x_origin;
  uint64_t source_y_origin;
  uint64_t source_x_limit;
  uint64_t source_y_limit;
  uint64_t source_width;
  uint64_t source_height;
  uint64_t requested_device_scratch_capacity_bytes;
  uint64_t requested_pinned_scratch_capacity_bytes;
  uint64_t source_file_bytes;
  uint64_t storage_read_bytes;
  uint64_t retained_compressed_bytes;
  uint64_t compressed_host_allocation_calls;
  uint64_t cugeo_raster_retained_host_bytes;
  uint64_t preparation_duration_ns;
  uint64_t known_flags;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_prepare_receipt_v1;

typedef struct cugeo_raster_jpeg2000_execution_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend_policy;
  uint32_t first_rejection;
  uint32_t fallback;
  uint32_t device_completion;
  uint32_t discard_levels;
  uint32_t reserved0;
  uint64_t resolution_x_origin;
  uint64_t resolution_y_origin;
  uint64_t resolution_x_limit;
  uint64_t resolution_y_limit;
  uint64_t resolution_width;
  uint64_t resolution_height;
  uint64_t source_window_x;
  uint64_t source_window_y;
  uint64_t source_window_width;
  uint64_t source_window_height;
  uint64_t logical_output_bytes;
  uint64_t addressed_output_bytes;
  uint64_t caller_output_capacity_bytes;
  uint64_t cugeo_raster_output_allocation_calls;
  uint64_t device_scratch_capacity_bytes;
  uint64_t device_scratch_high_water_bytes;
  uint64_t device_scratch_allocation_calls;
  uint64_t pinned_scratch_capacity_bytes;
  uint64_t pinned_scratch_high_water_bytes;
  uint64_t pinned_scratch_allocation_calls;
  uint64_t foreign_device_capacity_bytes;
  uint64_t foreign_device_high_water_bytes;
  uint64_t foreign_pinned_capacity_bytes;
  uint64_t foreign_pinned_high_water_bytes;
  uint64_t compressed_h2d_bytes;
  uint64_t d2h_bytes;
  uint64_t d2d_bytes;
  uint64_t conversion_bytes;
  uint64_t intermediate_bytes;
  uint64_t band_map_upload_bytes;
  uint64_t host_controller_wait_ns;
  uint64_t host_submission_ns;
  uint32_t raw_processing_status;
  uint32_t reserved1;
  uint64_t known_flags;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_execution_receipt_v1;

/* Resources supply explicit positive byte and record capacities. The borrowed
 * context must outlive every pool, pending operation and resource user.
 * No source, stream, decoder or backing allocation is required at creation. */
typedef struct cugeo_raster_jpeg2000_pool_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t context;
  const cugeo_raster_memory_resource *device_resource;
  const cugeo_raster_memory_resource *pinned_resource;
  const cugeo_raster_memory_admission *admission;
  uint32_t decoder_lanes;
  uint32_t reserved0;
  uint64_t arena_capacity_bytes;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_pool_options_v1;

typedef struct cugeo_raster_jpeg2000_pool_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_memory_resource_info_v1 device_resource;
  cugeo_raster_memory_resource_info_v1 pinned_resource;
  uint32_t decoder_lanes;
  uint32_t lane_ceiling; /* per bank; two banks share the resource limits */
  uint32_t warmed_lanes; /* committed capacity per bank, not total native slots */
  uint32_t state_capacity;
  uint32_t warmed_states;
  uint32_t leased_states;
  uint32_t pending_banks;
  uint32_t shutdown;
  uint32_t reserved0;
  uint64_t admission_capacity_bytes; /* Zero means no configured admission owner. */
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_pool_info_v1;

/* Uniform-window batch read into one caller-owned rank-4 CUDA allocation.
 * BIP and BSQ require packed pixels. Rows, BSQ bands, and requests may
 * have padding. */
/* Scratch capacities bound aggregate codec allocations in both banks.
 * Arena capacity includes both banks and excludes codec scratch/mappings.
 * native_capacity_bytes bounds tracked/requested device bytes: both banks'
 * retained arenas, mappings and callback-observed codec scratch, including
 * replacement overlap. Zero inherits the selected pool's finite cap. Caller output,
 * compressed/pinned host storage and unknown foreign/runtime memory are excluded.
 * Automatic lanes are capped by useful decode units; capped calls may reduce
 * lanes or use independent GPU ROIs. An impossible schedule returns RESOURCE_LIMIT
 * before any allocation exceeds the cap. A cap cannot change with pending work.
 * With a configured resource pair, zero/unknown inherits its finite caps and any
 * explicit native/scratch cap must match its provider. Automatic lanes inherit
 * the configured policy. Arena capacity remains a geometry bound. */
typedef struct cugeo_raster_jpeg2000_batch_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t context;
  uintptr_t stream;
  uint64_t max_compressed_bytes;
  uint32_t device_scratch_kind;
  uint32_t pinned_scratch_kind;
  uint32_t decoder_lanes; /* zero selects the native policy, currently <= 8 */
  uint32_t reserved0;
  uint64_t device_scratch_capacity_bytes;
  uint64_t pinned_scratch_capacity_bytes;
  uint64_t arena_capacity_bytes; /* zero means no caller-imposed arena cap */
  uint64_t native_capacity_bytes;
  /* Optional one-based indexes borrowed for this call. Null with zero selects all.
   * Indexes are in 1..components, preserve order and repeats, and have one entry
   * per output band. An empty or invalid selection returns INVALID_ARGUMENT. */
  const uint32_t *band_indexes;
  size_t band_index_count;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_batch_options_v1;

typedef struct cugeo_raster_jpeg2000_batch_output_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t dtype; /* cugeo_raster_native_sample_type; independent of source dtype */
  uint32_t layout;
  void *data;
  uint64_t request_count;
  uint64_t width;
  uint64_t height;
  uint64_t bands;
  uint64_t batch_stride_bytes;
  uint64_t row_stride_bytes;
  uint64_t pixel_stride_bytes;
  uint64_t band_stride_bytes;
  uint64_t extent_bytes;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_batch_output_v1;

typedef struct cugeo_raster_jpeg2000_batch_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t schema_version;
  uint32_t route;
  uint32_t decoder_lanes;
  uint32_t wave_count;
  uint32_t blocking_wait_count;
  uint32_t fallback;
  uint64_t request_count;
  uint64_t decode_count;
  uint64_t reused_request_count;
  uint64_t arena_bytes;
  uint64_t output_bytes;
  uint64_t device_to_device_bytes;
  uint64_t host_to_device_bytes;
  uint64_t retained_compressed_bytes;
  uint64_t storage_read_bytes;
  uint64_t device_scratch_high_water_bytes;
  uint64_t pinned_scratch_high_water_bytes;
  uint64_t duration_ns;
  uint64_t known_flags;
  uint64_t reserved[4];
  uint32_t decoder_reused;
  uint32_t lanes_reused;
  uint64_t device_allocation_calls;
  uint64_t pinned_allocation_calls;
  /* With a configured pair these counters are shared provider-cumulative facts,
   * including arenas/maps and other users; otherwise they cover the source pool.
   * Aggregate effective cap (zero means uncapped), retained requested bytes
   * at completion, and peak charged requested bytes over this pool's lifetime.
   * These include arena, both mappings and observed device scratch. They do
   * not measure total physical residency or unknown foreign/runtime memory. */
  uint64_t native_capacity_bytes;
  uint64_t native_retained_bytes;
  uint64_t native_peak_bytes;
  uint64_t mapping_bytes; /* both banks' retained device mappings at completion */
  uint64_t conversion_bytes; /* destination bytes written with sample conversion */
  uint64_t requested_bytes; /* logical output bytes requested by the operation */
  uint64_t decoded_bytes; /* logical bytes at the source dtype across decoder invocations and retries */
} cugeo_raster_jpeg2000_batch_receipt_v1;

/* Synchronous batched nvCOMP Deflate read of tiled little-endian UInt16 C1
 * TIFF windows into caller-owned native UInt8, UInt16, Int16, Int32, Float32
 * or Float64 CUDA rasters. Read conversion saturates integer destinations,
 * rounds half ties away from zero and maps NaN to integer zero; floating
 * conversion rounds to nearest ties to even. Identity preserves sample bits.
 * Requires the nvcomp build feature. Each call returns after device completion.
 * Every tile's zlib header, nvCOMP status, decompressed size, and Adler-32 are verified before
 * any destination byte is written; failed requests leave their destination
 * unchanged and report a nonzero status. */
typedef enum cugeo_raster_deflate_tiff_status_v1 {
  CUGEO_RASTER_DEFLATE_TIFF_STATUS_COMPLETED = 0,
  CUGEO_RASTER_DEFLATE_TIFF_STATUS_ZLIB_HEADER_INVALID = 1,
  CUGEO_RASTER_DEFLATE_TIFF_STATUS_DECOMPRESS_FAILED = 2,
  CUGEO_RASTER_DEFLATE_TIFF_STATUS_SIZE_MISMATCH = 3,
  CUGEO_RASTER_DEFLATE_TIFF_STATUS_CHECKSUM_MISMATCH = 4,
  CUGEO_RASTER_DEFLATE_TIFF_STATUS_STREAM_TOO_SHORT = 5
} cugeo_raster_deflate_tiff_status_v1;

#define CUGEO_RASTER_DEFLATE_TIFF_LIMIT_PINNED 1u
#define CUGEO_RASTER_DEFLATE_TIFF_LIMIT_DEVICE 2u

/* device_resource and pinned_resource are optional. A non-null resource must
 * be open, have CUDA-device or pinned-host residency respectively, be bound to
 * the current context and its device, and guarantee 256-byte (device) or 64-byte
 * (pinned) alignment. The reader and each pending batch retain it until the
 * reader and its last batch are released, by which time its frees have
 * completed; all of that residency's scratch is allocated from it. A null
 * resource leaves that residency on cudaMalloc or cudaHostAlloc. A submission
 * whose scratch a resource cannot hold fails with CUGEO_RASTER_RESOURCE_LIMIT
 * before any read or write. The caller keeps the selected stream valid in
 * the current context until the reader and its last batch are released. */
typedef struct cugeo_raster_deflate_tiff_reader_options_v1 {
  uint32_t abi_size;
  uint32_t flags; /* CUGEO_RASTER_DEFLATE_TIFF_LIMIT_* bits enable the caps below */
  uintptr_t stream;
  uint64_t max_pinned_bytes;
  uint64_t max_device_bytes;
  uint32_t host_threads; /* zero reads compressed tiles on one thread */
  uint32_t reserved0;
  const cugeo_raster_memory_resource *device_resource;
  const cugeo_raster_memory_resource *pinned_resource;
  uint64_t reserved[4];
} cugeo_raster_deflate_tiff_reader_options_v1;

typedef struct cugeo_raster_deflate_tiff_request_v1 {
  uint32_t abi_size;
  uint32_t flags;
  const cugeo_raster_raster_source *dataset;
  uint64_t image_index;
  cugeo_raster_window window;
  cugeo_raster_native_raster_v1 destination;
  uint64_t reserved[2];
} cugeo_raster_deflate_tiff_request_v1;

typedef struct cugeo_raster_deflate_tiff_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t status;
  uint32_t failed_tile_count;
  uint64_t first_failed_tile; /* UINT64_MAX when no tile failed */
  int32_t nvcomp_status;
  uint32_t has_nvcomp_status;
  uint64_t reserved[2];
} cugeo_raster_deflate_tiff_result_v1;

typedef struct cugeo_raster_deflate_tiff_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_count;
  uint64_t failed_request_count;
  uint64_t tile_count;
  uint64_t failed_tile_count;
  uint64_t piece_count;
  uint64_t storage_read_bytes;
  uint64_t host_to_device_bytes;
  uint64_t device_to_host_bytes;
  uint64_t decompressed_bytes;
  uint64_t output_bytes;
  uint64_t conversion_bytes;
  uint64_t pinned_capacity_bytes;
  uint64_t device_capacity_bytes;
  uint64_t nvcomp_temp_bytes;
  uint64_t host_read_ns;
  uint64_t host_prepare_ns;
  uint64_t device_ns;
  uint64_t total_ns;
  uint64_t bank_index;
  uint64_t bank_reused;
  uint64_t device_allocation_calls;
  uint64_t pinned_allocation_calls;
  /* Each *_known is 1 when the reader has that resource; its info is the
   * resource ledger when completion was first observed, else all zeros. */
  uint32_t device_resource_known;
  uint32_t pinned_resource_known;
  cugeo_raster_memory_resource_info_v1 device_resource;
  cugeo_raster_memory_resource_info_v1 pinned_resource;
  uint64_t reserved[4];
} cugeo_raster_deflate_tiff_receipt_v1;

typedef struct cugeo_raster_jpeg2000_window_options {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_jpeg2000_prepare_options_v1 decoder;
  cugeo_raster_read_geometry_request geometry;
  uint32_t interpolation;
  uint32_t discard_levels;
  uint32_t has_source_nodata;
  uint32_t reserved;
  double source_nodata;
  /* Optional one-based destination indexes copied at preparation. */
  const uint32_t *band_indexes;
  size_t band_index_count;
} cugeo_raster_jpeg2000_window_options;

/* Select from the existing codestream ladder using effective source spans and
 * actual output dimensions, with the strict 1.2 oversampling threshold. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_auto_discard_level(
    double source_width, double source_height, size_t output_width, size_t output_height,
    uint32_t resolution_levels, uint32_t *selected, cugeo_raster_error *error);

typedef struct cugeo_raster_read_sample_values {
  uint32_t abi_size;
  uint32_t has_source_nodata;
  double source_nodata;
  double output_fill;
} cugeo_raster_read_sample_values;

/* Convert a selected image's scalar nodata declaration for native sampling
 * and omitted fill. sample_type uses cugeo_raster_sample_type values. This
 * does not apply nodata to ordinary nearest reads or produce a mask. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_normalize_read_sample_values(
    uint32_t sample_type, uint32_t has_nodata, double declaration,
    cugeo_raster_read_sample_values *output, cugeo_raster_error *error);

/* The original normalized geometry and actual selected-grid sampling map.
 * has_geometry is zero for an arbitrary affine operation. Source dimensions
 * describe the physical selected grid, independently of the decoded ROI. */
typedef struct cugeo_raster_read_sampling_grid {
  uint32_t abi_size;
  uint32_t has_geometry;
  cugeo_raster_read_geometry geometry;
  size_t source_width;
  size_t source_height;
  double destination_to_source[6];
  uint32_t interpolation;
  uint32_t reserved;
} cugeo_raster_read_sampling_grid;

/* Direct nvJPEG2000 decode plus affine-v1 sampling. The transform maps
 * destination pixel-corner coordinates into full-resolution source-local
 * coordinates. discard_levels rescales that map into the selected-resolution
 * grid. Native resolution decodes the conservative affine source ROI;
 * reduced resolution decodes its complete selected grid. */
typedef struct cugeo_raster_jpeg2000_affine_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_jpeg2000_prepare_options_v1 decoder;
  cugeo_raster_warp_options warp;
  uint32_t discard_levels;
  uint32_t reserved0;
  uint64_t reserved[4];
  /* Optional one-based destination indexes copied at preparation. Sampling
   * uses all source bands. decoder.band_indexes and its count must be zero. */
  const uint32_t *band_indexes;
  size_t band_index_count;
} cugeo_raster_jpeg2000_affine_options_v1;

typedef struct cugeo_raster_decode_sampling_io {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_raster decode_scratch;
  cugeo_raster_raster destination;
  uint8_t *status;
  size_t status_bytes;
  uint8_t *destination_validity;
  size_t destination_validity_bytes;
  uint64_t reserved[4];
  /* Caller-owned packed full-band intermediate retained through execution close.
   * Both fields must be zero when preparation requires no sampled scratch. */
  void *sampled_scratch;
  size_t sampled_scratch_bytes;
} cugeo_raster_decode_sampling_io;

/* Known requested native payloads for one scalar binding/execution. Sampling
 * plan identities permit deduplication. Outside windows reserve no C++ decode
 * record. Shared decoder-pool state, allocator/provider internals,
 * reference-count control blocks, source metadata
 * and opaque SDK/CUDA event storage remain excluded. These are requested-byte
 * charges, not a measurement of total heap/SDK allocation or process memory.
 * Initialize abi_size; flags must be zero. Query performs no CUDA/SDK work. */
typedef struct cugeo_raster_nvtiff_record_cost {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t prepared_identity;
  uintptr_t sampling_plan_identity;
  uint64_t prepared_bytes;
  uint64_t sampling_plan_bytes;
  uint64_t execution_bytes;
} cugeo_raster_nvtiff_record_cost;

/* Native scalar sampling facts. The scratch descriptor specifies caller-owned
 * pitched BIP storage; a zero extent means no decode. Foreign codec allocations
 * and transfers remain unknown. Geometry and coverage do not depend on fill. */
typedef struct cugeo_raster_nvtiff_window_receipt {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t completion;
  uint32_t reserved0;
  cugeo_raster_read_sampling_grid sampling;
  cugeo_raster_raster scratch;
  size_t decode_window[4];
  uintptr_t context;
  uintptr_t stream;
  uint32_t decode_required;
  uint32_t has_compute;
  cugeo_raster_compute_receipt_v1 compute;
  uint64_t destination_capacity_bytes;
  uint64_t status_capacity_bytes;
  uint64_t public_wait_count;
  uint64_t reserved[4];
} cugeo_raster_nvtiff_window_receipt;

typedef struct cugeo_raster_jpeg2000_affine_prepare_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t decode_required;
  uint32_t discard_levels;
  /* Legacy cudaMalloc/cudaHostAlloc paths may block the caller; cudaMalloc or
   * cudaFree may additionally impose device-wide synchronization. */
  uint32_t allocator_calls_may_block_host;
  uint32_t allocator_calls_may_synchronize_device;
  cugeo_raster_jpeg2000_prepare_receipt_v1 decoder;
  /* data is always NULL; the remaining raster fields are the exact minimum
   * caller-owned decode scratch schema. */
  cugeo_raster_raster scratch;
  /* Exact packed sampled scratch schema, or zeroed when selection is identity. */
  cugeo_raster_raster sampled_scratch;
  cugeo_raster_read_sampling_grid sampling;
  /* Executed local rectangle in global destination pixel indices. */
  cugeo_raster_window destination_window;
  uint64_t reserved[4];
} cugeo_raster_jpeg2000_affine_prepare_receipt_v1;

typedef struct cugeo_raster_jpeg2000_affine_execution_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t completion;
  uint32_t fallback;
  uint32_t decode_required;
  uint32_t discard_levels;
  /* Same legacy allocator caveats as the preparation receipt. */
  uint32_t allocator_calls_may_block_host;
  uint32_t allocator_calls_may_synchronize_device;
  cugeo_raster_jpeg2000_execution_receipt_v1 decoder;
  cugeo_raster_compute_receipt_v1 compute;
  uint64_t decode_scratch_capacity_bytes;
  uint64_t destination_capacity_bytes;
  uint64_t status_capacity_bytes;
  uint64_t destination_validity_capacity_bytes;
  uint64_t decoded_pixel_host_round_trip_bytes;
  uint64_t public_wait_count;
  cugeo_raster_read_sampling_grid sampling;
  /* Executed local rectangle in global destination pixel indices. */
  cugeo_raster_window destination_window;
  uint64_t reserved[4];
  uint64_t sampled_scratch_capacity_bytes;
  uint64_t band_map_upload_bytes;
  uint64_t gather_bytes;
} cugeo_raster_jpeg2000_affine_execution_receipt_v1;

typedef struct cugeo_raster_read_plan_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t executable;
  uint32_t backend;
  uint32_t output_residency;
  /* cugeo_raster_block_layout: physical TIFF tiles or strips. */
  uint32_t storage_layout;
  uint32_t compression;
  uint32_t io_strategy;
  /* cugeo_raster_layout_class: caller-facing logical sample layout assumption. */
  uint32_t destination_layout;
  uint32_t conversions;
  uint64_t image_index;
  cugeo_raster_window_v1 window;
  uint32_t sample_type;
  uint32_t has_decoded_bytes;
  uint32_t has_read_amplification;
  uint32_t destination_layout_detail;
  uint64_t block_width;
  uint64_t block_height;
  uint64_t selected_chunks;
  uint64_t selected_bytes;
  uint64_t decoded_bytes;
  uint64_t temporary_bytes;
  uint64_t cached_selected_chunks;
  uint64_t chunk_cache_capacity_bytes;
  uint64_t chunk_cache_resident_bytes;
  uint64_t chunk_cache_high_water_bytes;
  /* Exact execution peak of transient allocations plus retained cache bytes;
   * caller-owned destination storage is excluded. */
  uint64_t working_memory_high_water_bytes;
  double read_amplification;
  uint64_t unsupported_reason_bytes;
  uint64_t reserved[4];
} cugeo_raster_read_plan_v1;

/* Immutable same-dataset read-many contract. Specifications contain no data
 * pointer, so a plan can be reused with different caller allocations that
 * have the same logical shape, native sample type, residency, and strides.
 * minimum_extent_bytes must be the exact addressed extent implied by the
 * shape/strides/sample type. All counts and capacities are uint64_t to avoid
 * truncating realistic BigTIFF workloads; implementations reject values that
 * cannot be represented safely on the local LP64 target. */
typedef struct cugeo_raster_read_policy_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t backend;
  uint32_t allow_sub_batches;
  /* Zero selects min(8, native available parallelism); explicit values are
   * restricted to 1..8. */
  uint32_t max_workers;
  uint32_t reserved0;
  uint64_t memory_budget_bytes;
  uint64_t reserved[4];
} cugeo_raster_read_policy_v1;

typedef struct cugeo_raster_read_request_spec_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_id;
  uint64_t image_index;
  cugeo_raster_window_v1 window;
  uint32_t destination_sample_type;
  uint32_t destination_residency;
  uint64_t destination_width;
  uint64_t destination_height;
  uint64_t destination_bands;
  uint64_t destination_row_stride_bytes;
  uint64_t destination_pixel_stride_bytes;
  uint64_t destination_band_stride_bytes;
  uint64_t minimum_extent_bytes;
  uint64_t reserved[4];
} cugeo_raster_read_request_spec_v1;

typedef struct cugeo_raster_read_request_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_id;
  uint64_t image_index;
  cugeo_raster_window_v1 window;
  cugeo_raster_native_raster_v1 destination;
  uint64_t reserved[4];
} cugeo_raster_read_request_v1;

typedef struct cugeo_raster_read_batch_plan_info_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t plan_id;
  uint64_t request_count;
  uint32_t backend_policy;
  uint32_t planned_backend;
  uint32_t planned_io_strategy;
  uint32_t allow_sub_batches;
  uint32_t max_workers;
  uint32_t worker_count;
  /* Total requested-capacity ceiling for all plan-retained host resources.
   * Dataset-owned cache capacity is reported separately and excluded. */
  uint64_t memory_budget_bytes;
  uint64_t payload_arena_required_bytes;
  uint64_t payload_arena_alignment_bytes;
  uint64_t peak_encoded_staging_bytes;
  uint64_t peak_endian_conversion_scratch_bytes;
  uint64_t schedule_bytes;
  uint64_t workspace_io_scratch_bytes;
  uint64_t worker_stack_count;
  uint64_t worker_stack_bytes;
  uint64_t worker_queue_requested_bytes;
  uint64_t worker_queue_capacity;
  uint64_t total_retained_host_requested_bytes;
  uint64_t retained_allocation_count;
  uint32_t retained_heap_memory_resource;
  uint32_t worker_stack_memory_resource;
  /* Boolean fields below are always zero or one. */
  uint32_t requested_byte_accounting_is_exact;
  uint32_t allocator_bytes_are_exact;
  uint32_t allocator_bytes_are_measured;
  uint32_t reserved_memory0;
  uint64_t chunk_cache_capacity_bytes;
  uint64_t chunk_cache_resident_bytes;
  uint64_t chunk_cache_high_water_bytes;
  uint64_t device_bytes;
  uint64_t pinned_host_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t codec_scratch_bytes;
  uint64_t planned_subbatch_count;
  uint64_t unique_blocks;
  uint64_t duplicate_blocks;
  uint64_t requested_bytes;
  uint64_t stored_bytes;
  uint64_t decoded_bytes;
  uint64_t output_bytes;
  uint64_t conversion_bytes;
  uint64_t minimum_required_bytes;
  uint64_t peak_planned_live_bytes;
  uint32_t has_read_amplification;
  uint32_t reserved1;
  double read_amplification;
  uint64_t reserved[4];
} cugeo_raster_read_batch_plan_info_v1;

/* Additive planning decision view. `output_bytes` is aggregate logical caller
 * output, while `candidate_jobs` is the pre-resource cap on independently
 * schedulable storage/scatter work. The automatic threshold is descriptive,
 * not caller-owned capacity. */
typedef struct cugeo_raster_read_worker_decision_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t selection;
  uint32_t worker_count;
  uint64_t output_bytes;
  uint64_t automatic_threshold_bytes;
  uint64_t candidate_jobs;
  uint64_t reserved[4];
} cugeo_raster_read_worker_decision_v1;

typedef struct cugeo_raster_read_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t request_id;
  uint32_t status;
  uint32_t actual_backend;
  uint32_t actual_io_strategy;
  uint32_t reserved0;
  uint64_t selected_blocks;
  uint64_t requested_bytes;
  uint64_t stored_bytes;
  uint64_t decoded_bytes;
  uint64_t output_bytes;
  uint64_t conversion_bytes;
  uint64_t reserved[4];
} cugeo_raster_read_result_v1;

typedef struct cugeo_raster_read_batch_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t plan_id;
  uint32_t completion;
  uint32_t actual_backend;
  uint32_t actual_io_strategy;
  uint32_t worker_count;
  uint64_t request_count;
  uint64_t completed_requests;
  uint64_t completed_prefix;
  uint64_t cancelled_requests;
  uint64_t failed_requests;
  uint64_t system_calls;
  uint64_t storage_read_time_ns;
  uint64_t decode_endian_predictor_time_ns;
  uint64_t scatter_conversion_time_ns;
  uint64_t unique_blocks;
  uint64_t duplicate_blocks;
  uint64_t requested_bytes;
  uint64_t stored_bytes;
  uint64_t decoded_bytes;
  uint64_t output_bytes;
  uint64_t conversion_bytes;
  uint64_t cache_hits;
  uint64_t subbatch_count;
  uint64_t peak_planned_live_bytes;
  uint64_t active_payload_high_water_bytes;
  uint64_t transient_host_high_water_bytes;
  uint64_t retained_plan_requested_bytes;
  uint64_t execution_allocation_count;
  uint64_t execution_allocation_bytes;
  uint32_t execution_memory_resource;
  /* Boolean fields below are always zero or one. */
  uint32_t execution_requested_byte_accounting_is_exact;
  uint32_t execution_allocator_bytes_are_exact;
  uint32_t execution_allocator_bytes_are_measured;
  uint64_t physical_storage_range_count;
  uint64_t device_bytes;
  uint64_t pinned_host_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t codec_scratch_bytes;
  /* Absent only when requested_bytes is zero. The value is zero whenever
   * has_read_amplification is zero. */
  uint32_t has_read_amplification;
  uint32_t reserved1;
  double read_amplification;
  uint64_t reserved[4];
} cugeo_raster_read_batch_receipt_v1;

/* Host scalar read facts. Geometry uses selected-image pixel-corner
 * coordinates; decode_window is present only when has_decode is one. Staging
 * bounds the whole decoded backing and resolved-mask work, including temporary
 * mask decode storage; selection_bytes counts the retained band
 * map. Both exclude the caller's output. completion uses read_batch_completion
 * values. Cancellation/failure receipts retain decode facts without claiming
 * completed sampling. All flags/reserved fields must be zero on entry. */
typedef struct cugeo_raster_scalar_read_receipt {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_read_geometry geometry;
  cugeo_raster_window decode_window;
  uint32_t has_decode;
  uint32_t sampling_executed;
  uint32_t completion;
  uint32_t executed_interpolation;
  uint64_t staging_bytes;
  uint64_t selection_bytes;
  /* Logical output payload at destination sample size. */
  uint64_t output_bytes;
  cugeo_raster_read_batch_receipt_v1 decode;
  uint64_t reserved[2];
} cugeo_raster_scalar_read_receipt;

/* Synchronous TIFF sampling into six-type native caller-owned positive strides.
 * Source-typed sampling precedes saturating storage conversion; float/integer
 * ties round away from zero. Explicit fill converts directly to destination.
 * Indexes are one-based and preserve order/repetition; NULL with count zero
 * selects all bands. The request uses finite selected-image geometry. Native
 * integer storage reads retain their separate checked interface. Callers own
 * disjoint writable samples and no input/output overlap. Invalid arguments,
 * missing capabilities and resource limits return their distinct native codes
 * before output writes. Decode failure/cancellation returns IO_ERROR with
 * a typed partial receipt and leaves destination samples unchanged. Dataset,
 * destination, policy and receipt are required; cancellation is optional.
 * The host call borrows input records/output storage until return. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_read_window_host(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    const uint32_t *indexes, uint64_t index_count,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_read_policy_v1 *policy,
    const cugeo_raster_read_batch_cancellation *cancellation,
    cugeo_raster_scalar_read_receipt *receipt, cugeo_raster_error *error);

/* Opens a replacement source and sidecar snapshot using the captured path.
 * output is NULL on failure. Old handles/plans retain their established files.
 * Release the returned handle with dataset_release_v1 or its fallible close. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_reopen(
    const cugeo_raster_raster_source *dataset, cugeo_raster_raster_source **output,
    cugeo_raster_error *error);

/* Converts a raw declaration to effective source-domain nodata and padding.
 * has_nodata is boolean; output pointers are required, borrowed until return.
 * No effective nodata produces has_effective=0, effective=0 and padding=0. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_normalize_nodata(
    uint32_t sample_type, uint32_t has_nodata, double declaration,
    uint32_t *has_effective, double *effective, double *padding, cugeo_raster_error *error);

typedef enum cugeo_raster_mask_source_kind {
  CUGEO_RASTER_MASK_ALL_VALID = 0,
  CUGEO_RASTER_MASK_NODATA = 1,
  CUGEO_RASTER_MASK_ALPHA = 2,
  CUGEO_RASTER_MASK_INTERNAL = 3,
  CUGEO_RASTER_MASK_EXTERNAL = 4
} cugeo_raster_mask_source_kind;

/* Detached source facts. Storage indexes are zero-based, identifying this
 * dataset except for EXTERNAL, which identifies its retained sidecar.
 * mask_flags uses the GDAL mask bits 1/2/4/8; nodata is source-domain effective
 * nodata, independent of the raw declaration. Zero flags is a per-band mask. */
typedef struct cugeo_raster_mask_source {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t kind;
  uint32_t mask_flags;
  uint64_t storage_image;
  uint64_t storage_band;
  uint32_t has_nodata;
  uint32_t reserved0;
  double nodata;
} cugeo_raster_mask_source;

/* Zero-based JPEG2000 source band; no CUDA initialization or pixel decode.
 * Facts use source-open-time native/PAM/sidecar inspection and retained SAFE
 * nodata association. Alpha, sidecar validity and uninspected metadata return
 * UNSUPPORTED. Output requires abi_size and zero flags/reserved0. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_mask_source(
    const cugeo_raster_jpeg2000_source *source, uint64_t band,
    cugeo_raster_mask_source *output, cugeo_raster_error *error);

/* Inspects one zero-based band's resolved source without pixel decode or CUDA.
 * output requires abi_size and zero flags/reserved0. Borrow lasts until return. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_mask_source(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    uint64_t band_index, cugeo_raster_mask_source *output, cugeo_raster_error *error);

/* Admits the host mask read below without reading pixel payloads or writing
 * destination. Uses the executor's source/profile, geometry and workspace
 * admission, including its serial portable read plan. Only policy's memory
 * budget controls execution; other policy fields remain validated. All temporary
 * admission resources and borrows end on return. No resources are reserved for
 * a later read: allocation or storage failures can still occur during execution.
 * Arguments and refusal codes match cugeo_raster_dataset_read_masks_host. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_masks_host_admit(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    const uint32_t *indexes, uint64_t index_count, uint32_t dataset_mask,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_read_policy_v1 *policy,
    const cugeo_raster_read_batch_cancellation *cancellation, cugeo_raster_error *error);

/* Synchronous nearest uint8 masks. One-based ordered/repeated indexes select
 * band masks; NULL/count zero selects all. dataset_mask=1 requires NULL/count
 * zero and a one-band destination, combines after sampling, and preserves
 * shared alpha bytes. Dataset/destination/geometry/policy are required; all
 * borrows end on return. Preflight and storage failures leave output unchanged.
 * Non-nearest returns UNSUPPORTED; resource exhaustion returns RESOURCE_LIMIT.
 * Short destination extents return BUFFER_ERROR. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_read_masks_host(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    const uint32_t *indexes, uint64_t index_count, uint32_t dataset_mask,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_read_policy_v1 *policy,
    const cugeo_raster_read_batch_cancellation *cancellation, cugeo_raster_error *error);

/* Detached native storage grid. source_window is present only when has_source=1.
 * Scale maps selected-image corners to storage corners. This record proves no
 * decoder eligibility. Every nested record has its exact ABI header. */
typedef struct cugeo_raster_mask_grid {
  uint32_t abi_size;
  uint32_t flags;
  size_t width;
  size_t height;
  double scale[2];
  uint32_t has_source;
  uint32_t reserved0;
  cugeo_raster_window source_window;
} cugeo_raster_mask_grid;

/* Native output-to-selected-grid map and half-open physical bounds in that
 * frame. Copy exact fractional phase/bounds from the native format plan;
 * bounds are left,top,right,bottom in pixel-corner coordinates. has_source
 * is planned coverage presence and matches mask_grid.has_source. Storage ROI
 * and selected-to-storage scale remain in mask_grid. destination_origin is the
 * global destination [column,row] index of the local output. Evaluate the
 * unchanged map at origin+local index+0.5; do not translate its coefficients.
 * Nonempty origin+local extent must fit exact binary64 half-integer centers. */
typedef struct cugeo_raster_mask_sampling_grid {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t has_source;
  uint32_t reserved0;
  size_t image_width;
  size_t image_height;
  size_t output_height;
  size_t output_width;
  size_t destination_origin[2];
  double destination_to_source[6];
  double physical_bounds[4];
} cugeo_raster_mask_sampling_grid;

typedef struct cugeo_raster_mask_sample_spec {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_mask_source source;
  cugeo_raster_mask_grid grid;
  cugeo_raster_mask_sampling_grid sampling;
} cugeo_raster_mask_sample_spec;

/* Finishing consumes already sampled native pixels and independent uint8 masks.
 * mode0 preserves each selected sample; mode1 fills only that selected mask's
 * zero samples; mode2 fills only zero physical coverage. indexes is one-based,
 * ordered/repeated (null/count0 selects all). masks has one shared band or one
 * per selected output; coverage has one band. fills is one scalar or one per
 * original source band, converted directly to destination dtype, and is empty for mode0. Native
 * format owners resolve geometry, precedence and omitted fills. No resampling,
 * or validity inference from value equality occurs. All six native source and
 * destination types use the native read conversion rules: saturating integer
 * conversion, half ties away from zero, NaN-to-integer zero; floating conversion
 * rounds to nearest ties to even. Identity preserves unfilled sample bits.
 * Parameter arrays are copied during the call. flags/reserved0 must be zero. */
typedef struct cugeo_raster_mask_pixel_finish_spec {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t mode;
  uint32_t reserved0;
  const uint32_t *indexes;
  uint64_t index_count;
  const double *fills;
  uint64_t fill_count;
} cugeo_raster_mask_pixel_finish_spec;

/* context is current; stream may name the caller's default stream. The caller
 * charges each complete retained device backing once, not each view's forward
 * span. Views may share a backing; writable samples must remain disjoint from
 * inputs and other writes. The union of declared forward address spans must
 * fit the supplied total; overlap contributes once and disjoint spans add.
 * backing discovery and the complete distinct-backing sum belong to the caller.
 * memory_budget_bytes covers those backings and requested native host records.
 * This compute boundary allocates no device buffers or decoded host staging. */
typedef struct cugeo_raster_mask_cuda_options {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t context;
  uintptr_t stream;
  size_t memory_budget_bytes;
  size_t retained_device_bytes;
} cugeo_raster_mask_cuda_options;

/* File-open/metadata discovery and foreign CUDA event/driver
 * allocations are excluded. Storage, decode and transfer bytes are zero for
 * compute-only operations; decoded input backings are charged in retained_device_bytes.
 * operation: 0 sample, 1 OR, 2 unpack, 3 all-valid read, 4 pixel finishing, 5 pack,
 * 6 native mask storage. Storage reads/transfers/allocations are actual issued
 * counts for operation 6; storage_image is valid iff has_storage_image is 1.
 * host_waits counts explicit event waits, including fallible close. */
typedef struct cugeo_raster_mask_cuda_receipt {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t operation;
  uint32_t device_complete;
  uint64_t output_bytes;
  uint64_t output_extent_bytes;
  uint64_t retained_device_bytes;
  uint64_t retained_host_bytes;
  uint64_t kernel_launches;
  uint64_t host_waits;
  uint64_t storage_read_bytes;
  uint64_t decoded_bytes;
  uint64_t host_to_device_bytes;
  uint64_t device_to_host_bytes;
  /* Resource-scoped cumulative issued host waits, including external clients.
   * Valid when pinned_host_bytes > 0; no resource is represented by zero bytes.
   * This is separate from this execution's own host_waits. */
  uint64_t pinned_resource_host_waits_total;
  uint64_t pinned_host_bytes;
  uint64_t retained_pinned_host_bytes;
  uint64_t storage_read_calls;
  uint64_t device_to_device_bytes;
  uint64_t device_scratch_bytes;
  uint64_t allocation_count;
  uint64_t storage_image;
  uint32_t has_storage_image;
  uint32_t reserved0;
  uintptr_t context;
  uintptr_t stream;
} cugeo_raster_mask_cuda_receipt;

typedef struct cugeo_raster_mask_cuda_execution cugeo_raster_mask_cuda_execution;

/* Preflight source/geometry/selection and compiled CUDA capability without
 * context initialization, output allocation or device submission. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_masks_cuda_admit(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    const uint32_t *indexes, uint64_t index_count, uint32_t dataset_mask,
    const cugeo_raster_read_batch_cancellation *cancellation,
    size_t memory_budget_bytes, cugeo_raster_error *error);

/* One immutable native mask plan retains the original dataset/sidecar snapshot.
 * Indexes are one-based, ordered and repeated; NULL selects all bands. Dataset
 * masks require NULL indexes and use native dataset selection/precedence.
 * Planning uses the supplied host-record budget; no CUDA, codec state, decode
 * or output allocation. Metadata/source/control-block opaque costs are excluded.
 * Invalid arguments return INVALID_ARGUMENT; unsupported meaning returns
 * UNSUPPORTED; insufficient known record budget returns RESOURCE_LIMIT.
 * Creation clears output on failure. Close clears its slot and performs no CUDA;
 * submitted storage executions independently retain the same plan/source. */
typedef struct cugeo_raster_mask_plan cugeo_raster_mask_plan;
typedef enum cugeo_raster_mask_plan_projection {
  CUGEO_RASTER_MASK_PLAN_SOURCE = 0,
  CUGEO_RASTER_MASK_PLAN_COVERAGE = 1,
  CUGEO_RASTER_MASK_PLAN_SAMPLED_BYTE_RESULT = 2
} cugeo_raster_mask_plan_projection;

typedef enum cugeo_raster_mask_presentation {
  CUGEO_RASTER_MASK_BANDS = 0,
  CUGEO_RASTER_MASK_DATASET_DIRECT = 1,
  CUGEO_RASTER_MASK_DATASET_OR = 2
} cugeo_raster_mask_presentation;

typedef struct cugeo_raster_mask_plan_info {
  uint32_t abi_size;
  uint32_t flags;
  size_t selection_count;
  size_t retained_host_bytes;
  uint32_t presentation;
  uint32_t reserved0;
  cugeo_raster_read_geometry geometry;
} cugeo_raster_mask_plan_info;

typedef struct cugeo_raster_mask_storage_requirements {
  uint32_t abi_size;
  uint32_t flags;
  size_t device_bytes;
  size_t pinned_bytes;
  size_t retained_host_bytes;
} cugeo_raster_mask_storage_requirements;

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_prepare_mask_plan(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    const uint32_t *indexes, uint64_t index_count, uint32_t dataset_mask,
    const cugeo_raster_read_batch_cancellation *cancellation,
    size_t memory_budget_bytes, cugeo_raster_mask_plan **output, cugeo_raster_error *error);

/* Queries copy pointer-free facts without CUDA, decoding or replanning. Outputs
 * require abi_size and zero flags/reserved fields; output storage is caller-owned.
 * selected_position indexes the native selection, starting at zero; original_band
 * is zero-based in the selected image. Ordered repetitions remain repetitions.
 * projection SOURCE preserves resolved storage facts and the original map;
 * COVERAGE projects this same native ReadSampling independently of validity.
 * SAMPLED_BYTE_RESULT applies only to an actual submitted/completed native
 * external-NONE storage result: its logical device image/plane are 0, its
 * local grid/map are identity and its bytes (including 128) are preserved.
 * These derived image/plane fields are NOT physical TIFF metadata. Obtain that
 * association separately with SOURCE; original_band always identifies the
 * original selected image band. No original-source map is translated.
 * Empty results have no source, never fabricated data. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_plan_info_get(
    const cugeo_raster_mask_plan *plan, cugeo_raster_mask_plan_info *output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_plan_sample_spec(
    const cugeo_raster_mask_plan *plan, size_t selected_position, uint32_t projection,
    uint64_t *original_band, cugeo_raster_mask_sample_spec *output, cugeo_raster_error *error);

/* Inspect the existing native source classifier without CUDA, I/O or SDK state.
 * strategy: 0 generated, 1 decoded image samples, 2 native uncompressed bit unpack,
 * 3 native uncompressed external byte storage, 4 nvTIFF external byte storage.
 * This admits metadata capability, not runtime qualification. Missing backend or
 * unsupported profile returns UNSUPPORTED; failure clears strategy to zero. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_plan_admit_source(
    const cugeo_raster_mask_plan *plan, size_t selected_position,
    const cugeo_raster_read_batch_cancellation *cancellation, uint32_t *strategy,
    cugeo_raster_error *error);

/* Use the same validated native storage parameters as enqueue. No CUDA, I/O,
 * resource allocation or SDK state; bounded parameter vectors are prepared under
 * memory_budget_bytes. Output descriptor needs no live CUDA pointer for this
 * host query. retained_host_bytes includes this plan once, the actual C execution
 * body and vector capacities; device/pinned bytes are required staging payloads,
 * not whole allocation capacities. Whole distinct backings remain caller-declared.
 * Internal output is the native storage ROI; external byte output is the planned
 * sampled image grid. Native pointers/positive strides/layouts are validated. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_plan_storage_requirements(
    const cugeo_raster_mask_plan *plan, size_t selected_position,
    const cugeo_raster_native_raster_v1 *destination, size_t retained_device_bytes,
    size_t memory_budget_bytes, cugeo_raster_mask_storage_requirements *output,
    cugeo_raster_error *error);

/* Retains the same plan/source and caller-bound preallocated device/pinned
 * resources through completion/failed-close retry. Original source handles own
 * encoded reads; decoded data remains on device. The current context must match
 * options.context; prior producers precede options.stream, including default
 * stream zero. The caller retains output backing/context/stream through close.
 * Admission charges complete registered resource backings and known native bodies
 * before submission; no host decode, migration or runtime sample-alias check.
 * Unsupported profiles return UNSUPPORTED before I/O/submission/output writes.
 * Output is cleared on error; use existing mask execution query/wait/close. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_plan_enqueue_storage(
    const cugeo_raster_mask_plan *plan, size_t selected_position,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_memory_resource *device, const cugeo_raster_memory_resource *pinned,
    const cugeo_raster_mask_cuda_options *options, cugeo_raster_mask_cuda_execution **output,
    cugeo_raster_error *error);
/* Validate a live caller CUDA view through the shared native layout/device/
 * context/access/span authority before source submission. No event, I/O, output
 * write or migration; context must be current and stream live (zero permitted).
 * Writable access and nonoverlapping samples remain caller preconditions. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_validate_view(
    const cugeo_raster_native_raster_v1 *view, uintptr_t context, uintptr_t stream,
    cugeo_raster_error *error);

/* Actual requested native control construction payload for one mask storage
 * resource: C owner, Rust inner body, C++ resource and its record array once.
 * No allocation, context/CUDA/SDK initialization or snapshots. Arc/provider/
 * driver opaque payloads are excluded, not zero. Zero capacity is INVALID_ARGUMENT;
 * overflow is BUFFER_ERROR; missing CUDA is UNSUPPORTED; failure clears output.
 * This query grants no allocation; aggregate both actual resources and all whole
 * distinct backings before construction/use. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_storage_resource_host_bytes(
    size_t record_capacity, size_t *output, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_plan_close(
    cugeo_raster_mask_plan **plan, cugeo_raster_error *error);

/* One zero-based JP2 band, using the retained native window planner and mask
 * source facts. No CUDA initialization or decode; borrow lasts until return.
 * Output requires abi_size and zero flags. Selected frame, phase, physical
 * bounds and decode ROI project the existing native JPEG2000 read plan.
 * Empty outputs bypass this nonempty sampling query.
 * Non-nearest is UNSUPPORTED; fill in mask geometry is INVALID_ARGUMENT.
 * Missing CUDA build is CUDA_UNAVAILABLE, missing nvJPEG2000 is UNSUPPORTED. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_mask_sample_spec(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    uint32_t discard_levels, uint64_t band,
    cugeo_raster_mask_sample_spec *output, cugeo_raster_error *error);

/* Physical coverage only, using the same native read plan and errors as mask
 * sampling. The source record is an all-valid geometric plane with zero mask
 * flags; it makes no claim about source validity. No validity metadata admission
 * or decode occurs. Sampling with decoded=NULL yields 255 inside the source
 * and zero outside. Keep source alive until this query returns. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_coverage_sample_spec(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    uint32_t discard_levels, cugeo_raster_mask_sample_spec *output,
    cugeo_raster_error *error);

/* Project the actual native decoder selection, without decoding or replanning.
 * source and prepared must share the identical retained source snapshot; names
 * and dimensions alone do not establish association. band is zero-based.
 * coverage is 0 for resolved source validity or 1 for geometric coverage only.
 * Output requires abi_size and zero flags. Borrow all handles until return.
 * Wrong source/fields are INVALID_ARGUMENT; unadmitted validity/selection or
 * a missing nvJPEG2000 build is UNSUPPORTED, missing CUDA is CUDA_UNAVAILABLE.
 * No CUDA initialization, device access/allocation or GPU synchronization. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepared_mask_sample_spec(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_prepared *prepared,
    const cugeo_raster_jpeg2000_selection_v1 *selection, uint64_t band,
    uint32_t coverage, cugeo_raster_mask_sample_spec *output, cugeo_raster_error *error);

/* Same association and coverage contract, using the actual affine plan's
 * selected frame, source ROI, output map and physical bounds. Non-nearest
 * plans return UNSUPPORTED. No independent read geometry is constructed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_mask_sample_spec(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_affine_prepared *prepared, uint64_t band,
    uint32_t coverage, cugeo_raster_mask_sample_spec *output, cugeo_raster_error *error);

/* Known requested cuGeo payload bytes for one actual preparation and one future
 * live execution. Includes Rust record bodies, native adapter preparation,
 * binding/component vector capacity and admission atomics; the selection is
 * inline. Source payload is its Vec body plus actual compressed capacity.
 * Plan payloads are separate shared objects. Identity keys are opaque equality
 * tokens, valid only while their source/prepared owners remain retained; zero
 * means no such object. Charge each shared identity once, each distinct live
 * preparation/execution once. No source is copied or execution submitted.
 * Excludes allocator/shared-pointer bookkeeping, SDK/event internals, source
 * metadata and shared pool/resource controls. Those quantities are unexposed,
 * never represented as zero here; codec/pinned/device limits remain separate.
 * This is not total host memory, per-query attribution or a pool reservation. */
typedef struct cugeo_raster_jpeg2000_record_cost {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t source_identity;
  uintptr_t plan_identity;
  uintptr_t sampling_plan_identity;
  uint64_t source_payload_bytes;
  uint64_t plan_payload_bytes;
  uint64_t sampling_plan_payload_bytes;
  uint64_t prepared_payload_bytes;
  uint64_t execution_payload_bytes;
} cugeo_raster_jpeg2000_record_cost;

/* Query the source's optional retained compressed snapshot without file I/O,
 * codec preparation or CUDA initialization. Borrow source through return.
 * source_identity/source_payload_bytes are zero when its cache is absent;
 * all prepared/plan/execution fields are zero. Available without CUDA/codec
 * features. Output requires abi_size and zero flags. INVALID_ARGUMENT for
 * invalid fields/source; BUFFER_ERROR for size overflow. Source metadata,
 * reader, allocator and Arc controls are unexposed, not zero. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_record_cost(
    const cugeo_raster_jpeg2000_source *source,
    cugeo_raster_jpeg2000_record_cost *output, cugeo_raster_error *error);

/* Borrow source/prepared until return; require their identical source snapshot.
 * Output needs abi_size and zero flags. No CUDA initialization, device
 * allocation or GPU synchronization. Wrong fields/source are INVALID_ARGUMENT;
 * overflow is BUFFER_ERROR; missing nvJPEG2000 is UNSUPPORTED, missing CUDA
 * CUDA_UNAVAILABLE. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepared_record_cost(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_prepared *prepared,
    cugeo_raster_jpeg2000_record_cost *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_record_cost(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_affine_prepared *prepared,
    cugeo_raster_jpeg2000_record_cost *output, cugeo_raster_error *error);

/* Validate the entire caller-owned JP2 mask output before any codec/kernel
 * submission. band_count is the presentation band count, including repeats;
 * dataset_mask is 0 for selected band masks or 1 for one dataset output;
 * the latter charges every source-band sample and the dataset OR record.
 * shape comes from native geometry, dtype is UINT8. Uses the shared native
 * descriptor/span validator and requires the current options.context. No
 * pixel write, allocation, decode or producer join occurs. Charges all live
 * primitive host records plus options.retained_device_bytes; adapters repeat
 * admission with actual complete intermediate backings before submission.
 * Compressed-source and codec-scratch controls remain separate. Backing/budget
 * failures return BUFFER_ERROR, invalid shape/dtype/flags INVALID_ARGUMENT;
 * missing CUDA is CUDA_UNAVAILABLE, missing nvJPEG2000 is UNSUPPORTED. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_masks_cuda_admit(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_read_geometry_request *geometry, uint64_t band_count, uint32_t dataset_mask,
    uint64_t max_compressed_bytes, const cugeo_raster_native_raster_v1 *output,
    const cugeo_raster_mask_cuda_options *options, cugeo_raster_error *error);

/* Async one-band compute over native source-domain decoded storage. decoded is
 * NULL for all-valid or uncovered sources. Other sources use the exact native
 * ROI and band order; INTERNAL consumes bytes from device unpack, never packed
 * bits. No fill/conversion or source discovery occurs here. Public execution
 * handles borrow all device allocations/producer/codec owners through successful
 * close; caller retains those owners. Input/output overlap is forbidden without
 * runtime alias checks. Preflight failure leaves destination unchanged and
 * *output=NULL. Missing CUDA support is CUDA_UNAVAILABLE. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_sample(
    const cugeo_raster_mask_sample_spec *spec, const cugeo_raster_native_raster_v1 *decoded,
    const cugeo_raster_native_raster_v1 *destination, const cugeo_raster_mask_cuda_options *options,
    cugeo_raster_mask_cuda_execution **output, cugeo_raster_error *error);

/* OR already sampled uint8 bands into one uint8 band, normalized to 0/255.
 * Lifetime, stream, budget and non-overlap rules are the same as sample. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_any_valid(
    const cugeo_raster_native_raster_v1 *sampled, const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_mask_cuda_options *options, cugeo_raster_mask_cuda_execution **output,
    cugeo_raster_error *error);

/* Pack a tight one-band byte/boolean HW device plane into row-aligned MSB-first
 * bits. Source sample_type is UINT8, including one-byte boolean storage; nonzero
 * means valid. Destination is UINT8, one band, ceil(source.width/8) by height,
 * pixel stride1 and positive row stride. Low unused tail bits become zero; row
 * padding is untouched. Requires explicit stream; all producer work
 * precedes it. Allocations/backings and foreign owners remain live until close.
 * No device allocation, transfer, storage mutation or publication occurs.
 * Existing mask options/budget/receipt/completion rules apply (operation5).
 * Unsupported dtype/layout2, invalid shape/stream1, resource/extent3, absentCUDA5.
 * Preflight refuses before writes. Unsafe aliasing remains caller responsibility. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_pack(
    const cugeo_raster_native_raster_v1 *source,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_mask_cuda_options *options,
    cugeo_raster_mask_cuda_execution **execution, cugeo_raster_error *error);

/* Borrow an ACTIVE exact-base pinned resource allocation for one tight encoded
 * payload. pinned_destination/extent_bytes describe that actual logical lease;
 * retained_backing_bytes is the writer allocation owner's complete known whole
 * backing, which may exceed both the lease and resource hard capacity. Quota,
 * forward extent and aggregate current_bytes never stand in for this fact.
 * Caller keeps the lease ACTIVE and free of writes until successful close;
 * the execution retains the resource owner. It does not allocate/free staging.
 * Existing source/context/stream ownership rules apply. Packed device rows must
 * be tight; pitched download is UNSUPPORTED before submission. One contiguous
 * ceil(source.width/8)*height-byte D2H copy excludes row padding. The SAME event
 * is re-recorded after copy, so query/wait cover it. A partial submission failure
 * drains the caller stream before returning, retaining borrowed owners for close.
 * wait retains encoded host bytes until close. Its host_waits reports this
 * operation's issued waits; pinned_resource_host_waits_total is separately scoped
 * cumulative resource observation. Staging allocation/readiness/free work remains
 * the writer owner's separate accounting, never a fabricated mutation zero.
 * A writer waits/consumes/closes before its synchronous mutation returns.
 * Invalid/non-active/wrong-resource lease1, short extent/backing/budget3,
 * unsupported layout/kind2, non-current context5; no host encoding fallback. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_download_packed(
    cugeo_raster_mask_cuda_execution *execution,
    const cugeo_raster_memory_resource *pinned_resource, uint8_t *pinned_destination,
    size_t extent_bytes, size_t retained_backing_bytes, size_t memory_budget_bytes,
    cugeo_raster_error *error);

/* Borrow completed encoded bytes until close. Returns BUFFER_ERROR while
 * pending and INVALID_ARGUMENT without a successfully submitted download.
 * Refusal clears *data and *bytes. The caller neither frees nor overwrites data.
 * No decoded mask or ordinary raster transfer is exposed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_packed_bytes(
    cugeo_raster_mask_cuda_execution *execution, const uint8_t **data, size_t *bytes,
    cugeo_raster_error *error);

/* Expand packed TIFF rows. packed is uint8/one-band, pixel_stride=1, width is
 * accessible packed bytes per row; source_bit_offset is 0..7, fill_order 1/2.
 * Row/pixel strides of byte output remain authoritative. Other lifetime,
 * stream, budget and non-overlap rules are the same as sample. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_unpack(
    const cugeo_raster_native_raster_v1 *packed, size_t source_bit_offset, uint32_t fill_order,
    const cugeo_raster_native_raster_v1 *destination, const cugeo_raster_mask_cuda_options *options,
    cugeo_raster_mask_cuda_execution **output, cugeo_raster_error *error);

/* Native ordinary all-valid execution, operation=3. Requires nearest bounded
 * in-bounds integer geometry at native resolution and image 0; other source or
 * composed pixel/mask rows are UNSUPPORTED before submission. Selection is
 * one-based/ordered/repeated; dataset_mask=1 requires NULL/count0 and one band.
 * This operation reads no stored pixel or mask bytes. Source facts are copied
 * before return, so closing dataset does not invalidate submitted output. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_read_masks_cuda(
    const cugeo_raster_raster_source *dataset, uint64_t image_index,
    const cugeo_raster_read_geometry_request *geometry, uint32_t interpolation,
    const uint32_t *indexes, uint64_t index_count, uint32_t dataset_mask,
    const cugeo_raster_read_batch_cancellation *cancellation,
    const cugeo_raster_native_raster_v1 *destination, const cugeo_raster_mask_cuda_options *options,
    cugeo_raster_mask_cuda_execution **output, cugeo_raster_error *error);

/* Known requested C execution-record bytes for primitive sample/OR jobs. The
 * record includes its embedded Rust completion/input bodies exactly once.
 * Allocates nothing and initializes/submits no CUDA work. Add each concurrent
 * job's charge and complete registered backings before any caller write.
 * Arc/allocator/foreign codec/pool controls and process RSS are excluded, not
 * zero. Required output is zero on failure. Missing CUDA feature returns2. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_primitive_host_bytes(
    size_t *bytes, cugeo_raster_error *error);

/* Validate actual finishing descriptors using the same native constructor and
 * parameter reservation as enqueue; return known C execution-record bytes,
 * including selection/fill/parameter payload and embedded bodies exactly once.
 * Descriptor device pointers remain opaque. Bounded temporary host records
 * may be allocated; no context initialization, GPU allocation, pointer access,
 * kernel/transfer/event submission, output mutation or codec lease occurs.
 * context/stream are ignored and may be zero. memory_budget_bytes includes
 * retained_device_bytes, which must cover complete registered backings and
 * at least all declared view extents. Query all actual concurrently live jobs
 * and admit their aggregate before any caller write. This disposable cost
 * query binds no future descriptors; enqueue validates its actual charges.
 * Equal-cost valid subviews remain valid. Same opaque exclusions as the fixed
 * query apply. Invalid1, unsupported dtype/fill or missing CUDA2, budget/
 * overflow3; required bytes output clears on failure. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_finish_host_bytes(
    const cugeo_raster_mask_pixel_finish_spec *spec,
    const cugeo_raster_native_raster_v1 *source,
    const cugeo_raster_native_raster_v1 *masks,
    const cugeo_raster_native_raster_v1 *coverage,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_mask_cuda_options *options,
    size_t *bytes, cugeo_raster_error *error);

/* source/output admit all six native sample types independently. All arrays
 * have matching HW and positive strides; output bands match selection. Caller
 * resources remain live through successful close; producers precede stream.
 * No device allocation or sample transfer occurs. Invalid arguments1, missing
 * capability2, budget3 and absent CUDA5 refuse before output writes. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_finish_pixels(
    const cugeo_raster_mask_pixel_finish_spec *spec,
    const cugeo_raster_native_raster_v1 *source,
    const cugeo_raster_native_raster_v1 *masks,
    const cugeo_raster_native_raster_v1 *coverage,
    const cugeo_raster_native_raster_v1 *destination,
    const cugeo_raster_mask_cuda_options *options,
    cugeo_raster_mask_cuda_execution **execution, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_query(
    cugeo_raster_mask_cuda_execution *execution, int *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_wait(
    cugeo_raster_mask_cuda_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_get_receipt(
    const cugeo_raster_mask_cuda_execution *execution, cugeo_raster_mask_cuda_receipt *output,
    cugeo_raster_error *error);
/* Drain only this operation under its captured context and restore the caller
 * context. Success consumes and clears *execution; failure preserves it for
 * retry. A NULL handle is a successful no-op; the pointer slot is required. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_mask_cuda_close(
    cugeo_raster_mask_cuda_execution **execution, cugeo_raster_error *error);
/* Null-safe fallback finalization; an unsafe drain/cleanup aborts. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_mask_cuda_release(
    cugeo_raster_mask_cuda_execution *execution);

typedef struct cugeo_raster_grid {
  uint32_t abi_size;
  uint32_t reserved;
  size_t width;
  size_t height;
  double transform[6];
} cugeo_raster_grid;

/* Complete UTF-8 source/destination CRS definitions are required. Strings are
 * borrowed only during plan creation; the plan owns their definitions afterward.
 * Raster execution uses traditional X/Y units. Native inspection validates both
 * complete 2D horizontal meanings before an identity bypass. Valid unavailable
 * operations return UNSUPPORTED; malformed definitions return INVALID_ARGUMENT. */
typedef struct cugeo_raster_reproject_options {
  uint32_t abi_size;
  const char *source_crs;
  const char *destination_crs;
  uint32_t dtype;
  uint32_t interpolation;
  uint32_t has_source_nodata;
  uint32_t reserved;
  size_t bands;
  double source_nodata;
  double output_fill;
  cugeo_raster_grid source_grid;
  cugeo_raster_grid destination_grid;
  uint32_t nodata_policy;
  uint32_t invalid_output_policy;
} cugeo_raster_reproject_options;

/* Exact-size RPC00B descriptor. values contains the 92 doubles from GeoTIFF
 * RPCCoefficientTag (50844), unchanged and in tag order. Reserved fields are
 * zero. flags bit 0 marks detached finite metadata: executable-domain gaps
 * return UNSUPPORTED. Zero flags validate a raw model with INVALID_ARGUMENT
 * for violated invariants. Other flags are invalid. Neither prepares CUDA. */
typedef struct cugeo_raster_rpc_model_v1 {
  uint32_t abi_size;
  uint32_t flags;
  double values[92];
  uint64_t reserved[4];
} cugeo_raster_rpc_model_v1;

typedef struct cugeo_raster_rpc_uncertainty_options {
  uint32_t abi_size;
  uint32_t reserved;
  double frame_anchor[3];
  double observation_epoch;
  double step_metres;
} cugeo_raster_rpc_uncertainty_options;

typedef enum cugeo_raster_rpc_uncertainty_status {
  CUGEO_RASTER_RPC_UNCERTAINTY_SUCCESS = 0,
  CUGEO_RASTER_RPC_UNCERTAINTY_UNKNOWN = 1,
  CUGEO_RASTER_RPC_UNCERTAINTY_INVALID_COVARIANCE = 2,
  CUGEO_RASTER_RPC_UNCERTAINTY_DEGENERATE = 3,
  CUGEO_RASTER_RPC_UNCERTAINTY_NUMERICAL_FAILURE = 4,
  CUGEO_RASTER_RPC_UNCERTAINTY_COORDINATE_FAILURE = 5,
  CUGEO_RASTER_RPC_UNCERTAINTY_OUTSIDE_FOOTPRINT = 6,
  CUGEO_RASTER_RPC_UNCERTAINTY_INVALID_POINT = 7
} cugeo_raster_rpc_uncertainty_status;

typedef enum cugeo_raster_rpc_uncertainty_cause {
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_NONE = 0,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_COVARIANCE_ARITHMETIC = 1,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_LINEARIZATION_ARITHMETIC = 2,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_SUMMARY_ARITHMETIC = 3,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_COORDINATE = 4,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_POINT = 5,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_COVARIANCE_INPUT = 6,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_UNOBSERVABLE = 7,
  CUGEO_RASTER_RPC_UNCERTAINTY_CAUSE_MISSING_UNCERTAINTY = 8
} cugeo_raster_rpc_uncertainty_cause;

typedef struct cugeo_raster_rpc_uncertainty_execution cugeo_raster_rpc_uncertainty_execution;

/* Raster-DEM terrain owns its complete UTF-8 CRS definition after creation.
 * Heights require explicit metre units and ellipsoidal or orthometric reference;
 * orthometric conversion requires the orthorectification compound source below.
 * nodata is raw, before binary64 scale/offset conversion. */
typedef struct cugeo_raster_terrain_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t width;
  size_t height;
  double transform[6];
  const char *crs;
  uint32_t interpolation;
  uint32_t dtype;
  uint32_t has_nodata;
  uint32_t units;
  uint32_t vertical_reference;
  uint32_t reserved0;
  uint32_t reserved1;
  double scale;
  double offset;
  double nodata;
  uint64_t reserved[4];
} cugeo_raster_terrain_options_v1;

typedef struct cugeo_raster_orthorect_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t source_width;
  size_t source_height;
  size_t source_bands;
  uint32_t source_dtype;
  uint32_t interpolation;
  size_t destination_width;
  size_t destination_height;
  double destination_transform[6];
  const char *destination_crs;
  uint32_t has_source_nodata;
  double source_nodata;
  double output_fill;
  /* A non-null terrain_vertical_crs is the complete orthometric compound source
   * CRS, including its geographic horizontal and metre vertical components.
   * Grids are read only from terrain_grid_directory. The epoch is a decimal year
   * when has_terrain_coordinate_epoch=1. Null requires WGS84 ellipsoidal terrain,
   * null directory and no epoch. Strings are borrowed only during creation. */
  const char *terrain_grid_directory;
  double terrain_coordinate_epoch;
  const char *terrain_vertical_crs;
  uint32_t has_terrain_coordinate_epoch;
  uint64_t reserved[1];
} cugeo_raster_orthorect_options_v1;

/* Single-band positive-stride DEM view, optionally rooted at an exact full-
 * grid ROI. Host functions borrow host memory synchronously. CUDA functions
 * borrow device memory through geometry completion. */
typedef struct cugeo_raster_terrain_io_v1 {
  uint32_t abi_size;
  uint32_t flags;
  void *data;
  size_t extent_bytes;
  size_t origin_x;
  size_t origin_y;
  size_t width;
  size_t height;
  size_t row_stride_bytes;
  size_t pixel_stride_bytes;
  uint32_t dtype;
  uint32_t reserved0;
  const uint8_t *validity;
  size_t validity_bytes;
  uint64_t reserved[4];
} cugeo_raster_terrain_io_v1;

typedef struct cugeo_raster_orthorect_tile_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t x;
  size_t y;
  size_t width;
  size_t height;
  uint64_t reserved[4];
} cugeo_raster_orthorect_tile_v1;

typedef struct cugeo_raster_geometry_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t tile_x;
  size_t tile_y;
  size_t tile_width;
  size_t tile_height;
  uint32_t has_source_window;
  uint32_t reserved0;
  size_t source_x;
  size_t source_y;
  size_t source_width;
  size_t source_height;
  uint64_t eligible_pixels;
  uint64_t rejected_pixels;
  uint64_t horizontal_coordinate_failures;
  uint64_t terrain_coordinate_failures;
  uint64_t terrain_coverage_failures;
  uint64_t terrain_nodata_failures;
  uint64_t terrain_vertical_failures;
  uint64_t sensor_footprint_failures;
  uint64_t sensor_numerical_failures;
  uint64_t source_coverage_failures;
  uint64_t source_nodata_failures;
  uint64_t reserved[4];
} cugeo_raster_geometry_result_v1;

typedef struct cugeo_raster_orthorect_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t tile_x;
  size_t tile_y;
  size_t tile_width;
  size_t tile_height;
  uint32_t has_source_window;
  uint32_t has_source_origin;
  size_t source_x;
  size_t source_y;
  size_t source_width;
  size_t source_height;
  size_t source_origin_x;
  size_t source_origin_y;
  uint64_t valid_pixels;
  uint64_t horizontal_coordinate_failures;
  uint64_t terrain_coordinate_failures;
  uint64_t terrain_coverage_failures;
  uint64_t terrain_nodata_failures;
  uint64_t terrain_vertical_failures;
  uint64_t sensor_footprint_failures;
  uint64_t sensor_numerical_failures;
  uint64_t source_coverage_failures;
  uint64_t source_nodata_failures;
  uint64_t reserved[4];
} cugeo_raster_orthorect_result_v1;

/* has_source==0 requires a completely zero source raster, origin, and source
 * validity. Host source rasters are borrowed synchronously; CUDA rasters and
 * auxiliary allocations remain caller-owned through execution completion. */
typedef struct cugeo_raster_orthorect_io_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t has_source;
  uint32_t reserved0;
  cugeo_raster_raster source;
  size_t source_origin_x;
  size_t source_origin_y;
  cugeo_raster_raster destination;
  const uint8_t *source_validity;
  size_t source_validity_bytes;
  uint8_t *destination_validity;
  size_t destination_validity_bytes;
  uint8_t *status;
  size_t status_bytes;
  uint64_t reserved[4];
} cugeo_raster_orthorect_io_v1;

typedef struct cugeo_raster_orthorect_file_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t image_index;
  size_t dem_image_index;
  size_t preferred_width;
  size_t preferred_height;
  size_t minimum_width;
  size_t minimum_height;
  size_t budget_bytes;
  uint32_t dem_decoder;
  uint32_t image_decoder;
  uint32_t geometry_backend;
  uint32_t sampler_backend;
  uint32_t allocator;
  uint32_t buffers;
  uint64_t reserved[5];
} cugeo_raster_orthorect_file_options_v1;

typedef struct cugeo_raster_orthorect_file_output_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_raster destination;
  uint8_t *destination_validity;
  size_t destination_validity_bytes;
  uint8_t *status;
  size_t status_bytes;
  uint64_t reserved[4];
} cugeo_raster_orthorect_file_output_v1;

/* Five disjoint caller-owned device regions reused by the synchronous CUDA
 * file executor. Zero image strides select tightly packed rows; otherwise all
 * three strides must be positive. */
typedef struct cugeo_raster_orthorect_cuda_file_arena_v1 {
  uint32_t abi_size;
  uint32_t flags;
  void *terrain;
  size_t terrain_extent_bytes;
  void *scratch;
  size_t scratch_extent_bytes;
  void *image;
  size_t image_extent_bytes;
  size_t image_row_stride_bytes;
  size_t image_pixel_stride_bytes;
  size_t image_band_stride_bytes;
  uint8_t *status;
  size_t status_extent_bytes;
  uint8_t *validity;
  size_t validity_extent_bytes;
  uint64_t reserved[4];
} cugeo_raster_orthorect_cuda_file_arena_v1;

#if SIZE_MAX == UINT64_MAX
#if defined(__cplusplus)
#define CUGEO_RASTER_STATIC_ASSERT(condition, message) static_assert(condition, message)
#else
#define CUGEO_RASTER_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#endif
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sample_minimum_spec_v1) == 256,
                       "cugeo_raster_sample_minimum_spec_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sample_minimum_io_v1) == 800,
                       "cugeo_raster_sample_minimum_io_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sample_minimum_receipt_v1) == 176,
                       "cugeo_raster_sample_minimum_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_memory_resource_options_v1) == 88,
                       "cugeo_raster_memory_resource_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_memory_callbacks_v1) == 80,
                       "cugeo_raster_memory_callbacks_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_preallocated_memory_v1) == 88,
                       "cugeo_raster_preallocated_memory_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_info_v1) == 104,
                       "cugeo_raster_jpeg2000_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sentinel2_info_v1) == 48,
                       "cugeo_raster_sentinel2_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sentinel2_band_descriptor_v1) == 24,
                       "cugeo_raster_sentinel2_band_descriptor_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sentinel2_subdataset_id_v1) == 24,
                       "cugeo_raster_sentinel2_subdataset_id_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sentinel2_subdataset_info_v1) == 112,
                       "cugeo_raster_sentinel2_subdataset_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_sentinel2_band_metadata_v1) == 168,
                       "cugeo_raster_sentinel2_band_metadata_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_prepare_options_v1) == 120,
                       "cugeo_raster_jpeg2000_prepare_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_selection_v1) == 80,
                       "cugeo_raster_jpeg2000_selection_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_prepare_receipt_v1) == 232,
                       "cugeo_raster_jpeg2000_prepare_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_execution_receipt_v1) == 336,
                       "cugeo_raster_jpeg2000_execution_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_batch_options_v1) == 128,
                       "cugeo_raster_jpeg2000_batch_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_batch_output_v1) == 128,
                       "cugeo_raster_jpeg2000_batch_output_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_jpeg2000_batch_receipt_v1) == 248,
                       "cugeo_raster_jpeg2000_batch_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_deflate_tiff_reader_options_v1) == 88,
                       "cugeo_raster_deflate_tiff_reader_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_deflate_tiff_request_v1) == 192,
                       "cugeo_raster_deflate_tiff_request_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_deflate_tiff_result_v1) == 48,
                       "cugeo_raster_deflate_tiff_result_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_deflate_tiff_receipt_v1) == 688,
                       "cugeo_raster_deflate_tiff_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_memory_resource_info_v1) == 232,
                       "cugeo_raster_memory_resource_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_rmm_resource_options_v1) == 48,
                       "cugeo_raster_rmm_resource_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_rmm_resource_info_v1) == 184,
                       "cugeo_raster_rmm_resource_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_memory_admission_options_v1) == 56,
                       "cugeo_raster_memory_admission_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_memory_admission_info_v1) == 128,
                       "cugeo_raster_memory_admission_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_memory_lease_info_v1) == 56,
                       "cugeo_raster_memory_lease_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_backend_policy_v1) == 56,
                       "cugeo_raster_device_read_backend_policy_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_destination_spec_v1) == 104,
                       "cugeo_raster_device_read_destination_spec_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_request_spec_v1) == 200,
                       "cugeo_raster_device_read_request_spec_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_request_v1) == 168,
                       "cugeo_raster_device_read_request_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_result_v1) == 120,
                       "cugeo_raster_device_read_result_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_plan_info_v1) == 120,
                       "cugeo_raster_device_read_plan_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_prepare_options_v1) == 64,
                       "cugeo_raster_device_read_prepare_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_prepare_receipt_v1) == 616,
                       "cugeo_raster_device_read_prepare_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_pool_member_v1) == 64,
                       "cugeo_raster_device_read_pool_member_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_pool_options_v1) == 80,
                       "cugeo_raster_device_read_pool_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_pool_info_v1) == 200,
                       "cugeo_raster_device_read_pool_info_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_pool_receipt_v1) == 96,
                       "cugeo_raster_device_read_pool_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_device_read_receipt_v1) == 784,
                       "cugeo_raster_device_read_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_gds_read_receipt_v1) == 344,
                       "cugeo_raster_gds_read_receipt_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_rpc_model_v1) == 776,
                       "cugeo_raster_rpc_model_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_terrain_options_v1) == 168,
                       "cugeo_raster_terrain_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_options_v1) == 176,
                       "cugeo_raster_orthorect_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_terrain_io_v1) == 128,
                       "cugeo_raster_terrain_io_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_tile_v1) == 72,
                       "cugeo_raster_orthorect_tile_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_geometry_result_v1) == 200,
                       "cugeo_raster_geometry_result_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_result_v1) == 208,
                       "cugeo_raster_orthorect_result_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_io_v1) == 256,
                       "cugeo_raster_orthorect_io_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_file_options_v1) == 128,
                       "cugeo_raster_orthorect_file_options_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_file_output_v1) == 144,
                       "cugeo_raster_orthorect_file_output_v1 ABI size");
CUGEO_RASTER_STATIC_ASSERT(sizeof(cugeo_raster_orthorect_cuda_file_arena_v1) == 144,
                       "cugeo_raster_orthorect_cuda_file_arena_v1 ABI size");
#undef CUGEO_RASTER_STATIC_ASSERT
#endif

/* Frozen exact-size reducer descriptor. Every enum-valued field must contain
 * a known value even when the selected reducer family does not use it. New
 * reducer families are added through kind values without changing the plan or
 * session ABI. flags and reserved must be zero in ABI v1. */
typedef struct cugeo_raster_reducer_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t kind;
  uint32_t bands;
  uint32_t dtype;
  uint32_t key_dtype;
  uint32_t accumulation_precision;
  uint32_t output_precision;
  uint32_t variance_mode;
  uint32_t key_direction;
  uint32_t tie_time;
  uint32_t tie_ordinal;
  uint32_t qa_direction;
  uint32_t score_direction;
  uint32_t metric_direction;
  uint32_t has_target_timestamp;
  double quantile;
  int64_t target_timestamp;
  double fill;
  uint64_t reserved[4];
} cugeo_raster_reducer_options_v1;

/* The output grid uses pixel-corner transform coefficients [c,a,b,f,d,e].
 * ABI v1 requires matching output/candidate value schemas, strict increasing
 * ordinals, and duplicate-scene rejection. max_workspace_bytes is a plan-time
 * ceiling when its presence field is one. */
typedef struct cugeo_raster_composite_options_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t output_width;
  size_t output_height;
  size_t output_bands;
  uint32_t output_dtype;
  uint32_t candidate_dtype;
  size_t candidate_bands;
  double output_transform[6];
  uint32_t has_output_epsg;
  uint32_t output_epsg;
  uint32_t scene_order;
  uint32_t duplicate_scenes;
  uint32_t upstream_failures;
  uint32_t products;
  uint32_t has_max_workspace_bytes;
  size_t max_workspace_bytes;
  uint64_t reserved[4];
} cugeo_raster_composite_options_v1;

typedef struct cugeo_raster_composite_tile_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t x;
  size_t y;
  size_t width;
  size_t height;
  uint64_t reserved[4];
} cugeo_raster_composite_tile_v1;

/* values may use any positive-stride layout that fits its declared extent.
 * Optional scalar arrays are packed row-major with exact byte extents. key,
 * score, and metric are float64; qa_class is uint32; status is one of
 * cugeo_raster_candidate_status; validity is an LSB-first bitmap. Candidate data
 * is borrowed only for this synchronous call. */
typedef struct cugeo_raster_candidate_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_raster values;
  const uint8_t *validity;
  size_t validity_bytes;
  const uint8_t *status;
  size_t status_bytes;
  const double *key;
  size_t key_bytes;
  const uint32_t *qa_class;
  size_t qa_class_bytes;
  const double *score;
  size_t score_bytes;
  const double *metric;
  size_t metric_bytes;
  uint64_t scene_id;
  int64_t timestamp;
  uint64_t scene_ordinal;
  uint64_t reserved[4];
} cugeo_raster_candidate_v1;

/* destination and uncertainty use the reducer's declared output precision:
 * candidate dtype for NATIVE, CUGEO_RASTER_FLOAT64 for FLOAT64. Core validity,
 * cugeo_raster_composite_pixel_status, and uint64 count are required. Requested
 * optional products are required and unrequested products must be null/zero.
 * An absent uncertainty raster is completely zero-initialized, including
 * abi_size. Output buffers and active workspace must be pairwise disjoint. */
typedef struct cugeo_raster_composite_output_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_raster destination;
  uint8_t *validity;
  size_t validity_bytes;
  uint8_t *status;
  size_t status_bytes;
  uint64_t *count;
  size_t count_bytes;
  uint64_t *scene_id;
  size_t scene_id_bytes;
  int64_t *timestamp;
  size_t timestamp_bytes;
  uint64_t *scene_ordinal;
  size_t scene_ordinal_bytes;
  double *selected_key;
  size_t selected_key_bytes;
  cugeo_raster_raster uncertainty;
  uint64_t reserved[4];
} cugeo_raster_composite_output_v1;

/* Caller-owned CUDA temporal-composite descriptors. Device addresses and
 * stream/context handles are opaque uintptr_t values. All flags and reserved
 * fields must be zero in ABI v1. */
typedef struct cugeo_raster_composite_cuda_tile_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t x;
  size_t y;
  size_t width;
  size_t height;
  uint64_t reserved[4];
} cugeo_raster_composite_cuda_tile_v1;

typedef struct cugeo_raster_composite_cuda_layout_v1 {
  uint32_t abi_size;
  uint32_t flags;
  size_t state_bytes;
  size_t state_alignment;
  size_t scratch_bytes;
  size_t scratch_alignment;
  uint64_t reserved[4];
} cugeo_raster_composite_cuda_layout_v1;

typedef struct cugeo_raster_composite_cuda_begin_v1 {
  uint32_t abi_size;
  uint32_t flags;
  cugeo_raster_composite_cuda_tile_v1 tile;
  uintptr_t state;
  size_t state_bytes;
  uintptr_t scratch;
  size_t scratch_bytes;
  uintptr_t stream;
  uint64_t reserved[4];
} cugeo_raster_composite_cuda_begin_v1;

/* replay_digest is a caller-provided 256-bit multipass attestation over exact
 * values/key/QA/score/metric/validity/status content plus schema, presence,
 * and positive-stride layout. It is not library-computed or cryptographic;
 * stale or forged values cannot be detected independently. Producer work must
 * be ordered before accumulation on the session stream, and described bytes
 * must remain unchanged until that stream consumes the submission. */
typedef struct cugeo_raster_composite_cuda_candidate_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t values;
  size_t values_bytes;
  size_t value_row_stride_bytes;
  size_t value_pixel_stride_bytes;
  size_t value_band_stride_bytes;
  uintptr_t validity;
  size_t validity_bytes;
  uintptr_t status;
  size_t status_bytes;
  uintptr_t key;
  size_t key_bytes;
  size_t key_row_stride_bytes;
  size_t key_pixel_stride_bytes;
  uintptr_t qa_class;
  size_t qa_class_bytes;
  size_t qa_row_stride_bytes;
  size_t qa_pixel_stride_bytes;
  uintptr_t score;
  size_t score_bytes;
  size_t score_row_stride_bytes;
  size_t score_pixel_stride_bytes;
  uintptr_t metric;
  size_t metric_bytes;
  size_t metric_row_stride_bytes;
  size_t metric_pixel_stride_bytes;
  uint64_t scene_id;
  int64_t timestamp;
  uint64_t scene_ordinal;
  uint32_t has_replay_digest;
  uint32_t reserved0;
  uint64_t replay_digest[4];
  uint64_t reserved[4];
} cugeo_raster_composite_cuda_candidate_v1;

typedef struct cugeo_raster_composite_cuda_output_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uintptr_t destination;
  size_t destination_bytes;
  size_t destination_row_stride_bytes;
  size_t destination_pixel_stride_bytes;
  size_t destination_band_stride_bytes;
  uintptr_t validity;
  size_t validity_bytes;
  uintptr_t status;
  size_t status_bytes;
  uintptr_t count;
  size_t count_bytes;
  uintptr_t scene_id;
  size_t scene_id_bytes;
  uintptr_t timestamp;
  size_t timestamp_bytes;
  uintptr_t scene_ordinal;
  size_t scene_ordinal_bytes;
  uintptr_t selected_key;
  size_t selected_key_bytes;
  uintptr_t uncertainty;
  size_t uncertainty_bytes;
  size_t uncertainty_row_stride_bytes;
  size_t uncertainty_pixel_stride_bytes;
  size_t uncertainty_band_stride_bytes;
  uint64_t reserved[4];
} cugeo_raster_composite_cuda_output_v1;

typedef struct cugeo_raster_composite_cuda_status_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t lifecycle;
  uint32_t reserved0;
  size_t current_pass;
  size_t required_passes;
  size_t accumulated_candidates;
  size_t completed_passes;
  uint64_t candidate_submissions;
  uint64_t reserved[3];
} cugeo_raster_composite_cuda_status_v1;

/* Authoritative additive typed composite-compute receipt. Callers initialize
 * abi_size exactly, flags to zero, and reserved to zero. A query replaces the
 * record only on success. Layout and route values are derived exclusively
 * from validated byte strides; *_present is zero at plan time and until the
 * corresponding runtime descriptor is submitted. candidate_dtype and
 * output_dtype are the planned raster-schema types; the physical runtime
 * element widths are recorded separately. Semantic-conversion byte counts are
 * logical traffic bounds rather than instruction counts, and their exactness
 * flag is cleared when masks or data-dependent Float32 rejection prevent an
 * exact count. Timings are host wall time spent submitting work and observing
 * completion, not CUDA event duration. */
typedef struct cugeo_raster_composite_compute_receipt_v2 {
  uint32_t abi_size;
  uint32_t flags;
  uint32_t schema_version;
  uint32_t backend;
  uint32_t phase;
  uint32_t cuda_backend_built;
  uint32_t source_present;
  uint32_t destination_present;
  uint32_t completion_observed;
  uint32_t semantic_conversion_bytes_exact;
  uint32_t memory_scope;
  uint32_t library_allocation_count_exact;
  uint32_t library_allocated_bytes_exact;
  uint32_t active_memory_high_water_exact;
  uint32_t source_layout;
  uint32_t source_route;
  uint32_t destination_layout;
  uint32_t destination_route;
  uint32_t candidate_dtype;
  uint32_t output_dtype;
  uint64_t bands;
  uint64_t passes;
  uint64_t source_element_bytes;
  uint64_t source_row_stride_bytes;
  uint64_t source_pixel_stride_bytes;
  uint64_t source_band_stride_bytes;
  uint64_t source_logical_bytes;
  uint64_t source_addressed_bytes;
  uint64_t destination_element_bytes;
  uint64_t destination_row_stride_bytes;
  uint64_t destination_pixel_stride_bytes;
  uint64_t destination_band_stride_bytes;
  uint64_t destination_logical_bytes;
  uint64_t destination_addressed_bytes;
  uint64_t f64_source_submissions;
  uint64_t single_band_submissions;
  uint64_t bip_submissions;
  uint64_t bsq_submissions;
  uint64_t bil_submissions;
  uint64_t general_submissions;
  uint64_t layout_conversion_bytes;
  uint64_t copy_bytes;
  uint64_t native_to_f64_input_bytes;
  uint64_t native_to_f64_output_bytes;
  uint64_t accumulator_to_native_input_bytes;
  uint64_t accumulator_to_native_output_bytes;
  uint64_t host_to_device_transfer_bytes;
  uint64_t device_to_host_transfer_bytes;
  uint64_t device_to_device_copy_bytes;
  uint64_t caller_state_bytes;
  uint64_t caller_state_extent_bytes;
  uint64_t caller_scratch_bytes;
  uint64_t caller_scratch_extent_bytes;
  uint64_t library_allocation_count;
  uint64_t library_allocated_bytes;
  uint64_t active_memory_high_water_bytes;
  uint64_t cuda_event_count;
  uint64_t enqueue_time_ns;
  uint64_t completion_time_ns;
  uint64_t reserved[8];
} cugeo_raster_composite_compute_receipt_v2;

#if SIZE_MAX == UINT64_MAX
#if defined(__cplusplus)
#define CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(condition, message) static_assert(condition, message)
#else
#define CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#endif
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_cuda_tile_v1) == 72,
                                      "cugeo_raster_composite_cuda_tile_v1 ABI size");
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_cuda_layout_v1) == 72,
                                      "cugeo_raster_composite_cuda_layout_v1 ABI size");
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_cuda_begin_v1) == 152,
                                      "cugeo_raster_composite_cuda_begin_v1 ABI size");
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_cuda_candidate_v1) == 304,
                                      "cugeo_raster_composite_cuda_candidate_v1 ABI size");
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_cuda_output_v1) == 232,
                                      "cugeo_raster_composite_cuda_output_v1 ABI size");
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_cuda_status_v1) == 80,
                                      "cugeo_raster_composite_cuda_status_v1 ABI size");
CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT(sizeof(cugeo_raster_composite_compute_receipt_v2) == 456,
                                      "cugeo_raster_composite_compute_receipt_v2 ABI size");
#undef CUGEO_RASTER_COMPOSITE_CUDA_STATIC_ASSERT
#endif

CUGEO_RASTER_API uint32_t CUGEO_RASTER_CALL cugeo_raster_abi_version(void);
CUGEO_RASTER_API const char *CUGEO_RASTER_CALL cugeo_raster_version(void);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_capabilities(char *buffer, size_t capacity,
                                           size_t *required,
                                           cugeo_raster_error *error);

/* Bounded resource creation is an optional CUDA surface. All symbols remain
 * callable in a feature-disabled library and return CUGEO_RASTER_UNSUPPORTED after
 * validating and zero-initializing output handles. CUDA pool resources support
 * both CUDA_DEVICE and toolkit-supported PINNED_HOST locations. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_create_cuda_async_pool_v1(
    const cugeo_raster_memory_resource_options_v1 *options,
    cugeo_raster_memory_resource **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_create_preallocated_v1(
    const cugeo_raster_memory_resource_options_v1 *options,
    const cugeo_raster_preallocated_memory_v1 *memory,
    cugeo_raster_memory_resource **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_create_callbacks_v1(
    const cugeo_raster_memory_resource_options_v1 *options,
    const cugeo_raster_memory_callbacks_v1 *callbacks,
    cugeo_raster_memory_resource **output, cugeo_raster_error *error);
/* The symbol is always present. Feature-disabled builds validate inputs, null
 * output, and return CUGEO_RASTER_UNSUPPORTED. The factory never reads or installs
 * an RMM process-global resource. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_create_rmm_v1(
    const cugeo_raster_memory_resource_options_v1 *options,
    const cugeo_raster_rmm_resource_options_v1 *rmm,
    cugeo_raster_memory_resource **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_get_info_v1(
    const cugeo_raster_memory_resource *resource,
    cugeo_raster_memory_resource_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_get_rmm_info_v1(
    const cugeo_raster_memory_resource *resource,
    cugeo_raster_rmm_resource_info_v1 *info, cugeo_raster_error *error);
/* Close consumes and nulls the handle only on success. Current-context
 * mismatch, pending frees, allocations, or retained leases leave it valid for
 * retry. Last-resort destruction activates the owner context; failure to
 * restore the caller context aborts. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_resource_close_v1(
    cugeo_raster_memory_resource **resource, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_memory_resource_release(
    cugeo_raster_memory_resource *resource);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_admission_create_v1(
    const cugeo_raster_memory_admission_options_v1 *options,
    cugeo_raster_memory_admission **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_admission_get_info_v1(
    const cugeo_raster_memory_admission *admission,
    cugeo_raster_memory_admission_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_admission_try_v1(
    const cugeo_raster_memory_admission *admission, size_t bytes,
    size_t alignment_bytes, uint32_t *status, cugeo_raster_memory_lease **output,
    cugeo_raster_error *error);
/* Atomic owner-slot close for language bindings. A null slot is invalid; a
 * null handle is an idempotent success. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_admission_close_v1(
    cugeo_raster_memory_admission **admission, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_memory_admission_release(
    cugeo_raster_memory_admission *admission);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_lease_get_info_v1(
    const cugeo_raster_memory_lease *lease, cugeo_raster_memory_lease_info_v1 *info,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_memory_lease_close_v1(
    cugeo_raster_memory_lease **lease, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_memory_lease_release(
    cugeo_raster_memory_lease *lease);

/* Generic advanced device-read lifecycle. Every input/output v1 record needs
 * exact abi_size and zero flags/reserved. Planning validates the complete
 * pointer-free array before retaining an immutable copy. Enqueue validates the
 * complete request and result-capacity arrays before mutation, preserves
 * caller order, initializes only the request-count result prefix, and never
 * retains results/receipt pointers; capacity tails remain bit-for-bit intact.
 *
 * query is nonblocking: success+complete=0 means not ready, while any returned
 * error is terminal for that observation. wait copies final ordered results
 * and the receipt only after completion. Prepared/execution close consumes and
 * nulls its pointer only on success; owner-context activation/current-context
 * mismatch, wait, or destroy failure leaves it valid for retry. Caller-context
 * restoration failure is terminal and aborts. release is null-safe but callers
 * should prefer close.
 * The raw stream passed to prepare must be a valid live stream in
 * the exact current context/device named by both resources. It is a caller
 * precondition rather than a safely probeable value. Keep the stream alive
 * until prepared close and completion of every execution. Keep destination
 * allocations alive without recycling them until execution close succeeds;
 * the CUDA context must outlive every retained native owner. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_plan_device_reads_v1(
    const cugeo_raster_dataset *dataset,
    const cugeo_raster_device_read_request_spec_v1 *specifications,
    size_t specification_count,
    const cugeo_raster_device_read_backend_policy_v1 *policy,
    cugeo_raster_device_read_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_plan_get_info_v1(
    const cugeo_raster_device_read_plan *plan,
    cugeo_raster_device_read_plan_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_plan_explain_v1(
    const cugeo_raster_device_read_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_plan_close_v1(
    cugeo_raster_device_read_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_device_read_plan_release(
    cugeo_raster_device_read_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_plan_prepare_v1(
    const cugeo_raster_device_read_plan *plan, uintptr_t stream,
    const cugeo_raster_device_read_prepare_options_v1 *options,
    cugeo_raster_device_read_prepared **output,
    cugeo_raster_device_read_prepare_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_prepared_enqueue_v1(
    const cugeo_raster_device_read_prepared *prepared,
    const cugeo_raster_device_read_request_v1 *requests, size_t request_count,
    cugeo_raster_device_read_result_v1 *results, size_t result_capacity,
    cugeo_raster_device_read_receipt_v1 *receipt,
    cugeo_raster_device_read_execution **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_prepared_close_v1(
    cugeo_raster_device_read_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_device_read_prepared_release(
    cugeo_raster_device_read_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_plan_prepare_pool_v1(
    const cugeo_raster_device_read_plan *plan,
    const cugeo_raster_device_read_pool_options_v1 *options,
    cugeo_raster_device_read_pool **output, cugeo_raster_device_read_pool_info_v1 *info,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_pool_get_info_v1(
    const cugeo_raster_device_read_pool *pool,
    cugeo_raster_device_read_pool_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_pool_explain_v1(
    const cugeo_raster_device_read_pool *pool, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_pool_enqueue_v1(
    const cugeo_raster_device_read_pool *pool,
    const cugeo_raster_device_read_request_v1 *requests, size_t request_count,
    cugeo_raster_device_read_result_v1 *results, size_t result_capacity,
    cugeo_raster_device_read_receipt_v1 *receipt,
    cugeo_raster_device_read_pool_receipt_v1 *pool_receipt,
    cugeo_raster_device_read_execution **output, cugeo_raster_error *error);
/** Install the existing nvTIFF slot/resource/admission owner as the current
 * context default before first default use. Closing the facade does not shut
 * down the installed owner. Pending work retains its admission binding. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_pool_configure_default_v1(
    const cugeo_raster_device_read_pool *pool, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_pool_close_v1(
    cugeo_raster_device_read_pool **pool, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_device_read_pool_release(
    cugeo_raster_device_read_pool *pool);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_execution_query_v1(
    cugeo_raster_device_read_execution *execution, uint32_t *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_execution_wait_v1(
    cugeo_raster_device_read_execution *execution,
    cugeo_raster_device_read_result_v1 *results, size_t result_capacity,
    cugeo_raster_device_read_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_execution_explain_v1(
    const cugeo_raster_device_read_execution *execution, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/* On-demand deterministic phase chronology derived from the authoritative
 * receipt and ordered request results. Formatting performs no CUDA query,
 * synchronization, transfer, range emission, or execution-path mutation. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_execution_chronology_v1(
    const cugeo_raster_device_read_execution *execution, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_execution_pool_receipt_v1(
    const cugeo_raster_device_read_execution *execution,
    cugeo_raster_device_read_pool_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_device_read_execution_close_v1(
    cugeo_raster_device_read_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_device_read_execution_release(
    cugeo_raster_device_read_execution *execution);

/** Parse one GDAL-domain RPC field without model admission or CUDA.
 * key/text are nonnull UTF-8. Coefficients consume at most twenty tokens;
 * other keys consume one scalar token. Query required with capacity zero;
 * nonzero capacity must fit the complete result. Outputs initialize on error.
 * Invalid numbers return INVALID_ARGUMENT. No input storage is retained.
 */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_parse_gdal_field(
    const char* key, const char* text, double* buffer, size_t capacity,
    size_t* required, cugeo_raster_error* error);

/** Extract finite GeoTIFF metadata using GDAL RPC-domain scalar defaults.
 * Required coefficient keys use GDALExtractRPCInfoV2 token semantics, distinct
 * from detached field conversion. Inputs are borrowed UTF-8 strings. Query
 * required (92 doubles) with capacity zero; insufficient buffers return
 * BUFFER_ERROR. Missing coefficient keys/nonfinite values return
 * INVALID_ARGUMENT. Outputs initialize on error. No CUDA or model is prepared.
 */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_metadata_from_gdal(
    const char* const* keys, const char* const* texts, size_t count,
    double* buffer, size_t capacity, size_t* required, cugeo_raster_error* error);

/* Owned, closed sensor-model surface. correction is NULL for identity or points
 * to six aligned readable finite doubles (a0,a1,a2,b0,b1,b2), copied at creation.
 * Singular corrections admit forward geometry. No foreign callbacks are retained or
 * invoked. Coordinates are longitude, latitude, and model-compatible height;
 * successful sample/line outputs use the pixel-corner convention. Evaluation
 * failures are reported in result while the function itself returns success.
 * sample and line are NaN unless result is CUGEO_RASTER_SENSOR_RESULT_SUCCESS. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_create_rpc(
    const cugeo_raster_rpc_model_v1 *descriptor, const double *correction, cugeo_raster_sensor_model **output,
    cugeo_raster_error *error);
/* Correction precedes the single +0.5 corner shift.
 * Exporting nonidentity geometry as plain RPC00B returns UNSUPPORTED; required
 * initializes to zero. NULL/zero buffer queries the required double count. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_rpc_values(
    const cugeo_raster_sensor_model *model, double *values, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_sensor_model_release(cugeo_raster_sensor_model *model);
/* Atomic owner-slot close: a null slot is invalid, a null handle is an
 * idempotent success, and *model is nulled only after successful cleanup. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_close_v1(
    cugeo_raster_sensor_model **model, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_explain(
    const cugeo_raster_sensor_model *model, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_ground_to_pixel(
    const cugeo_raster_sensor_model *model, double longitude, double latitude,
    double height, double *sample, double *line, uint32_t *result,
    cugeo_raster_error *error);

/* Static WGS84 ENU frame_anchor=(longitude degrees,latitude degrees,ellipsoidal
 * metres). observation_epoch is the caller's finite decimal-year declaration;
 * no epoch transform is performed. step_metres is positive finite. The height
 * constraint is displacement along this frame's Up, not implicit DEM/geoid or
 * ellipsoidal height away from the anchor. Input points are packed XYZ metres
 * in EPSG:4978. Each noise row has 41 doubles: correction6x6, sample/line
 * mensuration2x2, Up variance. Known bits 1/2/4 identify these independent
 * zero-mean Gaussian blocks; unknown is never zero. No scalar RPC error tag
 * is used to infer a covariance. Within-block correlations are supported.
 *
 * values has count*37 doubles: sample,line; sample/line by XYZ (6); by ENU (6);
 * by a0,a1,a2,b0,b1,b2 (12); ENU covariance row-major (9); LE90,circular CE90.
 * Ground partials are central ECEF differences with the supplied metre step.
 * Parameter partials use raw RPC centres before correction/+0.5. Derivative
 * units are pixels/m or pixels/parameter-unit; covariance is m², summaries m.
 * statuses has count*3 uint32: derivative status, uncertainty status, cause.
 * Values 0..25 are valid only on derivative success; 26..36 only on uncertainty
 * success. Geometry degeneracy differs from singular noise covariance.
 *
 * Capacities are element counts, not bytes. Empty batches permit null arrays.
 * Arrays are contiguous, aligned, writable as declared and count-matched;
 * outputs must be disjoint from every input/output. Non-overlap and borrowed
 * allocation validity are caller obligations. Preflight errors leave arrays
 * unchanged. Host completes synchronously; global runtime failure may leave
 * partial output. Row failures return call SUCCESS with typed row statuses. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_uncertainty_host(
    const cugeo_raster_sensor_model *model, const cugeo_raster_rpc_uncertainty_options *options,
    size_t count, const double *points, const double *noise, const uint8_t *known,
    double *values, size_t capacity, uint32_t *statuses, size_t status_capacity,
    cugeo_raster_error *error);
/* Same packed arrays in the current CUDA context. Returns native execution;
 * inputs/outputs, stream and context outlive its close. Model/options are copied.
 * No device-to-host coordinate/solver fallback. Budget counts retained caller
 * backings, native resource control and device payload, excluding unmeasured
 * driver/runtime-private storage. Failure after submission drains its stream.
 * Feature-off stub returns CUDA_UNAVAILABLE. A valid output slot is null on
 * failure; caller arrays are unspecified after a runtime submission failure. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sensor_model_uncertainty_cuda(
    const cugeo_raster_sensor_model *model, const cugeo_raster_rpc_uncertainty_options *options,
    size_t count, const double *points, const double *noise, const uint8_t *known,
    double *values, size_t capacity, uint32_t *statuses, size_t status_capacity,
    uintptr_t stream, size_t budget, cugeo_raster_rpc_uncertainty_execution **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_uncertainty_execution_query(
    cugeo_raster_rpc_uncertainty_execution *execution, uint32_t *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_uncertainty_execution_wait(
    cugeo_raster_rpc_uncertainty_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_uncertainty_execution_close(
    cugeo_raster_rpc_uncertainty_execution **execution, cugeo_raster_error *error);

/* Reusable W1 RPC00B + raster-DEM library surface. Host geometry writes into
 * aligned caller scratch and the returned geometry retains that exclusive
 * borrow until release. Geometry and sampling are separate so callers can
 * decode only the exact source window. All descriptors require exact v1 size,
 * zero flags, and zero reserved fields. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_terrain_plan_create_raster(
    const cugeo_raster_terrain_options_v1 *options,
    cugeo_raster_terrain_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_terrain_plan_release(cugeo_raster_terrain_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_terrain_plan_close_v1(
    cugeo_raster_terrain_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_terrain_plan_explain(
    const cugeo_raster_terrain_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_plan_create(
    const cugeo_raster_sensor_model *sensor, const cugeo_raster_terrain_plan *terrain,
    const cugeo_raster_orthorect_options_v1 *options,
    cugeo_raster_orthorect_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_plan_release(cugeo_raster_orthorect_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_plan_close_v1(
    cugeo_raster_orthorect_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_plan_explain(
    const cugeo_raster_orthorect_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_plan_scratch_bytes(
    const cugeo_raster_orthorect_plan *plan,
    const cugeo_raster_orthorect_tile_v1 *tile, size_t *bytes,
    size_t *alignment, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_host(
    const cugeo_raster_orthorect_plan *plan, const cugeo_raster_terrain_io_v1 *terrain,
    const cugeo_raster_orthorect_tile_v1 *tile, void *scratch,
    size_t scratch_bytes, cugeo_raster_orthorect_geometry **output,
    cugeo_raster_geometry_result_v1 *result, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_sample_host(
    const cugeo_raster_orthorect_plan *plan,
    const cugeo_raster_orthorect_geometry *geometry,
    const cugeo_raster_orthorect_io_v1 *io, cugeo_raster_orthorect_result_v1 *result,
    cugeo_raster_error *error);
/* Convenience full-source/full-destination host call. It materializes geometry
 * internally but never copies source imagery. Use the two-phase calls above
 * for caller-owned geometry scratch and exact-ROI decode. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_host(
    const cugeo_raster_orthorect_plan *plan, const cugeo_raster_terrain_io_v1 *terrain,
    const cugeo_raster_orthorect_io_v1 *io, cugeo_raster_orthorect_result_v1 *result,
    cugeo_raster_error *error);

/* CUDA geometry uses caller-owned scratch and status in the prepared current
 * context. maximum_pixels is an explicit capacity. The explicit stream may
 * be a default token; defaults use an ordered managed stream retained through
 * completion. Geometry result is readable only after query reports complete
 * or wait succeeds. Release drains outstanding work. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_prepare_cuda(
    const cugeo_raster_orthorect_plan *plan, uintptr_t cuda_context,
    size_t maximum_pixels, cugeo_raster_orthorect_prepared **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_prepared_release(cugeo_raster_orthorect_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_prepared_close_v1(
    cugeo_raster_orthorect_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_cuda_scratch_bytes(
    const cugeo_raster_orthorect_prepared *prepared,
    const cugeo_raster_orthorect_tile_v1 *tile, size_t *bytes,
    size_t *alignment, size_t *coordinate_workspace_upper_bound,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_cuda_enqueue(
    const cugeo_raster_orthorect_prepared *prepared,
    const cugeo_raster_terrain_io_v1 *terrain,
    const cugeo_raster_orthorect_tile_v1 *tile, void *scratch,
    size_t scratch_bytes, uint8_t *status, size_t status_bytes,
    uintptr_t stream, cugeo_raster_orthorect_geometry **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_query(
    const cugeo_raster_orthorect_geometry *geometry, int *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_wait(
    const cugeo_raster_orthorect_geometry *geometry, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_result(
    const cugeo_raster_orthorect_geometry *geometry,
    cugeo_raster_geometry_result_v1 *result, cugeo_raster_error *error);
/* A host geometry closes immediately. For a CUDA geometry, close_v1 activates
 * the stored context, drains only this geometry's stream/event/coordinate
 * chain, destroys its resources, and restores the caller context. A null
 * owner-slot is invalid; a non-null slot containing null is an idempotent
 * success. An activation, completion, or destroy failure leaves the exact
 * wrapper in *geometry for retry and all caller owners must remain live.
 * Caller-context restoration failure terminates the process because returning
 * under the geometry context cannot be made safe. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_close_v1(
    cugeo_raster_orthorect_geometry **geometry, cugeo_raster_error *error);
/* Compatibility destructor fallback. It terminates the process if completion,
 * cleanup, or caller-context restoration cannot be proven. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_geometry_release(cugeo_raster_orthorect_geometry *geometry);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_sample_cuda_enqueue(
    const cugeo_raster_orthorect_geometry *geometry,
    const cugeo_raster_orthorect_io_v1 *io, uintptr_t stream,
    cugeo_raster_orthorect_execution **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_execution_query(
    cugeo_raster_orthorect_execution *execution, int *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_execution_wait(
    cugeo_raster_orthorect_execution *execution, cugeo_raster_error *error);
/* Final receipt becomes readable only after query reports complete or wait
 * succeeds. Exactly result_transfer_bytes are copied device-to-host to build
 * it; ABI v1 currently reports 64 bytes. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_execution_result(
    const cugeo_raster_orthorect_execution *execution,
    cugeo_raster_orthorect_result_v1 *result, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_execution_compute_receipt_v1(
    const cugeo_raster_orthorect_execution *execution,
    cugeo_raster_compute_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_cuda_result_transfer_bytes(
    size_t *bytes, cugeo_raster_error *error);
/* Release drains under the stored context without materializing the optional
 * host result. On error the handle and every native owner remain valid and
 * must be retried; caller buffers stay live. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_execution_release(
    cugeo_raster_orthorect_execution *execution, cugeo_raster_error *error);
/* Atomic owner-slot form of release. Null owner slots are invalid; null
 * handles are idempotent successes. Failures preserve the exact handle. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_execution_close_v1(
    cugeo_raster_orthorect_execution **execution, cugeo_raster_error *error);

/* Bounded native file convenience layered over the low-level library surface.
 * Backend fields are explicit; no automatic selection or fallback occurs.
 * A receipt handle is returned after synchronous execution so JSON can be read
 * without executing twice. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_plan_open(
    const cugeo_raster_orthorect_plan *plan, const char *image_path,
    const char *dem_path, const cugeo_raster_orthorect_file_options_v1 *options,
    cugeo_raster_orthorect_file_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_file_plan_release(cugeo_raster_orthorect_file_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_plan_close_v1(
    cugeo_raster_orthorect_file_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_plan_explain(
    const cugeo_raster_orthorect_file_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_host_buffers_create(
    cugeo_raster_orthorect_host_buffers **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_host_buffers_release(cugeo_raster_orthorect_host_buffers *buffers);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_host_buffers_close_v1(
    cugeo_raster_orthorect_host_buffers **buffers, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_host_buffers_retained_bytes(
    const cugeo_raster_orthorect_host_buffers *buffers, size_t *bytes,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_cancellation_create(
    cugeo_raster_orthorect_cancellation **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_cancellation_cancel(
    cugeo_raster_orthorect_cancellation *cancellation);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_cancellation_release(
    cugeo_raster_orthorect_cancellation *cancellation);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_cancellation_close_v1(
    cugeo_raster_orthorect_cancellation **cancellation, cugeo_raster_error *error);
/* execution is initialized to null before ordinary validation. Once file
 * execution begins, both success and an execution/runtime/cancellation error
 * can return a non-null receipt handle describing the completed prefix. The
 * caller must therefore inspect *execution on every return and close any
 * non-null handle with cugeo_raster_orthorect_file_execution_close_v1 (or the
 * legacy release fallback). Failures
 * before execution begins leave it null. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_execute_host(
    const cugeo_raster_orthorect_file_plan *plan,
    const cugeo_raster_orthorect_file_output_v1 *output,
    const cugeo_raster_orthorect_cancellation *cancellation,
    cugeo_raster_orthorect_host_buffers *buffers,
    cugeo_raster_orthorect_file_execution **execution, cugeo_raster_error *error);
/* Synchronous CUDA file composition on one explicit stream.
 * Native TIFF image decode remains host-resident and is reported as an H2D
 * transfer; an explicitly selected nvTIFF decoder remains the narrow C3
 * device-resident route. No backend fallback occurs. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_execute_cuda(
    const cugeo_raster_orthorect_file_plan *plan, uintptr_t cuda_context,
    uintptr_t cuda_stream, size_t maximum_pixels,
    const cugeo_raster_orthorect_cuda_file_arena_v1 *arena,
    const cugeo_raster_orthorect_file_output_v1 *output,
    const cugeo_raster_orthorect_cancellation *cancellation,
    cugeo_raster_orthorect_file_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_execution_receipt(
    const cugeo_raster_orthorect_file_execution *execution, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_orthorect_file_execution_release(
    cugeo_raster_orthorect_file_execution *execution);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_orthorect_file_execution_close_v1(
    cugeo_raster_orthorect_file_execution **execution, cugeo_raster_error *error);

/* Bounded-memory streaming temporal composition. Handles own only native
 * metadata and replay ledgers; the pixel-dependent state is the aligned
 * caller workspace returned by state_bytes. The caller must keep it alive and
 * exclusively borrowed until session release. Validation errors do not modify
 * workspace, session state, or output buffers. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reducer_create(
    const cugeo_raster_reducer_options_v1 *options, cugeo_raster_reducer **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_reducer_release(cugeo_raster_reducer *reducer);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reducer_close_v1(
    cugeo_raster_reducer **reducer, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reducer_explain(
    const cugeo_raster_reducer *reducer, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_create(
    const cugeo_raster_composite_options_v1 *options,
    const cugeo_raster_reducer *reducer, cugeo_raster_composite_plan **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_composite_plan_release(cugeo_raster_composite_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_close_v1(
    cugeo_raster_composite_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_explain(
    const cugeo_raster_composite_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_receipt_v2(
    const cugeo_raster_composite_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_compute_receipt_v2(
    const cugeo_raster_composite_plan *plan,
    cugeo_raster_composite_compute_receipt_v2 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_state_bytes(
    const cugeo_raster_composite_plan *plan,
    const cugeo_raster_composite_tile_v1 *tile, size_t *bytes,
    size_t *alignment, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_plan_tiles(
    const cugeo_raster_composite_plan *plan, size_t preferred_width,
    size_t preferred_height, size_t memory_budget_bytes, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_begin(
    const cugeo_raster_composite_plan *plan,
    const cugeo_raster_composite_tile_v1 *tile, void *workspace,
    size_t workspace_bytes, cugeo_raster_composite_host_session **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_accumulate(
    cugeo_raster_composite_host_session *session,
    const cugeo_raster_candidate_v1 *candidate, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_next_pass(
    cugeo_raster_composite_host_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_finalize(
    cugeo_raster_composite_host_session *session,
    const cugeo_raster_composite_output_v1 *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_receipt(
    const cugeo_raster_composite_host_session *session, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/* Additive schema-v2 layout/route/resource/timing receipt. This does not
 * enlarge or reinterpret any v1 descriptor or the v1 lifecycle JSON. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_receipt_v2(
    const cugeo_raster_composite_host_session *session, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_compute_receipt_v2(
    const cugeo_raster_composite_host_session *session,
    cugeo_raster_composite_compute_receipt_v2 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_composite_host_session_release(
    cugeo_raster_composite_host_session *session);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_host_session_close_v1(
    cugeo_raster_composite_host_session **session, cugeo_raster_error *error);

/* Reusable CUDA temporal composition. The prepared object is context-bound;
 * each session is bound to one caller-created stream; 0, 1, and 2 are
 * rejected. State, scratch, candidates, outputs, and their owners remain live
 * through successful drain.
 * Session/execution release can fail if completion cannot be proven and then
 * leaves the handle valid for retry after restoring the owning context.
 * Candidate-status validation is asynchronous: invalid device status is
 * reported by next_pass/finalize before selection or output mutation. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_prepare_cuda(
    const cugeo_raster_composite_plan *plan, uintptr_t cuda_context,
    cugeo_raster_composite_prepared **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_composite_prepared_release(cugeo_raster_composite_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_prepared_close_v1(
    cugeo_raster_composite_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_state_layout(
    const cugeo_raster_composite_prepared *prepared,
    const cugeo_raster_composite_cuda_tile_v1 *tile,
    cugeo_raster_composite_cuda_layout_v1 *layout, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_begin(
    const cugeo_raster_composite_prepared *prepared,
    const cugeo_raster_composite_cuda_begin_v1 *begin,
    cugeo_raster_composite_cuda_session **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_accumulate(
    cugeo_raster_composite_cuda_session *session,
    const cugeo_raster_composite_cuda_candidate_v1 *candidate,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_next_pass(
    cugeo_raster_composite_cuda_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_finalize(
    cugeo_raster_composite_cuda_session *session,
    const cugeo_raster_composite_cuda_output_v1 *output,
    cugeo_raster_composite_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_status(
    const cugeo_raster_composite_cuda_session *session,
    cugeo_raster_composite_cuda_status_v1 *status, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_receipt_v2(
    const cugeo_raster_composite_cuda_session *session, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_compute_receipt_v2(
    const cugeo_raster_composite_cuda_session *session,
    cugeo_raster_composite_compute_receipt_v2 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_cancel(
    cugeo_raster_composite_cuda_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_release(
    cugeo_raster_composite_cuda_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_cuda_session_close_v1(
    cugeo_raster_composite_cuda_session **session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_execution_query(
    cugeo_raster_composite_execution *execution, int *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_execution_wait(
    cugeo_raster_composite_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_execution_receipt_v2(
    const cugeo_raster_composite_execution *execution, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_execution_compute_receipt_v2(
    const cugeo_raster_composite_execution *execution,
    cugeo_raster_composite_compute_receipt_v2 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_execution_release(
    cugeo_raster_composite_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_composite_execution_close_v1(
    cugeo_raster_composite_execution **execution, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_validity_convert(
    const cugeo_raster_validity_io *io, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_plan_create(const cugeo_raster_warp_options *options,
                                          cugeo_raster_plan **output,
                                          cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_plan_release(cugeo_raster_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_plan_close_v1(
    cugeo_raster_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_plan_explain(const cugeo_raster_plan *plan,
                                           char *buffer, size_t capacity,
                                           size_t *required,
                                           cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_plan_tiles(
    const cugeo_raster_plan *plan, size_t preferred_width,
    size_t preferred_height, size_t device_budget_bytes, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_warp_host(const cugeo_raster_plan *plan,
                                        const cugeo_raster_warp_io *io,
                                        cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_warp_host_with_receipt_v1(
    const cugeo_raster_plan *plan, const cugeo_raster_warp_io *io,
    cugeo_raster_compute_receipt_v1 *receipt, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_copy_host_v1(
    const cugeo_raster_layout_copy_io_v1 *io,
    cugeo_raster_layout_copy_receipt_v1 *receipt, cugeo_raster_error *error);

/* Explicit, CUDA-feature-gated layout conversion. Destroy functions are
 * null-safe through pointer-to-handle arguments; repeated wait/query before
 * destroy and repeated destroy are idempotent. Stream values 0 and 1 select
 * the legacy default stream; 2 selects the submitting thread's default stream.
 * Destroy waits only for this execution's event, never the device. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_prepare_v1(
    const cugeo_raster_layout_cuda_options_v1 *options,
    cugeo_raster_layout_cuda_prepared **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_prepared_destroy_v1(
    cugeo_raster_layout_cuda_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_enqueue_v1(
    const cugeo_raster_layout_cuda_prepared *prepared,
    const cugeo_raster_layout_cuda_io_v1 *io, uintptr_t stream,
    cugeo_raster_layout_cuda_execution **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_execution_query_v1(
    cugeo_raster_layout_cuda_execution *execution, int *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_execution_wait_v1(
    cugeo_raster_layout_cuda_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_execution_receipt_v1(
    const cugeo_raster_layout_cuda_execution *execution,
    cugeo_raster_layout_cuda_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_layout_cuda_execution_destroy_v1(
    cugeo_raster_layout_cuda_execution **execution, cugeo_raster_error *error);

/* Optional additive CUDA-runtime BIP owner. Capacity is checked against the
 * exact requested pitch-times-height allocation before cudaMalloc is called.
 * Destroy is fallible: retained foreign owners or cudaFree failure leave the
 * handle and device pointer valid for retry. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_cuda_bip_allocation_create_v1(
    const cugeo_raster_cuda_bip_allocation_options_v1 *options,
    cugeo_raster_cuda_bip_allocation **output,
    cugeo_raster_cuda_bip_allocation_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_cuda_bip_allocation_get_info_v1(
    const cugeo_raster_cuda_bip_allocation *allocation,
    cugeo_raster_cuda_bip_allocation_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_cuda_bip_allocation_get_raster_v1(
    const cugeo_raster_cuda_bip_allocation *allocation,
    cugeo_raster_raster_v1 *raster, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_cuda_bip_allocation_get_owner_v1(
    const cugeo_raster_cuda_bip_allocation *allocation,
    cugeo_raster_cuda_owner_v1 *owner, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_cuda_bip_allocation_destroy_v1(
    cugeo_raster_cuda_bip_allocation **allocation, cugeo_raster_error *error);

/* After non-aliasing and exact output-size preflight, these prepared-host
 * calls initialize every valid-size output record to semantic zeros while
 * preserving its ABI size header; execute also preserves copy.abi_size.
 * Create similarly nulls a non-aliased handle output before ordinary
 * validation. Aliased outputs and records with a wrong ABI size are left
 * untouched. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepared_layout_copy_host_memory_v1(
    const cugeo_raster_layout_copy_io_v1 *io,
    const cugeo_raster_prepared_layout_copy_options_v1 *options,
    cugeo_raster_prepared_layout_copy_memory_v1 *memory, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepared_layout_copy_host_create_v1(
    const cugeo_raster_layout_copy_io_v1 *io,
    const cugeo_raster_prepared_layout_copy_options_v1 *options,
    cugeo_raster_prepared_layout_copy_host **output,
    cugeo_raster_prepared_layout_copy_memory_v1 *memory, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepared_layout_copy_host_execute_v1(
    const cugeo_raster_prepared_layout_copy_host *prepared,
    const cugeo_raster_layout_copy_io_v1 *io,
    cugeo_raster_prepared_layout_copy_receipt_v1 *receipt,
    cugeo_raster_error *error);
/* Null-safe. The caller must synchronize release against execute. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_prepared_layout_copy_host_release_v1(
    cugeo_raster_prepared_layout_copy_host *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepared_layout_copy_host_close_v1(
    cugeo_raster_prepared_layout_copy_host **prepared, cugeo_raster_error *error);

/* Optional CUDA feature. Device buffers, bitmaps, and status remain owned by
 * the caller until execution completes. cuda_context and stream are opaque
 * CUcontext/CUstream pointer values. Affine and reprojection compute admit
 * live streams in the bound current context, including null/default,
 * legacy-default and per-thread-default handles 0, 1 and 2. Other operation
 * families retain their documented stream admission. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepare_cuda(const cugeo_raster_plan *plan,
                                           uintptr_t cuda_context,
                                           cugeo_raster_prepared **output,
                                           cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_prepared_release(cugeo_raster_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepared_close_v1(
    cugeo_raster_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_warp_cuda_enqueue(
    const cugeo_raster_prepared *prepared, const cugeo_raster_warp_io *io,
    uintptr_t stream, cugeo_raster_execution **output, cugeo_raster_error *error);

/* Optional exact four-scene sample-to-minimum leaf. The four sources and
 * destination are CUDA UInt16 C3 tight/pitched BIP. It performs four ordered
 * launches, allocates no operation memory, materializes no candidate raster,
 * transfers no data, and never selects another backend. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_prepare_cuda_v1(
    const cugeo_raster_sample_minimum_spec_v1 *specification, uintptr_t context,
    cugeo_raster_sample_minimum_prepared **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_sample_minimum_prepared_release_v1(
    cugeo_raster_sample_minimum_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_prepared_close_v1(
    cugeo_raster_sample_minimum_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_enqueue_v1(
    const cugeo_raster_sample_minimum_prepared *prepared,
    const cugeo_raster_sample_minimum_io_v1 *io, uintptr_t stream,
    cugeo_raster_sample_minimum_receipt_v1 *receipt,
    cugeo_raster_sample_minimum_execution **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_execution_query_v1(
    cugeo_raster_sample_minimum_execution *execution, uint32_t *complete,
    cugeo_raster_sample_minimum_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_execution_wait_v1(
    cugeo_raster_sample_minimum_execution *execution,
    cugeo_raster_sample_minimum_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_execution_explain_v1(
    const cugeo_raster_sample_minimum_execution *execution, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sample_minimum_execution_close_v1(
    cugeo_raster_sample_minimum_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_sample_minimum_execution_release_v1(
    cugeo_raster_sample_minimum_execution *execution);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_execution_query(cugeo_raster_execution *execution,
                                              int *complete,
                                              cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_execution_wait(cugeo_raster_execution *execution,
                                             cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_execution_receipt_v1(
    const cugeo_raster_execution *execution, cugeo_raster_compute_receipt_v1 *receipt,
    cugeo_raster_error *error);
/* close_v1 has the same null/idempotence/retry/restoration contract documented
 * for cugeo_raster_orthorect_geometry_close_v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_execution_close_v1(
    cugeo_raster_execution **execution, cugeo_raster_error *error);
/* Compatibility destructor fallback. It terminates unless wait, event cleanup,
 * and caller-context restoration all succeed. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_execution_release(cugeo_raster_execution *execution);

typedef enum cugeo_raster_grid_override_kind {
  CUGEO_RASTER_GRID_OVERRIDE_NONE = 0,
  CUGEO_RASTER_GRID_OVERRIDE_RESOLUTION = 1,
  CUGEO_RASTER_GRID_OVERRIDE_DIMENSIONS = 2
} cugeo_raster_grid_override_kind;

/* Inactive fields must be zero. Resolution components are positive axis units;
 * dimensions are positive counts. Overrides apply to the rounded suggestion. */
typedef struct cugeo_raster_grid_override {
  uint32_t abi_size;
  uint32_t kind;
  double resolution[2];
  size_t width;
  size_t height;
} cugeo_raster_grid_override;

/* Synchronous host suggestion from a pixel-corner planning grid and complete
 * borrowed CRS definitions in traditional X/Y units. The selected forward
 * source and complete inverse-check domains are certified; every required
 * numerical row is checked. No operation is reselected for inversion.
 * use_bounds_proxy is 0 for a planning affine, or 1 to derive Rasterio array
 * bounds and an axis-aligned proxy from an original sampling affine. Source
 * dimensions are retained and image sampling is unchanged. Other values are
 * invalid. Source, request and output must be disjoint. output->abi_size is required;
 * failures clear output dimensions/coefficients. Invalid source/inversion is
 * INVALID_ARGUMENT, unprovable/failed domains UNSUPPORTED, unrepresentable
 * coefficients/scales BUFFER_ERROR, and dimension/count overflow or allocation
 * exhaustion RESOURCE_LIMIT. No image access or CUDA execution. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_suggested_output(
    const cugeo_raster_grid *source, uint32_t use_bounds_proxy,
    const char *source_crs, const char *target_crs,
    const cugeo_raster_grid_override *request, cugeo_raster_grid *output,
    cugeo_raster_error *error);

/* Bounds-based adapter to the same native suggestion. bounds addresses four
 * doubles [left,bottom,right,top] in source X/Y units and must not alias output.
 * A north-up planning proxy is constructed natively; no sampling affine or
 * pixels are changed. Other arguments, failures and ownership follow
 * cugeo_raster_suggested_output. Collapsed or reversed projected bounds are
 * invalid; reversed geographic X is an unsupported antimeridian crossing. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_calculate_default_transform(
    size_t width, size_t height, const double *bounds, const char *source_crs,
    const char *target_crs, const cugeo_raster_grid_override *request,
    cugeo_raster_grid *output, cugeo_raster_error *error);

/* Synchronous host grid alignment in world units. source/output are disjoint;
 * output->abi_size must equal sizeof(*output). Failure clears output dimensions
 * and coefficients. Non-north-up grids return UNSUPPORTED; derived overflow
 * returns BUFFER_ERROR. No image buffers or CUDA work are involved. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_aligned_target(
    const cugeo_raster_grid *source, double xres, double yres,
    cugeo_raster_grid *output, cugeo_raster_error *error);

/** Extent-free host affine coordinates in native [c,a,b,f,d,e] order.
 * xy adds column_offset/row_offset before applying the full map. All arrays
 * contain count doubles; null arrays are allowed only for count == 0. Input
 * and output arrays must not overlap. Outputs may be partially written on
 * failure. Coefficients, offsets, inputs and results must be finite, and the
 * linear part must pass native nonsingularity admission (INVALID_ARGUMENT).
 * Count overflow returns BUFFER_ERROR. No extent, CRS or CUDA is required. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_affine_xy(
    const double *transform, const double *rows, const double *columns,
    size_t count, double column_offset, double row_offset,
    double *xs, double *ys, cugeo_raster_error *error);

/** Invert an affine and return row before column without clipping.
 * floor is 0 for continuous coordinates or 1 for exact floor with no bias.
 * Results are doubles with no integer-width restriction. Requires finite
 * representable inverse coefficients and finite inputs/results; violations
 * return INVALID_ARGUMENT. Non-null outputs are zeroed on failure. Transform
 * points to six native [c,a,b,f,d,e] coefficients; outputs must not overlap
 * each other or transform. Completes on the host and retains no storage. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_affine_rowcol(
    const double *transform, double x, double y, uint32_t floor,
    double *row, double *column, cugeo_raster_error *error);

/** Invert a native [c,a,b,f,d,e] affine once for count host X/Y pairs.
 * Return doubles in row/column order. Floor is 0 for continuous coordinates
 * or 1 for exact floor without an integer bound. Array lengths, nullability,
 * non-overlap, partial writes and statuses follow cugeo_raster_affine_xy.
 * Inverse admission also requires representable coefficients for count == 0. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_affine_rowcol_batch(
    const double *transform, const double *xs, const double *ys, size_t count,
    uint32_t floor, double *rows, double *columns, cugeo_raster_error *error);

/** Compute four host bounds [west,south,east,north] in coordinate units.
 * Native [c,a,b,f,d,e] coefficients and output storage must be disjoint.
 * Height and width are finite nonnegative pixel extents (INVALID_ARGUMENT).
 * Singular affines are allowed. Reflected axis-aligned edges remain unsorted;
 * rotated or sheared affines use the extrema of all four corners. Nonfinite
 * coefficients or corners return BUFFER_ERROR. Failure leaves output intact. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_affine_bounds(
    const double *transform, double height, double width, double *output,
    cugeo_raster_error *error);


/* Complete CRS definitions are borrowed until return. bounds/output address
 * disjoint four-double arrays [left,bottom,right,top] in traditional X/Y units.
 * Samples include endpoints plus densify_pts interior points on each edge.
 * The coordinate owner certifies the entire closed domain; any failed sample
 * returns UNSUPPORTED. Geographic targets need densify_pts >= 2. Failure zeros
 * output. Points and lines are admitted; count overflow returns RESOURCE_LIMIT. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_transform_bounds(
    const char *source_crs, const char *target_crs, const double *bounds,
    size_t densify_pts, double *output, cugeo_raster_error *error);

/* Shared cugeo-proj adapter. cugeo-raster owns grids and sampling; cugeo-proj owns the
 * destination-CRS to source-CRS coordinate operation. */
/* Optional host preparation admission: zero budget is unbounded and requires
 * retained_input_bytes=0. A positive budget admits known requested storage,
 * including simultaneously retained caller input, before growth. Opaque
 * coordinate resources remain unknown; this is not process-memory isolation.
 * Optional retained_host_bytes excludes declared caller input and survives in
 * the plan through execution. Failures set output=NULL and the count to zero.
 * RESOURCE_LIMIT is code 8. Text is borrowed until return. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_plan_create(
    const cugeo_raster_reproject_options *options, size_t memory_budget_bytes, size_t retained_input_bytes, size_t *retained_host_bytes,
    cugeo_raster_reproject_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_reproject_plan_release(cugeo_raster_reproject_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_plan_close_v1(
    cugeo_raster_reproject_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_plan_explain(
    const cugeo_raster_reproject_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_host(
    const cugeo_raster_reproject_plan *plan, const cugeo_raster_warp_io *io,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_host_with_receipt_v1(
    const cugeo_raster_reproject_plan *plan, const cugeo_raster_warp_io *io,
    cugeo_raster_compute_receipt_v1 *receipt, cugeo_raster_error *error);

/* Optional CUDA + cugeo-proj path. Scratch is 33 bytes per affine output pixel,
 * 58 per RPC output pixel; query cuda_scratch_bytes for checked sizing. It remains
 * caller-owned and live through execution. maximum_pixels reserves the
 * reusable cugeo-proj workspace capacity and bounds every submitted destination
 * tile. The prepared object serializes enqueues through that workspace; use
 * one prepared object per concurrent stream. Every stage is enqueued on the
 * supplied stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_plan_cuda_scratch_bytes(
    const cugeo_raster_reproject_plan *plan, size_t destination_width,
    size_t destination_height, size_t *bytes, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_prepare_cuda(
    const cugeo_raster_reproject_plan *plan, uintptr_t cuda_context,
    size_t maximum_pixels, cugeo_raster_reproject_prepared **output,
    cugeo_raster_error *error);
/* JSON facts: exact workspace_bytes and the coordinate owner's preparation
 * accounting. No device work or completion wait. Caller-buffer text query. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_prepared_explain(
    const cugeo_raster_reproject_prepared *prepared, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_reproject_prepared_release(
    cugeo_raster_reproject_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_prepared_close_v1(
    cugeo_raster_reproject_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_cuda_enqueue(
    const cugeo_raster_reproject_prepared *prepared, const cugeo_raster_warp_io *io,
    void *scratch, size_t scratch_bytes, uintptr_t stream,
    cugeo_raster_reproject_execution **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_execution_query(
    cugeo_raster_reproject_execution *execution, int *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_execution_wait(
    cugeo_raster_reproject_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_execution_receipt_v1(
    const cugeo_raster_reproject_execution *execution,
    cugeo_raster_compute_receipt_v1 *receipt, cugeo_raster_error *error);
/* Owned RPC/terrain scratch peak and explicit additional wait counts. NULL/0
 * queries the UTF-8 JSON size including NUL; this submits no device work. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_execution_memory(
    const cugeo_raster_reproject_execution *execution, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/* close_v1 drains the downstream sampler, finalizes the coordinate execution,
 * then destroys the sampler event while retaining prepared/workspace state.
 * It has the same null/idempotence/retry/restoration contract documented for
 * cugeo_raster_orthorect_geometry_close_v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_reproject_execution_close_v1(
    cugeo_raster_reproject_execution **execution, cugeo_raster_error *error);
/* Compatibility destructor fallback; any unprovable completion or cleanup
 * failure terminates the process. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_reproject_execution_release(
    cugeo_raster_reproject_execution *execution);

/* Native TIFF/BigTIFF metadata and uncompressed host reads. The parser is
 * always present and has no GDAL dependency. image_index addresses the
 * explicitly reported IFD/SubIFD list. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_open_v1(
    const char *path, cugeo_raster_dataset **output, cugeo_raster_error *error);
/* Open with an explicit byte-bounded LRU of encoded chunks for repeated host
 * windows. A zero capacity disables caching, as cugeo_raster_dataset_open_v1
 * does. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_open_cached_v1(
    const char *path, size_t cache_capacity_bytes, cugeo_raster_dataset **output,
    cugeo_raster_error *error);
/* Uncached source metadata under the native requested-payload cap. Retained
 * input is charged during open and typed metadata queries. Reopening charges
 * old/new snapshot overlap during construction. Coordinate/XML/transport private
 * storage remains unobserved; no process-memory or isolation bound is implied. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_open_bounded(
    const char *path, size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_raster_dataset **output, cugeo_raster_error *error);
/* Primary image facts without catalog copying. flags bit0 requests nodata;
 * bit1 requests a stored transform; bit2 requests CRS text under positive
 * budget_bytes. retained_input_bytes covers concurrent caller controls/outputs;
 * native source metadata is charged automatically. Other bits/reserved are zero.
 * Dimensions/type and admitted retained/opening payload are always returned;
 * zero retained bytes means an external unadmitted source, not zero storage.
 * Scalar requests perform no CRS interpretation, catalog copy or device query.
 * CRS uses the existing definition owner; crs_bytes includes NUL (0 if absent).
 * NULL/0 queries the count before caller growth. The query admits simultaneous
 * native text and a six-byte-per-UTF8-byte presentation reservation (C buffer,
 * byte copy and up to four-byte Unicode storage); query_peak_bytes describes
 * that admission bound, not process memory. Opaque provider storage is unknown.
 * Output aliases neither source nor error. Invalid size/flags are refused. */
typedef struct cugeo_raster_file_source_facts {
  uint32_t abi_size;
  uint32_t flags;
  size_t width;
  size_t height;
  size_t bands;
  uint32_t sample_type;
  uint32_t has_nodata;
  double nodata;
  uint32_t has_transform;
  uint32_t reserved;
  double transform[6];
  size_t retained_bytes;
  size_t opening_peak_bytes;
  size_t budget_bytes;
  size_t retained_input_bytes;
  size_t crs_bytes;
  size_t query_peak_bytes;
} cugeo_raster_file_source_facts;
typedef enum cugeo_raster_file_source_kind {
  CUGEO_RASTER_FILE_SOURCE_TIFF = 1,
  CUGEO_RASTER_FILE_SOURCE_JPEG2000 = 2
} cugeo_raster_file_source_kind;
/* Borrowed codec-discriminated handle. TIFF uses cugeo_raster_dataset;
 * JPEG2000 uses cugeo_raster_jpeg2000_source. A file controller snapshots and
 * retains its admitted input independently of subsequent caller close. */
typedef struct cugeo_raster_file_source {
  uint32_t abi_size;
  uint32_t kind;
  const void *handle;
} cugeo_raster_file_source;
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_source_get_facts(
    const cugeo_raster_file_source *dataset, cugeo_raster_file_source_facts *output,
    char *crs, size_t capacity, cugeo_raster_error *error);
/* JSON requested-payload facts, or null for a source opened without admission.
 * The ordinary two-call string-output contract applies. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_memory_info(
    const cugeo_raster_dataset *dataset, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_dataset_release_v1(
    cugeo_raster_dataset *dataset);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_info_v1(
    const cugeo_raster_dataset *dataset, cugeo_raster_dataset_info_v1 *info,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_image_info_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    cugeo_raster_image_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_georeference_v1(
    const cugeo_raster_dataset *dataset, cugeo_raster_georeference_v1 *georeference,
    cugeo_raster_error *error);
/* Metadata-complete synchronous host or exact CUDA-device output. Plan creation validates the
 * complete profile and source layout before any destination file is created.
 * Execute writes a same-directory temporary file, reopens it through the
 * native parser, and atomically publishes it. Unsupported metadata is an
 * error; it is never omitted. The plan copies all profile metadata and does
 * not retain the source pointer. */
/* Creation copies either a typed profile or primitive creation options,
 * exclusively. No samples are borrowed and no destination is published.
 * Relative destinations bind to the creation directory; receipts retain the supplied spelling.
 * Mutation completes copying or encoding on the supplied stream; backing_bytes
 * names the whole retained allocation, including storage outside a view.
 * Mutation has no publication receipt. Successful close validates and publishes
 * once. Release aborts; it never publishes. Calls on one session are serialized.
 * Profile band indexes are zero-based. Query buffers use element capacities;
 * a null buffer with zero capacity probes the required count. */
/* Fold a canonical driver spelling through native creation admission.
 * Returns its write-driver code; aliases are unsupported. Output is zero on failure. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_normalize_driver(
    const char *name, uint32_t *driver, cugeo_raster_error *error);

/* Query the entire mapped CUDA allocation containing pointer in the current
 * context. Unknown extent is a typed refusal. On failure, outputs are zero
 * (device is -1). No stream work or context switch is performed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_device_facts(
    uint64_t pointer, uint64_t *base, uint64_t *backing_bytes, int32_t *device,
    uint64_t *available_bytes, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_create(
    const char *path, const cugeo_raster_raster_write_profile_v1 *profile,
    const cugeo_raster_writer_option *creation, uint64_t creation_count,
    const cugeo_raster_writer_session_options *options,
    cugeo_raster_writer_session **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_write(
    cugeo_raster_writer_session *session, const cugeo_raster_native_raster_v1 *source,
    uint64_t backing_bytes, uintptr_t stream, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_preflight_bands(
    const cugeo_raster_writer_session *session, const uint64_t *indexes, uint64_t count,
    cugeo_raster_error *error);
/** Synchronously replaces one dataset HW byte/bool mask window; nonzero is valid.
 * NULL window means full replacement; otherwise use integral in-bounds geometry
 * with no resizing/fill/boundless flags. Internal full-resolution GTiff only.
 * Host input accepts positive strides and stream=0; CUDA requires tight HW on
 * an explicit stream already ordered after its producer. Source and
 * complete backing remain live through return, including failure draining.
 * First partial mutation leaves untouched validity invalid. Close alone publishes. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_write_mask(
    cugeo_raster_writer_session *session, const cugeo_raster_native_raster_v1 *source,
    uint64_t backing_bytes, const cugeo_raster_read_geometry_request *window,
    uintptr_t stream, cugeo_raster_error *error);
/* Validates session state and immutable CUDA encoding capability without
 * inspecting source buffers, initializing CUDA or selecting residency. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_preflight_device(
    const cugeo_raster_writer_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_preflight_window(
    const cugeo_raster_writer_session *session, const cugeo_raster_read_geometry_request *request,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_close(
    cugeo_raster_writer_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_abort(
    cugeo_raster_writer_session *session, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_writer_session_release(
    cugeo_raster_writer_session *session);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_receipt(
    const cugeo_raster_writer_session *session, cugeo_raster_raster_write_receipt_v1 *output,
    uint32_t *present, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_budget(
    const cugeo_raster_writer_session *session, cugeo_raster_writer_budget *output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_profile(
    const cugeo_raster_writer_session *session, cugeo_raster_writer_profile_info *output,
    cugeo_raster_error *error);
/** Copies accepted creation domains and band text into a detached snapshot.
 * Native snapshot band indexes are zero-based; release with metadata_release_v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_metadata(
    const cugeo_raster_writer_session *session,
    cugeo_raster_metadata **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_band(
    const cugeo_raster_writer_session *session, uint64_t index,
    cugeo_raster_write_band_metadata_v1 *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_overviews(
    const cugeo_raster_writer_session *session, uint64_t *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_writer_session_get_rpc(
    const cugeo_raster_writer_session *session, double *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_write_plan_create_v1(
    const cugeo_raster_raster_write_profile_v1 *profile,
    const cugeo_raster_native_raster_v1 *source,
    cugeo_raster_raster_write_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_write_plan_execute_v1(
    const cugeo_raster_raster_write_plan *plan, const char *path,
    const cugeo_raster_native_raster_v1 *source, uint64_t backing_bytes, uintptr_t stream,
    cugeo_raster_raster_write_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_write_plan_close_v1(
    cugeo_raster_raster_write_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_raster_write_plan_release_v1(
    cugeo_raster_raster_write_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_plan_read_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    const cugeo_raster_window_v1 *window,
    const cugeo_raster_native_raster_v1 *destination, cugeo_raster_read_plan_v1 *plan,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_read_host_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    const cugeo_raster_window_v1 *window,
    const cugeo_raster_native_raster_v1 *destination,
    cugeo_raster_error *error);

/* Planning and execution each cross the native ABI once for the whole array.
 * The plan is bound to the exact dataset instance and preserves specification
 * order. Every specification/request/result record is exact-size and must
 * have zero flags/reserved fields. Raw control/destination aliasing is rejected
 * before any result, receipt, error, or output pixel is modified. Otherwise a
 * valid receipt is initialized on capacity/result-array failure, a bad result
 * record leaves the whole result array untouched, and request/layout or
 * destination-schema validation failure initializes the used results
 * and receipt; destination pixels remain untouched on every preflight failure.
 * The used request/result prefixes, receipt, error, dataset, plan, optional
 * cancellation, and exact addressed destination spans must be pairwise
 * disjoint. Caller-declared allocation extents may overlap when their exact
 * addressed destination spans do not. If error aliases another argument, the
 * numeric return code is authoritative and the error record remains unchanged.
 * A non-NULL cancellation is observed only
 * between immutable atomic sub-batches. Per-request statuses identify every
 * completed request; completed_prefix is only the count of the longest leading
 * run of COMPLETED results because source-deduplicating sub-batches may contain
 * noncontiguous request indices. If an atomic sub-batch fails, its requests are
 * FAILED, unstarted requests remain PENDING, the receipt is populated with
 * exact work completed so far, and the call returns a non-success error code.
 * Plan/cancellation release is null-safe. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_plan_reads_v1(
    const cugeo_raster_dataset *dataset,
    const cugeo_raster_read_request_spec_v1 *specifications,
    uint64_t specification_count, const cugeo_raster_read_policy_v1 *policy,
    cugeo_raster_read_batch_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_read_batch_plan_get_info_v1(
    const cugeo_raster_read_batch_plan *plan,
    cugeo_raster_read_batch_plan_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_read_batch_plan_worker_decision_v1(
    const cugeo_raster_read_batch_plan *plan,
    cugeo_raster_read_worker_decision_v1 *decision, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_read_batch_plan_release_v1(
    cugeo_raster_read_batch_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_read_batch_plan_close_v1(
    cugeo_raster_read_batch_plan **plan, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_read_batch_cancellation_create_v1(
    cugeo_raster_read_batch_cancellation **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_read_batch_cancellation_cancel_v1(
    cugeo_raster_read_batch_cancellation *cancellation, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_read_batch_cancellation_release_v1(
    cugeo_raster_read_batch_cancellation *cancellation);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_read_batch_cancellation_close_v1(
    cugeo_raster_read_batch_cancellation **cancellation, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_read_many_v1(
    const cugeo_raster_dataset *dataset, const cugeo_raster_read_batch_plan *plan,
    const cugeo_raster_read_request_v1 *requests, uint64_t request_count,
    cugeo_raster_read_result_v1 *results, uint64_t result_capacity,
    const cugeo_raster_read_batch_cancellation *cancellation,
    cugeo_raster_read_batch_receipt_v1 *receipt, cugeo_raster_error *error);

/* String copy-out uses the same convention as diagnostic JSON: required is
 * mandatory and includes the trailing NUL; buffer may be NULL only when
 * capacity is zero. Array capacities and required values are element counts.
 * Successful calls copy complete elements and never return dataset-owned
 * pointers. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_path_v1(
    const cugeo_raster_dataset *dataset, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/* Raw stored CRS citation, not a parseable CRS definition. Its required size
 * equals georeference.crs_text_bytes, including NUL, or zero when absent.
 * Unsupported CRS interpretation does not prevent raw metadata queries. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_crs_text_v1(
    const cugeo_raster_dataset *dataset, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/* Complete canonical WKT2_2019, independently owned by the caller after copy.
 * Query NULL/zero for required bytes including NUL; absent CRS succeeds with
 * required=0. Unsupported stored meaning returns UNSUPPORTED, unavailable
 * authority database returns IO_ERROR. Every call initializes required=0 and
 * buffer[0]=NUL when writable before validation; a short buffer returns
 * BUFFER_ERROR with the required size. No pixels or raw facts are changed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_crs_definition_v1(
    const cugeo_raster_dataset *dataset, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_geo_ascii_v1(
    const cugeo_raster_dataset *dataset, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_geo_keys_v1(
    const cugeo_raster_dataset *dataset, uint16_t *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_geo_doubles_v1(
    const cugeo_raster_dataset *dataset, double *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/* Stored tag doubles only; required is zero for absent or text-only RPC.
 * has_rpc can be true with no stored tag; query its text in the RPC catalog. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_rpc_coefficients_v1(
    const cugeo_raster_dataset *dataset, double *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/* Creates a detached immutable embedded-metadata snapshot; *output is NULL
 * on failure. The snapshot survives source close and is released exactly once.
 * No pixel decode, CUDA initialization or decoded-pixel transfer occurs. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_metadata_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    cugeo_raster_metadata **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_get_metadata_v1(
    const cugeo_raster_jpeg2000_source *source, cugeo_raster_metadata **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_metadata_v1(
    const cugeo_raster_sentinel2_product *product, cugeo_raster_metadata **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_metadata_release_v1(cugeo_raster_metadata *metadata);
/* Counts are zero on failure; discovery is UNAVAILABLE. PRESENT discovery
 * establishes absence only within inspected embedded sources, excluding PAM and
 * synthetic domains. Every known domain is enumerable, including unlisted ones.
 * Counts and discovery outputs must be non-NULL. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_metadata_get_counts_v1(
    const cugeo_raster_metadata *metadata, size_t *domains, size_t *bands,
    uint32_t *discovery, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_metadata_get_domain_v1(
    const cugeo_raster_metadata *metadata, size_t domain_index,
    cugeo_raster_metadata_domain_v1 *output, cugeo_raster_error *error);
/* UTF-8 caller-buffer queries: NULL/0 queries required bytes including NUL.
 * Absent keys/text require zero bytes; present empty strings require one byte.
 * Short buffers return BUFFER_ERROR and the full required count; the first
 * byte is cleared when capacity permits. Invalid indexes return INVALID_ARGUMENT.
 * required is mandatory and zero on failure except BUFFER_ERROR. Copies survive
 * metadata release. Domain order, native raw item order and XML payloads are
 * preserved. Item reads of unsupported/unavailable domains return UNSUPPORTED.
 * Band-text status is copied independently, including UNSUPPORTED; reading an
 * absent or unsupported band text returns SUCCESS with required=0. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_metadata_get_domain_name_v1(
    const cugeo_raster_metadata *metadata, size_t domain_index, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_metadata_get_item_v1(
    const cugeo_raster_metadata *metadata, size_t domain_index, size_t item_index,
    uint32_t field, char *buffer, size_t capacity, size_t *required,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_metadata_get_band_text_v1(
    const cugeo_raster_metadata *metadata, size_t band_index, uint32_t field,
    uint32_t *status, char *buffer, size_t capacity, size_t *required,
    cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_band_info_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    cugeo_raster_band_info_v1 *buffer, size_t capacity, size_t *required,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_overview_indices_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index, uint64_t *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_sub_ifd_offsets_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index, uint64_t *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/* Reads exactly one complete eligible tile selected by block coordinates.
 * There is no POSIX, GDAL, codec, or backend fallback. The synchronous call
 * reports one host-blocking wait on success. Failures proven before cuFileRead
 * submission leave destination unchanged. After submission, any returned
 * error -- including I/O or route-proof/configuration/statistics ambiguity --
 * means destination may be partially or completely modified, publishes no
 * valid success receipt, and requires the caller to discard or reinitialize
 * it. Failure to prove buffer deregistration or restoration of the caller's
 * prior CUDA context is terminal and aborts instead of returning ownership or
 * control under the wrong context. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_read_gds_tile_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index, uint64_t block_x,
    uint64_t block_y, const cugeo_raster_raster *destination,
    cugeo_raster_gds_read_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_get_read_unsupported_reason_v1(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    const cugeo_raster_window_v1 *window,
    const cugeo_raster_native_raster_v1 *destination, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);

/* JSON diagnostics, host reads into a cugeo_raster_raster, and owner-slot
 * close over a dataset handle. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_source_close_v1(
    cugeo_raster_raster_source **source, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_source_explain(
    const cugeo_raster_raster_source *source, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_source_plan_read(
    const cugeo_raster_raster_source *source, size_t image_index,
    const cugeo_raster_window *window, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_raster_source_read_host(
    const cugeo_raster_raster_source *source, size_t image_index,
    const cugeo_raster_window *window, const cugeo_raster_raster *destination,
    cugeo_raster_error *error);

/* Explicit JPEG2000 source. JP2 and raw J2K are detected by content. GeoJP2
 * is the only geospatial metadata authority in ABI v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_open_v1(
    const char *path, cugeo_raster_jpeg2000_source **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_info_v1(
    const cugeo_raster_jpeg2000_source *source,
    cugeo_raster_jpeg2000_info_v1 *info, cugeo_raster_error *error);
/* Ordinary metadata block shape, in (height, width) order. Both outputs must
 * be non-NULL and are zero on failure. Physical tile facts remain in info_v1;
 * this host metadata query requires no decoder or CUDA initialization. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_get_block_shape(
    const cugeo_raster_jpeg2000_source *source,
    uint64_t *height, uint64_t *width, cugeo_raster_error *error);
/* Zero-based band's owned ExtraSamples declaration. Status is ABSENT or
 * PRESENT; a declared value of zero remains PRESENT. Physical JP2 components
 * imply no TIFF ExtraSamples. Both outputs must be non-NULL and are zero on
 * failure. This host query requires no decoder or CUDA initialization. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_get_band_extra_sample(
    const cugeo_raster_jpeg2000_source *source, uint64_t band_index,
    uint32_t *status, uint32_t *value, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_georeference_v1(
    const cugeo_raster_jpeg2000_source *source,
    cugeo_raster_georeference_v1 *georeference, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_get_band_info_v1(
    const cugeo_raster_jpeg2000_source *source,
    cugeo_raster_band_info_v1 *buffer, size_t capacity, size_t *required,
    cugeo_raster_error *error);
/* Stored owned-box or GeoJP2 tag doubles; zero for absent or text-only RPC.
 * The selected text-only RPC domain remains available in the catalog. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1(
    const cugeo_raster_jpeg2000_source *source,
    double *buffer, size_t capacity, size_t *required,
    cugeo_raster_error *error);
/* Explicit nvImageCodec device read. NULL window selects the whole image.
 * NULL indexes with count zero select all bands. Otherwise provide a nonempty
 * array of one-based indexes in output order, with repetitions allowed.
 * Output holds the selected band count in packed or pitched BIP or BSQ.
 * An identity selection with packed-component pitched BIP decodes directly.
 * Retain destination and stream through successful execution close. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_read_device_v1(
    const cugeo_raster_jpeg2000_source *source, const cugeo_raster_window *window,
    const cugeo_raster_raster *destination, uintptr_t stream,
    const uint32_t *band_indexes, size_t band_index_count,
    cugeo_raster_nvimagecodec_decode **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_close_v1(
    cugeo_raster_jpeg2000_source **source, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_release(
    cugeo_raster_jpeg2000_source *source);

/* Unpacked single-granule L1C/L2A product or standalone PSD15 L1B catalog.
 * The path is its directory or original metadata XML. open_band returns an
 * independent JPEG2000 source checked against the catalog's available grid
 * facts; it stays valid after the product is closed. A resolution of 0
 * selects the only resolution at which the product references the band.
 * Scale and offset follow raw * scale + offset; stored samples are unchanged. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_open_v1(
    const char *path, cugeo_raster_sentinel2_product **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_info_v1(
    const cugeo_raster_sentinel2_product *product,
    cugeo_raster_sentinel2_info_v1 *info, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_bands_v1(
    const cugeo_raster_sentinel2_product *product,
    cugeo_raster_sentinel2_band_descriptor_v1 *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/** Copy the validated processing baseline as NUL-terminated UTF-8.
 * required includes NUL; NULL buffer and zero capacity query the size.
 * Insufficient capacity returns BUFFER_ERROR and the required size. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_processing_baseline_v1(
    const cugeo_raster_sentinel2_product *product, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/** Copy native source text by PSD field name, or an empty string when absent.
 * required includes NUL; NULL buffer and zero capacity query the size.
 * Insufficient capacity returns BUFFER_ERROR; outputs are initialized on failure.
 * Footprint/angles describe the source; they establish no raster CRS or GCPs. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_source_text_v1(
    const cugeo_raster_sentinel2_product *product, const char *key,
    char *buffer, size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_band_path_v1(
    const cugeo_raster_sentinel2_product *product, size_t index, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/* Copy the canonical SAFE root as NUL-terminated UTF-8 into caller-owned memory.
 * required is mandatory and counts bytes including NUL. NULL buffer with zero
 * capacity queries size; NULL with nonzero capacity is INVALID_ARGUMENT.
 * Insufficient capacity returns BUFFER_ERROR and the required size. A writable
 * nonempty buffer starts with NUL on failure; required starts at zero before
 * validation. A NULL product or required pointer is INVALID_ARGUMENT.
 * A canonical root that cannot be represented as UTF-8 is INVALID_ARGUMENT,
 * with required zero and a writable nonempty buffer starting with NUL.
 * The copy remains valid after product closure. No filesystem lookup is done. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_root_v1(
    const cugeo_raster_sentinel2_product *product, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/** Count admitted, explicitly referenced auxiliary images, including missing files. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_asset_count_v1(
    const cugeo_raster_sentinel2_product *product, size_t *count, cugeo_raster_error *error);
/** Copy an auxiliary descriptor and its relative UTF-8 path. A null buffer
 * and zero capacity query the required path size including NUL. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_asset_v1(
    const cugeo_raster_sentinel2_product *product, size_t index,
    cugeo_raster_sentinel2_asset_descriptor_v1 *descriptor, char *path,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/** Open one auxiliary asset at its stored resolution. Zero requires a unique
 * referenced resolution. The native-grid source is owned by the caller and
 * survives product close. Metadata carries the SAFE grid and numeric facts.
 * The caller releases details with cugeo_raster_metadata_release_v1. Its
 * default domain holds UNITS when supplied. SCENE_CLASSIFICATION maps
 * decimal class codes to exact product labels. Pixel preparation that discards
 * levels, resizes, changes nodata, or samples fractional or out-of-image
 * coordinates returns UNSUPPORTED (2). */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_open_asset(
    const cugeo_raster_sentinel2_product *product, uint32_t kind,
    uint32_t resolution_metres, cugeo_raster_sentinel2_asset_metadata_v1 *metadata,
    cugeo_raster_jpeg2000_source **source, cugeo_raster_metadata **details,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_open_band_v1(
    const cugeo_raster_sentinel2_product *product, const char *name,
    uint32_t resolution_metres, cugeo_raster_sentinel2_band_metadata_v1 *metadata,
    cugeo_raster_jpeg2000_source **source, cugeo_raster_error *error);
/** Open an ordered spectral selection on a common projected grid. A zero
 * resolution selects each band's unique resolution. The reader retains its
 * sources after product close. Names may repeat. Unknown or ambiguous bands
 * and grid mismatches return INVALID_ARGUMENT. Standalone L1B returns
 * UNSUPPORTED. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_open_bands_v1(
    const cugeo_raster_sentinel2_product *product, const char *const *names,
    size_t count, uint32_t resolution_metres, cugeo_raster_sentinel2_reader **reader,
    cugeo_raster_error *error);
/** Copy metadata for a zero-based band index. Initialize output.abi_size.
 * An index outside the selection returns INVALID_ARGUMENT. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_reader_band_v1(
    const cugeo_raster_sentinel2_reader *reader, size_t index,
    cugeo_raster_sentinel2_band_metadata_v1 *output, cugeo_raster_error *error);
/** Read raw native samples synchronously into packed NCHW CUDA storage with
 * optional batch padding. Output bytes must be disjoint from all other work.
 * A null session uses the context default. Keep output, stream and context
 * live through return. The reader owns its band order. Batch band_indexes
 * must be null and band_index_count must be zero. Other dtypes, non-BSQ multi-band storage and builds
 * without nvJPEG2000 return UNSUPPORTED. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_reader_read_many_v1(
    const cugeo_raster_sentinel2_reader *reader, const cugeo_raster_window *windows,
    size_t count, const cugeo_raster_jpeg2000_batch_output_v1 *output,
    const cugeo_raster_jpeg2000_batch_options_v1 *options,
    const cugeo_raster_jpeg2000_pool *session,
    cugeo_raster_jpeg2000_batch_receipt_v1 *receipt, cugeo_raster_error *error);
/** Release the reader and null its slot. A null slot returns INVALID_ARGUMENT. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_reader_close_v1(
    cugeo_raster_sentinel2_reader **reader, cugeo_raster_error *error);

/** Count implemented groups in discovery order. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_subdataset_count_v1(
    const cugeo_raster_sentinel2_product *product, size_t *count, cugeo_raster_error *error);
/** Copy the typed identifier and its UTF-8 XML path. Required capacity includes
 * NUL. A null path with zero capacity queries size. A short path returns code 3. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_subdataset_v1(
    const cugeo_raster_sentinel2_product *product, size_t index,
    cugeo_raster_sentinel2_subdataset_id_v1 *identifier, char *path,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/** Copy the canonical name as UTF-8. Required capacity includes NUL. A null
 * name with zero capacity queries the size. A short buffer returns BUFFER_ERROR. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_get_subdataset_name_v1(
    const cugeo_raster_sentinel2_product *product, size_t index, char *name,
    size_t capacity, size_t *required, cugeo_raster_error *error);
/** Open group metadata without opening its referenced raster assets. The call
 * borrows the identifier and path. Relative paths resolve at open time. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_open_v1(
    const cugeo_raster_sentinel2_subdataset_id_v1 *identifier,
    const char *path, cugeo_raster_sentinel2_subdataset **output, cugeo_raster_error *error);
/** Open a canonical SENTINEL2_L1C or SENTINEL2_L2A name, followed by the
 * XML path, resolution or TCI selector, and EPSG code, separated by colons.
 * A missing field, an empty path, or a level or grid inconsistent with the
 * product returns INVALID_ARGUMENT. Unsupported level, selector, EPSG syntax,
 * transport or group returns UNSUPPORTED. A missing local XML returns IO_ERROR. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_open_name_v1(
    const char *name, cugeo_raster_sentinel2_subdataset **output, cugeo_raster_error *error);
/** Copy native grid and band facts. Initialize abi_size to sizeof(*output)
 * and set flags to zero. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_get_info_v1(
    const cugeo_raster_sentinel2_subdataset *group, cugeo_raster_sentinel2_subdataset_info_v1 *output,
    cugeo_raster_error *error);
/**
 * Copy the validated processing baseline as NUL-terminated UTF-8. Required is
 * the byte count including the terminator. Pass NULL with zero capacity to
 * query the count. Insufficient capacity returns BUFFER_ERROR. A writable
 * buffer's first byte and a provided required are cleared before the group is
 * validated.
 */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
    const cugeo_raster_sentinel2_subdataset *group, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/** Return an owned metadata snapshot. Release with cugeo_raster_metadata_release_v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_get_metadata_v1(
    const cugeo_raster_sentinel2_subdataset *group, cugeo_raster_metadata **output,
    cugeo_raster_error *error);
/** Retain only the requested one-based indexes. Order and duplicates are
 * preserved. The selected reader survives group closure. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_select_bands_v1(
    const cugeo_raster_sentinel2_subdataset *group, const size_t *indexes, size_t count,
    cugeo_raster_sentinel2_reader **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_subdataset_close_v1(
    cugeo_raster_sentinel2_subdataset **group, cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_close_v1(
    cugeo_raster_sentinel2_product **product, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_sentinel2_product_release(
    cugeo_raster_sentinel2_product *product);

/* Direct nvJPEG2000 preparation retains an immutable compressed-host snapshot
 * and shared pool, with no Slot, arena or mapping bank. options.pool=NULL resolves
 * the native current-context default. An explicit pool uses the same executor.
 * Supplied resources must be the pool's actual pair; omitted limits inherit its
 * immutable policy and conflicting limits return INVALID_ARGUMENT. The caller
 * owns pitched BIP or BSQ output and keeps context and stream alive through
 * execution close. Ordered one-based indexes may repeat. Selection and layout
 * copy use a native-component intermediate when needed. Resource byte and
 * record counters aggregate provider use across all callers. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepare_device_v1(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_prepare_options_v1 *options,
    const cugeo_raster_memory_resource *device_resource,
    const cugeo_raster_memory_resource *pinned_resource,
    cugeo_raster_jpeg2000_prepared **output,
    cugeo_raster_jpeg2000_prepare_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepared_receipt_v1(
    const cugeo_raster_jpeg2000_prepared *prepared,
    cugeo_raster_jpeg2000_prepare_receipt_v1 *receipt, cugeo_raster_error *error);
/* stream is the execution's caller-selected stream. Shared Slot pressure
 * returns SUCCESS, *output=NULL and owned *availability before work. Otherwise
 * *output is non-null and *availability=NULL. Both control outputs are required.
 * A live execution of this preparation is INVALID_ARGUMENT. Query/wait retain
 * its Slot; successful close observes SDK completion before releasing it.
 * Wait for availability outside caller lifecycle locks, then retry. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepared_enqueue_v1(
    cugeo_raster_jpeg2000_prepared *prepared, uintptr_t stream,
    const cugeo_raster_jpeg2000_selection_v1 *selection,
    const cugeo_raster_raster *destination,
    cugeo_raster_jpeg2000_execution **output,
    cugeo_raster_jpeg2000_batch_availability **availability,
    cugeo_raster_jpeg2000_execution_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepared_close_v1(
    cugeo_raster_jpeg2000_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_jpeg2000_prepared_release(
    cugeo_raster_jpeg2000_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_execution_query_v1(
    cugeo_raster_jpeg2000_execution *execution, int *complete,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_execution_wait_v1(
    cugeo_raster_jpeg2000_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_execution_get_receipt_v1(
    const cugeo_raster_jpeg2000_execution *execution,
    cugeo_raster_jpeg2000_execution_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_execution_close_v1(
    cugeo_raster_jpeg2000_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_jpeg2000_execution_release(
    cugeo_raster_jpeg2000_execution *execution);

/* Prepare a normalized scalar window read. Integer boundless nearest and
 * bounded fractional/clipped nearest or per-axis non-reducing bilinear are
 * admitted. Excluded valid geometries return Unsupported before output writes.
 * Empty outputs bypass this nonempty preparation. Uses the affine execution
 * lifecycle, caller stream and retained device allocations. destination_window
 * is an optional nonempty integer subrectangle of the global normalized output;
 * NULL selects the whole output. Its origin is applied before center evaluation,
 * preserving the global map. The input record is copied during preparation. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_window_prepare_device(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_window_options *options,
    const cugeo_raster_window *destination_window,
    cugeo_raster_jpeg2000_affine_prepared **prepared,
    cugeo_raster_jpeg2000_affine_prepare_receipt_v1 *receipt,
    cugeo_raster_error *error);
/* The composed path retains one completion chain over direct decode and affine
 * sampling on the enqueue caller's stream, including partial-failure drain.
 * It allocates no output or decode raster. Shared pressure and own-preparation
 * inflight behavior match scalar enqueue. All-outside sampling holds no Slot.
 * Allocator callbacks may block the host or synchronize device work. Unknown
 * codec transfer/memory measurements remain typed unknown. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_prepare_device_v1(
    const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_jpeg2000_affine_options_v1 *options,
    cugeo_raster_jpeg2000_affine_prepared **output,
    cugeo_raster_jpeg2000_affine_prepare_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_prepared_receipt_v1(
    const cugeo_raster_jpeg2000_affine_prepared *prepared,
    cugeo_raster_jpeg2000_affine_prepare_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(
    cugeo_raster_jpeg2000_affine_prepared *prepared, uintptr_t stream,
    const cugeo_raster_decode_sampling_io *io,
    cugeo_raster_jpeg2000_affine_execution **output,
    cugeo_raster_jpeg2000_batch_availability **availability,
    cugeo_raster_jpeg2000_affine_execution_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_execution_query_v1(
    cugeo_raster_jpeg2000_affine_execution *execution, int *complete,
    cugeo_raster_jpeg2000_affine_execution_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_execution_wait_v1(
    cugeo_raster_jpeg2000_affine_execution *execution,
    cugeo_raster_jpeg2000_affine_execution_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_execution_get_receipt_v1(
    const cugeo_raster_jpeg2000_affine_execution *execution,
    cugeo_raster_jpeg2000_affine_execution_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_prepared_close_v1(
    cugeo_raster_jpeg2000_affine_prepared **prepared, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_prepared_release(
    cugeo_raster_jpeg2000_affine_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_execution_close_v1(
    cugeo_raster_jpeg2000_affine_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_jpeg2000_affine_execution_release(
    cugeo_raster_jpeg2000_affine_execution *execution);

/* Optional nvImageCodec 0.9 path. ABI v1 supports full-image and explicit ROI
 * GPU-only decode into packed, interleaved caller-owned device memory.
 * The explicit stream may be a default token; defaults use an ordered managed
 * stream so SDK host workers retain the submitting thread's dependencies.
 * extension_path may be NULL for nvImageCodec's default discovery. This path
 * waits for nvImageCodec's future-side host scheduling before returning an
 * execution; query/wait observe the later caller-stream device completion.
 * It does not claim GDS or GeoTIFF metadata handling. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_decode_nvimagecodec(
    const char *path, const char *extension_path,
    const cugeo_raster_raster *destination, uintptr_t stream,
    cugeo_raster_nvimagecodec_decode **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_decode_nvimagecodec_window(
    const char *path, const char *extension_path,
    const cugeo_raster_window *window, const cugeo_raster_raster *destination,
    uintptr_t stream, cugeo_raster_nvimagecodec_decode **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_reader_create_v1(
    const cugeo_raster_deflate_tiff_reader_options_v1 *options,
    cugeo_raster_deflate_tiff_reader **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_reader_read_many_v1(
    cugeo_raster_deflate_tiff_reader *reader,
    const cugeo_raster_deflate_tiff_request_v1 *requests, size_t request_count,
    cugeo_raster_deflate_tiff_result_v1 *results,
    cugeo_raster_deflate_tiff_receipt_v1 *receipt, cugeo_raster_error *error);
/* Pending outputs and their stream remain borrowed until close succeeds.
 * Two batches may be pending; reader/source closure does not cancel them. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_reader_submit_many_v1(
    cugeo_raster_deflate_tiff_reader *reader,
    const cugeo_raster_deflate_tiff_request_v1 *requests, size_t request_count,
    cugeo_raster_deflate_tiff_pending **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_batch_query_v1(
    cugeo_raster_deflate_tiff_pending *pending, int *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_batch_complete_v1(
    cugeo_raster_deflate_tiff_pending *pending, cugeo_raster_deflate_tiff_result_v1 *results,
    size_t result_count, cugeo_raster_deflate_tiff_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_batch_close_v1(
    cugeo_raster_deflate_tiff_pending **pending, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_deflate_tiff_reader_release_v1(
    cugeo_raster_deflate_tiff_reader *reader);
/* Create/lookup return SUCCESS with status MEMORY_ADMISSION_ACQUIRED and a
 * non-null pool, or MEMORY_ADMISSION_WOULD_BLOCK and a null pool before work.
 * Explicit construction requires resource owners. First default lookup atomically
 * creates CUDA pools: device scratch has no byte ceiling (reported as SIZE_MAX)
 * and 256 records. Pinned limits are 64 MiB and 128 records. The auto lane
 * ceiling is 8 per bank with 16 shared native slots. Configure finite resources
 * before publication to override. Record/event metadata initializes eagerly;
 * SDK states and byte backing grow lazily. Missing context-lifetime identity
 * capability is UNSUPPORTED for default lookup; explicit pools do not require it.
 * Keep the borrowed context alive through all retained users; shut down its
 * default before context destruction. Info is resource-wide requested bytes. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_create_v1(
    const cugeo_raster_jpeg2000_pool_options_v1 *options, uint32_t *status,
    cugeo_raster_jpeg2000_pool **pool, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_clone_v1(
    const cugeo_raster_jpeg2000_pool *pool, cugeo_raster_jpeg2000_pool **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_get_info_v1(
    const cugeo_raster_jpeg2000_pool *pool, cugeo_raster_jpeg2000_pool_info_v1 *info,
    cugeo_raster_error *error);
/* Resolve a whole-backing output gate without another N reservation. Zero budget
 * means omitted. A configured admission requires omitted/equal B and absent/same
 * actual requested owner. Otherwise B defaults to 1 GiB and capacity is B minus
 * the finite native capacity. An unbounded device resource makes no deduction.
 * output_records is the caller's bounded live-backing schedule, and is positive.
 * The returned handle owns an independent reference, closed with memory_admission
 * close/release. It shares a configured ledger without closing the original handle.
 * No output envelope is RESOURCE_LIMIT; a conflicting owner or B is INVALID_ARGUMENT.
 * Output is null on error. The current context must match the pool. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_resolve_output_admission_v1(
    const cugeo_raster_jpeg2000_pool *pool, size_t budget_bytes,
    const cugeo_raster_memory_admission *requested_owner, size_t output_records,
    cugeo_raster_memory_admission **output, cugeo_raster_error *error);
/* Retire idle storage while retaining policy/admission. Any pending bank through
 * any alias refuses trim with INVALID_ARGUMENT (code 1), without cancellation. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_trim_v1(
    const cugeo_raster_jpeg2000_pool *pool, cugeo_raster_error *error);
/* Shutdown stops shared acquisitions and wakes waiters; retained work completes.
 * Close/release remove only this reference. They never shut down other readers. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_shutdown_v1(
    const cugeo_raster_jpeg2000_pool *pool, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_close_v1(
    cugeo_raster_jpeg2000_pool **pool, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_release(cugeo_raster_jpeg2000_pool *pool);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_default_pool_configure_v1(
    const cugeo_raster_jpeg2000_pool_options_v1 *options, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_default_pool_lookup_v1(
    uint32_t *status, cugeo_raster_jpeg2000_pool **pool, cugeo_raster_error *error);
/* Synchronous default acquisition through the same factory. Waits only for
 * configured N admission, outside registry/executor locks, retaining configured
 * owners. Replacement/publication/shutdown wake retries; terminal shutdown is
 * INVALID_ARGUMENT, impossible N > B is RESOURCE_LIMIT. Pool is null on error.
 * The borrowed current context must remain live throughout the call. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_default_pool_lookup_wait_v1(
    cugeo_raster_jpeg2000_pool **pool, cugeo_raster_error *error);
/* Terminal for this PID/context-lifetime identity, including before first use.
 * No reset or recreation is supported in the same context lifetime. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_default_pool_shutdown_v1(cugeo_raster_error *error);
/* Pool-bound batches retain the pool and source binding through completion.
 * Source, output, options and caller stream retain their existing batch meanings. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_read_many_device_v1(
    const cugeo_raster_jpeg2000_pool *pool, const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_window *windows, size_t window_count,
    const cugeo_raster_jpeg2000_batch_output_v1 *output,
    const cugeo_raster_jpeg2000_batch_options_v1 *options,
    cugeo_raster_jpeg2000_batch_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_pool_submit_many_device_v1(
    const cugeo_raster_jpeg2000_pool *pool, const cugeo_raster_jpeg2000_source *source,
    const cugeo_raster_window *windows, size_t window_count,
    const cugeo_raster_jpeg2000_batch_output_v1 *output,
    const cugeo_raster_jpeg2000_batch_options_v1 *options,
    cugeo_raster_jpeg2000_batch **pending,
    cugeo_raster_jpeg2000_batch_availability **availability, cugeo_raster_error *error);

/* Both resource handles are supplied together or both NULL. Source entry points
 * resolve the context default; a supplied pair must be that owner's actual pair.
 * Omission inherits its immutable policy. Only an explicitly supplied matching
 * pair permits a per-operation arena geometry bound; it changes no pool policy.
 * Native/scratch caps and lane ceilings otherwise inherit or must match; conflicts
 * are INVALID_ARGUMENT. The resources share a context/device, four-byte minimum
 * alignment and finite byte/record capacities. All storage/SDK callbacks use them;
 * provider errors do not fall back. Synchronous reads wait outside acquisition
 * locks; drain held pending work to make progress. Keep context, output and stream
 * live through completion. Source close releases a reference only. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_read_many_device_v1(
    const cugeo_raster_jpeg2000_source *source, const cugeo_raster_window *windows,
    size_t window_count, const cugeo_raster_jpeg2000_batch_output_v1 *output,
    const cugeo_raster_jpeg2000_batch_options_v1 *options,
    const cugeo_raster_memory_resource *device_resource,
    const cugeo_raster_memory_resource *pinned_resource,
    cugeo_raster_jpeg2000_batch_receipt_v1 *receipt, cugeo_raster_error *error);
/* An availability token observes a single busy submission. It owns its wake
 * state independently of the source and resources. Wait until a bank release
 * changes that observation, then retry with live handles. It does not reserve
 * a bank. A holder must drain its pending work to allow progress. Tokens and
 * sources reject inherited explicit use/close with code 1 before locks/CUDA. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_batch_availability_wait_v1(
    const cugeo_raster_jpeg2000_batch_availability *availability, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_batch_availability_close_v1(
    cugeo_raster_jpeg2000_batch_availability **availability, cugeo_raster_error *error);
/* Source batch entry points resolve the native context default. Supplied
 * resources must be its actual configured pair; omission inherits it. Explicit
 * pool entry points use the same executor. An explicit matching pair permits a
 * per-call arena bound: zero inherits a nonzero configured cap, positive bounds
 * cannot exceed it. A zero configured cap permits any valid operation bound.
 * Omitted resources and pool entry points inherit immutable arena policy.
 * Conflicting policy or a mismatched pair is INVALID_ARGUMENT.
 * Retain destination and consumer stream until complete or close succeeds.
 * Two batches may be pending and share an allocation when their written bytes
 * are disjoint. Shared bank/slot pressure returns SUCCESS
 * with *pending=NULL and owned *availability before work. Both outputs are
 * required. Close releases references; shared shutdown stops new acquisitions. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_source_submit_many_device_v1(
    const cugeo_raster_jpeg2000_source *source, const cugeo_raster_window *windows,
    size_t window_count, const cugeo_raster_jpeg2000_batch_output_v1 *output,
    const cugeo_raster_jpeg2000_batch_options_v1 *options,
    const cugeo_raster_memory_resource *device_resource,
    const cugeo_raster_memory_resource *pinned_resource,
    cugeo_raster_jpeg2000_batch **pending,
    cugeo_raster_jpeg2000_batch_availability **availability,
    cugeo_raster_error *error);
/* Observes gather readiness without releasing the bank or retained state. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_batch_query_v1(
    cugeo_raster_jpeg2000_batch *pending, int *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_batch_complete_v1(
    cugeo_raster_jpeg2000_batch *pending, cugeo_raster_jpeg2000_batch_receipt_v1 *receipt,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_jpeg2000_batch_close_v1(
    cugeo_raster_jpeg2000_batch **pending, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvimagecodec_decode_explain(
    const cugeo_raster_nvimagecodec_decode *decode, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvimagecodec_decode_query(
    cugeo_raster_nvimagecodec_decode *decode, int *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvimagecodec_decode_wait(
    cugeo_raster_nvimagecodec_decode *decode, cugeo_raster_error *error);
/* close_v1 waits for future-side host scheduling and caller-stream device
 * completion, then destroys every codec owner. It has the same null,
 * idempotence, retry, and restoration contract documented for
 * cugeo_raster_orthorect_geometry_close_v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvimagecodec_decode_close_v1(
    cugeo_raster_nvimagecodec_decode **decode, cugeo_raster_error *error);
/* Compatibility destructor fallback; cleanup failure terminates. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_nvimagecodec_decode_release(
    cugeo_raster_nvimagecodec_decode *decode);

/* Optional direct nvTIFF path. Deflate corruption may return success with
 * undefined pixels; compressed tile integrity is not verified.
 * Decodes the first IFD unchanged into packed,
 * interleaved caller-owned device memory on an owned work stream, ordered
 * after the explicit caller stream and before its subsequent consumers.
 * The caller stream must remain live through completion and prepared close;
 * the context and destination must outlive the execution. Tokens 0 and 1
 * select legacy default; 2 selects the submitting thread's default. */
/* A prepared binding retains source metadata and borrows a pool slot per
 * execution. It permits one in-flight decode. Releasing it after submission
 * preserves the execution's decoder, resources and destination lifetimes. */
/* Install finite shared nvTIFF resources before default publication. Slots
 * share both aggregate ledgers; no SDK state is allocated until acquisition.
 * An unconfigured default has eight slots using SDK allocation without byte
 * caps. Install an existing distinct-member owner with
 * cugeo_raster_device_read_pool_configure_default_v1 instead of this function.
 * Resources/context survive all retained users. Busy decode returns WOULD_BLOCK,
 * actual allocation exhaustion RESOURCE_LIMIT. Shutdown is terminal per context. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_pool_configure_v1(
    const cugeo_raster_memory_resource *device_resource,
    const cugeo_raster_memory_resource *pinned_resource, size_t slots,
    cugeo_raster_error *error);
/* Trim rejects pending work; shutdown preserves pending executions. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_pool_trim_v1(cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_pool_shutdown_v1(cugeo_raster_error *error);

/* Retain the already-open native source independently through preparation and
 * every execution, including wholly outside windows. Source may be closed on
 * return; replacement/unlink of its pathname does not rebind its storage.
 * Validate the native selected-IFD profile and scalar geometry, preserving
 * binary64 coordinates. ordinary_read is 0 or 1; 1 admits nearest sampling on
 * current/default streams. Advanced sampling accepts the same defaults and
 * caller-created streams. Optional device/pinned resources are a pair retained through native
 * decoder destruction; omitted resources use the existing default pool.
 * Preparation acquires no codec slot. Empty allocations bypass this API.
 * Unsupported geometry/profile returns code 2; malformed arguments code 1;
 * resource capacity code 8; short caller storage code 3. No CPU or alternate codec fallback. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_prepare(
    const cugeo_raster_raster_source *dataset, size_t image_index,
    const cugeo_raster_read_geometry_request *request, uint32_t interpolation,
    uintptr_t stream, uint32_t ordinary_read,
    const cugeo_raster_memory_resource *device_resource,
    const cugeo_raster_memory_resource *pinned_resource,
    cugeo_raster_nvtiff_window_prepared **output,
    cugeo_raster_nvtiff_window_receipt *receipt, cugeo_raster_error *error);
/* Read captured known-record costs without acquiring a slot, initializing CUDA
 * or submitting work. Live bindings only; invalid schema is code 1, absent
 * nvTIFF code 2. The scalar query has no sampling-plan payload or identity. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_prepared_record_cost(
    const cugeo_raster_nvtiff_prepared *prepared,
    cugeo_raster_nvtiff_record_cost *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_record_cost(
    const cugeo_raster_nvtiff_window_prepared *prepared,
    cugeo_raster_nvtiff_record_cost *output, cugeo_raster_error *error);
/* Queue decode and sampling on the selected stream. Retain every allocation,
 * context and stream until successful execution close. The caller guarantees
 * writable views do not overlap. All-outside reads require empty scratch.
 * Completion queries observe application codec errors. Close may wait and is
 * retryable: only successful close consumes and nulls the owner slot. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_enqueue(
    cugeo_raster_nvtiff_window_prepared *prepared,
    const cugeo_raster_decode_sampling_io *io,
    cugeo_raster_nvtiff_window_execution **output,
    cugeo_raster_nvtiff_window_receipt *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_query(
    cugeo_raster_nvtiff_window_execution *execution, int32_t *complete,
    cugeo_raster_nvtiff_window_receipt *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_wait(
    cugeo_raster_nvtiff_window_execution *execution,
    cugeo_raster_nvtiff_window_receipt *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_prepared_close(
    cugeo_raster_nvtiff_window_prepared **owner, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_window_close(
    cugeo_raster_nvtiff_window_execution **owner, cugeo_raster_error *error);

/* Prepare the retained selected native TIFF source. A null mask_band selects
 * image pixels; otherwise its zero-based band resolves external byte-mask storage
 * through the dataset's existing mask authority. No path reopen or host decode.
 * The source and optional device/pinned resource pair are retained through decode
 * destruction, including early source release and failed submissions. No decoder
 * slot is acquired until enqueue. source_info has abi_size initialized and returns
 * packed source-dtype shape/strides/extent with data=NULL (metadata only).
 * Outputs never imply mask codec eligibility from the image codec. INVALID_ARGUMENT
 * selects malformed input, UNSUPPORTED an unqualified source/feature, BUFFER_ERROR
 * resource exhaustion. The current context and stream outlive all executions. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_dataset_prepare_nvtiff(
    const cugeo_raster_dataset *dataset, uint64_t image_index,
    const uint64_t *mask_band, uintptr_t stream,
    const cugeo_raster_memory_resource *device,
    const cugeo_raster_memory_resource *pinned,
    cugeo_raster_nvtiff_prepared **output, cugeo_raster_raster *source_info,
    cugeo_raster_error *error);

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_prepare_nvtiff(
    const char *path, uintptr_t stream, cugeo_raster_nvtiff_prepared **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_nvtiff_prepared_release(cugeo_raster_nvtiff_prepared *prepared);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_prepared_close_v1(
    cugeo_raster_nvtiff_prepared **prepared, cugeo_raster_error *error);
/* Per-operation execution stream, including defaults; C has no inheritance
 * sentinel. Preparation resources remain bound, and the selected stream must be
 * live through execution close. Python/C++ supply their inherited stream when
 * the caller omits an override. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_decode_nvtiff_prepared(
    const cugeo_raster_nvtiff_prepared *prepared,
    const cugeo_raster_raster *destination, uintptr_t stream, cugeo_raster_nvtiff_decode **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_decode_nvtiff_prepared_window(
    const cugeo_raster_nvtiff_prepared *prepared, const cugeo_raster_window *window,
    const cugeo_raster_raster *destination, uintptr_t stream, cugeo_raster_nvtiff_decode **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_decode_nvtiff(
    const char *path, const cugeo_raster_raster *destination, uintptr_t stream,
    cugeo_raster_nvtiff_decode **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_decode_nvtiff_window(
    const char *path, const cugeo_raster_window *window,
    const cugeo_raster_raster *destination, uintptr_t stream,
    cugeo_raster_nvtiff_decode **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_decode_explain(
    const cugeo_raster_nvtiff_decode *decode, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_decode_query(
    cugeo_raster_nvtiff_decode *decode, int *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_decode_wait(
    cugeo_raster_nvtiff_decode *decode, cugeo_raster_error *error);
/* close_v1 waits only for this decode event, finalizes allocator state, and
 * destroys decoder resources. It has the same null, idempotence, retry, and
 * restoration contract documented for cugeo_raster_orthorect_geometry_close_v1. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_nvtiff_decode_close_v1(
    cugeo_raster_nvtiff_decode **decode, cugeo_raster_error *error);
/* Compatibility destructor fallback; cleanup failure terminates. */
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_nvtiff_decode_release(cugeo_raster_nvtiff_decode *decode);

/* L1B calibration source[3]: UInt16 corrected DN, Float32 illumination
 * U*cos(solar zenith), UInt8 quality validity (zero invalid). Output Float32
 * grid matches DN; illumination/quality axes broadcast from one. parameters[5]
 * are physical gain, radiometric DN offset, solar irradiance W m^-2 um^-1,
 * nodata DN, saturated DN. Gain/irradiance finite positive; offset finite;
 * special codes integers within UInt16. Invalid/special/masked samples and
 * nonfinite/nonpositive illumination yield NaN. Negative/>1 values remain
 * unclipped. Current-context, positive-stride and disjoint-output rules apply.
 * Waits for caller stream; no allocation or pixel transfer. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_l1b_to_reflectance_cuda(
    const cugeo_raster_raster *source, const cugeo_raster_raster *destination,
    const double *parameters, uintptr_t stream, cugeo_raster_error *error);

/* Experimental correction ordering; Weak BRDF is a diagnostic. */
typedef enum cugeo_raster_surface_correction {
    CUGEO_RASTER_SURFACE_TERRAIN = 0,
    CUGEO_RASTER_SURFACE_ADJACENCY = 1,
    CUGEO_RASTER_SURFACE_SEQUENTIAL = 2,
    CUGEO_RASTER_SURFACE_WEAK_BRDF = 3
} cugeo_raster_surface_correction;

/* Nine UInt8 source planes share the output grid. Components 1..8 must be
 * zero; cloud component 9 does not invalidate. Writes UInt8 0/1 validity.
 * Positive strides, current context and disjoint output; waits for stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_quality_validity_cuda(
    const cugeo_raster_raster *source, const cugeo_raster_raster *destination,
    uintptr_t stream, cugeo_raster_error *error);
/* source[3]: Float32 elevation metres, solar zenith degrees [0,70], grid-relative
 * solar azimuth degrees. destination[2]: Float32 illumination cosine and sky
 * factor. spacing[2]: positive column/row metres. horn=0 central differences
 * with one-sided edges (extents >=2), horn=1 Horn/nearest boundaries (singletons
 * accepted). Elevation matches outputs; angles broadcast. Nonfinite gradient
 * contributors/angles yield NaN. Outputs are disjoint; waits for stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_terrain_illumination_cuda(
    const cugeo_raster_raster *source, const cugeo_raster_raster *destination,
    const double *spacing, uint32_t horn, uintptr_t stream, cugeo_raster_error *error);
/* Host-only query; nonempty grid, exactly 32 bytes per pixel. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_correction_workspace_bytes(
    size_t width, size_t height, size_t *bytes, cugeo_raster_error *error);
/* source[10]: Float32 TOA, six SI LUT terms in sampler order, solar zenith
 * degrees, terrain cosine, sky factor. destination[2]: Float32 output and
 * packed UInt8 [1,workspace_bytes] scratch, aligned to 8. TOA matches output;
 * other inputs broadcast. parameters[2]: positive 1-AU irradiance W m^-2 um^-1,
 * square pixel size metres. band: PSD index 0..12 excluding B10=10; mode uses
 * cugeo_raster_surface_correction values. Three terrain iterations use finite
 * normalized constant-boundary box means (500 m), then optional adjacency
 * (2000 m); widths round ties to even, minimum one pixel. Finite negative
 * reflectance is preserved; nonfinite output is NaN. Weak BRDF uses exponent
 * 1/3 for B8A, .75 otherwise, clipped [.22,1], without classification. Every
 * writable range is disjoint. No allocation/pixel copy; waits for stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_correction_cuda(
    const cugeo_raster_raster *source, const cugeo_raster_raster *destination,
    const double *parameters, uint32_t band, uint32_t mode,
    uintptr_t stream, cugeo_raster_error *error);

/* DDV workspace query is host-only. Nonempty dimensions and finite positive
 * pixel size in metres are required; returns the exact packed byte capacity. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_ddv_workspace_bytes(
    size_t width, size_t height, double pixel_size_m, size_t *bytes,
    cugeo_raster_error *error);
/* DDV retrieval: tables[2] are uploaded B04/B12 20/60 m lattices; source[7]
 * are Float32 red/NIR/SWIR TOA, solar zenith, elevation, view zenith, relative
 * azimuth. Geometry units/domains match LUT sampling. Images match the grid;
 * geometry broadcasts. parameters[4] are red irradiance, SWIR irradiance,
 * initial/fallback VIS km [5,120], positive pixel size m. destination[3] are
 * Float32 visibility, UInt8 support (0 invalid,1 DDV,2 mean,3 fallback), and
 * an 8-byte-aligned packed UInt8 [1,workspace_bytes] raster. Writable ranges
 * overlap no inputs, tables or each other. Eleven bounded bisections precede
 * reflect-mode Gaussian smoothing, sigma=1000/pixel_size/6, truncate=3.
 * At least 1% bounded candidates is required. Host counts[4] report valid,
 * DDV, bounded pixels, and the native used-DDV decision (0 or 1) that selects
 * the visibility field and support codes; statistics[5] report upper DDV
 * threshold, retrieved mean VIS, applied mean VIS, applied minimum, applied
 * maximum (km).
 * Missing numeric diagnostics are NaN. No CAMS fallback/atmosphere selection.
 * Uploads Gaussian weights and downloads 192 diagnostic bytes; no device
 * allocation. Views/stream belong to current context; waits for caller stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_ddv_retrieve_cuda(
    const cugeo_raster_raster *tables, const cugeo_raster_raster *source,
    const cugeo_raster_raster *destination, const double *parameters,
    uint64_t *counts, double *statistics, uintptr_t stream,
    cugeo_raster_error *error);

/* Spatial solar grids use SAFE nodal registration, direct bilinear degree
 * interpolation and explicit mean or detector-nodal viewing. DEM heights are EGM96
 * orthometric; physical ortho ellipsoidal terrain remains a separate resource. */
typedef struct cugeo_raster_surface_geometry_plan cugeo_raster_surface_geometry_plan;
typedef struct cugeo_raster_surface_geometry_prepared cugeo_raster_surface_geometry_prepared;
typedef struct cugeo_raster_surface_geometry_options {
    uint32_t abi_size;
    uint32_t flags;
    uint32_t epsg;
    uint32_t interpolation;
    uint32_t dem_kind;
    uint32_t height_datum;
    size_t width;
    size_t height;
    double transform[6];
    double metres_per_unit;
    const char *dem_path;
    const int32_t *hgt_cells;
    size_t hgt_cell_count;
    const char *const *dem_paths;
    size_t dem_path_count;
    double mean_solar_zenith;
    double mean_solar_azimuth;
    uint32_t viewing_strategy;
    uint32_t viewing_detector_id;
} cugeo_raster_surface_geometry_options;
/* flags=0, interpolation=0 bilinear or 1 cubic B-spline without prefilter;
 * dem_kind=0 dem_path is an HGT directory with explicit (west,south) pairs;
 * dem_kind=1 dem_paths lists GeoTIFFs and dem_path is NULL. The unused list count is zero;
 * height_datum=0 EGM96. HGT units must be 1 metre. GeoTIFF units are explicit.
 * viewing_strategy=0 uses per-band means and requires viewing_detector_id=0.
 * viewing_strategy=1 samples only detector 1..12, with independent component
 * registration, strict finite contributors and no extrapolation. Absent pairs
 * have no coverage. Viewing azimuth interpolates weighted unit vectors; length
 * <=1e-12 is undefined (NaN). Unused detector grids are ignored in mean mode.
 * Both mean_solar fields must be NaN for spatial angles; two finite degree
 * values explicitly replace solar nodes for comparisons, preserving convergence.
 * Grid is north-up, square-pixel WGS84 UTM; transform addresses pixel corners.
 * Preparation inventories/reads only declared terrain; holes/voids stay NaN. */
/* Info flags bit zero records explicit constant mean-solar selection. */
typedef struct cugeo_raster_surface_geometry_info {
    uint32_t abi_size;
    uint32_t flags;
    uint32_t epsg;
    uint32_t interpolation;
    uint32_t height_datum;
    uint32_t reserved;
    size_t width;
    size_t height;
    size_t staging_bytes;
    size_t resource_count;
    double irradiance_factor;
    double metres_per_unit;
    double viewing_zenith[13];
    double viewing_azimuth[13];
    uint32_t viewing_strategy;
    uint32_t viewing_detector_id;
} cugeo_raster_surface_geometry_info;
/* Borrowed native Float64 WGS84 longitude/latitude degrees. Positive strides
 * and nonempty shape; source owner/readiness remains live through execution. */
typedef struct cugeo_raster_surface_geometry_coordinate {
    uint32_t abi_size;
    uint32_t flags;
    const void *data;
    size_t extent_bytes;
    size_t width;
    size_t height;
    size_t row_stride;
    size_t pixel_stride;
} cugeo_raster_surface_geometry_coordinate;
/* Ten inputs follow surface correction ordering. destination[4] is Float32
 * path/transmission/albedo plus aligned packed UInt8 correction scratch. Three
 * terrain iterations prepare coefficients on provisional TOA; no adjacency or
 * BRDF. parameters[2] is irradiance at 1 AU and pixel metres. Inputs broadcast,
 * outputs match TOA; disjoint writable ranges. Waits only on supplied stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_terrain_coefficients_cuda(
    const cugeo_raster_raster *source, const cugeo_raster_raster *destination,
    const double *parameters, uintptr_t stream, cugeo_raster_error *error);
typedef struct cugeo_raster_atmospheric_lut cugeo_raster_atmospheric_lut;
typedef struct cugeo_raster_atmospheric_lut_prepared cugeo_raster_atmospheric_lut_prepared;
/* Copy explicit normalized path/transmission/albedo values from a host native
 * raster [product(axis_lengths),3], Float32 or Float64. axis_count is 1..6;
 * concatenated Float64 nodes are finite, strictly increasing per axis, >=2
 * nodes each. Names are unique nonempty UTF8; provenance is required. Last axis
 * varies fastest. band is 0..12 excluding 10. Output cleared on failure. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_create(
    uint32_t band, const char *provenance, size_t axis_count, const char *const *axis_names,
    const size_t *axis_lengths, const double *axis_nodes, size_t node_count,
    const cugeo_raster_native_raster_v1 *values, cugeo_raster_atmospheric_lut **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_release(cugeo_raster_atmospheric_lut *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_staging_bytes(
    const cugeo_raster_atmospheric_lut *plan, size_t *output, cugeo_raster_error *error);
/* Upload bounded immutable axes/coefficients in explicit current context; waits
 * only on supplied stream. Prepared resource survives host-plan release. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_prepare_cuda(
    const cugeo_raster_atmospheric_lut *plan, uintptr_t context, uintptr_t stream,
    cugeo_raster_atmospheric_lut_prepared **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_prepared_release(cugeo_raster_atmospheric_lut_prepared *prepared);
/* Positive-stride one-band Float32/Float64 CUDA coordinates broadcast to three
 * matching native CUDA outputs of the LUT's value type. Coordinate axis order
 * matches creation. No extrapolation/clipping: nonfinite/outside coordinates
 * produce NaN. Writable ranges disjoint. No device allocation/pixel transfers;
 * waits only on supplied stream, bound context must be current. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_sample_cuda(
    const cugeo_raster_atmospheric_lut_prepared *prepared, const cugeo_raster_native_raster_v1 *coordinates,
    size_t axis_count, const cugeo_raster_native_raster_v1 *outputs, uintptr_t stream, cugeo_raster_error *error);
/* Explicit device LUT provider. Metadata follows host creation; values are a
 * Float32/Float64 CUDA [axis product,3] raster ready/live on stream through
 * preparation. Owns a device copy, uploads only axis nodes; no coefficient D2H.
 * Output cleared on failure; current context and stream required. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_prepare_device_cuda(
    uint32_t band, const char *provenance, size_t axis_count, const char *const *axis_names,
    const size_t *axis_lengths, const double *axis_nodes, size_t node_count,
    const cugeo_raster_native_raster_v1 *values, uintptr_t context, uintptr_t stream,
    cugeo_raster_atmospheric_lut_prepared **output, cugeo_raster_error *error);
/* Host-to-device bytes explicitly staged; device-value copies excluded. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_atmospheric_lut_prepared_staging_bytes(
    const cugeo_raster_atmospheric_lut_prepared *prepared, size_t *output, cugeo_raster_error *error);
/* Four native CUDA inputs: TOA, path, transmission, albedo. Float32/Float64 may
 * mix, using C++ expression promotion. Output is Float32 and matches TOA;
 * coefficients broadcast, all strides positive, output disjoint. Invalid or
 * nonphysical inputs/denominators yield NaN. No device allocation/pixel transfer;
 * completes on the supplied stream, current context. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_toa_to_surface_native_cuda(
    const cugeo_raster_native_raster_v1 *inputs, const cugeo_raster_raster *output,
    uintptr_t stream, cugeo_raster_error *error);
typedef struct cugeo_raster_surface_field_sampler cugeo_raster_surface_field_sampler;
/* Prepare UTM common-grid coefficient sampling in an explicit current context.
 * transform[6] is north-up square-pixel corner registration. maximum_rows bounds
 * each raw-source window. Creation owns coordinate resources; output cleared on
 * failure. Release with the bound context current. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_field_sampler_create(
    const double *transform, uint32_t epsg, size_t width, size_t height,
    size_t maximum_rows, uintptr_t context, cugeo_raster_surface_field_sampler **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_surface_field_sampler_release(cugeo_raster_surface_field_sampler *sampler);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_field_sampler_workspace_bytes(
    size_t width, size_t height, size_t *output, cugeo_raster_error *error);
/* Two matching Float64 WGS84 degree coordinate lattices, registration[4] first
 * source pixel-corner X/Y plus signed steps, source origin. Three Float32 fields
 * match the common grid; three outputs match the source window. Strict bilinear
 * contributors; outside/invalid yields NaN. Positive strides, disjoint writable
 * ranges; aligned packed UInt8 scratch is round_up(17*source pixels,8) bytes.
 * No pixel transfers or device allocation; completes on supplied stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_field_sampler_sample_cuda(
    cugeo_raster_surface_field_sampler *sampler, const cugeo_raster_surface_geometry_coordinate *coordinates,
    const double *registration, size_t origin_x, size_t origin_y, const cugeo_raster_raster *input,
    const cugeo_raster_raster *output, const cugeo_raster_raster *scratch,
    uintptr_t stream, cugeo_raster_error *error);
/* Float64 lon/lat degrees, ellipsoidal height metres, ITRS Sun X/Y/Z metres.
 * Six coordinate descriptors; geometry shapes match, Sun fields broadcast.
 * Nodal factors are bilinearly sampled at source pixel centres. registration[4]
 * is first-node pixel-corner X/Y and signed nonzero steps. Window origin is in
 * source pixels. Invalid contributing nodes/coverage write NaN Float32 output.
 * Scratch is packed aligned UInt8, eight bytes per nodal sample. All writable
 * ranges are disjoint. No pixel transfer/allocation; waits only on stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_source_illumination_workspace_bytes(
    size_t width, size_t height, size_t *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_source_illumination_cuda(
    const cugeo_raster_surface_geometry_coordinate *inputs, const cugeo_raster_raster *output,
    const cugeo_raster_raster *scratch, const double *registration, size_t origin_x, size_t origin_y,
    uintptr_t stream, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_plan_create(
    const cugeo_raster_sentinel2_product *product, const cugeo_raster_surface_geometry_options *options,
    cugeo_raster_surface_geometry_plan **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_surface_geometry_plan_release(cugeo_raster_surface_geometry_plan *plan);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_plan_info(
    const cugeo_raster_surface_geometry_plan *plan, cugeo_raster_surface_geometry_info *output, cugeo_raster_error *error);
/* Query one canonical source path, including SAFE XML and each declared DEM.
 * required includes NUL; NULL buffer with zero capacity queries the size. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_resource_path(
    const cugeo_raster_surface_geometry_plan *plan, size_t index, char *buffer,
    size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_workspace_bytes(
    size_t width, size_t height, size_t *output, cugeo_raster_error *error);
/* Registered illumination scratch: two Float64 planes and one byte status
 * plane per output pixel, rounded to eight bytes. Nonempty extents required. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_illumination_workspace_bytes(
    size_t width, size_t height, size_t *output, cugeo_raster_error *error);
/* Upload angle and DEM buffers; bind the current context and maximum sample
 * count. Staging waits only on the supplied stream. Plan may then be
 * released. Concurrent executions require separate prepared objects/scratch. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_prepare_cuda(
    const cugeo_raster_surface_geometry_plan *plan, uintptr_t context, size_t maximum_rows, uintptr_t stream,
    cugeo_raster_surface_geometry_prepared **output, cugeo_raster_error *error);
CUGEO_RASTER_API void CUGEO_RASTER_CALL cugeo_raster_surface_geometry_prepared_release(cugeo_raster_surface_geometry_prepared *prepared);
/* Outputs[6]: SZA degrees, relative azimuth degrees (180=backscatter), grid
 * solar azimuth degrees, elevation metres, kilometres, U*cos(SZA). Float32,
 * positive strides, disjoint from inputs and packed eight-byte-aligned UInt8
 * scratch with queried capacity. Waits only for stream. No device allocation or
 * host pixel transfers. Invalid samples write NaN. Default streams are admitted.
 * coordinates=NULL selects a destination window at origin_x/y; two coordinate
 * descriptors select solar-only WGS84 sampling with zero origin (heights NaN).
 * registration=NULL consumes dense query coordinates. Non-NULL registration
 * gives the first WGS84 node's source pixel-corner X/Y and signed nonzero X/Y
 * steps (four doubles); coordinates are bilinearly sampled at source centers.
 * mode=1 accepts one output raster, relative azimuth, with no coordinate
 * descriptors or registration; terrain and shared fields are not resampled.
 * mode=0 writes all six outputs; mode=3 accepts two outputs, viewing zenith
 * then relative azimuth, without coordinate descriptors or registration.
 * Nodal viewing gaps invalidate both paired viewing values; solar-azimuth
 * gaps additionally invalidate relative azimuth. Solar azimuth uses direct bilinear degrees.
 * Grid azimuth = true solar azimuth minus PROJ-defined UTM convergence.
 * All buffers and prepared resources remain live/ready through return. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_execute_cuda(
    cugeo_raster_surface_geometry_prepared *prepared, size_t origin_x, size_t origin_y,
    const cugeo_raster_surface_geometry_coordinate *coordinates, const double *registration, uint32_t mode,
    const cugeo_raster_raster *outputs,
    const cugeo_raster_raster *workspace, uint32_t band_id, uintptr_t stream, cugeo_raster_error *error);

/* Ordered CUDA first-complete selection. Mode 0: one illumination or seven
 * fields (the six execution fields followed by viewing zenith). Calls start
 * at product_index 0, initializing outputs to NaN and mode-0 selection to -1.
 * Mode 1: two band fields copied by an existing selection. Inputs broadcast;
 * outputs and optional Int32 selection share positive-stride HW extents.
 * Selection is required for seven-field or mode-1 calls. Nonnegative product
 * indexes follow declared order. Buffers are current-context owned, disjoint,
 * ready on the supplied stream. Enqueues without a completion wait or allocation;
 * reports validation/launch errors here, execution errors at stream completion.
 * Caller retains every backing allocation and stream until completion, including
 * draining after an error that may follow submission. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_compose_cuda(
    const cugeo_raster_raster *candidates, const cugeo_raster_raster *outputs,
    uint32_t field_count, const cugeo_raster_native_raster_v1 *selection,
    int32_t product_index, uint32_t mode, uintptr_t stream, cugeo_raster_error *error);

/* Write only U*cos(SZA) from two registered WGS84 Float64 coordinate lattices.
 * Registration/origin/NaN/positive-stride rules match geometry_execute_cuda.
 * No viewing, azimuth, terrain or UTM convergence is evaluated. Output is one
 * caller-owned Float32 raster; scratch uses illumination_workspace_bytes.
 * Imagery non-overlap is a caller precondition. Rejects insufficient
 * scratch/capacity. Default streams are admitted. Resources and buffers
 * belong to the bound current context and remain ready/live through
 * return. Waits only on stream, including partial errors; allocates/transfers no
 * device pixels. Invalid solar/projection/coordinate contributors write NaN. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_surface_geometry_sample_illumination_cuda(
    cugeo_raster_surface_geometry_prepared *prepared, size_t origin_x, size_t origin_y,
    const cugeo_raster_surface_geometry_coordinate *coordinates, const double *registration,
    const cugeo_raster_raster *output, const cugeo_raster_raster *workspace,
    uintptr_t stream, cugeo_raster_error *error);

/* Decode exact-size external XDR LUT bytes into 43008 host Float32 values.
 * Band is the PSD index 0..12; resolution is 10,20,60 m. Layout is
 * [8 visibility,8 solar zenith,8 height,2 view zenith,7 azimuth,6 terms],
 * row-major. Terms: path radiance, diffuse flux, beam flux, direct/diffuse
 * transmittance, spherical albedo. Radiance/flux use SI units at 1 AU;
 * fluxes include upward total transmission. Output overlaps no source bytes.
 * capacity must equal 43008. Invalid size, coordinates or values fail closed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sen2cor_lut_decode(
    const uint8_t *bytes, size_t length, uint32_t band, uint32_t resolution,
    float *values, size_t capacity, cugeo_raster_error *error);
/* Decode and copy 172032 bytes to a caller-owned packed Float32 [7168,6]
 * CUDA raster. Waits for the supplied stream. No device allocation.
 * Capture on that stream returns CUGEO_RASTER_CUDA_ERROR before copying.
 * Temporarily relaxes only the calling thread's capture interaction mode;
 * restores it before return. A failed mode exchange aborts if the original or
 * restored mode is unestablished, including before copying. Uncertain stream
 * completion after a copy attempt aborts before host storage is released.
 * Spacecraft/profile/ozone/water-vapour/aerosol selection is caller-owned. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sen2cor_lut_upload(
    const uint8_t *bytes, size_t length, uint32_t band, uint32_t resolution,
    const cugeo_raster_raster *destination, uintptr_t stream,
    cugeo_raster_error *error);
/* Sample the uploaded lattice. Five Float32 coordinate rasters are ordered
 * visibility km [5,120], solar zenith degrees [0,70], elevation km above sea
 * level [0,infinity), view zenith degrees [0,10], relative azimuth degrees
 * [0,180] (180=backscatter). Elevations above 3.5 use 3.5 km. Invalid coordinates
 * produce six NaNs. Coordinates broadcast to the six output rasters' grid.
 * All outputs are Float32, mutually disjoint and overlap no table/input.
 * All device views and the stream belong to the current context.
 * Positive strides are supported. Allocates/transfers nothing; waits for stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sen2cor_lut_sample_cuda(
    const cugeo_raster_raster *table, const cugeo_raster_raster *coordinates,
    const cugeo_raster_raster *destination, uintptr_t stream,
    cugeo_raster_error *error);
/* Normalize five Float32 fields: SI path radiance, diffuse flux, beam flux,
 * spherical albedo, solar zenith degrees. Three outputs: dimensionless path,
 * transmission, spherical albedo. Irradiance is finite positive W m^-2 um^-1
 * at 1 AU. Invalid solar zenith yields NaN path/transmission. Inputs broadcast;
 * outputs are disjoint. Device/stride/stream semantics match LUT sampling. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_radiative_terms_normalize_cuda(
    const cugeo_raster_raster *source, const cugeo_raster_raster *destination,
    double irradiance, uintptr_t stream, cugeo_raster_error *error);
/* Encode Float32 physical reflectance into UInt16. Finite values round ties
 * to even after surface*quantification-offset, clamping DN to [1,65535].
 * Nonfinite surface yields nodata zero. Quantification is finite positive;
 * offset finite. Grids match; output overlaps no input. Device/stride/stream
 * semantics match LUT sampling. This operation creates no SAFE container. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_encode_l2a_cuda(
    const cugeo_raster_raster *surface, const cugeo_raster_raster *destination,
    double quantification, double offset, uintptr_t stream,
    cugeo_raster_error *error);

/* Invert TOA = p + t * surface / (1 - s * surface) on CUDA.
 * All descriptors name single-band Float32 device rasters in the current
 * context. Each coefficient axis is either one or the corresponding TOA size;
 * destination matches TOA and overlaps no input. Positive strides are accepted.
 * Nonfinite inputs, p < 0, t <= 0, s outside [0,1), and nonfinite/nonpositive
 * denominators produce NaN; finite negative and >1 outputs remain unclipped.
 * Numeric nodata and masks must be represented as NaN. Waits only for the
 * caller-created stream, retaining no pointers after return.
 * Allocates no device memory and transfers no pixels. Missing CUDA is UNSUPPORTED.
 * No atmosphere retrieval, terrain, adjacency or BRDF correction is applied. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_toa_to_surface_cuda(
    const cugeo_raster_raster *toa, const cugeo_raster_raster *path,
    const cugeo_raster_raster *transmission, const cugeo_raster_raster *albedo,
    const cugeo_raster_raster *destination, uintptr_t stream,
    cugeo_raster_error *error);

/* CUDA X/Y pairs and packed point-major output. Coordinate elements are native
 * float32 (4 bytes) or float64 (8 bytes), with positive aligned byte strides.
 * Empty coordinates/output may be null. Reserved fields/flags are zero. */
typedef struct cugeo_raster_point_sample_io_v1 {
  uint32_t abi_size;
  uint32_t flags;
  const void *coordinates;
  size_t coordinate_extent_bytes;
  size_t point_count;
  size_t row_stride_bytes;
  size_t axis_stride_bytes;
  uint32_t coordinate_element_bytes;
  uint32_t reserved0;
  void *output;
  size_t output_extent_bytes;
  uintptr_t stream;
  uint64_t reserved[4];
} cugeo_raster_point_sample_io_v1;

/* Known operation-local costs after wait; codec-pool allocations and compressed
 * storage are additional. UINT64_MAX decoded_bytes means unexposed by codec. */
typedef struct cugeo_raster_point_sample_receipt_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t point_count;
  uint64_t point_batches;
  uint64_t decode_units;
  uint64_t decoded_bytes;
  uint64_t planning_device_to_host_bytes;
  uint64_t mapping_host_to_device_bytes;
  uint64_t scratch_bytes;
  uint64_t scratch_allocation_count;
  uint64_t reserved[4];
} cugeo_raster_point_sample_receipt_v1;

/* Supply exactly one source. Sample its stored default-image affine using
 * binary64 inverse arithmetic and exact floor. Nonfinite/outside points use
 * effective first-band nodata or zero. In-image stored samples ignore masks,
 * nodata and scale/offset. Indexes are ordered one-based values; a null pointer
 * selects all bands. A nonnull pointer with zero count is invalid.
 * Output is (point_count, selected_bands), native dtype.
 * Coordinates/output are nonoverlapping device borrows in the current context;
 * retain both, context and stream through successful execution close. Source
 * handles may close after enqueue. Work joins the supplied stream (including
 * default streams); no unconditional completion wait precedes return. Internal
 * bounded batches may block for planning, scratch reuse and SDK errors.
 * Missing affine/profile/codec is UNSUPPORTED, invalid affine is INVALID_ARGUMENT.
 * Execution capacity held by another pending owner is WOULD_BLOCK (retry after
 * completing that owner); submission never waits for another owner's lease.
 * Real allocation exhaustion is RESOURCE_LIMIT. No fallback or imagery D2H.
 * On failure, *execution is null and submitted work is safely drained. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_point_sample_enqueue_v1(
    const cugeo_raster_raster_source *tiff,
    const cugeo_raster_jpeg2000_source *jpeg2000,
    const cugeo_raster_point_sample_io_v1 *io,
    const uint32_t *indexes, size_t index_count,
    cugeo_raster_point_sample_execution **execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_point_sample_query_v1(
    cugeo_raster_point_sample_execution *execution, uint32_t *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_point_sample_wait_v1(
    cugeo_raster_point_sample_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_point_sample_get_receipt_v1(
    const cugeo_raster_point_sample_execution *execution,
    cugeo_raster_point_sample_receipt_v1 *output, cugeo_raster_error *error);
/* Close waits/observes decoder errors before reclamation; failure retains the
 * handle for retry. A null handle is a no-op. Requires the captured context. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_point_sample_close_v1(
    cugeo_raster_point_sample_execution **execution, cugeo_raster_error *error);

/* Owned RPC metadata/options snapshot. JSON arrays retain ordered [name,value] string pairs.
 * Full GDAL mapping bounds affect inverse initialization. No runtime GDAL is
 * used. Policy 0 selects ordinary reference iteration and requires a
 * nonsingular reference affine. Policy 1 selects the grid planner's bounded
 * Newton policy and admits a singular reference affine. A policy-0 host
 * inverse on that singular owner reports point nonconvergence.
 * correction is NULL for ordinary admission, or six aligned finite doubles
 * (a0,a1,a2,b0,b1,b2), copied into specialist geometry. Specialist forward
 * creation does not require an inverse reference seed, regardless of policy.
 * Correction, metadata and options must not overlap output or error controls.
 * Preparation is independent: BOUNDED retains a native DEM source and reads
 * demanded windows; POINT_SNAPSHOT decodes all DEM nodes at construction,
 * releases the source/cache, and retains immutable nodes without a CUDA context.
 * Creation initializes *output to NULL before fallible work, except rejected
 * control/input aliases leave all overlapping storage untouched. */
typedef struct cugeo_raster_rpc_transformer cugeo_raster_rpc_transformer;
typedef enum cugeo_raster_rpc_preparation {
  CUGEO_RASTER_RPC_BOUNDED = 0,
  CUGEO_RASTER_RPC_POINT_SNAPSHOT = 1
} cugeo_raster_rpc_preparation;
/** Create a shared reprojection plan retaining the RPC model/options/DEM.
 * Source dimensions and band count are positive. Destination is a pixel-corner
 * grid in destination_crs; native grid/CRS admission applies. RPC ground is
 * WGS84 degrees, with user Z zero and the retained height policy. Ordinary
 * sampler dtype, nodata, fill/preserve and interpolation policies apply.
 * Per-pixel statuses are 0 valid, 1 source coverage, 2 source nodata,
 * 3 coordinate, 4 terrain and 5 sensor failure. Call errors retain their codes.
 * The returned plan uses the normal host/CUDA reproject execution and close
 * APIs. It outlives transformer close. Initializes *output to NULL on failure.
 */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_reproject_plan_create(
    const cugeo_raster_rpc_transformer *owner, size_t width, size_t height,
    size_t bands, uint32_t dtype, const cugeo_raster_grid *destination,
    const char *destination_crs, uint32_t interpolation, uint32_t has_nodata,
    double nodata, double fill, uint32_t nodata_policy, uint32_t invalid_policy, size_t memory_budget_bytes, size_t retained_input_bytes, size_t *retained_host_bytes,
    cugeo_raster_reproject_plan **output, cugeo_raster_error *error);
/** Synchronous host suggestion from a retained RPC model/options/DEM snapshot.
 * Source dimensions are positive; target CRS is required. Ground coordinates
 * use WGS84 degrees and user Z zero. Shares scale, border and override rules
 * with cugeo_raster_suggested_output; reads no source imagery. Required failed
 * RPC/coordinate points refuse the whole request with UNSUPPORTED. Samples do
 * not certify complete terrain coverage or global inverse uniqueness. Resource
 * errors retain their codes. Output is cleared before fallible work. The caller
 * retains the transformer through return and serializes its host resource use.
 */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_suggested_output(
    const cugeo_raster_rpc_transformer *transformer, size_t width, size_t height,
    const char *target_crs, const cugeo_raster_grid_override *request,
    cugeo_raster_grid *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_transformer_create(
    const char *metadata, const char *options, uint32_t policy, uint32_t preparation,
    const double *correction, cugeo_raster_rpc_transformer **output,
    cugeo_raster_error *error);
/* Synchronous Float64 host coordinates: direction 0 is lon/lat/Z to column/row,
 * direction 1 is column/row/Z to lon/lat. Policy 0 selects reference iteration;
 * policy 1 selects the grid planner's bounded 1e-5/30 Newton policy.
 * Arrays contain count elements; inputs may alias each other. Outputs and status
 * are disjoint from inputs, each other and the error record. Empty arrays may
 * be NULL. Point statuses: 0 success, 1 numerical, 2 nonconvergence, 3 terrain,
 * 4 coordinate operation, 5 footprint. Failed coordinates are NaN. A point
 * failure is not a call-level error. All ground units are degrees/metres. */
/* Corrected inverse first removes correction/corner shift and reuses the
 * selected solver. Strict residual thresholds use corrected image pixels;
 * iteration steps/DEM heuristics retain raw RPC pixels. A singular correction
 * or nonrepresentable inverse linear part returns UNSUPPORTED even for count=0.
 * Nonfinite target arithmetic gives point status 1. No global convergence or
 * uniqueness guarantee is provided. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_transformer_host(
    const cugeo_raster_rpc_transformer *owner, uint32_t direction, uint32_t policy,
    size_t count, const double *x, const double *y, const double *z,
    double *out_x, double *out_y, uint8_t *status, cugeo_raster_error *error);
/* Null owner is a no-op; successful close clears the slot. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_transformer_close(
    cugeo_raster_rpc_transformer **owner, cugeo_raster_error *error);

typedef struct cugeo_raster_rpc_execution cugeo_raster_rpc_execution;
/* Async contiguous device Float64 forward points on the selected stream.
 * Direction 1 explicitly refuses device inverse (UNSUPPORTED); no host copy.
 * Allocating convenience: prepares execution resources before submission.
 * Point snapshots perform no recurring DEM I/O; bounded preparation may wait
 * for device demand summaries and native reads. Budget includes full foreign
 * device allocations, retained immutable nodes, device scratch, pinned DEM
 * staging and known native controls. Caller retains arrays through completion
 * and the context through execution close; native state and
 * DEM/coordinate resources remain owned by execution after transformer close.
 * Outputs/status are disjoint from all other buffers. Producer handoff belongs
 * to the caller. All preflight failures initialize *output=NULL; submission
 * failures drain before returning. An error-record alias returns INVALID_ARGUMENT
 * without writing overlapping controls. Builds without CUDA return CUDA_UNAVAILABLE. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_transformer_cuda(
    const cugeo_raster_rpc_transformer *owner, uint32_t direction, size_t count,
    const double *x, const double *y, const double *z, double *out_x, double *out_y,
    uint8_t *status, uintptr_t stream, size_t budget, cugeo_raster_rpc_execution **output,
    cugeo_raster_error *error);
/* Query/wait require the captured current context. Query initializes complete=0,
 * except rejected error-record aliases leave overlapping controls untouched.
 * Close activates/restores that context, drains, clears the slot on success,
 * and retains it on failure for retry. A null owner slot value is a no-op. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_execution_query(
    cugeo_raster_rpc_execution *owner, uint32_t *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_execution_wait(
    cugeo_raster_rpc_execution *owner, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_rpc_execution_close(
    cugeo_raster_rpc_execution **owner, cugeo_raster_error *error);

/* Static UTF-8 point cause; unknown bytes return "unknown". Never NULL or owned. */
CUGEO_RASTER_API const char *CUGEO_RASTER_CALL cugeo_raster_rpc_point_status_name(uint8_t status);

typedef struct cugeo_raster_file_warp cugeo_raster_file_warp;
typedef struct cugeo_raster_file_warp_execution cugeo_raster_file_warp_execution;
/* flags bit 0 retains a complete wave trace. The cap charges known requested
 * working payload, declared complete output backings and admitted source
 * metadata. Unadmitted source metadata, allocator bookkeeping and opaque
 * codec/driver storage remain external/unknown. Tile sizes are positive; minimum <=
 * preferred. Complete smaller waves serve footprints that exceed capacity.
 * retained_auxiliary_bytes charges known retained payload absent from declared
 * output backings, such as native owner controls or unpacked validity results;
 * this charge applies even when a foreign backing capacity is unknown.
 * retained_creation_bytes declares simultaneously live payload during controller
 * creation, excluding admitted source metadata and the registered plan, which
 * their native owners charge. Registered enqueue derives the output minimum. */
typedef struct cugeo_raster_file_warp_options {
  uint32_t abi_size;
  uint32_t flags;
  size_t memory_budget_bytes;
  size_t preferred_width;
  size_t preferred_height;
  size_t minimum_width;
  size_t minimum_height;
  size_t retained_auxiliary_bytes;
  size_t retained_creation_bytes;
} cugeo_raster_file_warp_options;

/* Retain geometry and the selected native dataset snapshot. Source dimensions
 * and dtype agree with geometry. Indexes are ordered/repeated one-based values;
 * NULL/0 selects every band, non-NULL/0 is invalid. No pixels are materialized
 * here. Creation clears *output before fallible work. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_create(
    const cugeo_raster_reproject_plan *geometry, const cugeo_raster_file_source *source,
    size_t image_index, const uint32_t *indexes, size_t index_count,
    const cugeo_raster_file_warp_options *options, cugeo_raster_file_warp **output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_close(
    cugeo_raster_file_warp **owner, cugeo_raster_error *error);
/* Synchronous bounded native decode and source-map sampling. IO source fields
 * are zero/NULL; source validity is file-owned. Destination is the full planned
 * grid at origin 0,0, with required byte status and optional LSB-first validity.
 * Positive strides and sampler fill/preserve/nodata policies apply. Known
 * retained output/ancillary backing bytes use known=1; unknown uses known=0,
 * bytes=0 and charges addressed spans without inventing a zero backing size.
 * Failure may leave partial pixels and a non-NULL drained receipt owner, which
 * the caller closes. NULL output means no receipt was constructed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_host(
    const cugeo_raster_file_warp *owner, const cugeo_raster_warp_io *io,
    uint32_t retained_output_known, size_t retained_output_bytes,
    cugeo_raster_file_warp_execution **output, cugeo_raster_error *error);
/* Device geometry and sampling with bounded native TIFF decode/H2D stages.
 * IO and retained-output rules match host. Every device view is ready on stream
 * and retained through execution close. Maps stay on device; only bounded
 * source/terrain-window summaries cross to host. The final sampling wave may
 * remain pending. Submission failure drains before returning a partial receipt.
 * Default stream tokens are bridged to a retained native execution stream. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_cuda(
    const cugeo_raster_file_warp *owner, const cugeo_raster_warp_io *io,
    uint32_t retained_output_known, size_t retained_output_bytes, uintptr_t stream,
    cugeo_raster_file_warp_execution **output, cugeo_raster_error *error);
/* Query/wait require the captured current context for device execution. Host
 * executions are already complete. Query initializes complete=0 before errors. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_execution_query(
    cugeo_raster_file_warp_execution *owner, uint32_t *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_execution_wait(
    cugeo_raster_file_warp_execution *owner, cugeo_raster_error *error);
/* Owned JSON facts; NULL/0 queries required bytes including NUL. No work is
 * resubmitted. Compute is available after at least one sampled wave. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_execution_receipt(
    const cugeo_raster_file_warp_execution *owner, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_execution_compute(
    const cugeo_raster_file_warp_execution *owner, cugeo_raster_compute_receipt_v1 *output,
    cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_file_warp_execution_close(
    cugeo_raster_file_warp_execution **owner, cugeo_raster_error *error);
/* Borrowed registered coordinate fields. Dtype is 0=Float32, 1=Float64;
 * residency uses cugeo_raster_residency. Shape and strides describe HW;
 * separable axes use (1,N). Admission never accesses node memory. */
typedef struct cugeo_raster_geolocation_field {
  uint32_t abi_size;
  uint32_t dtype;
  uint32_t residency;
  uint32_t reserved;
  const void *data;
  size_t extent_bytes;
  size_t width;
  size_t height;
  size_t row_stride_bytes;
  size_t column_stride_bytes;
} cugeo_raster_geolocation_field;

/* Form: 0=dense, 1=separable axes, 2=Rasterio raw pair. Convention: 0=corner,
 * 1=center; center adds half a lattice step independently per axis. Explicit
 * steps are finite, nonzero and may be signed. X-only nodata uses exact equality.
 * Pair form requires zero inactive registration/nodata fields, equal HW shapes,
 * and derives dimension-ratio steps, zero offsets and corner convention; a
 * one-row pair supplies separable axes. CRS is a complete literal X/Y chart. */
typedef struct cugeo_raster_geolocation_options {
  uint32_t abi_size;
  uint32_t form;
  size_t source_width;
  size_t source_height;
  cugeo_raster_geolocation_field x;
  cugeo_raster_geolocation_field y;
  const char *crs;
  double offsets[2];
  double steps[2];
  uint32_t convention;
  uint32_t has_x_nodata;
  double x_nodata;
  /* Positive caps admit requested host constructor payload and concurrent input.
   * Zero leaves construction uncapped and requires retained_input_bytes=0.
   * Coordinate spans remain external; opaque provider memory remains unknown. */
  size_t host_memory_budget_bytes;
  size_t retained_input_bytes;
} cugeo_raster_geolocation_options;

/* A positive host_memory_budget_bytes admits native constructor text, controls
 * and growth overlap, with retained_input_bytes charged during construction.
 * A zero host cap requires zero retained input and selects uncapped creation.
 * Opaque coordinate-provider internals remain unobserved. */
typedef struct cugeo_raster_geolocation_plan_options {
  uint32_t abi_size;
  uint32_t dtype;
  size_t bands;
  cugeo_raster_grid destination;
  const char *destination_crs;
  uint32_t interpolation;
  uint32_t nodata_policy;
  uint32_t invalid_output_policy;
  uint32_t has_source_nodata;
  double source_nodata;
  double output_fill;
  size_t host_memory_budget_bytes;
  size_t retained_input_bytes;
} cugeo_raster_geolocation_plan_options;

typedef enum cugeo_raster_geolocation_planning_budget_scope {
  CUGEO_RASTER_GEOLOCATION_PLANNING_WORKSPACE = 0,
  CUGEO_RASTER_GEOLOCATION_PLANNING_OWNED = 1
} cugeo_raster_geolocation_planning_budget_scope;

/* WORKSPACE keeps the inverse/planning workspace limit; zero selects available
 * device memory. OWNED requires a positive cap and admits explicit host/device
 * planning storage, including field uploads and simultaneous growth. Retained
 * inputs/outputs are additional caller-declared charges; unknown output backing
 * uses retained_output_known=0 with retained_output_bytes=0. Borrowed fields and
 * opaque provider/driver allocations remain separate. reserved must be zero. */
typedef struct cugeo_raster_geolocation_planning_options {
  uint32_t abi_size;
  uint32_t budget_scope;
  size_t budget_bytes;
  size_t retained_input_bytes;
  size_t retained_output_bytes;
  uint32_t retained_output_known;
  uint32_t reserved;
} cugeo_raster_geolocation_planning_options;

/* Completed geometry-only work. Allocated bytes describe live device payload;
 * peak_allocated_bytes includes overlapping transient seed/sort storage.
 * seed_resource_failures counts failures recovered through device reconstruction. Kernel
 * counts cover direct raster launches; seed_sort_calls names opaque CCCL work.
 * Compiled local products are estimates, excluding opaque driver backing. */
typedef struct cugeo_raster_geolocation_planning_receipt {
  uint32_t abi_size;
  uint32_t reserved;
  uint64_t allocation_count;
  uint64_t allocated_bytes;
  uint64_t host_to_device_bytes;
  uint64_t device_to_host_bytes;
  uint64_t wait_count;
  uint64_t kernel_launches;
  uint64_t forward_rows;
  uint64_t inverse_rows;
  uint64_t host_coordinate_rows;
  uint64_t host_coordinate_calls;
  uint64_t workspace_bytes;
  uint64_t workers;
  uint64_t host_report_bytes;
  uint64_t retained_coordinate_bytes;
  uint64_t borrowed_coordinate_span_bytes;
  uint64_t metadata_reduction_bytes;
  uint64_t query_capacity;
  uint64_t seed_bytes;
  uint64_t seed_construction_peak_bytes;
  uint64_t peak_allocated_bytes;
  uint64_t seed_sort_calls;
  uint64_t seed_wave_samples;
  uint64_t seed_resource_failures;

  uint64_t compiled_seed_local_bytes_for_wave;
  uint64_t compiled_inverse_local_bytes_for_wave;
  uint32_t budget_scope;
  uint32_t work_counts_complete;
  uint64_t budget_bytes;
  uint64_t known_peak_bytes;
  uint64_t control_bytes;
  uint64_t retained_input_bytes;
  uint64_t retained_output_bytes;
  uint64_t retained_output_known;
  uint64_t preparation_attempts;
  uint64_t resource_retries;
  uint64_t admission_requests;
  uint64_t admission_acquired;
} cugeo_raster_geolocation_planning_receipt;

typedef struct cugeo_raster_geolocation_grid cugeo_raster_geolocation_grid;
typedef struct cugeo_raster_geolocation_plan cugeo_raster_geolocation_plan;
typedef struct cugeo_raster_geolocation_prepared cugeo_raster_geolocation_prepared;
typedef struct cugeo_raster_geolocation_execution cugeo_raster_geolocation_execution;

/* All handles are confined to their creating OS thread and process, including
 * close. Borrowed coordinate arrays remain unchanged after declared production
 * and alive through completion; closing grid/plan/prepared aliases does not end
 * consuming native ownership. Source/output/status/validity, context, producer
 * events and stream remain caller-owned through execution close. No unsafe
 * cross-thread transfer is supported. Close nulls successfully reclaimed slots;
 * null slots' values are no-ops. A wait may report RESOURCE_LIMIT after device
 * completion; execution close still reclaims a safely completed owner.
 *
 * CUDA images only, with independent host-uploaded/device coordinate fields.
 * Execution reuses complete unique-only inverse and shared nearest/bilinear
 * sampler. Numerical ambiguity/uncertainty is status3, proved absence is1.
 * No CPU image fallback, file decode or physical sensor model is performed.
 * Normal enqueue allocates/compiles nothing. Preparation may allocate and wait;
 * partial submission failures drain before releasing queued storage.
 * Native stream 0/1/2 and context-owned explicit streams are admitted. Every
 * supplied producer event must be nonnull and is waited on before node/image
 * use. Metadata stream tags alone do not establish a producer dependency.
 * Budget0 selects current free-memory/work/occupancy bounds; positive budgets
 * limit inverse/planning payload, excluding field uploads and coordinate-owner
 * resources, host metadata and driver-managed local-memory backing. */
/* Creation initializes output=NULL and optional retained_host_bytes=0 before
 * fallible work. The optional byte output reports admitted grid/handle payload;
 * zero means external uncapped construction. It aliases no other argument. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_grid_create(
    const cugeo_raster_geolocation_options *options, cugeo_raster_geolocation_grid **output,
    size_t *retained_host_bytes, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_grid_metadata(
    const cugeo_raster_geolocation_grid *grid, char *buffer, size_t capacity, size_t *required, cugeo_raster_error *error);
/* Geometry-only synchronous suggestion uses reference planning chart/branch
 * semantics, without granting image coverage or global exterior uniqueness.
 * OWNED receipts bound known requested payload, not process/physical memory.
 * Admission counts describe reservations rather than allocator-call counts.
 * work_counts_complete=0 means failed attempts have unpublished work counts;
 * direct-launch counts still exclude opaque CCCL/driver work. Budget fields
 * remain available on a failed OWNED attempt; no grid is published on failure. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_grid_suggested_output(
    const cugeo_raster_geolocation_grid *grid, const char *destination_crs,
    const cugeo_raster_grid_override *request, uintptr_t context, uintptr_t stream,
    const cugeo_raster_geolocation_planning_options *options,
    const uintptr_t *producer_events, size_t producer_count,
    cugeo_raster_grid *output, cugeo_raster_geolocation_planning_receipt *receipt, cugeo_raster_error *error);
/* Optional retained_host_bytes reports known native plan/handle payload for
 * subsequent admission; initializes to zero before fallible construction.
 * It and output overlap neither each other nor controls/error records. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_plan_create(
    const cugeo_raster_geolocation_grid *grid, const cugeo_raster_geolocation_plan_options *options,
    cugeo_raster_geolocation_plan **output, size_t *retained_host_bytes, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_prepare_cuda(
    const cugeo_raster_geolocation_plan *plan, uintptr_t context, size_t maximum_pixels,
    size_t budget, uintptr_t stream, cugeo_raster_geolocation_prepared **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_prepared_memory(
    const cugeo_raster_geolocation_prepared *prepared, char *buffer, size_t capacity, size_t *required, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_enqueue_cuda(
    const cugeo_raster_geolocation_prepared *prepared, const cugeo_raster_warp_io *io,
    uintptr_t stream, const uintptr_t *producer_events, size_t producer_count,
    cugeo_raster_geolocation_execution **output, cugeo_raster_error *error);
/* Registered-grid file mapping through the shared bounded file controller.
 * Native TIFF admission, ordered one-based indexes and empty-source IO follow
 * file_warp_create/file_warp_cuda. Every producer event precedes geometry use,
 * including field uploads. The execution retains the source and grid/CRS owners;
 * foreign arrays, output backings, events, stream and context remain caller
 * borrows through successful close. The same file execution query/wait/receipt/
 * close functions apply. Registered executions remain creator-thread/process
 * confined. Partial submission failure drains and may return an owned receipt.
 * Optional read cancellation is checked before first submission and between
 * atomic waves. Cancellation drains submitted work; unsubmitted pixels, status
 * and validity stay untouched. Receipt complete means submitted work drained;
 * cancelled and requested/submitted/completed_pixels distinguish partial work
 * from full request completion. Caller retains the token through this call.
 * Owned coordinate uploads count against the file payload cap; borrowed field
 * spans and unknown foreign storage are reported separately. No terrain or
 * physical sensor preparation occurs. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_file_warp_cuda(
    const cugeo_raster_geolocation_plan *plan, const cugeo_raster_file_source *source,
    size_t image_index, const uint32_t *indexes, size_t index_count,
    const cugeo_raster_file_warp_options *options, const cugeo_raster_warp_io *io,
    uint32_t retained_output_known, size_t retained_output_bytes,
    const cugeo_raster_read_batch_cancellation *cancellation, uintptr_t stream,
    const uintptr_t *producer_events, size_t producer_count,
    cugeo_raster_file_warp_execution **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_execution_query(
    cugeo_raster_geolocation_execution *execution, int32_t *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_execution_wait(
    cugeo_raster_geolocation_execution *execution, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_execution_receipt(
    const cugeo_raster_geolocation_execution *execution, cugeo_raster_compute_receipt_v1 *receipt, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_grid_close(
    cugeo_raster_geolocation_grid **owner, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_plan_close(
    cugeo_raster_geolocation_plan **owner, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_prepared_close(
    cugeo_raster_geolocation_prepared **owner, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_geolocation_execution_close(
    cugeo_raster_geolocation_execution **owner, cugeo_raster_error *error);

/* Explicit optional Sentinel physical preparation. Configuration is UTF-8 JSON
 * with product, optional datastrip, calibration (extracted XML/DBL directory),
 * dem (EGM96 HGT directory), matched EGM96 geoid TIFF and positive
 * memory_budget_bytes. No file is downloaded or built. Missing artifact returns
 * UNSUPPORTED. Catalog/radiometry selection does not select this artifact.
 * Ordinary discovery loads no artifact. Model preparation is host-only.
 * Grid preparation requires core CUDA and a CUDA physical artifact, otherwise
 * UNSUPPORTED. It allocates/uploads with the
 * explicit current CUDA context and selected stream. No CPU grid fallback.
 * Compiled producer availability establishes no numerical qualification.
 * Prepared models have no geolocation-handle thread restriction. */
typedef struct cugeo_raster_sentinel2_physical_model cugeo_raster_sentinel2_physical_model;
typedef struct cugeo_raster_sentinel2_physical_grid cugeo_raster_sentinel2_physical_grid;
typedef struct cugeo_raster_sentinel2_physical_grid_request {
  uint32_t abi_size;
  uint32_t band;
  size_t granule;
  size_t width;
  size_t height;
  double offsets[2];
  double steps[2];
} cugeo_raster_sentinel2_physical_grid_request;
typedef struct cugeo_raster_sentinel2_physical_grid_fields {
  uint32_t abi_size;
  uint32_t reserved;
  uintptr_t coordinates[3];
  uintptr_t status;
  size_t shape[2];
  size_t source_shape[2];
  uintptr_t producer_event;
  uintptr_t stream;
} cugeo_raster_sentinel2_physical_grid_fields;

CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_prepare(
    const char *configuration, cugeo_raster_sentinel2_physical_model **output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_inspect(
    const cugeo_raster_sentinel2_physical_model *model, char *buffer, size_t capacity,
    size_t *required, cugeo_raster_error *error);
/* Dense Float64 longitude/latitude degrees and ellipsoidal height metres.
 * Band is zero-based B01..B08,B8A,B09..B12; granule indexes inspect's inventory.
 * Registration uses source-pixel offsets and signed nonzero steps, with center
 * convention. Raw L1B pixels receive no affine/map CRS. Demanded dates must be
 * covered by prepared state/EOP/leap resources. Each successful output owns its
 * fields independently of model close. Per-node failures retain terrain/sensor
 * status 4/5 and explicit X-nodata -32768. No physical inverse is constructed. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_prepare_cuda(
    const cugeo_raster_sentinel2_physical_model *model,
    const cugeo_raster_sentinel2_physical_grid_request *request, uintptr_t context, uintptr_t stream,
    cugeo_raster_sentinel2_physical_grid **output, cugeo_raster_error *error);
/* Submit once on the prepared stream. No explicit first-party file access,
 * allocation, upload or synchronization occurs. Opaque driver local-memory
 * reservation may grow on first launch. Failure retains partial work until retryable close.
 * Model close does not invalidate grid resources. Query/wait require the
 * preparation context current. Close activates it and restores the caller. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_enqueue_cuda(
    const cugeo_raster_sentinel2_physical_grid *grid, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_query(
    const cugeo_raster_sentinel2_physical_grid *grid, uint32_t *complete, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_wait(
    const cugeo_raster_sentinel2_physical_grid *grid, cugeo_raster_error *error);
/* Returns an independently retained generic device grid with horizontal EPSG:4326.
 * Call after successful enqueue. Order every consumer on producer_event or
 * the prepared stream, or wait first. Fields remain immutable and allocated
 * through the generic grid and all its consuming executions.
 * Generic handles retain their existing creator-thread/process rules. Generic
 * inverse/reprojection consumes this terrain-bound grid without terrain work. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_geolocation(
    const cugeo_raster_sentinel2_physical_grid *grid,
    cugeo_raster_geolocation_grid **output, cugeo_raster_error *error);
/* Borrowed immutable device addresses after successful enqueue. Shape and
 * source_shape are HW. Output uses three packed Float64 HW planes and packed
 * uint8 node status. Owner/context stay alive through consumer completion.
 * Default-stream submissions publish back to that submitting thread before
 * return; producer_event also permits explicit cross-stream ordering. */
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_get_fields(
    const cugeo_raster_sentinel2_physical_grid *grid,
    cugeo_raster_sentinel2_physical_grid_fields *output, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_close(
    cugeo_raster_sentinel2_physical_model **model, cugeo_raster_error *error);
CUGEO_RASTER_API cugeo_raster_error_code CUGEO_RASTER_CALL cugeo_raster_sentinel2_physical_grid_close(
    cugeo_raster_sentinel2_physical_grid **grid, cugeo_raster_error *error);

#ifdef __cplusplus
}
#endif
#endif
