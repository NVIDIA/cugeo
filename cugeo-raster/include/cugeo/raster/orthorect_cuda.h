// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_ORTHORECT_CUDA_H
#define CUGEO_RASTER_ORTHORECT_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define CUGEO_RASTER_ORTHO_NOEXCEPT noexcept
extern "C" {
#else
#define CUGEO_RASTER_ORTHO_NOEXCEPT
#endif

/* Internal CUDA adapter ABI. The stable public ABI remains in cugeo/raster/raster.h. */
#define CUGEO_RASTER_ORTHO_CUDA_ABI_VERSION 2u
#define CUGEO_RASTER_ORTHO_RPC_VALUE_COUNT 92u
#define CUGEO_RASTER_ORTHO_DETAIL_FAILURE_COUNT 11u

typedef enum cugeo_raster_ortho_dem_interpolation {
  CUGEO_RASTER_ORTHO_DEM_NEAREST = 1,
  CUGEO_RASTER_ORTHO_DEM_BILINEAR = 2
} cugeo_raster_ortho_dem_interpolation;

/* Detailed geometry-stage status. These values are intentionally distinct
 * from the public pixel status written by RPC evaluation. */
typedef enum cugeo_raster_ortho_detail_status {
  CUGEO_RASTER_ORTHO_DETAIL_OK = 0,
  CUGEO_RASTER_ORTHO_DETAIL_DEM_COORDINATE = 1,
  CUGEO_RASTER_ORTHO_DETAIL_DEM_COVERAGE = 2,
  CUGEO_RASTER_ORTHO_DETAIL_DEM_MASKED = 3,
  CUGEO_RASTER_ORTHO_DETAIL_DEM_NODATA = 4,
  CUGEO_RASTER_ORTHO_DETAIL_DEM_NONFINITE_SAMPLE = 5,
  CUGEO_RASTER_ORTHO_DETAIL_DEM_NONFINITE_HEIGHT = 6,
  /* Reserved for a host-side structural mismatch. A validated CUDA launch
   * never emits this value, keeping CUDA and host receipt codes aligned. */
  CUGEO_RASTER_ORTHO_DETAIL_DEM_VIEW_MISMATCH = 7,
  CUGEO_RASTER_ORTHO_DETAIL_HORIZONTAL_COORDINATE = 8,
  CUGEO_RASTER_ORTHO_DETAIL_RPC_FOOTPRINT = 9,
  CUGEO_RASTER_ORTHO_DETAIL_RPC_NUMERICAL = 10,
  /* Produced by bounds reduction when the full nonzero-weight
   * source-sampling footprint is not in bounds. */
  CUGEO_RASTER_ORTHO_DETAIL_SOURCE_OUTSIDE = 11
} cugeo_raster_ortho_detail_status;

typedef enum cugeo_raster_ortho_public_pixel_status {
  CUGEO_RASTER_ORTHO_PIXEL_VALID = 0,
  CUGEO_RASTER_ORTHO_PIXEL_OUTSIDE_SOURCE = 1,
  CUGEO_RASTER_ORTHO_PIXEL_SOURCE_NODATA = 2,
  CUGEO_RASTER_ORTHO_PIXEL_HORIZONTAL_COORDINATE = 3,
  CUGEO_RASTER_ORTHO_PIXEL_TERRAIN = 4,
  CUGEO_RASTER_ORTHO_PIXEL_SENSOR = 5
} cugeo_raster_ortho_public_pixel_status;

typedef struct cugeo_raster_ortho_grid_params_v1 {
  uint32_t abi_size;
  uint32_t flags;
  double *x;
  size_t x_extent_bytes;
  double *y;
  size_t y_extent_bytes;
  size_t width;
  size_t height;
  size_t destination_x;
  size_t destination_y;
  double transform[6];
} cugeo_raster_ortho_grid_params_v1;

/* dem points to the type selected by the typed launcher. The raster is one
 * band with positive byte strides. coordinate_to_dem_pixel maps transformed
 * DEM-CRS coordinates to full-DEM pixel-corner coordinates; dem_origin is
 * then subtracted to address a bounded DEM ROI. coordinate_status may be NULL
 * with a zero extent. validity is LSB-first and may likewise be absent.
 * coordinate_status and detail_status may be exactly the same allocation. */
typedef struct cugeo_raster_ortho_dem_params_v1 {
  uint32_t abi_size;
  uint32_t flags;
  const void *dem;
  size_t dem_extent_bytes;
  size_t dem_width;
  size_t dem_height;
  size_t dem_row_stride;
  size_t dem_pixel_stride;
  const uint8_t *validity;
  size_t validity_extent_bytes;
  const double *coordinate_x;
  size_t coordinate_x_extent_bytes;
  const double *coordinate_y;
  size_t coordinate_y_extent_bytes;
  const uint8_t *coordinate_status;
  size_t coordinate_status_extent_bytes;
  double *height_out;
  size_t height_out_extent_bytes;
  uint8_t *detail_status;
  size_t detail_status_extent_bytes;
  size_t count;
  size_t dem_origin_x;
  size_t dem_origin_y;
  double coordinate_to_dem_pixel[6];
  uint32_t has_nodata;
  uint32_t reserved;
  double nodata;
  double scale;
  double offset;
} cugeo_raster_ortho_dem_params_v1;

enum {
  /* Reject longitude/latitude outside the inclusive axis-aligned footprint.
   * Normalized RPC values outside [-1, 1] remain permitted. */
  CUGEO_RASTER_ORTHO_RPC_HAS_FOOTPRINT = 1u << 0
};

/* longitude_sample and latitude_line are transformed WGS84 inputs and are
 * replaced in place by source pixel-corner sample/line coordinates. Terrain
 * correction holds six finite (a0,a1,a2,b0,b1,b2) parameters, identity
 * (0,1,0,0,0,1), applied to raw centers before +0.5. Singular forward maps
 * are admitted; a nonfinite intermediate gives sensor numerical status.
 * Terrain failures take precedence over horizontal-coordinate failures. On success
 * both statuses are zero. terrain_status/detail_status and
 * horizontal_status/public_status may alias exactly. */
typedef struct cugeo_raster_ortho_rpc_params_v1 {
  uint32_t abi_size;
  uint32_t flags;
  double *longitude_sample;
  size_t longitude_sample_extent_bytes;
  double *latitude_line;
  size_t latitude_line_extent_bytes;
  const double *height;
  size_t height_extent_bytes;
  const uint8_t *terrain_status;
  size_t terrain_status_extent_bytes;
  const uint8_t *horizontal_status;
  size_t horizontal_status_extent_bytes;
  uint8_t *detail_status;
  size_t detail_status_extent_bytes;
  uint8_t *public_status;
  size_t public_status_extent_bytes;
  size_t count;
  double rpc[CUGEO_RASTER_ORTHO_RPC_VALUE_COUNT];
  double correction[6];
  double footprint_min_longitude;
  double footprint_min_latitude;
  double footprint_max_longitude;
  double footprint_max_latitude;
} cugeo_raster_ortho_rpc_params_v1;

typedef struct cugeo_raster_ortho_roi_adjust_params_v1 {
  uint32_t abi_size;
  uint32_t flags;
  double *x;
  size_t x_extent_bytes;
  double *y;
  size_t y_extent_bytes;
  const uint8_t *public_status;
  size_t public_status_extent_bytes;
  size_t count;
  size_t source_origin_x;
  size_t source_origin_y;
} cugeo_raster_ortho_roi_adjust_params_v1;

/* Exactly 64 bytes. The reduction writes abi_size and all other fields. When
 * valid_count is zero, min/max values are NaN and flags is zero. */
typedef struct cugeo_raster_ortho_bounds_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t valid_count;
  double min_x;
  double min_y;
  double max_x;
  double max_y;
  uint64_t invalid_count;
  uint64_t reserved;
} cugeo_raster_ortho_bounds_result_v1;

/* Exactly 152 bytes. ABI v2 retains the v1 fields through invalid_count and
 * uses the former reserved tail as the start of one fixed counter for each
 * detailed failure status 1..11. Index zero is status 1. The counters sum to
 * invalid_count; successes remain represented by valid_count. */
typedef struct cugeo_raster_ortho_bounds_result_v2 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t valid_count;
  double min_x;
  double min_y;
  double max_x;
  double max_y;
  uint64_t invalid_count;
  uint64_t detailed_status_counts[CUGEO_RASTER_ORTHO_DETAIL_FAILURE_COUNT];
  uint64_t reserved;
} cugeo_raster_ortho_bounds_result_v2;

enum { CUGEO_RASTER_ORTHO_BOUNDS_HAS_VALID = 1u << 0 };

/* The reduction first rejects status-zero coordinates whose nearest/bilinear
 * full nonzero-weight footprint is not contained by the declared source. It
 * writes detailed status SOURCE_OUTSIDE and public status OUTSIDE_SOURCE for
 * those pixels. The retained finite coordinates are then reduced exactly to
 * min/max. */
typedef struct cugeo_raster_ortho_bounds_params_v1 {
  uint32_t abi_size;
  uint32_t flags;
  const double *x;
  size_t x_extent_bytes;
  const double *y;
  size_t y_extent_bytes;
  uint8_t *detail_status;
  size_t detail_status_extent_bytes;
  uint8_t *public_status;
  size_t public_status_extent_bytes;
  size_t source_width;
  size_t source_height;
  uint32_t interpolation;
  uint32_t reserved;
  size_t count;
  void *scratch;
  size_t scratch_bytes;
  cugeo_raster_ortho_bounds_result_v1 *result;
  size_t result_extent_bytes;
} cugeo_raster_ortho_bounds_params_v1;

/* ABI v2 differs only in the fixed result record type. */
typedef struct cugeo_raster_ortho_bounds_params_v2 {
  uint32_t abi_size;
  uint32_t flags;
  const double *x;
  size_t x_extent_bytes;
  const double *y;
  size_t y_extent_bytes;
  uint8_t *detail_status;
  size_t detail_status_extent_bytes;
  uint8_t *public_status;
  size_t public_status_extent_bytes;
  size_t source_width;
  size_t source_height;
  uint32_t interpolation;
  uint32_t reserved;
  size_t count;
  void *scratch;
  size_t scratch_bytes;
  cugeo_raster_ortho_bounds_result_v2 *result;
  size_t result_extent_bytes;
} cugeo_raster_ortho_bounds_params_v2;

/* Final public pixel-status counts after image sampling. Indexes 0..5 map
 * one-to-one to cugeo_raster_ortho_public_pixel_status. The fixed record is copied
 * to owned host storage before the completion event becomes observable. */
typedef struct cugeo_raster_ortho_sample_status_result_v1 {
  uint32_t abi_size;
  uint32_t flags;
  uint64_t status_counts[6];
  uint64_t reserved;
} cugeo_raster_ortho_sample_status_result_v1;

typedef struct cugeo_raster_ortho_sample_status_params_v1 {
  uint32_t abi_size;
  uint32_t flags;
  const uint8_t *status;
  size_t status_extent_bytes;
  size_t count;
  void *scratch;
  size_t scratch_bytes;
  cugeo_raster_ortho_sample_status_result_v1 *result;
  size_t result_extent_bytes;
} cugeo_raster_ortho_sample_status_params_v1;

uint32_t cugeo_raster_ortho_cuda_abi_version(void) CUGEO_RASTER_ORTHO_NOEXCEPT;

int cugeo_raster_ortho_cuda_generate_grid(
    const cugeo_raster_ortho_grid_params_v1 *params,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;

int cugeo_raster_ortho_cuda_sample_dem_i16(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;
int cugeo_raster_ortho_cuda_sample_dem_i32(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;
int cugeo_raster_ortho_cuda_sample_dem_f32(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;
int cugeo_raster_ortho_cuda_sample_dem_f64(
    const cugeo_raster_ortho_dem_params_v1 *params, uint32_t interpolation,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;

int cugeo_raster_ortho_cuda_evaluate_rpc00b(
    const cugeo_raster_ortho_rpc_params_v1 *params,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;

int cugeo_raster_ortho_cuda_adjust_roi_origin(
    const cugeo_raster_ortho_roi_adjust_params_v1 *params,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;

/* Workspace is capped at 1024 144-byte partials (144 KiB). Query performs no
 * CUDA work. Reduction queues two kernels on stream and never synchronizes. */
int cugeo_raster_ortho_cuda_bounds_scratch_bytes(
    size_t count, size_t *scratch_bytes) CUGEO_RASTER_ORTHO_NOEXCEPT;
int cugeo_raster_ortho_cuda_reduce_bounds(
    const cugeo_raster_ortho_bounds_params_v2 *params,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;
int cugeo_raster_ortho_cuda_reduce_sample_status(
    const cugeo_raster_ortho_sample_status_params_v1 *params,
    uintptr_t stream) CUGEO_RASTER_ORTHO_NOEXCEPT;

#ifdef __cplusplus
} /* extern "C" */
#endif

#undef CUGEO_RASTER_ORTHO_NOEXCEPT
#endif
