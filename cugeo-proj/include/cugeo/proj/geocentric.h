// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_GEOCENTRIC_H
#define CUGEO_PROJ_GEOCENTRIC_H

#include "cugeo/proj/proj.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CUGEO_PROJ_GEOCENTRIC_ARGUMENT_LAYOUT_VERSION 1u

typedef struct cugeo_proj_geocentric_prepared_v1 cugeo_proj_geocentric_prepared_v1;
typedef struct cugeo_proj_geocentric_workspace_v1 cugeo_proj_geocentric_workspace_v1;
typedef struct cugeo_proj_geocentric_workspace_v1 cugeo_proj_geocentric_execution_v1;

typedef enum cugeo_proj_geocentric_profile_v1 {
  CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1 = 1,
  /* EPSG:4326 longitude/latitude promoted with an explicit, fixed
   * ellipsoidal height of zero metres, then converted to EPSG:4978. */
  CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1 = 2,
  /* EPSG:3857 easting/northing inverted to WGS 84 longitude/latitude,
   * promoted with an explicit ellipsoidal height of zero metres, then
   * converted to EPSG:4978. */
  CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1 = 3,
  /* EPSG:32631 UTM zone 31N easting/northing inverted to WGS 84
   * longitude/latitude, promoted with an explicit ellipsoidal height of zero
   * metres, then converted to EPSG:4978. */
  CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1 = 4,
} cugeo_proj_geocentric_profile_v1;

typedef enum cugeo_proj_geocentric_direction_v1 {
  CUGEO_PROJ_GEOCENTRIC_FORWARD_V1 = 0,
  CUGEO_PROJ_GEOCENTRIC_INVERSE_V1 = 1,
} cugeo_proj_geocentric_direction_v1;

typedef struct cugeo_proj_geocentric_plan_options_v1 {
  uint32_t abi_size;
  uint32_t profile;
  uint32_t direction;
  uint32_t dimensions;
  uint32_t always_xy;
  uint32_t allow_ballpark;
  uint32_t allow_network;
  uint32_t reserved;
} cugeo_proj_geocentric_plan_options_v1;

/* Public immutable descriptor for an exact registered EPSG:9602 WGS 84
 * profile. Profile 1 maps EPSG:4979 longitude/latitude/ellipsoidal-height to
 * EPSG:4978 geocentric X/Y/Z and supports the inverse. Profile 2 maps
 * EPSG:4326 longitude/latitude with fixed ellipsoidal height zero to EPSG:4978.
 * Profile 3 first applies the exact inverse EPSG:1024 operation to EPSG:3857
 * easting/northing, then the same height-zero EPSG:9602 conversion. Profiles 2
 * and 3 are forward-only. Profile 4 first applies the exact inverse EPSG:9807
 * UTM zone 31N operation, then the height-zero EPSG:9602 conversion. Profiles
 * 2, 3, and 4 are forward-only. For composed profiles, method_code names the
 * terminal EPSG:9602 stage; plan explain records the complete ordered stage
 * identity. */
typedef struct cugeo_proj_geocentric_plan_v1 {
  uint32_t argument_layout_version;
  uint32_t profile;
  uint32_t direction;
  uint32_t dimensions;
  uint32_t source_epsg;
  uint32_t target_epsg;
  uint32_t method_code;
  uint32_t always_xy;
  double semi_major_metres;
  double eccentricity_squared;
  double height_min_metres;
  double height_max_metres;
  double ecef_component_xy_max_metres;
  double ecef_component_z_max_metres;
  double ecef_radius_min_metres;
  double ecef_radius_max_metres;
} cugeo_proj_geocentric_plan_v1;

typedef struct cugeo_proj_geocentric_io_v1 {
  uint32_t abi_size;
  uint32_t reserved;
  cugeo_proj_buffer x;
  cugeo_proj_buffer y;
  cugeo_proj_buffer z;
  cugeo_proj_buffer out_x;
  cugeo_proj_buffer out_y;
  cugeo_proj_buffer out_z;
  const cugeo_proj_bitmap *input_validity;
  cugeo_proj_bitmap *output_validity;
  cugeo_proj_status_buffer status;
} cugeo_proj_geocentric_io_v1;

/* Profiles 2, 3, and 4 require z to be the canonical unused descriptor:
 * abi_size set, every other field zero. Their x/y inputs and all three outputs
 * remain ordinary count-matched fp64 descriptors. */

cugeo_proj_error_code cugeo_proj_geocentric_plan_create_v1(
    const cugeo_proj_geocentric_plan_options_v1 *options,
    cugeo_proj_geocentric_plan_v1 *out, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_geocentric_plan_explain_v1(
    const cugeo_proj_geocentric_plan_v1 *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_geocentric_selection_explain_v1(
    const cugeo_proj_geocentric_plan_options_v1 *options, char *buffer,
    size_t capacity, size_t *required, cugeo_proj_error *error);

/* Synchronous CPU PROJ oracle path. Buffers are host allocations. Row
 * classification and overlap rules are identical to the CUDA entry point. */
cugeo_proj_error_code cugeo_proj_geocentric_transform_host_v1(
    const cugeo_proj_geocentric_plan_v1 *plan,
    const cugeo_proj_geocentric_io_v1 *io, cugeo_proj_error *error);

/* Prepare immutable CUDA state in cuda_context. With CUDA enabled and valid
 * output and error descriptors, *out is null on failure.
 * UNSUPPORTED names a missing arithmetic capability; PROJ_ERROR reports a
 * linked PROJ operation or calibration fault. Preparation may allocate;
 * enqueue uses the caller stream. `resource` follows cugeo_proj_prepare_cuda;
 * the prepared plan and each workspace created from it retain it. */
cugeo_proj_error_code cugeo_proj_geocentric_prepare_cuda(
    const cugeo_proj_geocentric_plan_v1 *plan, uintptr_t cuda_context,
    cugeo_proj_device_resource *resource,
    cugeo_proj_geocentric_prepared_v1 **out, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_geocentric_prepared_explain_v1(
    const cugeo_proj_geocentric_prepared_v1 *prepared, char *buffer,
    size_t capacity, size_t *required, cugeo_proj_error *error);
void cugeo_proj_geocentric_prepared_release_v1(
    cugeo_proj_geocentric_prepared_v1 *prepared);
cugeo_proj_error_code cugeo_proj_geocentric_workspace_create_for_count_v1(
    const cugeo_proj_geocentric_prepared_v1 *prepared, size_t maximum_rows,
    cugeo_proj_geocentric_workspace_v1 **out, cugeo_proj_error *error);
void cugeo_proj_geocentric_workspace_release_v1(
    cugeo_proj_geocentric_workspace_v1 *workspace);

/* Preparation preloads the selected geocentric and projection kernels.
 * Enqueue is allocation-free and asynchronous. The returned execution aliases
 * workspace completion storage. Enqueue copies descriptor values, including
 * bitmap descriptors, before it returns. The referenced allocations stay
 * live, and the workspace stays busy, until execution_release. A failure after
 * possible submission may return a non-NULL cleanup execution. Release it
 * before reusing the workspace or any borrowed resource. */
cugeo_proj_error_code cugeo_proj_geocentric_enqueue_v1(
    const cugeo_proj_geocentric_prepared_v1 *prepared,
    cugeo_proj_geocentric_workspace_v1 *workspace,
    const cugeo_proj_geocentric_io_v1 *io, uintptr_t stream,
    cugeo_proj_geocentric_execution_v1 **execution, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_geocentric_execution_query_v1(
    cugeo_proj_geocentric_execution_v1 *execution, int *complete,
    cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_geocentric_execution_wait_v1(
    cugeo_proj_geocentric_execution_v1 *execution, cugeo_proj_error *error);
/* Release attempts completion synchronization. It clears execution ownership
 * and workspace occupancy even when synchronization reports an asynchronous
 * CUDA error. Call wait first to observe that error. Failed outputs are
 * unspecified. */
void cugeo_proj_geocentric_execution_release_v1(
    cugeo_proj_geocentric_execution_v1 *execution);

#ifdef __cplusplus
}
#endif
#endif
