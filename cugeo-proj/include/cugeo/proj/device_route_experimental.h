// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_DEVICE_ROUTE_EXPERIMENTAL_H
#define CUGEO_PROJ_DEVICE_ROUTE_EXPERIMENTAL_H

#include "cugeo/proj/resolution.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUGEO_PROJ_DEVICE_ROUTE_API_VERSION 3u

/* Experimental prepared-route layouts. They are not part of the stable C ABI.
 * src/resolution/device.rs mirrors them and asserts the same sizes and
 * offsets. */

typedef enum cugeo_proj_device_route_step_kind_v1 {
  CUGEO_PROJ_DEVICE_ROUTE_AXIS_SWAP_V1 = 1,
  CUGEO_PROJ_DEVICE_ROUTE_UNIT_CONVERT_V1 = 2,
  CUGEO_PROJ_DEVICE_ROUTE_VERTICAL_GRID_SHIFT_V1 = 3,
  CUGEO_PROJ_DEVICE_ROUTE_CARTESIAN_V1 = 4,
  CUGEO_PROJ_DEVICE_ROUTE_HELMERT_V1 = 5,
  CUGEO_PROJ_DEVICE_ROUTE_PUSH_V1 = 6,
  CUGEO_PROJ_DEVICE_ROUTE_POP_V1 = 7,
  CUGEO_PROJ_DEVICE_ROUTE_PROJECTION_V1 = 8,
  CUGEO_PROJ_DEVICE_ROUTE_REGION_V1 = 9,
} cugeo_proj_device_route_step_kind_v1;

typedef enum cugeo_proj_device_route_units_v1 {
  CUGEO_PROJ_DEVICE_ROUTE_UNITS_WHATEVER_V1 = 0,
  CUGEO_PROJ_DEVICE_ROUTE_UNITS_DEGREES_V1 = 1,
  CUGEO_PROJ_DEVICE_ROUTE_UNITS_RADIANS_V1 = 2,
} cugeo_proj_device_route_units_v1;

typedef enum cugeo_proj_device_route_step_flags_v1 {
  CUGEO_PROJ_DEVICE_ROUTE_STEP_INVERSE_V1 = 1u << 0,
  CUGEO_PROJ_DEVICE_ROUTE_STEP_SKIP_PREPARE_V1 = 1u << 1,
  CUGEO_PROJ_DEVICE_ROUTE_STEP_SKIP_FINALIZE_V1 = 1u << 2,
  CUGEO_PROJ_DEVICE_ROUTE_STEP_APPLIES_V1 = 1u << 3,
  /* Forward radian preparation uses PROJ's strict southern pole boundary
   * and checks angular ranges before a HUGE_VAL height. Without this flag,
   * it checks HUGE_VAL first and allows 1e-12 radians beyond either pole. */
  CUGEO_PROJ_DEVICE_ROUTE_STEP_SOUTH_POLE_STRICT_V1 = 1u << 4,
} cugeo_proj_device_route_step_flags_v1;

typedef enum cugeo_proj_device_route_grid_flags_v1 {
  CUGEO_PROJ_DEVICE_ROUTE_GRID_FULL_WORLD_V1 = 1u << 0,
  CUGEO_PROJ_DEVICE_ROUTE_GRID_HAS_NODATA_V1 = 1u << 1,
} cugeo_proj_device_route_grid_flags_v1;

typedef struct cugeo_proj_device_route_grid_v1 {
  double west;
  double east;
  double south;
  double north;
  double inverse_resolution_x;
  double inverse_resolution_y;
  const float *samples;
  uint32_t width;
  uint32_t height;
  float nodata;
  uint32_t flags;
} cugeo_proj_device_route_grid_v1;

typedef struct cugeo_proj_device_route_axis_swap_v1 {
  uint32_t count;
  uint32_t source[3];
  double sign[3];
} cugeo_proj_device_route_axis_swap_v1;

typedef struct cugeo_proj_device_route_unit_convert_v1 {
  double xy_factor;
  double z_factor;
} cugeo_proj_device_route_unit_convert_v1;

typedef struct cugeo_proj_device_route_vertical_grid_shift_v1 {
  double multiplier;
  uint32_t grid_first;
  uint32_t grid_count;
} cugeo_proj_device_route_vertical_grid_shift_v1;

typedef struct cugeo_proj_device_route_cartesian_v1 {
  double semi_major;
  double eccentricity_squared;
  double reciprocal_semi_major;
  double semi_minor_ratio;
  double second_eccentricity_squared;
} cugeo_proj_device_route_cartesian_v1;

typedef struct cugeo_proj_device_route_helmert_v1 {
  double translation[3];
  double rotation[9];
  double scale;
  uint32_t translation_only;
  uint32_t reserved;
} cugeo_proj_device_route_helmert_v1;

/* A projection step runs a projection kernel between staged step kernels. It
 * has no device-callable form, so a route with one cannot be leased. */
typedef struct cugeo_proj_device_route_projection_v1 {
  uint32_t plan;
  uint32_t reserved;
} cugeo_proj_device_route_projection_v1;

#define CUGEO_PROJ_DEVICE_ROUTE_REGION_BOXES_V1 4u

/* A region step fails a row with CUGEO_PROJ_ROW_OUT_OF_DOMAIN unless one of
 * `count` closed boxes holds its first two ordinates, in the units and axis
 * order the route receives. Each box is {min_x, min_y, max_x, max_y}. When
 * longitude_axis is 1 or 2, that ordinate is degrees of longitude and is
 * normalized as PROJ normalizes it before the test: the step subtracts 360
 * above 180 or adds 360 below -180, and if the result r is still outside
 * [-180, 180] it takes fmod(r + 180, 360) - 180. The remainder keeps the sign
 * of r + 180, so a longitude below -540 normalizes into (-540, -180]. 0 tests
 * the ordinate as given. The step reads no flags or units. */
typedef struct cugeo_proj_device_route_region_v1 {
  double boxes[CUGEO_PROJ_DEVICE_ROUTE_REGION_BOXES_V1][4];
  uint32_t count;
  uint32_t longitude_axis;
} cugeo_proj_device_route_region_v1;

typedef struct cugeo_proj_device_route_step_v1 {
  uint32_t kind;
  uint32_t flags;
  uint32_t left;
  uint32_t right;
  union {
    cugeo_proj_device_route_axis_swap_v1 axis_swap;
    cugeo_proj_device_route_unit_convert_v1 unit_convert;
    cugeo_proj_device_route_vertical_grid_shift_v1 vertical_grid_shift;
    cugeo_proj_device_route_cartesian_v1 cartesian;
    cugeo_proj_device_route_helmert_v1 helmert;
    cugeo_proj_device_route_projection_v1 projection;
    cugeo_proj_device_route_region_v1 region;
  } parameters;
} cugeo_proj_device_route_step_v1;

typedef struct cugeo_proj_device_route_lease_v1 cugeo_proj_device_route_lease_v1;

/* A prepared route as caller kernels read it. steps and grids are immutable
 * device memory of `context`. They stay valid until the lease that produced
 * the view is released. */
typedef struct cugeo_proj_device_route_view_v1 {
  uint32_t abi_size;
  uint32_t api_version;
  uint32_t step_count;
  uint32_t grid_count;
  const cugeo_proj_device_route_step_v1 *steps;
  const cugeo_proj_device_route_grid_v1 *grids;
  uintptr_t context;
} cugeo_proj_device_route_view_v1;

/* A caller kernel evaluates the route's own checks. It does not run PROJ's
 * retry, with which cugeo_proj_route_enqueue classifies the cause of a row the
 * route rejects when PROJ has several operations for the pair, so such a row
 * can report the route's own OUTSIDE_OPERATION_DOMAIN, OUTSIDE_GRID or
 * GRID_NODATA where the batch route reports OUTSIDE_IMPLEMENTATION_LIMITS.
 *
 * Lease the device resources of a prepared route and describe them in *view.
 * The lease keeps them alive after cugeo_proj_route_prepared_release. Leasing
 * does not allocate device memory, launch work, or synchronize. A route with a
 * projection step returns CUGEO_PROJ_UNSUPPORTED. */
cugeo_proj_error_code cugeo_proj_experimental_device_route_lease_v1(
    const cugeo_proj_route_prepared *prepared, cugeo_proj_device_route_view_v1 *view,
    cugeo_proj_device_route_lease_v1 **lease, cugeo_proj_error *error);

/* Does not synchronize. Every kernel and graph that reads the view must be
 * complete or destroyed first. Releasing the last owner frees device memory
 * of the view's context. */
void cugeo_proj_experimental_device_route_lease_release_v1(
    cugeo_proj_device_route_lease_v1 *lease);

#ifdef __cplusplus
static_assert(sizeof(cugeo_proj_device_route_view_v1) == 40, "route view layout");
static_assert(offsetof(cugeo_proj_device_route_view_v1, steps) == 16,
              "route view layout");
static_assert(sizeof(cugeo_proj_device_route_grid_v1) == 72, "route grid layout");
static_assert(offsetof(cugeo_proj_device_route_grid_v1, samples) == 48,
              "route grid layout");
static_assert(offsetof(cugeo_proj_device_route_grid_v1, flags) == 68,
              "route grid layout");
static_assert(sizeof(cugeo_proj_device_route_axis_swap_v1) == 40,
              "route step layout");
static_assert(offsetof(cugeo_proj_device_route_axis_swap_v1, sign) == 16,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_unit_convert_v1) == 16,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_vertical_grid_shift_v1) == 16,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_cartesian_v1) == 40,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_helmert_v1) == 112,
              "route step layout");
static_assert(offsetof(cugeo_proj_device_route_helmert_v1, scale) == 96,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_projection_v1) == 8,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_region_v1) == 136,
              "route step layout");
static_assert(offsetof(cugeo_proj_device_route_region_v1, count) == 128,
              "route step layout");
static_assert(offsetof(cugeo_proj_device_route_step_v1, parameters) == 16,
              "route step layout");
static_assert(sizeof(cugeo_proj_device_route_step_v1) == 152,
              "route step layout");
#endif

#ifdef __cplusplus
}
#endif
#endif
