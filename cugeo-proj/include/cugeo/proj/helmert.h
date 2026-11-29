// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_HELMERT_H
#define CUGEO_PROJ_HELMERT_H

#include "cugeo/proj/proj.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Versioned geographic-domain Helmert CUDA ABI, additive to the descriptors and
 * plans of proj.h. */
#define CUGEO_PROJ_HELMERT_ARGUMENT_LAYOUT_VERSION 1u

typedef struct cugeo_proj_helmert_prepared_v1 cugeo_proj_helmert_prepared_v1;
typedef struct cugeo_proj_helmert_workspace_v1 cugeo_proj_helmert_workspace_v1;
typedef struct cugeo_proj_helmert_workspace_v1 cugeo_proj_helmert_execution_v1;

typedef enum cugeo_proj_helmert_direction_v1 {
  CUGEO_PROJ_HELMERT_FORWARD_V1 = 0,
  CUGEO_PROJ_HELMERT_INVERSE_V1 = 1,
} cugeo_proj_helmert_direction_v1;

typedef enum cugeo_proj_helmert_convention_v1 {
  CUGEO_PROJ_HELMERT_POSITION_VECTOR_V1 = 0,
  CUGEO_PROJ_HELMERT_COORDINATE_FRAME_V1 = 1,
} cugeo_proj_helmert_convention_v1;

typedef enum cugeo_proj_helmert_epoch_mode_v1 {
  CUGEO_PROJ_HELMERT_STATIC_V1 = 0,
  CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1 = 1,
  CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1 = 2,
} cugeo_proj_helmert_epoch_mode_v1;

typedef enum cugeo_proj_helmert_unit_v1 {
  CUGEO_PROJ_HELMERT_DEGREES_V1 = 1,
  CUGEO_PROJ_HELMERT_METRES_V1 = 2,
  CUGEO_PROJ_HELMERT_ARCSECONDS_V1 = 3,
  CUGEO_PROJ_HELMERT_PPM_V1 = 4,
  CUGEO_PROJ_HELMERT_DECIMAL_YEARS_V1 = 5,
} cugeo_proj_helmert_unit_v1;

/* Only exact, immutable EPSG operation profiles are accepted by the profile
 * factory.  The CRS factory additionally asks PROJ to promote both CRS inputs
 * to 3D and verifies the selected raw operation and method identities. */
typedef enum cugeo_proj_helmert_profile_v1 {
  CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1 = 1,
  CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1 = 2,
  CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1 = 3,
  CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1 = 4,
} cugeo_proj_helmert_profile_v1;

typedef struct cugeo_proj_helmert_profile_options_v1 {
  uint32_t abi_size;
  uint32_t profile;
  uint32_t direction;
  uint32_t epoch_mode;
  double coordinate_epoch_year;
  uint32_t reserved[4];
} cugeo_proj_helmert_profile_options_v1;

typedef struct cugeo_proj_helmert_crs_options_v1 {
  uint32_t abi_size;
  uint32_t source_epsg;
  uint32_t target_epsg;
  uint32_t direction;
  uint32_t epoch_mode;
  double coordinate_epoch_year;
  uint32_t always_xy;
  uint32_t allow_ballpark;
  uint32_t allow_network;
  uint32_t reserved;
} cugeo_proj_helmert_crs_options_v1;

typedef struct cugeo_proj_helmert_plan_v1 {
  uint32_t argument_layout_version;
  uint32_t method_code;
  uint32_t direction;
  uint32_t convention;
  uint32_t epoch_mode;
  uint32_t dimensions;
  uint32_t coordinate_angular_unit;
  uint32_t coordinate_linear_unit;
  uint32_t translation_unit;
  uint32_t rotation_unit;
  uint32_t scale_unit;
  uint32_t epoch_unit;
  double source_semi_major_metres;
  double source_eccentricity_squared;
  double target_semi_major_metres;
  double target_eccentricity_squared;
  double tx_metres;
  double ty_metres;
  double tz_metres;
  double rx_arcseconds;
  double ry_arcseconds;
  double rz_arcseconds;
  double scale_difference_ppm;
  double dtx_metres_per_year;
  double dty_metres_per_year;
  double dtz_metres_per_year;
  double drx_arcseconds_per_year;
  double dry_arcseconds_per_year;
  double drz_arcseconds_per_year;
  double dscale_ppm_per_year;
  double reference_epoch_year;
  double coordinate_epoch_year;
  double maximum_absolute_epoch_delta_years;
  double longitude_min_degrees;
  double longitude_max_degrees;
  double latitude_min_degrees;
  double latitude_max_degrees;
  double height_min_metres;
  double height_max_metres;
  double epoch_min_year;
  double epoch_max_year;
} cugeo_proj_helmert_plan_v1;

typedef struct cugeo_proj_helmert_io_v1 {
  uint32_t abi_size;
  uint32_t reserved;
  cugeo_proj_buffer longitude;
  cugeo_proj_buffer latitude;
  cugeo_proj_buffer height;
  cugeo_proj_buffer epoch;
  cugeo_proj_buffer out_longitude;
  cugeo_proj_buffer out_latitude;
  cugeo_proj_buffer out_height;
  cugeo_proj_buffer out_epoch;
  cugeo_proj_bitmap input_validity;
  cugeo_proj_bitmap output_validity;
  cugeo_proj_status_buffer status;
  uint32_t has_input_validity;
  uint32_t has_output_validity;
} cugeo_proj_helmert_io_v1;

/* Fill a descriptor for one exact registered profile. */
cugeo_proj_error_code cugeo_proj_helmert_plan_from_profile_v1(
    const cugeo_proj_helmert_profile_options_v1 *options,
    cugeo_proj_helmert_plan_v1 *out, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_plan_from_crs_v1(
    const cugeo_proj_helmert_crs_options_v1 *options,
    cugeo_proj_helmert_plan_v1 *out, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_selection_explain_v1(
    const cugeo_proj_helmert_crs_options_v1 *options, char *buffer,
    size_t capacity, size_t *required, cugeo_proj_error *error);

/* Enqueue one native fp64 operation on the caller's stream.  No memory is
 * allocated, copied, compiled, or synchronized on success.  plan and io are
 * copied into launch parameters before return; every referenced device
 * allocation and the stream must remain live until caller-observed stream/event
 * completion.  If a later kernel launch reports failure after an earlier
 * kernel may have queued, the non-capture error path synchronizes the stream
 * before returning so borrowed resources can be released safely. */
cugeo_proj_error_code cugeo_proj_helmert_enqueue_v1(
    const cugeo_proj_helmert_plan_v1 *plan, const cugeo_proj_helmert_io_v1 *io,
    uintptr_t cuda_context, uintptr_t stream, cugeo_proj_error *error);

/* Same contract as cugeo_proj_helmert_enqueue_v1, using the separately named
 * fixed-Q62 challenger.  It is never selected implicitly. */
cugeo_proj_error_code cugeo_proj_helmert_enqueue_fixed_q62_v1(
    const cugeo_proj_helmert_plan_v1 *plan, const cugeo_proj_helmert_io_v1 *io,
    uintptr_t cuda_context, uintptr_t stream, cugeo_proj_error *error);

/* Allocation-free enqueue with an observable caller-owned CUDA event.  The
 * event must have been created in cuda_context and remains caller-owned.  It is
 * recorded after the launch on stream; the resources borrowed by enqueue must
 * remain live until completion_query reports complete or completion_wait
 * returns success. */
cugeo_proj_error_code cugeo_proj_helmert_enqueue_with_event_v1(
    const cugeo_proj_helmert_plan_v1 *plan, const cugeo_proj_helmert_io_v1 *io,
    uintptr_t cuda_context, uintptr_t stream, uintptr_t completion_event,
    uint32_t fixed_q62, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_completion_query_v1(
    uintptr_t completion_event, int *complete, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_completion_wait_v1(
    uintptr_t completion_event, cugeo_proj_error *error);

/* Opaque-handle lifecycle for new consumers. This additive surface keeps the
 * legacy descriptor and raw-event functions above unchanged. Preparation
 * copies plan and binds it to cuda_context. Workspace creation allocates its
 * completion event before enqueue. Enqueue remains allocation-free and
 * returns an execution that aliases the exclusively busy workspace.
 *
 * The prepared object, workspace, stream, and borrowed IO allocations must
 * remain live until execution_release. Query and wait observe completion but
 * do not make the workspace reusable. Release waits when necessary and ends
 * the exclusive workspace lease. If release cannot establish completion, it
 * returns an error and leaves the execution active for retry. Workspace
 * release follows the same rule and does not destroy its event on failure.
 * Prepared enqueue rejects stream capture before submitting work. A prepared
 * object must outlive workspaces created from it. */
cugeo_proj_error_code cugeo_proj_helmert_prepare_cuda_v1(
    const cugeo_proj_helmert_plan_v1 *plan, uintptr_t cuda_context,
    cugeo_proj_helmert_prepared_v1 **out, cugeo_proj_error *error);
void cugeo_proj_helmert_prepared_release_v1(
    cugeo_proj_helmert_prepared_v1 *prepared);
cugeo_proj_error_code cugeo_proj_helmert_workspace_create_v1(
    const cugeo_proj_helmert_prepared_v1 *prepared,
    cugeo_proj_helmert_workspace_v1 **out, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_workspace_release_v1(
    cugeo_proj_helmert_workspace_v1 *workspace, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_enqueue_prepared_v1(
    const cugeo_proj_helmert_prepared_v1 *prepared,
    cugeo_proj_helmert_workspace_v1 *workspace,
    const cugeo_proj_helmert_io_v1 *io, uintptr_t stream, uint32_t fixed_q62,
    cugeo_proj_helmert_execution_v1 **execution, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_execution_query_v1(
    cugeo_proj_helmert_execution_v1 *execution, int *complete,
    cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_execution_wait_v1(
    cugeo_proj_helmert_execution_v1 *execution, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_helmert_execution_release_v1(
    cugeo_proj_helmert_execution_v1 *execution, cugeo_proj_error *error);

#ifdef __cplusplus
}
#endif
#endif
