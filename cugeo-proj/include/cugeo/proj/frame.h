// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_FRAME_H
#define CUGEO_PROJ_FRAME_H

#include "cugeo/proj/proj.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cugeo_proj_frame_plan cugeo_proj_frame_plan;
typedef struct cugeo_proj_frame_prepared cugeo_proj_frame_prepared;
typedef struct cugeo_proj_frame_workspace cugeo_proj_frame_workspace;
typedef struct cugeo_proj_frame_workspace cugeo_proj_frame_execution;

typedef enum cugeo_proj_frame_profile {
  CUGEO_PROJ_FRAME_QATAR_GRID_TO_UTM39N = 1,
} cugeo_proj_frame_profile;

typedef struct cugeo_proj_frame_plan_options {
  uint32_t abi_size;
  uint32_t profile;
  uint32_t direction;
  uint32_t dimensions;
  uint32_t always_xy;
  uint32_t allow_ballpark;
  uint32_t allow_network;
  uint32_t reserved;
} cugeo_proj_frame_plan_options;

/* Additive, size-tagged three-dimensional IO. Inputs use the axis units of
 * the source CRS and outputs use those of the target CRS: degrees for
 * geographic axes, and metres for projected, geocentric, and height axes.
 * A resolved route orders x and y by its axis order. z is the third ordinate
 * of each CRS: an ellipsoidal height, a gravity-related height, or geocentric
 * Z. Frame execution uses projected x and y with ellipsoidal height z.
 * failure_causes may be NULL; otherwise it receives one cugeo_proj_row_failure
 * byte per row. */
typedef struct cugeo_proj_transform_io_3d {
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
  cugeo_proj_status_buffer *failure_causes;
} cugeo_proj_transform_io_3d;

cugeo_proj_error_code cugeo_proj_frame_plan_create(
    const cugeo_proj_frame_plan_options *options, cugeo_proj_frame_plan **out,
    cugeo_proj_error *error);
void cugeo_proj_frame_plan_release(cugeo_proj_frame_plan *plan);
cugeo_proj_error_code cugeo_proj_frame_plan_explain(
    const cugeo_proj_frame_plan *plan, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_frame_selection_explain(
    const cugeo_proj_frame_plan_options *options, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error);

/* `resource` follows cugeo_proj_prepare_cuda; the prepared frame and each
 * workspace created from it retain it. */
cugeo_proj_error_code cugeo_proj_frame_prepare_cuda(
    const cugeo_proj_frame_plan *plan, uintptr_t cuda_context,
    cugeo_proj_device_resource *resource, cugeo_proj_frame_prepared **out,
    cugeo_proj_error *error);
void cugeo_proj_frame_prepared_release(cugeo_proj_frame_prepared *prepared);
cugeo_proj_error_code cugeo_proj_frame_workspace_create_for_count(
    const cugeo_proj_frame_prepared *prepared, size_t maximum_rows,
    cugeo_proj_frame_workspace **out, cugeo_proj_error *error);
void cugeo_proj_frame_workspace_release(cugeo_proj_frame_workspace *workspace);

/* Enqueue is allocation-free and asynchronous.  The prepared plan, workspace,
 * stream, and all IO allocations remain caller-owned and live until query or
 * wait reports completion.  The returned execution aliases the workspace's
 * allocation-free completion storage.  The workspace remains exclusively busy
 * until cugeo_proj_frame_execution_release, even after query/wait observes
 * completion.  If enqueue reports an error after submitting partial work, it
 * may still return a non-NULL execution; the caller must wait/release it before
 * reusing the workspace or releasing any borrowed resource. */
cugeo_proj_error_code cugeo_proj_frame_enqueue_3d(
    const cugeo_proj_frame_prepared *prepared,
    cugeo_proj_frame_workspace *workspace, const cugeo_proj_transform_io_3d *io,
    uintptr_t stream, cugeo_proj_frame_execution **execution,
    cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_frame_execution_query(
    cugeo_proj_frame_execution *execution, int *complete, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_frame_execution_wait(
    cugeo_proj_frame_execution *execution, cugeo_proj_error *error);
/* Release attempts completion synchronization. It clears execution ownership
 * and workspace occupancy even when synchronization reports an asynchronous
 * CUDA error. Call wait first to observe that error. Failed outputs are
 * unspecified. */
void cugeo_proj_frame_execution_release(cugeo_proj_frame_execution *execution);

#ifdef __cplusplus
}
#endif
#endif
