// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_RESOLUTION_H
#define CUGEO_PROJ_RESOLUTION_H

#include "cugeo/proj/proj.h"
#include "cugeo/proj/frame.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cugeo_proj_resolution cugeo_proj_resolution;
typedef struct cugeo_proj_host_transform cugeo_proj_host_transform;
typedef struct cugeo_proj_route_prepared cugeo_proj_route_prepared;
typedef struct cugeo_proj_route_workspace cugeo_proj_route_workspace;
typedef cugeo_proj_route_workspace cugeo_proj_route_execution;

typedef enum cugeo_proj_axis_order {
  CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY = 0,
  CUGEO_PROJ_AXIS_ORDER_NATIVE = 1,
} cugeo_proj_axis_order;

/* Resolve a JSON request to one PROJ operation, or, when PROJ picks more than
 * one for the rows, to the candidates rows run and PROJ's choice among them.
 * Optional scalar host preparation admission follows proj.h: zero budget is
 * unbounded; positive capacity includes retained_input_bytes and known owned
 * request/parser/candidate/control overlap before growth. RESOURCE_LIMIT is13.
 * memory_info may be NULL; initialize its abi_size otherwise. Captured shared
 * spans and opaque foreign storage remain distinct from new copies.
 * Fields:
 *   "source", "target": CRS definitions (required);
 *   "area_of_interest": [west, south, east, north] in degrees;
 *   "resource_directory": the only directory searched for grids;
 *   "pin": {"pin": "authority", "code": "EPSG:1173"} or
 *          {"pin": "candidate", "name": ..., "definition": ..., "grids": [...]};
 *   "epoch": {"choice": "supplied", "decimal_year": "2006.04"} or
 *            {"choice": "reference_epoch"}.
 * Each CRS definition is read as proj_create_crs_to_crs reads it. One that
 * PROJ refuses returns CUGEO_PROJ_INVALID_CRS. A definition's coordinate epoch,
 * the source's or else the target's, is the supplied epoch; a different
 * "epoch" returns CUGEO_PROJ_INVALID_ARGUMENT, and source and target
 * definitions with different epochs return CUGEO_PROJ_UNSUPPORTED. A
 * rejection because the selected or pinned operation needs absent grids
 * returns CUGEO_PROJ_MISSING_RESOURCE; any other rejection returns
 * CUGEO_PROJ_UNSUPPORTED. Each carries an actionable message. */
cugeo_proj_error_code cugeo_proj_resolution_create(const char *request,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
                                             cugeo_proj_resolution **out,
                                             cugeo_proj_error *error);

/* Load a resolved-operation record. The source and target CRS and the
 * operation are re-created through PROJ and verified; a record of an unpinned
 * request also verifies that PROJ still selects it over the record's checked
 * region, whose rows outside fail with CUGEO_PROJ_ROW_OUT_OF_DOMAIN. A recorded
 * CRS must be equivalent to the one PROJ instantiates now under
 * proj_is_equivalent_to with PJ_COMP_EQUIVALENT, so CRS metadata such as names
 * and remarks may differ, and its coordinate epoch must be equal. A difference
 * returns CUGEO_PROJ_UNSUPPORTED. A record of another schema version returns
 * CUGEO_PROJ_INVALID_ARGUMENT. resource_directory may be NULL. */
cugeo_proj_error_code cugeo_proj_resolution_load_record(
    const char *record, const char *resource_directory,
    cugeo_proj_resolution **out, cugeo_proj_error *error);

/* JSON {"resolution": ..., "drift": [...]}. Queries and fills borrow
 * metadata without owned JSON storage; required includes the NUL. */
cugeo_proj_error_code cugeo_proj_resolution_explain(
    const cugeo_proj_resolution *resolution, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error);

/* JSON resolved-operation record with the source and target CRS PROJ
 * instantiated (PROJJSON and coordinate epoch), grid digests and the checked
 * region. A resolution whose rows run different operations, because PROJ
 * picks more than one over them, returns CUGEO_PROJ_UNSUPPORTED. */
cugeo_proj_error_code cugeo_proj_resolution_record(
    const cugeo_proj_resolution *resolution, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error);

/* Write 3 when the source and target CRSs both have three ordinates, and 2
 * otherwise. Rows of a route carry z only when this is 3. */
cugeo_proj_error_code cugeo_proj_resolution_dimensions(
    const cugeo_proj_resolution *resolution, uint32_t *dimensions,
    cugeo_proj_error *error);

typedef enum cugeo_proj_executor {
  /* cugeo_proj_plan_create_resolution; always_xy rows of x and y. */
  CUGEO_PROJ_EXECUTOR_PROJECTION_PLAN = 1,
  /* cugeo_proj_host_transform_create and cugeo_proj_route_prepare_cuda. */
  CUGEO_PROJ_EXECUTOR_ROUTE = 2,
} cugeo_proj_executor;

/* Write the cugeo_proj_executor of the selected operation in axis_order. A
 * three-dimensional pair executes as a route. A two-dimensional pair executes
 * as a projection plan when one executes the selected pipeline in always_xy
 * order and the selected operation serves every row, and otherwise as a route when every stage, its projections included,
 * has a typed form. Neither returns CUGEO_PROJ_UNSUPPORTED with both reasons. */
cugeo_proj_error_code cugeo_proj_resolution_executor(
    const cugeo_proj_resolution *resolution, uint32_t axis_order,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    uint32_t *executor, cugeo_proj_error *error);

/* Create the two-dimensional projection plan that executes the selected
 * operation. The plan must select the same PROJ pipeline as the resolution;
 * otherwise this returns CUGEO_PROJ_UNSUPPORTED. */
cugeo_proj_error_code cugeo_proj_plan_create_resolution(
    const cugeo_proj_resolution *resolution,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,  cugeo_proj_plan **out,
    cugeo_proj_error *error);

void cugeo_proj_resolution_release(cugeo_proj_resolution *resolution);

/* Prepare host execution of a route through PROJ. The source and target CRSs
 * must have the same number of ordinates, two or three. Each projection step
 * fails its rows outside the step's registered domain, as device execution
 * does, and each pipeline step runs once per row. A two-dimensional pair
 * fails here with CUGEO_PROJ_UNSUPPORTED when its projection stages do not all
 * have a registered profile, or when a push or pop step has no typed form,
 * restores an ordinate that the row did not save, or takes units from its
 * neighbours in which host execution does not reproduce PROJ. Absent grids
 * fail here with CUGEO_PROJ_MISSING_RESOURCE, and a missing required epoch
 * fails here. */
cugeo_proj_error_code cugeo_proj_host_transform_create(
    const cugeo_proj_resolution *resolution, uint32_t axis_order,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_host_transform **out, cugeo_proj_error *error);

/* Prepare inverse execution from the exact retained selected operation, without
 * selecting another operation. The result owns independent host executors and
 * outlives source and its resolution. Input/output axes and units reverse;
 * original CRS, datum, epoch, resource, operation identity and restrictions
 * remain retained. The original input selection region gates recovered output.
 * Supports reversible 2D noop, regular WGS84 UTM and spherical Web Mercator
 * stages with admitted axis/unit steps. Unknown/noninvertible stages, per-row
 * choices and unpreservable restrictions return UNSUPPORTED before execution.
 * source is borrowed for the call and follows its one-call-at-a-time rule.
 * Release *out with cugeo_proj_host_transform_release. A writable out is set
 * to NULL on every failure; null source/out returns INVALID_ARGUMENT. */
cugeo_proj_error_code cugeo_proj_host_transform_create_inverse(
    const cugeo_proj_host_transform *source,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_host_transform **out, cugeo_proj_error *error);

/* Certify the entire closed rectangle in this executor's input axes and
 * units, including points and lines. Success proves that the selected
 * mathematical operation and its mathematical intermediate stages are defined
 * and continuous throughout the rectangle in one permitted longitude chart,
 * within retained implementation/domain/selection restrictions. No coordinates or
 * envelope are returned. Geographic latitude excludes both poles; longitude
 * stays within [-180,180] degrees, or the corresponding angular units.
 * This synchronous host metadata query selects no operation, transforms no
 * rows and calls no CUDA API. The borrowed transform must remain live for
 * the call; calls sharing it follow its one-call-at-a-time rule. It remains
 * usable after the query and outlives the resolution used to create it.
 * Nonfinite/reversed bounds or a 3D executor return INVALID_ARGUMENT.
 * Unprovable stages, per-row choices and domains return UNSUPPORTED (2).
 * The proof covers noop, regular WGS84 UTM and spherical Web Mercator stages,
 * and enclosing unit/axis stages, when every intermediate domain is proved.
 * Conservative enclosures may refuse otherwise valid rectangles. This is no
 * numerical accuracy qualification or guarantee that row execution cannot
 * fail: callers still check every required row status and finite output. */
cugeo_proj_error_code cugeo_proj_host_transform_certify_rectangle(
    const cugeo_proj_host_transform *transform,
    double min_first, double min_second, double max_first, double max_second,
    cugeo_proj_error *error);

/* Synchronous host execution over host memory. Each output ordinate may alias
 * its own input exactly. io->failure_causes may be NULL. For a
 * two-dimensional pair io->z and io->out_z must be zero-initialized; rows
 * enter with a height of 0. A handle serves one call at a time. */
/* Scalar host working admission follows cugeo_proj_transform_host. Insufficient
 * capacity refuses before output/status/validity writes. Successful retained
 * facts describe declared input and newly retained worker storage. */
cugeo_proj_error_code cugeo_proj_host_transform_3d(
    const cugeo_proj_host_transform *transform,
    const cugeo_proj_transform_io_3d *io, size_t memory_budget_bytes, size_t retained_input_bytes, cugeo_proj_preparation_info *memory_info,  cugeo_proj_error *error);

void cugeo_proj_host_transform_release(cugeo_proj_host_transform *transform);

/* Prepare device execution in `context`, which must be current. The selected
 * operation is lowered to typed steps; a stage without a device form fails
 * here. Grids are read, verified, decoded, and uploaded once per content
 * digest, context and device resource; prepared routes of the same resource
 * share each upload, and those of distinct resources each take their own. A
 * resolution loaded from a record verifies each grid against the record's
 * digest. Insufficient device memory fails here with
 * CUGEO_PROJ_OUT_OF_MEMORY. `resource` follows cugeo_proj_prepare_cuda; the
 * prepared route, its workspaces and its shared grids retain it. Scalar
 * preparation admission includes native host copies, lowering/metadata
 * overlap and newly requested device payload before growth. Retained host
 * facts exclude device payload held by the resource. */
cugeo_proj_error_code cugeo_proj_route_prepare_cuda(
    const cugeo_proj_resolution *resolution, uint32_t axis_order,
    uintptr_t context, cugeo_proj_device_resource *resource,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_route_prepared **out, cugeo_proj_error *error);

/* JSON with the typed steps, grid resources and digests, device memory, and
 * build identity. */
cugeo_proj_error_code cugeo_proj_route_explain(
    const cugeo_proj_route_prepared *prepared, char *buffer, size_t capacity,
    size_t *required, cugeo_proj_error *error);

/* Workspaces retain the prepared route, so its release may precede theirs. */
void cugeo_proj_route_prepared_release(cugeo_proj_route_prepared *prepared);

cugeo_proj_error_code cugeo_proj_route_workspace_create(
    const cugeo_proj_route_prepared *prepared, size_t maximum_rows,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_route_workspace **out, cugeo_proj_error *error);

/* Waits for pending work before it frees the workspace. */
void cugeo_proj_route_workspace_release(cugeo_proj_route_workspace *workspace);

/* Enqueue device rows on `stream` of the prepared context. Every buffer must
 * be device memory of that context. For a two-dimensional pair io->z and
 * io->out_z must be zero-initialized. Each output ordinate may alias its own
 * input exactly. io->failure_causes may be NULL. Enqueue does not allocate,
 * transfer coordinates, read files, or synchronize. On success, and on a
 * failure after submission, *execution receives a handle that keeps the
 * workspace busy until cugeo_proj_route_execution_release. Under stream capture no completion
 * event is recorded; query and wait then use the stream. */
cugeo_proj_error_code cugeo_proj_route_enqueue(
    const cugeo_proj_route_prepared *prepared, cugeo_proj_route_workspace *workspace,
    const cugeo_proj_transform_io_3d *io, uintptr_t stream,
    cugeo_proj_route_execution **execution, cugeo_proj_error *error);

cugeo_proj_error_code cugeo_proj_route_execution_query(
    cugeo_proj_route_execution *execution, int *complete, cugeo_proj_error *error);

cugeo_proj_error_code cugeo_proj_route_execution_wait(
    cugeo_proj_route_execution *execution, cugeo_proj_error *error);

/* Waits for the execution and returns the workspace to the caller. */
void cugeo_proj_route_execution_release(cugeo_proj_route_execution *execution);

#ifdef __cplusplus
}
#endif
#endif
