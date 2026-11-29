// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_PROJ_H
#define CUGEO_PROJ_PROJ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUGEO_PROJ_ABI_VERSION 12u
#define CUGEO_PROJ_ERROR_MESSAGE_CAPACITY 512u

typedef struct cugeo_proj_plan cugeo_proj_plan;
typedef struct cugeo_proj_prepared cugeo_proj_prepared;
typedef struct cugeo_proj_workspace cugeo_proj_workspace;
typedef struct cugeo_proj_execution cugeo_proj_execution;
typedef struct cugeo_proj_device_resource cugeo_proj_device_resource;

/* INVALID_ARGUMENT: a malformed argument or descriptor.
 * INVALID_CRS: a CRS definition the runtime PROJ refuses; neither proj_create
 *   nor proj_create_crs_to_crs reads it as a CRS.
 * UNSUPPORTED: a valid request cugeo-proj does not execute: a computation it
 *   does not implement; a CRS definition PROJ accepts that the entry point
 *   cannot take, such as coordinate metadata in operation resolution; or a
 *   resolved-operation record or recorded grid that the current PROJ database
 *   and resources do not reproduce, such as a changed grid digest, a grid
 *   outside the resource directory or a record without a grid digest.
 * MISSING_RESOURCE: a valid, implemented request whose grid is absent from the
 *   resource directory, including a grid removed after resolution, or that
 *   names no resource directory.
 * PROJ_VERSION_REQUIRED: a valid, implemented request whose exact semantics
 *   need a newer runtime PROJ.
 * PROJ_ERROR: an unexpected PROJ fault, including an unavailable PROJ
 *   database.
 * OUT_OF_MEMORY: device memory exhaustion: a device resource's allocate
 *   callback returned CUGEO_PROJ_OUT_OF_MEMORY, or CUDA returned
 *   cudaErrorMemoryAllocation or CUDA_ERROR_OUT_OF_MEMORY. Every other CUDA
 *   failure returns CUDA_ERROR.
 * RESOURCE_LIMIT: known host preparation requests exceed the explicit cap.
 * INTERNAL_ERROR: a host fault, including a host I/O failure, and decoded grid
 *   storage that exceeds the host memory available to the process or that the
 *   host allocator refuses. */
typedef enum cugeo_proj_error_code {
  CUGEO_PROJ_SUCCESS = 0,
  CUGEO_PROJ_INVALID_ARGUMENT = 1,
  CUGEO_PROJ_UNSUPPORTED = 2,
  CUGEO_PROJ_PROJ_ERROR = 3,
  CUGEO_PROJ_BUFFER_ERROR = 4,
  CUGEO_PROJ_WORKSPACE_BUSY = 5,
  CUGEO_PROJ_CUDA_UNAVAILABLE = 6,
  CUGEO_PROJ_CUDA_ERROR = 7,
  CUGEO_PROJ_CAPTURE_ERROR = 8,
  CUGEO_PROJ_INVALID_CRS = 9,
  CUGEO_PROJ_MISSING_RESOURCE = 10,
  CUGEO_PROJ_PROJ_VERSION_REQUIRED = 11,
  CUGEO_PROJ_OUT_OF_MEMORY = 12,
  CUGEO_PROJ_RESOURCE_LIMIT = 13,
  CUGEO_PROJ_INTERNAL_ERROR = 255
} cugeo_proj_error_code;

typedef enum cugeo_proj_row_status {
  CUGEO_PROJ_ROW_OK = 0,
  CUGEO_PROJ_ROW_NULL_INPUT = 1,
  CUGEO_PROJ_ROW_INVALID_INPUT = 2,
  CUGEO_PROJ_ROW_OUT_OF_DOMAIN = 3,
  CUGEO_PROJ_ROW_NUMERICAL_FAILURE = 4
} cugeo_proj_row_status;

/* The cause of a failed row. Successful and null rows have NONE. A row with
 * CUGEO_PROJ_ROW_INVALID_INPUT has INVALID_INPUT; CUGEO_PROJ_ROW_OUT_OF_DOMAIN
 * has OUTSIDE_OPERATION_DOMAIN, OUTSIDE_GRID, GRID_NODATA or
 * OUTSIDE_IMPLEMENTATION_LIMITS; CUGEO_PROJ_ROW_NUMERICAL_FAILURE has
 * NUMERICAL. Grid causes occur only in operations with grid stages.
 * OUTSIDE_OPERATION_DOMAIN: a check that holds PROJ's own test rejects the
 * row, and so does every operation PROJ's retry runs when it has several.
 * OUTSIDE_IMPLEMENTATION_LIMITS: PROJ may answer the row, and cugeo-proj does
 * not: the row failed a narrower bound or guard of cugeo-proj's own, or the
 * region a prepared operation choice supports, or PROJ's retry would run an
 * operation that cugeo-proj does not prepare or that does not reject the row.
 * docs/operations.md states each check's cause and the retry. */
typedef enum cugeo_proj_row_failure {
  CUGEO_PROJ_ROW_FAILURE_NONE = 0,
  CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT = 1,
  CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN = 2,
  CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID = 3,
  CUGEO_PROJ_ROW_FAILURE_GRID_NODATA = 4,
  CUGEO_PROJ_ROW_FAILURE_NUMERICAL = 5,
  CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS = 6
} cugeo_proj_row_failure;

typedef struct cugeo_proj_error {
  uint32_t abi_size;
  uint32_t code;
  char message[CUGEO_PROJ_ERROR_MESSAGE_CAPACITY];
} cugeo_proj_error;

typedef struct cugeo_proj_plan_options {
  uint32_t abi_size;
  uint32_t source_epsg;
  uint32_t target_epsg;
  uint32_t dimensions;
  uint32_t always_xy;
  uint32_t allow_ballpark;
  uint32_t allow_network;
  uint32_t reserved;
} cugeo_proj_plan_options;

/* Complete CRS constructor options. Strings are UTF-8, NUL-terminated,
 * and borrowed only for the duration of cugeo_proj_plan_create_crs. PROJ resolves
 * the strings; native execution requires an exact implemented profile.
 * allow_identity is 0 or 1. With 1, equivalent complete 2D horizontal CRSs
 * succeed with out=NULL, denoting an AlwaysXY identity. Admission precedes this
 * identity check; dimensions, components, datum and units are never discarded.
 * Other successful requests return one owned plan. Failures initialize out=NULL. */
typedef struct cugeo_proj_crs_plan_options {
  uint32_t abi_size;
  const char *source_crs;
  const char *target_crs;
  uint32_t dimensions;
  uint32_t always_xy;
  uint32_t allow_ballpark;
  uint32_t allow_network;
  uint32_t allow_identity;
} cugeo_proj_crs_plan_options;

/* data is the allocation base. extent_bytes makes offset/stride bounds
 * validation possible. Negative strides are not representable. */
typedef struct cugeo_proj_buffer {
  uint32_t abi_size;
  uint32_t reserved;
  void *data;
  size_t extent_bytes;
  size_t offset_bytes;
  size_t stride_bytes;
  size_t count;
} cugeo_proj_buffer;

/* Bounds on requested first-party host preparation storage, including new
 * shared-cache controls. peak_bytes includes declared retained_input_bytes;
 * allocator overhead and opaque PROJ/libtiff storage are unreported.
 * metadata_axis_count sizes a demanded CRS metadata array, otherwise SIZE_MAX.
 * borrowed_input_bytes counts borrowed UTF-8 input spans including their NUL;
 * external_retained_bytes bounds identified shared immutable spans, or is
 * SIZE_MAX when unmeasured. Aliases can overlap storage already admitted in
 * the same preparation. These facts give no process-isolation guarantee.
 * Initialize
 * abi_size to sizeof(cugeo_proj_preparation_info). admitted=1 makes retained
 * facts valid; otherwise retained_bytes=SIZE_MAX denotes unadmitted storage.
 * peak_bytes is the requested bound, including an attempted refusal. CUDA
 * constructors also admit delegated device payload while it overlaps host
 * preparation. Their peak includes that overlap, but retained_bytes counts
 * host storage; retained device payload belongs to the device resource and
 * workspace. Driver/runtime allocation remains unknown. */
typedef struct cugeo_proj_preparation_info {
  uint32_t abi_size;
  uint32_t admitted;
  size_t retained_bytes;
  size_t peak_bytes;
  size_t metadata_axis_count;
  size_t borrowed_input_bytes;
  size_t external_retained_bytes;
} cugeo_proj_preparation_info;

/* Arrow-compatible least-significant-bit-first validity bitmap. CUDA output
 * updates preserve unrelated bits. Disjoint slices may update a shared
 * boundary byte concurrently. Callers must still order writes to overlapping
 * bits. CUDA updates a partially written output byte through the aligned
 * 4-byte word that contains it. That word must lie inside
 * [data, data + extent_bytes). Enqueue rejects a device output bitmap that
 * breaks this rule with CUGEO_PROJ_BUFFER_ERROR. */
typedef struct cugeo_proj_bitmap {
  uint32_t abi_size;
  uint32_t reserved;
  uint8_t *data;
  size_t extent_bytes;
  size_t bit_offset;
  size_t count;
} cugeo_proj_bitmap;

typedef struct cugeo_proj_status_buffer {
  uint32_t abi_size;
  uint32_t reserved;
  uint8_t *data;
  size_t extent_bytes;
  size_t offset_bytes;
  size_t stride_bytes;
  size_t count;
} cugeo_proj_status_buffer;

/* failure_causes may be NULL. Otherwise it receives one
 * cugeo_proj_row_failure byte per row, under the rules of status: the same
 * memory space as the call, count equal to the row count, extent, offset and
 * stride bounds, no overlap with status, either validity bitmap or any
 * coordinate buffer, and for enqueue, lifetime until completion. A violation
 * fails the call before any row is written. A two-dimensional plan has no grid
 * stage, so its rows never report OUTSIDE_GRID or GRID_NODATA. */
typedef struct cugeo_proj_transform_io {
  uint32_t abi_size;
  uint32_t reserved;
  cugeo_proj_buffer x;
  cugeo_proj_buffer y;
  cugeo_proj_buffer out_x;
  cugeo_proj_buffer out_y;
  const cugeo_proj_bitmap *input_validity;
  cugeo_proj_bitmap *output_validity;
  cugeo_proj_status_buffer status;
  cugeo_proj_status_buffer *failure_causes;
} cugeo_proj_transform_io;

/* Check against CUGEO_PROJ_ABI_VERSION before any version-dependent call.
 * A mismatch must be refused without invoking the mismatched interface. */
uint32_t cugeo_proj_abi_version(void);
const char *cugeo_proj_version(void);
/* Returns 1 when the library was compiled with the CUDA backend and 0 for a
 * host-only build, in which every CUDA entry point fails with
 * CUGEO_PROJ_CUDA_UNAVAILABLE. Reads no device, driver or context state. */
uint32_t cugeo_proj_built_with_cuda(void);

/* Scalar preparation admission includes declared retained input and known
 * first-party host copies/controls before growth; zero budget is unbounded.
 * memory_info may be NULL; otherwise initialize abi_size. RESOURCE_LIMIT (13)
 * refuses capacity. Borrowed inputs and opaque foreign storage stay separate.
 * A plan executes one PROJ operation for every row. Both constructors fail
 * with CUGEO_PROJ_UNSUPPORTED when PROJ's transformer for the pair holds
 * several operations and picks one for each point; a resolution executes such
 * a pair (resolution.h). */
cugeo_proj_error_code cugeo_proj_plan_create(const cugeo_proj_plan_options *options,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
                                       cugeo_proj_plan **out,
                                       cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_plan_create_crs(
    const cugeo_proj_crs_plan_options *options,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,  cugeo_proj_plan **out,
    cugeo_proj_error *error);
void cugeo_proj_plan_release(cugeo_proj_plan *plan);

/* Returns required bytes including NUL. A NULL buffer with capacity 0 is a
 * size query. Queries and fills borrow metadata without owned JSON storage. */
cugeo_proj_error_code cugeo_proj_plan_explain(const cugeo_proj_plan *plan, char *buffer,
                                        size_t capacity, size_t *required,
                                        cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_capabilities(char *buffer, size_t capacity,
                                        size_t *required,
                                        cugeo_proj_error *error);

/* Admit known native host working storage before coordinate/status/validity
 * writes. Zero budget is unbounded. Successful retained facts include declared
 * input and newly created worker storage; peak also covers temporary buffers.
 * Logical block records are included; physical stack layout is not measured.
 * Caller arrays are borrowed. Opaque PROJ/platform-thread allocation is unknown.
 * Row failures retain their status/NaN contract; capacity refusal is code13. */
cugeo_proj_error_code cugeo_proj_transform_host(
    const cugeo_proj_plan *plan, const cugeo_proj_transform_io *io,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info, cugeo_proj_error *error);

/* The alignment, in bytes, of every allocation cugeo-proj requests from a
 * device resource. */
#define CUGEO_PROJ_DEVICE_ALIGNMENT 256u

/* A caller-supplied device allocator. cugeo_proj_prepare_cuda,
 * cugeo_proj_route_prepare_cuda, cugeo_proj_frame_prepare_cuda and
 * cugeo_proj_geocentric_prepare_cuda take an optional resource; the prepared
 * object and its workspaces take every device allocation they make from it:
 * workspace scratch, uploaded grids and tables, and temporary kernel preload
 * buffers. A NULL resource allocates with cudaMalloc and frees with cudaFree.
 * Enqueue never allocates.
 *
 * allocate: return CUGEO_PROJ_SUCCESS with *out pointing to `bytes` (never 0)
 *   bytes of device memory in the resource's context, aligned to `alignment`
 *   (CUGEO_PROJ_DEVICE_ALIGNMENT) and usable in order on `stream`, or return
 *   CUGEO_PROJ_OUT_OF_MEMORY when the resource cannot supply them. Any other
 *   return fails the calling constructor with CUGEO_PROJ_CUDA_ERROR, as does
 *   a success with a NULL pointer. A success with a misaligned pointer is
 *   handed back to deallocate and also fails with CUGEO_PROJ_CUDA_ERROR.
 * deallocate: receives each pointer allocate supplied exactly once, with the
 *   same bytes, alignment and stream, after all work that uses it completed.
 * release: may be NULL. Called once with owner, after the last deallocate
 *   returned, when the last reference to the resource is dropped.
 *
 * `stream` is always the resource's stream. allocate runs with the resource's
 * context current, deallocate and release with it pushed current. Callbacks
 * may run on any thread that calls cugeo-proj, concurrently; they must be
 * thread-safe, must not throw or unwind, and must not call cugeo-proj. */
typedef cugeo_proj_error_code (*cugeo_proj_device_allocate_fn)(
    void *owner, size_t bytes, size_t alignment, uintptr_t stream, void **out);
typedef void (*cugeo_proj_device_deallocate_fn)(void *owner, void *pointer,
                                                size_t bytes, size_t alignment,
                                                uintptr_t stream);
typedef void (*cugeo_proj_device_release_fn)(void *owner);

/* cuda_context and stream are CUcontext and CUstream pointer values. stream
 * must be an explicit stream of cuda_context: not 0, CU_STREAM_LEGACY or
 * CU_STREAM_PER_THREAD. reserved must be 0. */
typedef struct cugeo_proj_device_resource_options {
  uint32_t abi_size;
  uint32_t reserved;
  void *owner;
  cugeo_proj_device_allocate_fn allocate;
  cugeo_proj_device_deallocate_fn deallocate;
  cugeo_proj_device_release_fn release;
  uintptr_t cuda_context;
  uintptr_t stream;
} cugeo_proj_device_resource_options;

/* Validate and copy options. Missing callbacks, a zero context, a stream that
 * is not an explicit stream of the context, or a malformed descriptor return
 * CUGEO_PROJ_INVALID_ARGUMENT. On success *out holds one reference, and the
 * resource owns the obligation to call release. Scalar admission covers the
 * copied native control record before allocation. On failure *out is NULL and
 * no callback runs. Calls no callback. */
cugeo_proj_error_code cugeo_proj_device_resource_create(
    const cugeo_proj_device_resource_options *options,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_device_resource **out, cugeo_proj_error *error);
/* Drop the caller's reference. Prepared objects, their workspaces and device
 * grids shared among them each hold a reference until they are released.
 * Without a release callback, the caller keeps owner, callbacks, context and
 * stream valid until every release call of an object prepared with the
 * resource has returned. NULL is ignored. */
void cugeo_proj_device_resource_release(cugeo_proj_device_resource *resource);

/* cuda_context and stream are CUcontext/CUstream pointer values owned by the
 * caller. Preparation validates the current context and preloads every kernel
 * path required by the selected operation. Every enqueue revalidates the
 * current context.
 *
 * resource may be NULL; otherwise its context must be cuda_context
 * (INVALID_ARGUMENT) and its stream must not be capturing (CAPTURE_ERROR),
 * both checked before any allocation. A constructor given a resource runs
 * its initialization on the resource's stream and synchronizes that stream
 * after each allocation it takes, so the memory is usable on any stream when
 * the constructor returns, and the constructor waits for work the caller
 * queued there. A constructor that takes no allocation, such as the
 * workspace of a single-stage plan, does not synchronize the stream. The
 * prepared transform and each workspace created from it retain the resource;
 * workspace creation checks the stream again. A failed constructor returns
 * every allocation it took and leaves *out NULL. Scalar admission covers
 * native host records/text and delegated preload payload before growth;
 * retained_input_bytes includes simultaneously live caller storage. */
cugeo_proj_error_code cugeo_proj_prepare_cuda(const cugeo_proj_plan *plan,
                                        uintptr_t cuda_context,
                                        cugeo_proj_device_resource *resource,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
                                        cugeo_proj_prepared **out,
                                        cugeo_proj_error *error);
void cugeo_proj_prepared_release(cugeo_proj_prepared *prepared);
/* Exact retained requested device payload of a workspace (not allocator
 * reservations). bytes is initialized to zero on failure. No CUDA work runs. */
cugeo_proj_error_code cugeo_proj_workspace_requested_bytes(
    const cugeo_proj_workspace *workspace, size_t *bytes, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_prepared_explain(const cugeo_proj_prepared *prepared,
                                            char *buffer, size_t capacity,
                                            size_t *required,
                                            cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_workspace_create(const cugeo_proj_prepared *prepared,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
                                            cugeo_proj_workspace **out,
                                            cugeo_proj_error *error);
/* Reserves all device scratch needed for maximum_rows during workspace
 * creation. Composed plans require this sized form for nonempty enqueue;
 * enqueue itself never allocates, copies coordinates, or synchronizes.
 * Scalar admission covers the workspace record and requested device scratch
 * before allocation; retained_bytes reports its host record only. */
cugeo_proj_error_code cugeo_proj_workspace_create_for_count(
    const cugeo_proj_prepared *prepared, size_t maximum_rows,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_workspace **out, cugeo_proj_error *error);
void cugeo_proj_workspace_release(cugeo_proj_workspace *workspace);

/* All resources and foreign buffers must remain alive until the execution is
 * complete. Binding validation errors occur before launch and leave outputs
 * unchanged. A later launch or completion-record error may return a non-NULL
 * execution. Release that cleanup handle before reusing the workspace or any
 * borrowed resource. During stream capture, retain the execution and its
 * resources through all graph replays, destroy the graph objects, then release
 * the execution. */
cugeo_proj_error_code cugeo_proj_enqueue(const cugeo_proj_prepared *prepared,
                                   cugeo_proj_workspace *workspace,
                                   const cugeo_proj_transform_io *io,
                                   uintptr_t stream,
                                   cugeo_proj_execution **out,
                                   cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_execution_query(cugeo_proj_execution *execution,
                                           int *complete,
                                           cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_execution_wait(cugeo_proj_execution *execution,
                                          cugeo_proj_error *error);
/* Release waits when necessary so retained safe-wrapper leases cannot be
 * dropped while work is outstanding. A CUDA synchronization error means the
 * submitted execution failed and its outputs are unspecified. Release still
 * ends execution ownership and clears workspace occupancy after such an error.
 * Call cugeo_proj_execution_wait first when the caller needs to observe it. */
void cugeo_proj_execution_release(cugeo_proj_execution *execution);

#ifdef __cplusplus
}
#endif
#endif
