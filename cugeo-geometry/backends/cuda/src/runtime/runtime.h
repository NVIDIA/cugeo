// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>
#include "../geometry/geometry_column.h"

/** Private C++ provider runtime; these declarations are not installed or exported.
 *
 * Input descriptors borrow their spans for the duration of a blocking call.
 * Preparation copies geometry and keys into a session that owns its arenas;
 * prepared views borrow immutable storage until the session is released.
 * Coordinates retain the caller's CRS and units. Row states encode NULL, EMPTY
 * and nonempty independently of key validity; a NULL key has no Int64 sentinel.
 * Zone XY must be finite; a nonempty Point with NaN or infinite XY intersects
 * no zone (contracts/point-region-semantics.md).
 * Grouped execution uses the session's logical group count, including zero for
 * an empty group domain.
 *
 * The provider binds the thread's device, allocation mode and allocator while
 * its CUDA context is current, then restores the binding on scope exit.
 * memory_cap bounds owned physical bytes, including allocation rounding,
 * retained and scratch arenas and CUB workspace. Device-wide residency samples
 * are diagnostic and do not attribute other contexts' bytes to the operation.
 * A per-device lock covers physical reservation and explicit buffer/session
 * destruction; SDK execution releases it before geometry submission. The
 * provider context mutex protects retained-byte accounting and index ownership.
 *
 * Query stream entries require an explicit nondefault stream of the selected primary
 * CUDA context and selected-device input/output spans. Query calls drain work
 * before their temporary arenas retire, including cancellation and error exits.
 * Cancellation is cooperative between bounded submissions; the token must
 * outlive every call using it. Buffer owners complete every stream consumer
 * before freeing the buffer. Transfer sources and destinations stay live until
 * stream completion; runtime_copy submits without waiting.
 *
 * Integer status returns use the SDK status codes: zero is success, invalid
 * descriptors are 1, resource capacity is 2, device failures are 3, region
 * rows with a non-finite X or Y are 5, stale prepared identities are 6,
 * cancellation is 7 and host allocation failure is 10. query_error returns thread-local text valid until the next guarded call.
 */
typedef struct {
    uint64_t hi, lo, assurance_hi, assurance_lo;
    uint32_t assurance;
    int32_t srid;
    uint8_t srid_mode;
} cugeo_geometry_cuda_rt_identity;
struct cugeo_geometry_cuda_rt_points {
    const double* coordinates;
    const uint8_t* states;
    const uint8_t* dimensions;
    uint64_t rows;
    cugeo_geometry_cuda_rt_identity identity;
    cugeo_geometry_cuda::geometry::OperandRows operand_rows{};
    const int32_t* row_srid = nullptr;
};
// load replaces a retired window with [first, first+count), rebased to zero.
// count=0 releases its storage without submitting work. The owner outlives
// execution; failures use SDK status codes and retain their own diagnostic.
// room reports the caller's remaining capacity after the window is loaded.
struct cugeo_geometry_cuda_cpp_point_windows {
    void* owner;
    int (*load)(void*, uint64_t first, uint64_t count, cugeo_geometry_cuda_rt_points*);
    int (*room)(void*, uint64_t* bytes);
};
struct cugeo_geometry_cuda_rt_zones {
    const double* coordinates;
    const uint64_t* row_parts;
    const uint64_t* part_rings;
    const uint64_t* ring_coordinates;
    const uint8_t* states;
    const uint8_t* families;
    const uint8_t* dimensions;
    const int64_t* ids;
    const uint8_t* id_valid;
    uint64_t rows, parts, rings, vertices;
    cugeo_geometry_cuda_rt_identity identity;
    cugeo_geometry_cuda::geometry::OperandRows operand_rows{};
    // GeometryColumn::source_families.
    const uint8_t* source_families = nullptr;
    const int32_t* row_srid = nullptr;
};
typedef struct {
    uint64_t memory_cap, point_tile, work_per_launch;
} cugeo_geometry_cuda_rt_options;
typedef struct {
    uint64_t runtime_baseline, retained_bytes, scratch_bytes, planned_peak, observed_peak;
    uint64_t h2d_bytes, d2h_bytes, scalar_reads, launches, continuation_launches;
    uint64_t candidate_pairs, matched_pairs, sensitive_edges, effective_point_tile;
    uint64_t output_capacity, output_count, reused_index;
    double validation_ms, index_ms, grouping_ms, matching_ms, export_ms;
} cugeo_geometry_cuda_rt_query_stats;
typedef struct cugeo_geometry_cuda_rt_query_session cugeo_geometry_cuda_rt_query_session;

typedef struct cugeo_geometry_cuda_rt_cancel_token cugeo_geometry_cuda_rt_cancel_token;
typedef struct cugeo_geometry_cuda_rt_runtime_buffer cugeo_geometry_cuda_rt_runtime_buffer;

extern "C" {
const char* cugeo_geometry_cuda_rt_query_error(void);
int cugeo_geometry_cuda_rt_prepare_zones(const cugeo_geometry_cuda_rt_zones*, const cugeo_geometry_cuda_rt_options*, cugeo_geometry_cuda_rt_query_session**, cugeo_geometry_cuda_rt_query_stats*);
int cugeo_geometry_cuda_rt_execute_counts(cugeo_geometry_cuda_rt_query_session*, const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_rt_identity* expected_zone_version,
                      const cugeo_geometry_cuda_rt_options*, int64_t* output_ids, uint8_t* output_id_valid,
                      int64_t* output_counts, uint64_t output_capacity, cugeo_geometry_cuda_rt_query_stats*);
void cugeo_geometry_cuda_rt_release_zones(cugeo_geometry_cuda_rt_query_session*);
int cugeo_geometry_cuda_rt_runtime_identity(uint64_t* context, uint64_t* granularity);
int cugeo_geometry_cuda_rt_runtime_allocate(uint64_t bytes,uint64_t cap,cugeo_geometry_cuda_rt_runtime_buffer** buffer,void** address,cugeo_geometry_cuda_rt_query_stats*);
void cugeo_geometry_cuda_rt_runtime_free(cugeo_geometry_cuda_rt_runtime_buffer*);
cugeo_geometry_cuda_rt_cancel_token* cugeo_geometry_cuda_rt_cancel_create(void);
void cugeo_geometry_cuda_rt_cancel_request(cugeo_geometry_cuda_rt_cancel_token*);
void cugeo_geometry_cuda_rt_cancel_release(cugeo_geometry_cuda_rt_cancel_token*);
uint64_t cugeo_geometry_cuda_rt_cancel_progress(cugeo_geometry_cuda_rt_cancel_token*);
int cugeo_geometry_cuda_rt_prepare_zones_stream(const cugeo_geometry_cuda_rt_zones*,const cugeo_geometry_cuda_rt_options*,void* stream,cugeo_geometry_cuda_rt_cancel_token*,cugeo_geometry_cuda_rt_query_session**,cugeo_geometry_cuda_rt_query_stats*,uint64_t* d2d_bytes);
int cugeo_geometry_cuda_rt_execute_counts_stream(cugeo_geometry_cuda_rt_query_session*,const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_identity*,const cugeo_geometry_cuda_rt_options*,void* stream,cugeo_geometry_cuda_rt_cancel_token*,
    int64_t* ids,uint8_t* valid,int64_t* counts,uint64_t* device_count,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats*,uint64_t* d2d_bytes);
int cugeo_geometry_cuda_rt_runtime_stream_create(void** stream);
int cugeo_geometry_cuda_rt_runtime_stream_sync(void* stream);
int cugeo_geometry_cuda_rt_runtime_stream_free(void* stream);

int cugeo_geometry_cuda_rt_runtime_copy(void* destination,const void* source,uint64_t bytes,int kind,void* stream);
int cugeo_geometry_cuda_rt_runtime_host_allocate(uint64_t bytes,void** address);
int cugeo_geometry_cuda_rt_runtime_host_free(void* address);
// Teardown forms of stream_sync and host_free for destructors: they return
// 0, 2 (out of memory) or 3 (other CUDA error), or 1 for a null stream, never
// throw or allocate, check no current-context binding and leave
// cugeo_geometry_cuda_rt_query_error() unchanged.
int cugeo_geometry_cuda_rt_teardown_stream_sync(void* stream);
int cugeo_geometry_cuda_rt_teardown_host_free(void* address);

int cugeo_geometry_cuda_rt_runtime_test_delay(void* stream,uint64_t milliseconds);
int cugeo_geometry_cuda_cpp_runtime_binding(int device,int independent,int* previous_device,int* previous_independent);
void* cugeo_geometry_cuda_cpp_runtime_allocator(void* allocator);
int cugeo_geometry_cuda_cpp_runtime_presampled(int presampled);
void cugeo_geometry_cuda_cpp_primitive_telemetry(uint64_t* calls,uint64_t* bytes);
int cugeo_geometry_cuda_cpp_execute_counts_dense_stream(cugeo_geometry_cuda_rt_query_session*,const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_identity*,const cugeo_geometry_cuda_rt_options*,void* stream,cugeo_geometry_cuda_rt_cancel_token*,
    int64_t* ids,uint8_t* valid,int64_t* counts,uint64_t* device_count,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats*,uint64_t* d2d_bytes,const cugeo_geometry_cuda_cpp_point_windows* windows = nullptr);
int cugeo_geometry_cuda_rt_intersects_pairs(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_zones*,const uint64_t*,const cugeo_geometry_cuda_rt_options*,uint8_t*,uint8_t*,uint64_t,cugeo_geometry_cuda_rt_query_stats*);
int cugeo_geometry_cuda_cpp_intersects_pairs_stream(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_zones*,const uint64_t*,const cugeo_geometry_cuda_rt_options*,void* stream,
    cugeo_geometry_cuda_rt_cancel_token*,uint8_t* values,uint8_t* validity,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats*,uint64_t* d2d_bytes);
}
