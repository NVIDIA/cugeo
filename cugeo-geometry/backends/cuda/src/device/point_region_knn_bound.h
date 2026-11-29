// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

#include "../fragments/prepared_view.h"

#include <cstdint>

enum : uint64_t {
    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE = 16,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_CELLS = 256,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K = 32,
    // Grid-cell seeds are retained up to this k (256 * k target rows); the
    // subtree path needs them, so UPPER beyond it walks the tree.
    CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEED_DIRECTORY_MAX_K = 4096,
};

// One certificate page of `rows` outputs. Output o certifies query row
// selected[o] for a selected domain, first_query + o otherwise. A kernel
// position p writes output order[p] when the page carries a Morton order
// (cugeo_geometry_cuda_cpp_point_region_knn_bound_order), output p otherwise, so
// neighbouring threads walk neighbouring queries while every certificate
// still lands at its own output row.
struct CertificatePage {
    uint64_t first_query;
    uint64_t rows;
    const uint64_t* selected;
    const uint32_t* order;
#ifdef __CUDACC__
    __device__ __forceinline__ uint64_t output(uint64_t position) const {
        return order ? order[position] : position;
    }
    __device__ __forceinline__ uint64_t query(uint64_t output) const {
        return selected ? selected[output] : first_query + output;
    }
#endif
};

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_ready(uint64_t k, int emit);
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_reduce_temp_bytes(
    uint64_t page_rows, void* stream, uint64_t* bytes);
// Selects the k seed targets of all grid cells in one launch, for k up to
// CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEED_DIRECTORY_MAX_K.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_build(
    const cugeo_geometry_cuda_prepared_view*, uint64_t k, const uint8_t* index_flags,
    uint64_t* seed_targets, void* stream);
// Seeded register path: UPPER certificates for k <= 32 from each query's
// cell seeds and nearer-child subtree.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_emit(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const CertificatePage*,
    uint64_t k, uint32_t aggregate, int coordinate_compatible,
    const uint8_t* index_flags, const uint64_t* seed_targets,
    uint64_t* query_rows, double* upper_bounds, void* stream);
// Tree-walk path: every LOWER certificate, and the TIGHT UPPER certificates
// and those beyond the seed directory, for any k. Walks positions
// [position_begin, position_begin + query_count) of the page. UPPER keeps the
// k smallest witness bounds over all targets, starting from the cell seeds
// when `seed_targets` is given (k <= 32); `refine` adds the vertex search.
// LOWER ranks targets up to `lower_range` when it is positive and finite
// (cugeo_geometry_cuda_point_region_knn_bound_request). Readiness selects a zero-local-memory
// tile (8, 16 or 32 ranks), zeroes it on failure, and the cursor retains that
// selection for every page. Tile width changes passes, never requested k.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_ready(
    uint64_t k, uint32_t direction, int refine, int subtree, uint32_t* tile);
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const CertificatePage*,
    uint64_t position_begin, uint64_t query_count, uint64_t k,
    uint32_t aggregate, uint32_t direction, double lower_range, int refine,
    int coordinate_compatible, const uint8_t* index_flags,
    const uint64_t* seed_targets, uint64_t* query_rows,
    double* certificates, uint32_t tile, void* stream);
// Subtree path: UPPER certificates without TIGHT for k beyond the seeded
// register path, from the k targets with the smallest witness estimates
// among the query's cell seeds and a nearby subtree. Positions as for the
// walk.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_subtree(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const CertificatePage*,
    uint64_t position_begin, uint64_t query_count, uint64_t k,
    uint32_t aggregate, int coordinate_compatible,
    const uint8_t* index_flags, const uint64_t* seed_targets,
    uint64_t* query_rows, double* certificates, uint32_t tile, void* stream);
// Morton order of one page's queries inside the prepared root box,
// NULL/EMPTY queries last. `keys` and `positions` each hold 2 * rows words
// (CUB double buffers); rows must be below UINT32_MAX. Writes the device
// address of the ordered positions to *order.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_order_scratch(
    uint64_t rows, uint64_t* bytes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_order(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const CertificatePage*,
    uint32_t* keys, uint32_t* positions, void* scratch,
    uint64_t scratch_bytes, const uint32_t** order, void* stream);
// Counts the eligible (NONEMPTY) target rows once per cursor.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_count_temp_bytes(
    uint64_t target_rows, void* stream, uint64_t* bytes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_count_eligible(
    const uint8_t* target_states, uint64_t target_rows, uint64_t* count,
    void* temp_storage, uint64_t temp_storage_bytes, void* stream);
// Writes an unproved page (+INFINITY for UPPER, -INFINITY for LOWER) for a
// request whose k exceeds the eligible targets.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_emit_unproved(
    const CertificatePage*, uint32_t direction, uint64_t* query_rows,
    double* certificates, void* stream);
// Counts the finite certificates of an emitted page.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_reduce_finite(
    const double* upper_bounds, uint64_t rows, uint64_t* finite_count,
    void* temp_storage, uint64_t temp_storage_bytes, void* stream);
// Private regression hooks. They are hidden from the shared-library ABI; the
// device contract test compiles this module directly. The seed hook selects
// cell seeds from explicit boxes (xmin, ymin, xmax, ymax floats), per-row
// states and a host float4 extent, as an admitted index would.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_seeds_for_test(
    const void* bounds, const uint8_t* states, uint64_t rows,
    const float* extent, uint64_t k, uint64_t* seed_targets, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_fold_for_test(
    const double* bounds, uint64_t k, uint32_t aggregate, int sort,
    double* output, void* stream);
// Tree-walk hooks. The fold takes k ranked (lower distance, witness) pairs in
// the given order and writes {certificate, unscaled lower or upper sum}. The
// probe writes, per (box as four floats, point xy, leaf policies), the float
// node bound, the FP64 leaf key and the witness bound.
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_fold_for_test(
    const double* distances, const double* witnesses, uint64_t k,
    uint32_t aggregate, uint32_t direction, double* output, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_probe_for_test(
    const void* boxes, const double* points, const uint8_t* policies,
    uint64_t count, float* node_lower, double* leaf_key, double* witness,
    void* stream);
