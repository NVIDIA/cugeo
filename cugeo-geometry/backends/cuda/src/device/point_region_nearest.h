// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

#include "../fragments/prepared_view.h"

#include <cstdint>

enum cugeo_geometry_cuda_point_region_nearest_error : uint32_t {
    CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK = 0,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_TOPOLOGY = 1,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ROW = 2,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ORDER = 3,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNRESOLVED = 4,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNSUPPORTED_PROFILE = 5,
};

struct cugeo_geometry_cuda_point_region_nearest_control {
    uint64_t error_query;
    uint64_t error_target;
    uint64_t active_queries;
    uint64_t active_targets;
    uint64_t null_queries;
    uint64_t empty_queries;
    uint64_t inactive_targets;
    uint64_t completed_queries;
    uint64_t query_tiles;
    uint64_t radius_rounds;
    uint64_t exhaustive_rounds;
    uint64_t tree_node_visits;
    uint64_t bbox_candidates;
    uint64_t refinements;
    uint64_t finite_distances;
    uint64_t tile_output_count;
    // Traversal iterations executed by every lane of the tile; a step launch
    // that leaves lanes pending without executing any made no progress.
    uint64_t steps;
    // Spill-pool ranges the filter-then-refine lanes of the tile claimed
    // (device/nearest_leaves.h); past the pool's capacity, a claim failed.
    uint64_t spill_ranges;
    uint32_t error;
    int32_t pending;
};

extern "C" uint64_t cugeo_geometry_cuda_cpp_point_region_nearest_state_bytes();
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_ready();
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_preflight(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const uint64_t* query_rows,
    uint64_t first_query, uint64_t query_count, int scan_targets,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_reset(
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_validate_selection(
    const uint64_t* query_rows, uint64_t query_count, uint64_t point_rows,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_start(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const uint64_t* query_rows,
    uint64_t first_query, uint64_t query_count, uint64_t k,
    uint64_t active_targets, const uint8_t* index_flags, void* states,
    uint64_t* top_targets, double* top_distances,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_step(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, uint64_t query_count,
    uint64_t k, const uint8_t* index_flags, uint64_t work, void* states,
    uint64_t* top_targets, double* top_distances,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
/* Lowers `*lanes` to the step kernel's resident threads on the current
 * device (one query per thread). */
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_resident_lanes(uint64_t* lanes);
/* The scratch bytes assemble needs for a tile of `query_count` lanes. */
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_assemble_scratch(
    uint64_t query_count, uint64_t* bytes);
/* `states` is scratch for the assemble pass: it carries the scanned output
 * offsets and is reinitialised by the next tile's `start`. `scratch` holds
 * `scratch_bytes`, at least the assemble_scratch of `query_count`. */
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_assemble(
    uint64_t query_count, uint64_t k, void* states,
    const uint64_t* top_targets, const double* top_distances,
    uint64_t* packed_queries, uint64_t* packed_targets,
    double* packed_distances, void* scratch, uint64_t scratch_bytes,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
/* Copies packed pairs [first, first + count) of the assembled tile to the
 * page spans; the caller offsets the spans and publishes the page count. */
extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_emit(
    const uint64_t* packed_queries, const uint64_t* packed_targets,
    const double* packed_distances, uint64_t first, uint64_t count,
    uint64_t* query_rows, uint64_t* target_rows, double* distances,
    void* stream);
