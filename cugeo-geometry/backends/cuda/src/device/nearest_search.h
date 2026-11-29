// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the general fixed-k nearest search over a prepared index: a query
// geometry of any family in either layout against prepared target rows of any
// indexable family. One warp per query walks the target BVH nearest child
// first, prunes subtrees by a proved box-gap lower bound against the retained
// k-th distance, and measures each surviving target exactly with the
// ST_Distance accumulator (geometry/distance.cuh, query as the SQL-left
// operand). A pair whose accumulator stays at the binary32-maximum sentinel
// (ST_Distance NULL) is ineligible. Retained pairs are ordered by exact
// distance, then source target row.
// Does not own: the Point-to-areal radius-schedule search
// (point_region_nearest.cu), cursor state, tiling, cancellation or
// publication (providers/point_region_nearest_cursor.cpp).

#include "../fragments/prepared_view.h"
#include "point_region_nearest.h"

#include <cstdint>

// The query side: `region` selects `zones`, else `points`; `rows` is the
// geometry's row count.
struct cugeo_geometry_cuda_cpp_nearest_query {
    cugeo_geometry_cuda_rt_points points;
    cugeo_geometry_cuda_rt_zones zones;
    uint32_t region;
    uint32_t reserved;
    uint64_t rows;
};

// One query lane of a tile: its query row, retained pair count and, after
// assemble, its packed output offset.
struct cugeo_geometry_cuda_cpp_nearest_lane {
    uint64_t query;
    uint64_t count;
    uint64_t offset;
};

extern "C" uint64_t cugeo_geometry_cuda_cpp_nearest_search_lane_bytes();
extern "C" int cugeo_geometry_cuda_cpp_nearest_search_ready();
// Counts active / NULL / EMPTY queries of the domain and active / inactive
// targets of the prepared view into `control`.
extern "C" int cugeo_geometry_cuda_cpp_nearest_search_preflight(
    const cugeo_geometry_cuda_cpp_nearest_query*, const cugeo_geometry_cuda_prepared_view*,
    const uint64_t* query_rows, uint64_t first_query, uint64_t query_count,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
// Solves tile lanes [lane_first, lane_first + lane_count): lane i reads query
// row query_rows[i] (or first_query + i) and retains at most k pairs in
// top_targets / top_distances [i * k, i * k + k).
extern "C" int cugeo_geometry_cuda_cpp_nearest_search_solve(
    const cugeo_geometry_cuda_cpp_nearest_query*, const cugeo_geometry_cuda_prepared_view*,
    const uint64_t* query_rows, uint64_t first_query, uint64_t lane_first,
    uint64_t lane_count, uint64_t k, void* lanes, uint64_t* top_targets,
    double* top_distances, cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
// Lowers `*lanes` to the queries the solve kernel (the all-minimum one when
// `minimum` is nonzero) holds resident on the current device, one warp each.
extern "C" int cugeo_geometry_cuda_cpp_nearest_search_resident_lanes(int minimum, uint64_t* lanes);
// The scratch bytes the search (or, with `minimum`, the all-minimum) assemble
// needs for a tile of `query_count` lanes.
extern "C" int cugeo_geometry_cuda_cpp_nearest_search_assemble_scratch(uint64_t query_count,
                                                                       int minimum, uint64_t* bytes);
// Packs the retained pairs of lanes [0, query_count) in lane order and sets
// control->tile_output_count. `scratch` holds `scratch_bytes`, at least the
// assemble_scratch of `query_count`.
extern "C" int cugeo_geometry_cuda_cpp_nearest_search_assemble(
    uint64_t query_count, uint64_t k, void* lanes,
    const uint64_t* top_targets, const double* top_distances,
    uint64_t* packed_queries, uint64_t* packed_targets,
    double* packed_distances, void* scratch, uint64_t scratch_bytes,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);

// All-minimum lanes count exact ties, scan output ranges, then resume the BVH
// traversal directly into each page. No pair-product storage is retained.
struct cugeo_geometry_cuda_cpp_nearest_minimum_control {
    cugeo_geometry_cuda_point_region_nearest_control common;
    uint64_t uniform_count;
};

extern "C" uint64_t cugeo_geometry_cuda_cpp_nearest_minimum_lane_bytes();
extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_ready();
extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_solve(
    const cugeo_geometry_cuda_cpp_nearest_query*, const cugeo_geometry_cuda_prepared_view*,
    const uint64_t* query_rows, uint64_t first_query, uint64_t lane_first,
    uint64_t lane_count, double cutoff, void* lanes,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
// Scans lanes [0, query_count >= 1) into output ranges, the total into
// tile_output_count and, when every lane counts the same, that count into
// uniform_count (else 0). `scratch` is as for the search assemble.
extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_assemble(
    uint64_t query_count, void* lanes, void* scratch, uint64_t scratch_bytes,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_emit(
    const cugeo_geometry_cuda_cpp_nearest_query*, const cugeo_geometry_cuda_prepared_view*,
    uint64_t query_count, void* lanes, uint64_t first, uint64_t count, uint64_t uniform_count,
    uint64_t* query_rows, uint64_t* target_rows, double* distances,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
