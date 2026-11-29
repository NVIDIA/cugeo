// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the filter-then-refine strategy of the fixed-k nearest search over a
// prepared index of Point rows (contracts/point-region-nearest.md, "Filter
// then refine"): the Morton leaf overlay's build, the coarse step that admits
// a proven superset of each query's k nearest targets, and the exact refine
// that ranks the admitted targets by (exact distance, original target row).
// Does not own: overlay ownership, admission and charging, cursor state,
// tiling, cancellation or publication
// (providers/nearest_leaves.cpp, providers/point_region_nearest_cursor.cpp).

#include "../fragments/prepared_view.h"
#include "nearest_search.h"
#include "point_region_nearest.h"

#include <cstddef>
#include <cstdint>

constexpr uint32_t kNearestLeafPoints = 4;
constexpr uint32_t kNearestLeafFanout = 32;
// Levels of a fanout-32 hierarchy over at most 2^64 leaves, top level at
// most 32 nodes.
constexpr uint32_t kNearestLeafLevels = 14;
// The largest k the refine ranks: a warp per query up to 32, a 128-thread
// block up to 128.
constexpr uint64_t kNearestLeavesMaximumK = 128;
// Ranges each query of a tile writes in place; more go to the tile's pool.
constexpr uint64_t kNearestLeafQueryRanges = 32;

// One node box: binary32, relative to the overlay's origin, rounded outward
// from the exact binary64 bounds of its Points.
struct alignas(16) cugeo_geometry_cuda_nearest_leaf_box {
    float xmin, ymin, xmax, ymax;
};

// The overlay's device arrays and frame. `points` finite NONEMPTY target
// Points in Morton order with their coordinates and original target rows;
// leaf l holds Points [leaf_start[l], leaf_start[l + 1]) and starts with a
// Point of code leaf_code[l]; level 0 of `boxes` is the leaves, level i + 1
// groups 32 consecutive nodes of level i.
struct cugeo_geometry_cuda_nearest_leaves {
    const double* x;
    const double* y;
    const uint64_t* rows;
    const uint64_t* leaf_start;
    const uint64_t* leaf_code;
    const cugeo_geometry_cuda_nearest_leaf_box* boxes[kNearestLeafLevels];
    uint64_t nodes[kNearestLeafLevels];
    uint32_t levels;
    uint32_t reserved;
    uint64_t points;
    // Box origin.
    double cx, cy;
    // Morton frame: code of (x, y) quantizes (x - x0) * scale and
    // (y - y0) * scale.
    double x0, y0, scale;
};

// The writable arrays of an overlay under construction, sized for
// `capacity` Points and their leaves (at most capacity / 4 rounded up).
struct cugeo_geometry_cuda_nearest_leaves_storage {
    double* x;
    double* y;
    uint64_t* rows;
    uint64_t* leaf_start;
    uint64_t* leaf_code;
    cugeo_geometry_cuda_nearest_leaf_box* boxes;
    uint64_t capacity;
};

// The leaves an overlay of `points` Points can hold and the box slots of
// their levels; the levels' node counts for `leaves` leaves into `nodes`.
extern "C" uint64_t cugeo_geometry_cuda_cpp_nearest_leaves_leaf_capacity(uint64_t points);
extern "C" uint32_t cugeo_geometry_cuda_cpp_nearest_leaves_levels(uint64_t leaves,
                                                    uint64_t nodes[kNearestLeafLevels]);
// Build scratch for `rows` target rows and an overlay of `capacity` Points:
// four 8-byte arrays of the row count and the larger CUB scratch.
extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_scratch_bytes(uint64_t rows, uint64_t capacity,
                                                      size_t* bytes);
// Sorts the finite NONEMPTY Points of `view` by Morton code in `frame`
// (x0, y0, scale), writes their coordinates, original rows, leaf starts
// and codes into `storage`, and the finite Point count and leaf count to
// counts[0] and counts[1] (device, beside the scratch). The caller reads both
// before cugeo_geometry_cuda_cpp_nearest_leaves_boxes.
extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_sort(const cugeo_geometry_cuda_prepared_view* view,
                                             const cugeo_geometry_cuda_nearest_leaves* frame,
                                             const cugeo_geometry_cuda_nearest_leaves_storage* storage,
                                             void* scratch, size_t scratch_bytes,
                                             uint64_t* counts, void* stream);
// Writes every level's boxes of the complete overlay.
extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_boxes(const cugeo_geometry_cuda_nearest_leaves* overlay,
                                              void* stream);

// A run of admitted Points [start, start + n): `before` Points precede it in
// its query's admitted order.
struct cugeo_geometry_cuda_cpp_nearest_range {
    uint64_t start, before;
};
// One query lane: its query row and its admitted Points, `candidates`
// Points in `count` ranges from ranges[first].
struct cugeo_geometry_cuda_cpp_nearest_leaf_lane {
    uint64_t query, first, count, candidates;
};

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_ready();
// Lowers `*lanes` to the queries the coarse and refine variants for `k`
// (1 <= k <= kNearestLeavesMaximumK) both hold resident on the current device.
extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_resident_lanes(uint64_t k, uint64_t* lanes);
// At most 65535 lanes per coarse or refine call.
// The coarse step of tile lanes [lane_first, lane_first + lane_count) of a
// Point-layout query: lane i reads query row query_rows[i] (or
// first_query + i) and writes its admitted ranges to
// ranges[i * kNearestLeafQueryRanges ...), or, past those, to the tile
// pool of `pool_ranges` ranges at ranges[tile_lanes *
// kNearestLeafQueryRanges], claimed through control->spill_ranges. A lane
// whose claim exceeds the pool admits nothing.
extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_coarse(
    const cugeo_geometry_cuda_cpp_nearest_query*, const cugeo_geometry_cuda_nearest_leaves* overlay,
    const uint64_t* query_rows, uint64_t first_query, uint64_t lane_first,
    uint64_t lane_count, uint64_t tile_lanes, uint64_t pool_ranges, uint64_t k,
    cugeo_geometry_cuda_cpp_nearest_leaf_lane* leaf_lanes, cugeo_geometry_cuda_cpp_nearest_range* ranges,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
// Ranks the same lanes' admitted Points exactly and writes the lane records
// and retained pairs cugeo_geometry_cuda_cpp_nearest_search_assemble packs.
extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_refine(
    const cugeo_geometry_cuda_cpp_nearest_query*, const cugeo_geometry_cuda_nearest_leaves* overlay,
    uint64_t lane_first, uint64_t lane_count, uint64_t k,
    const cugeo_geometry_cuda_cpp_nearest_leaf_lane* leaf_lanes, const cugeo_geometry_cuda_cpp_nearest_range* ranges,
    void* lanes, uint64_t* top_targets, double* top_distances,
    cugeo_geometry_cuda_point_region_nearest_control*, void* stream);
