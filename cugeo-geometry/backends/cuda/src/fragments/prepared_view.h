// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "../geometry/zones_view.h"
#include "../geometry/point_region_y_directory.h"
#include "../geometry/point_region_coverage.h"
// C++ provider-private borrowed view. The session remains its sole owner and
// all pointers stay immutable until the retained index is released.
struct cugeo_geometry_cuda_prepared_view {
    uint32_t struct_size,abi_version;
    cugeo_geometry_cuda::geometry::ZonesView regions;
    uint64_t tree_leaves,groups;
    const void* bounds;
    const void* tree; // tree_leaves Box slots; only internal nodes [1, tree_leaves) are stored.
    const void* edges;
    const void* edge_superblocks; // optional union of 32 consecutive edge blocks
    // Optional outward fp32 box of each part's vertices (every ring). A part
    // that misses a Point envelope in Y or lies wholly west of it has an
    // Outside shell (fragments/point_region_group.cuh).
    const void* part_bounds;
    const void* part_superblocks; // optional union of 32 consecutive part boxes
    cugeo_geometry_cuda::geometry::PointRegionYDirectory point_region_y;
    // Optional per-row interior/exterior coverage grids: a Point in a
    // certified cell has that exact row location without an edge walk
    // (geometry/point_region_coverage.h). Null grids: no coverage.
    cugeo_geometry_cuda::geometry::PointRegionCoverage coverage;
    const uint64_t* order;
    const uint64_t* codes;
    const int64_t* group_keys;
    const uint8_t* group_validity;
    // Optional stable lineage for physically compacted region inputs. Tree,
    // bounds, codes, and topology use compact local rows; emitted pair and
    // region-left selection IDs use this map for original source row identity.
    const uint64_t* source_rows;
    void* context;
    // Most edges of one areal ring (its vertices less one); UINT64_MAX when
    // unknown.
    uint64_t max_ring_edges = UINT64_MAX;
    // Optional cugeo_geometry_cuda_region_pair_box_facts (device/region_pair_facts.h) of
    // every present row, which preparation reduced.
    const void* box_facts = nullptr;
};
extern "C" int cugeo_geometry_cuda_cpp_get_prepared_view(const cugeo_geometry_cuda_rt_query_session*,cugeo_geometry_cuda_prepared_view*);
extern "C" int cugeo_geometry_cuda_cpp_cancel_checkpoint(cugeo_geometry_cuda_rt_cancel_token*);
