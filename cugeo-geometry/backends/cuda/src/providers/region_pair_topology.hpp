// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cuda_cpp_internal.hpp"
#include "../device/region_pair_cursor.h"

namespace cugeo_geometry_cuda::cuda_cpp {

// The prepared view of `index` that region-pair refinement reads.
inline void region_pair_view(Context* c, Index* index, cugeo_geometry_cuda_prepared_view* view) {
    view->struct_size = sizeof(*view);
    view->abi_version = 1;
    require(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session, view),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "prepared region view is unavailable");
    require(view->context == c->context, CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
            "prepared region view belongs to another CUDA context");
    require(view->regions.rows == index->rows,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared region view row count does not match its index");
    require(!index->rows || view->bounds, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "prepared region view lacks row bounds");
    // The exact predicate reads Point rows of a mixed column, LineStrings and
    // areal rows; a MultiPoint row has no segment or probe vertex there.
    require(!(index->family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT), CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "region-pair execution does not take MultiPoint rows");
}

struct RegionPairTopologySlots {
    uint64_t blocks, supers, hypers, starts, band, shells, sides, chunks, lone, stopped;
};

inline RegionPairTopologySlots plan_region_pair_topology(
    Layout& layout, const cugeo_geometry_cuda_prepared_view& view, bool topology, bool sides) {
    RegionPairTopologySlots slots{};
    if (!topology) return slots;
    slots.blocks = layout.slot(mul(cugeo_geometry_cuda_cpp_region_pair_block_count(&view),
                                   cugeo_geometry_cuda_cpp_region_pair_block_bytes()));
    slots.supers = layout.slot(mul(cugeo_geometry_cuda_cpp_region_pair_superblock_count(&view),
                                   cugeo_geometry_cuda_cpp_region_pair_block_bytes()));
    slots.hypers = layout.slot(mul(cugeo_geometry_cuda_cpp_region_pair_hyperblock_count(&view),
                                   cugeo_geometry_cuda_cpp_region_pair_block_bytes()));
    slots.starts = layout.slot(
        mul(add(view.regions.vertices, 31) / 32, sizeof(uint32_t)));
    slots.band = layout.slot(view.regions.rows);
    slots.shells = layout.slot(mul(view.regions.rows, cugeo_geometry_cuda_cpp_region_pair_block_bytes()));
    slots.sides = sides ? layout.slot(view.regions.rings) : 0;
    slots.chunks = sides ? layout.slot(mul(cugeo_geometry_cuda_cpp_region_pair_chunk_count(&view),
                                           sizeof(uint64_t)))
                         : 0;
    slots.lone = sides ? layout.slot(mul(cugeo_geometry_cuda_cpp_region_pair_block_count(&view),
                                         sizeof(uint32_t)))
                       : 0;
    slots.stopped = sides ? layout.slot(add(view.regions.rows, 1)) : 0;
    return slots;
}

inline cugeo_geometry_cuda_region_pair_topology bind_region_pair_topology(
    Buffer& storage, const RegionPairTopologySlots& slots, bool topology, bool sides) {
    cugeo_geometry_cuda_region_pair_topology out{};
    if (!topology) return out;
    out.blocks = at<uint8_t>(storage, slots.blocks);
    out.superblocks = at<uint8_t>(storage, slots.supers);
    out.hyperblocks = at<uint8_t>(storage, slots.hypers);
    out.ring_starts = at<uint32_t>(storage, slots.starts);
    out.in_band = at<uint8_t>(storage, slots.band);
    out.shells = at<uint8_t>(storage, slots.shells);
    out.ring_sides = sides ? at<uint8_t>(storage, slots.sides) : nullptr;
    out.chunk_lowest = sides ? at<uint64_t>(storage, slots.chunks) : nullptr;
    out.lone_segments = sides ? at<uint32_t>(storage, slots.lone) : nullptr;
    out.lone_stopped = sides ? at<uint8_t>(storage, slots.stopped) : nullptr;
    return out;
}

// Adds the work a region-pair pass reports to `stats`.
inline void add_pass_work(cugeo_geometry_cuda_stats* stats, const cugeo_geometry_cuda_region_pair_work& work) {
    stats->kernel_launches = add(stats->kernel_launches, work.launches);
    stats->primitive_calls = add(stats->primitive_calls, work.primitive_calls);
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
