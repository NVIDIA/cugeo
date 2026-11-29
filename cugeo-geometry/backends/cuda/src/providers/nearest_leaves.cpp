// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "nearest_leaves.hpp"

#include "candidate_strategy.hpp"
#include "fragment_internal.hpp"

#include <algorithm>
#include <cmath>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct RetainedLayout {
    Layout layout;
    uint64_t x = 0, y = 0, rows = 0, leaf_start = 0, leaf_code = 0, boxes = 0;
};

// Sized for the most leaves `points` Points can form.
RetainedLayout retained_layout(uint64_t points) {
    RetainedLayout out;
    const auto leaves = cugeo_geometry_cuda_cpp_nearest_leaves_leaf_capacity(points);
    uint64_t nodes[kNearestLeafLevels]{};
    const auto levels = cugeo_geometry_cuda_cpp_nearest_leaves_levels(leaves, nodes);
    uint64_t boxes = 0;
    for (uint32_t level = 0; level < levels; ++level) boxes = add(boxes, nodes[level]);
    out.x = out.layout.slot(mul(points, 8));
    out.y = out.layout.slot(mul(points, 8));
    out.rows = out.layout.slot(mul(points, 8));
    out.leaf_start = out.layout.slot(mul(add(leaves, 1), 8));
    out.leaf_code = out.layout.slot(mul(leaves, 8));
    out.boxes = out.layout.slot(mul(boxes, sizeof(cugeo_geometry_cuda_nearest_leaf_box)));
    return out;
}

}  // namespace

const NearestLeavesOverlay* nearest_leaves(Context* c, Index* index,
                                           const cugeo_geometry_cuda_prepared_view& view, uint64_t present,
                                           void* cancel, cugeo_geometry_cuda_stats* stats) {
    if (index->nearest_leaves) return index->nearest_leaves.get();
    const auto& facts = index_box_facts(c, index, view, stats);
    const auto retained_at = retained_layout(present);
    size_t sort_bytes = 0;
    submitted(cugeo_geometry_cuda_cpp_nearest_leaves_scratch_bytes(index->rows, present, &sort_bytes));
    Layout scratch_at;
    const auto sort_at = scratch_at.slot(sort_bytes);
    const auto counts_at = scratch_at.slot(2 * sizeof(uint64_t));
    const auto physical = add(align(retained_at.layout.bytes, c->granularity),
                              align(scratch_at.bytes, c->granularity));
    if (physical > c->cap(physical)) return nullptr;
    std::unique_ptr<Buffer> retained, scratch;
    try {
        retained = std::make_unique<Buffer>(c, retained_at.layout.bytes);
        scratch = std::make_unique<Buffer>(c, scratch_at.bytes);
    } catch (const Failure& failure) {
        if (failure.status == CUGEO_GEOMETRY_CUDA_CAPACITY) return nullptr;
        throw;
    }
    Drain drain{c};
    auto overlay = std::make_unique<NearestLeavesOverlay>();
    auto& o = overlay->view;
    // The frame only places Points; any finite frame gives exact results.
    const double extent = std::max(facts.xmax - facts.xmin, facts.ymax - facts.ymin);
    o.x0 = facts.xmin;
    o.y0 = facts.ymin;
    o.scale = extent > 0 && std::isfinite(extent) ? 4294967294.0 / extent : 0.;
    o.cx = 0.5 * (facts.xmin + facts.xmax);
    o.cy = 0.5 * (facts.ymin + facts.ymax);
    if (!std::isfinite(o.cx) || !std::isfinite(o.cy)) o.cx = o.cy = 0.;
    const cugeo_geometry_cuda_nearest_leaves_storage storage{
        at<double>(*retained, retained_at.x),          at<double>(*retained, retained_at.y),
        at<uint64_t>(*retained, retained_at.rows),     at<uint64_t>(*retained, retained_at.leaf_start),
        at<uint64_t>(*retained, retained_at.leaf_code),
        at<cugeo_geometry_cuda_nearest_leaf_box>(*retained, retained_at.boxes), present};
    auto* counts = at<uint64_t>(*scratch, counts_at);
    checkpoint(cancel);
    submitted(cugeo_geometry_cuda_cpp_nearest_leaves_sort(&view, &o, &storage, at<uint8_t>(*scratch, sort_at),
                                            sort_bytes, counts, c->stream));
    stats->kernel_launches = add(stats->kernel_launches, 4);
    stats->primitive_calls = add(stats->primitive_calls, 2);
    uint64_t found[2]{};
    download(c, found, counts, sizeof(found));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(found));
    ++stats->scalar_reads;
    require(found[0] <= present && found[1] <= cugeo_geometry_cuda_cpp_nearest_leaves_leaf_capacity(present),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "nearest leaf overlay exceeds its storage");
    o.x = storage.x;
    o.y = storage.y;
    o.rows = storage.rows;
    o.leaf_start = storage.leaf_start;
    o.leaf_code = storage.leaf_code;
    o.points = found[0];
    o.levels = cugeo_geometry_cuda_cpp_nearest_leaves_levels(found[1], o.nodes);
    uint64_t box = 0;
    for (uint32_t level = 0; level < o.levels; ++level) {
        o.boxes[level] = storage.boxes + box;
        box += o.nodes[level];
    }
    checkpoint(cancel);
    submitted(cugeo_geometry_cuda_cpp_nearest_leaves_boxes(&o, c->stream));
    stats->kernel_launches = add(stats->kernel_launches, o.levels);
    drain.retire();
    stats->scratch_bytes = std::max(stats->scratch_bytes, scratch->bytes);
    overlay->retained = std::move(retained);
    index->nearest_leaves = std::move(overlay);
    return index->nearest_leaves.get();
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
