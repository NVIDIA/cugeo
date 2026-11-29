// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "fragment_internal.hpp"
#include "primitive_bridge.hpp"
#include "../device/proximity_morton.h"
#include "../index/selection.h"

namespace cugeo_geometry_cuda::cuda_cpp {

namespace {

void record_workspace(cugeo_geometry_cuda_stats* stats, const Buffer* primary,
                      const Buffer* secondary, const Buffer* tertiary,
                      const Buffer* transient, const Buffer* unpublished,
                      uint64_t* logical_workspace_peak) {
    if (logical_workspace_peak) {
        uint64_t logical = 0;
        for (const auto* buffer :
             {primary, secondary, tertiary, transient, unpublished})
            if (buffer) logical = add(logical, buffer->logical_bytes);
        *logical_workspace_peak =
            std::max(*logical_workspace_peak, logical);
    }
    stats->scratch_bytes = std::max(
        stats->scratch_bytes,
        pin_bytes({primary, secondary, tertiary, transient, unpublished}));
}

// The overlay's build and publication. Context serialization protects lazy
// publication; an incomplete or unproved overlay is never visible.
cugeo_geometry_cuda::index::PointRangeBuild build_morton(Context* c, Index* index, void* cancel,
                                           cugeo_geometry_cuda_stats* stats,
                                           const Buffer* primary_scratch,
                                           const Buffer* secondary_scratch,
                                           const Buffer* tertiary_scratch,
                                           uint64_t* logical_workspace_peak) {
    using cugeo_geometry_cuda::index::PointRangeBuild;
    launched(cugeo_geometry_cuda_cpp_proximity_morton_ready(), "proximity Morton kernel readiness check failed");

    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    require(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session, &view),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "prepared Morton view unavailable");

    const auto pc = primitive_context(c);
    cugeo_geometry_cuda_primitive_request sort{};
    sort.struct_size = sizeof(sort);
    sort.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
    sort.count = index->rows;
    sort.end_bit = 64;
    cugeo_geometry_cuda_primitive_requirements required{};
    const auto query_status = cugeo_geometry_cuda_primitive_query(&pc, &sort, &required);
    if (query_status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY) return PointRangeBuild::Capacity;
    primitive_check(query_status);

    Layout retained_layout;
    const auto header_offset =
        retained_layout.slot(sizeof(proximity_morton::Header));
    const auto keys0_offset = retained_layout.slot(mul(index->rows, 8));
    const auto rows0_offset = retained_layout.slot(mul(index->rows, 8));
    const auto keys1_offset = retained_layout.slot(mul(index->rows, 8));
    const auto rows1_offset = retained_layout.slot(mul(index->rows, 8));

    // Keep optional admission independent of current live-page packing. Both
    // caller-owned CUB scratch and the retained overlay must fit as rounded
    // mappings before any overlay launch or partial publication attempt. This
    // mirrors proximity-metadata admission and makes fallback deterministic
    // across allocator history; Buffer may subsequently co-pack the spans.
    const auto physical = add(align(retained_layout.bytes, c->granularity),
                              align(required.scratch_bytes, c->granularity));
    if (physical > c->cap(physical)) return PointRangeBuild::Capacity;

    std::unique_ptr<Buffer> retained;
    std::unique_ptr<Buffer> scratch;
    try {
        retained = std::make_unique<Buffer>(c, retained_layout.bytes);
        scratch = std::make_unique<Buffer>(c, required.scratch_bytes);
    } catch (const Failure& failure) {
        if (failure.status == CUGEO_GEOMETRY_CUDA_CAPACITY) {
            // A retained allocation may already have committed before the
            // primitive scratch reservation declined.  It is unpublished and
            // rolled back by this scope, so account that simultaneous
            // temporary reservation even though no overlay survives.
            record_workspace(stats, primary_scratch, secondary_scratch,
                             tertiary_scratch, scratch.get(), retained.get(),
                             logical_workspace_peak);
            return PointRangeBuild::Capacity;
        }
        throw;
    }

    Drain drain{c};
    auto* header = at<proximity_morton::Header>(*retained, header_offset);
    auto* keys0 = at<uint64_t>(*retained, keys0_offset);
    auto* rows0 = at<uint64_t>(*retained, rows0_offset);
    auto* keys1 = at<uint64_t>(*retained, keys1_offset);
    auto* rows1 = at<uint64_t>(*retained, rows1_offset);

    checkpoint(cancel);
    submitted(cugeo_geometry_cuda_cpp_proximity_morton_initialize(&view, header,
                                                     c->stream));
    ++stats->kernel_launches;
    submitted(cugeo_geometry_cuda_cpp_proximity_morton_seed(
        &view,
        static_cast<const uint8_t*>(index->proximity_flags->address), header,
        keys0, rows0, c->stream));
    ++stats->kernel_launches;

    proximity_morton::Header host{};
    download(c, &host, header, sizeof(host));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    ++stats->scalar_reads;
    checkpoint(cancel);
    if (!host.valid || !host.nonempty_rows) {
        // Neither allocation survives this structural decline, so both count
        // as transient workspace for this call.
        record_workspace(stats, primary_scratch, secondary_scratch,
                         tertiary_scratch, scratch.get(), retained.get(),
                         logical_workspace_peak);
        return PointRangeBuild::ProvedNone;
    }

    sort.input = {keys0, mul(index->rows, 8)};
    sort.output = {keys1, mul(index->rows, 8)};
    sort.values_input = {rows0, mul(index->rows, 8)};
    sort.values_output = {rows1, mul(index->rows, 8)};
    uint32_t selector = 0;
    checkpoint(cancel);
    primitive_check(cugeo_geometry_cuda_primitive_execute(
        &pc, &sort, {scratch->address, required.scratch_bytes}, &selector));
    ++stats->primitive_calls;
    submitted(cugeo_geometry_cuda_cpp_proximity_morton_classes(
        header, selector ? keys1 : keys0, index->rows, c->stream));
    ++stats->kernel_launches;
    stats->primitive_scratch_bytes =
        std::max(stats->primitive_scratch_bytes, required.scratch_bytes);
    synchronize(c);
    checkpoint(cancel);

    // The sorted overlay is retained index state after publication.  Only the
    // primitive buffer and caller temporaries are workspace for a successful
    // build; Index::retained_bytes accounts for the overlay itself.
    record_workspace(stats, primary_scratch, secondary_scratch,
                     tertiary_scratch, scratch.get(), nullptr,
                     logical_workspace_peak);

    index->proximity_morton = {header, selector ? keys1 : keys0,
                               selector ? rows1 : rows0, index->rows};
    index->proximity_morton_buffer = std::move(retained);
    index->proximity_morton_scanned = true;
    index->proximity_morton_decline = CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;

    stats->observed_peak =
        std::max<uint64_t>(stats->observed_peak, c->observed_residency());
    return PointRangeBuild::Built;
}

}  // namespace

void select_proximity_morton(Context* c, Index* index, bool finite_radius, void* cancel,
                             cugeo_geometry_cuda_stats* stats, const Buffer* primary_scratch,
                             const Buffer* secondary_scratch, const Buffer* tertiary_scratch,
                             uint64_t* logical_workspace_peak) {
    const bool held = index->proximity_morton.keys;
    const auto decision = cugeo_geometry_cuda::index::select_point_dwithin_range(
        {index->rows, held, bool(index->proximity_flags), finite_radius,
         index->proximity_morton_scanned && !held},
        [&] {
            return build_morton(c, index, cancel, stats, primary_scratch, secondary_scratch,
                                tertiary_scratch, logical_workspace_peak);
        });
    if (!decision.declined) return;
    // A declined build keeps the canonical prepared BVH and exact evaluator.
    // Capacity is retryable, since another call may find more room once
    // unrelated leases are released; only a completed proof suppresses
    // another build.
    index->proximity_morton_scanned = decision.proved_none;
    index->proximity_morton_decline = CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_DWITHIN_MORTON_RANGE_DECLINED;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
