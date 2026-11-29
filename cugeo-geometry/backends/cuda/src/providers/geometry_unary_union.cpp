// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the per-row areal unary union (contracts/areal-unary-union.md): the
// route pass and its one readback, the refusal of a row outside the
// operation's scope, the scalar cascade over one group per row on context
// buffers, the refusal of a row the cascade fails, and the publication of
// the copied, one-leaf and unioned rows through the region gather.
// Does not own: the route pass (device/unary_union_routes.h), the cascade
// (device/grouped_region_union.h), the gather (geometry_gather.hpp) or the
// caller's validation.
#include "geometry_unary_union.hpp"

#include "../device/grouped_region_union.h"
#include "../device/unary_union_routes.h"
#include "geometry_gather.hpp"
#include "region_union_workspace.hpp"

#include <algorithm>
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

static_assert(unary_union::kNullRow == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);

class UnionSink final : public region_union::OutputSink {
  public:
    UnionSink(Context* c, uint64_t rows, uint32_t* statuses, std::unique_ptr<Buffer>& buffer)
        : c_(c), rows_(rows), statuses_(statuses), buffer_(buffer) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        out = allocate_output(c_, rows_, totals, buffer_);
        this->totals = totals;
        return out;
    }
    uint32_t* row_status(uint64_t) override { return statuses_; }
    region_union::Output out{};
    region_union::Totals totals{};

  private:
    Context* c_;
    uint64_t rows_;
    uint32_t* statuses_;
    std::unique_ptr<Buffer>& buffer_;
};

[[noreturn]] void refused(const char* why, uint64_t row, cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
    char message[256]{};
    std::snprintf(message, sizeof(message), "unary union of row %llu: %s",
                  static_cast<unsigned long long>(row), why);
    throw Failure(status, message);
}

// The source row of storage slot `slot`; the map's keys are device memory.
uint64_t source_row(ContextWorkspace& workspace, geometry::OperandRows map, uint64_t slot) {
    if (!map.keys) return slot;
    uint64_t key = 0;
    workspace.download(&key, map.keys + slot, sizeof(key));
    map.keys = &key;
    return map.source(0);
}

uint64_t saturating_mul(uint64_t a, uint64_t b) {
    return a && b > UINT64_MAX / a ? UINT64_MAX : a * b;
}

}  // namespace

std::unique_ptr<Geometry> derive_unary_union(Context* c, const cugeo_geometry_cuda_cpp_function_source& source,
                                             const cugeo_geometry_cuda_geometry_identity& output_identity,
                                             cugeo_geometry_cuda_stats* stats) {
    launched(cugeo_geometry_cuda_cpp_geometry_gather_ready(), "unary union gather readiness check failed");
    const uint64_t rows = source.rows;
    require(rows < CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "unary union row count exceeds the scan domain");
    const bool region = source.region != 0;
    const auto map = region ? source.zones.operand_rows : source.points.operand_rows;
    const uint64_t storage = map.keys ? map.count : rows;

    // The gather reads storage slots directly: the route pass maps rows.
    cugeo_geometry_cuda_cpp_gather_source views[3]{};
    views[0].points = source.points;
    views[0].zones = source.zones;
    views[0].point = region ? 0u : 1u;
    views[0].points.operand_rows = views[0].zones.operand_rows = {};
    views[0].points.rows = views[0].zones.rows = storage;
    const uint64_t input_parts = region ? source.zones.parts : 0;

    Layout layout;
    const auto members_at = layout.slot(storage), offsets_at = layout.slot(mul(add(storage, 1), 8)),
               rows_at = layout.slot(mul(rows, 8)), sources_at = layout.slot(mul(rows, 4)),
               statuses_at = layout.slot(mul(storage, 4)),
               control_at = layout.slot(sizeof(unary_union::Control)),
               leaf_parts_at = layout.slot(mul(add(input_parts, 1), 8)),
               leaf_states_at = layout.slot(input_parts),
               leaf_families_at = layout.slot(input_parts),
               leaf_dimensions_at = layout.slot(input_parts);
    TemporaryScope temporaries(c);
    Buffer plan(c, layout.bytes);
    std::unique_ptr<Buffer> unioned;
    ContextWorkspace workspace(c, stats);
    const Counted counted{workspace, stats};
    Drain drain{c};

    const unary_union::Rows in{region ? source.zones.states : source.points.states,
                               region ? source.zones.families : nullptr,
                               region ? source.zones.dimensions : source.points.dimensions,
                               region ? source.zones.row_parts : nullptr,
                               region ? source.zones.part_rings : nullptr,
                               region ? source.zones.ring_coordinates : nullptr,
                               source.selected, map, rows, storage};
    const unary_union::Routes routes{at<uint8_t>(plan, members_at), at<uint64_t>(plan, offsets_at),
                                     at<uint64_t>(plan, rows_at), at<uint32_t>(plan, sources_at)};
    auto* device_control = at<unary_union::Control>(plan, control_at);
    launched(unary_union::route(in, routes, device_control, workspace.stream,
                                &workspace.primitive_calls),
             "unary union route launch failed");
    unary_union::Control control{};
    workspace.download(&control, device_control, sizeof(control));
    if (control.unsupported != UINT64_MAX)
        refused("only XY Polygon and MultiPolygon rows are unioned", control.unsupported);

    uint32_t source_count = 1;
    uint64_t parts = region ? source.zones.parts : 1;
    if (control.leaf != UINT64_MAX || control.unioned != UINT64_MAX) {
        auto* leaf_parts = at<uint64_t>(plan, leaf_parts_at);
        auto* leaf_states = at<uint8_t>(plan, leaf_states_at);
        auto* leaf_families = at<uint8_t>(plan, leaf_families_at);
        auto* leaf_dimensions = at<uint8_t>(plan, leaf_dimensions_at);
        launched(unary_union::leaf_view(input_parts, leaf_parts, leaf_states, leaf_families,
                                        leaf_dimensions, workspace.stream,
                                        &workspace.primitive_calls),
                 "unary union leaf view launch failed");
        views[1].zones = views[0].zones;
        views[1].zones.row_parts = leaf_parts;
        views[1].zones.states = leaf_states;
        views[1].zones.families = leaf_families;
        views[1].zones.dimensions = leaf_dimensions;
        views[1].zones.rows = input_parts;
        source_count = 2;
    }
    if (control.unioned != UINT64_MAX) {
        auto members = geometry::column_of(source.zones);
        members.states = routes.members;
        members.rows = storage;
        members.operand_rows = {};
        UnionSink sink(c, storage, at<uint32_t>(plan, statuses_at), unioned);
        // The reference's settings: its overlay output order, rows the
        // floating noder fails snap-rounded.
        region_union::Options options;
        options.ordering = region_union::OrderingPolicy::kReferenceOrder;
        options.renode = region_union::Renode::kSnapRounding;
        options.on_failure = region_union::OnFailure::kStop;
        const auto result = grouped_region_union::run_cascade(members, routes.offsets, storage,
                                                              workspace, sink, options);
        launched(result.cuda_status, "unary union cascade launch failed");
        if (result.exceeds_points)
            refused("its merge exceeds the union engine's 2^31-point segment index",
                    source_row(workspace, map, result.exceeding_row), CUGEO_GEOMETRY_CUDA_CAPACITY);
        if (result.failure != region_union::kNone)
            refused(failure_reason(result.failure), source_row(workspace, map, result.failed_row),
                    CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED);
        const auto& out = sink.out;
        const auto& totals = sink.totals;
        views[2].zones = {out.coordinates, out.row_parts,  out.part_rings,   out.ring_coordinates,
                          out.states,      out.families,   out.dimensions,   nullptr,
                          nullptr,         storage,        totals.parts,     totals.rings,
                          totals.vertices, identity(output_identity), {}};
        parts = std::max(parts, totals.parts);
        source_count = 3;
    }

    cugeo_geometry_cuda_cuda_geometry_gather_desc selection{};
    selection.count = rows;
    selection.rows = routes.gather_rows;
    selection.source_of = routes.gather_sources;
    selection.identity = output_identity;
    cugeo_geometry_cuda_stats gathered{};
    auto geometry = gather_regions(c, views, source_count, selection, saturating_mul(rows, parts),
                                   &gathered);
    drain.retire();
    stats->kernel_launches = add(stats->kernel_launches, gathered.kernel_launches);
    stats->primitive_calls = add(stats->primitive_calls, gathered.primitive_calls);
    stats->d2h_bytes = add(stats->d2h_bytes, gathered.d2h_bytes);
    stats->scalar_reads = add(stats->scalar_reads, gathered.scalar_reads);
    require(temporaries.finish(*geometry->buffer, stats->scratch_bytes), CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "unary union output is not its last allocation");
    stats->output_count = rows;
    stats->retained_bytes = gathered.retained_bytes;
    return geometry;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
