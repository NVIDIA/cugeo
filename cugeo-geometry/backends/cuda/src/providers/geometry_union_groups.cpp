// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../device/grouped_region_union.h"
#include "../device/segments/readback.h"
#include "region_union_workspace.hpp"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

// A region column of rows rows and totals' parts, rings and vertices in one
// new buffer.
template<class Owner> region_union::Output allocate_column(Context* c, uint64_t rows, const region_union::Totals& totals,
                                     Owner& buffer) {
    Layout layout;
    const auto co = layout.slot(mul(totals.vertices, 32)), st = layout.slot(rows),
               fa = layout.slot(rows), di = layout.slot(rows),
               rp = layout.slot(mul(add(rows, 1), 8)),
               pr = layout.slot(mul(add(totals.parts, 1), 8)),
               rc = layout.slot(mul(add(totals.rings, 1), 8));
    buffer = std::make_unique<Buffer>(c, layout.bytes);
    auto& b = *buffer;
    return {at<uint8_t>(b, st),  at<uint8_t>(b, fa),  at<uint8_t>(b, di), at<uint64_t>(b, rp),
            at<uint64_t>(b, pr), at<uint64_t>(b, rc), at<double>(b, co)};
}

// The engine's rows written into one buffer.
class ColumnSink final : public region_union::OutputSink {
  public:
    ColumnSink(Context* c, uint64_t rows, ContextWorkspace& workspace)
        : c_(c), rows_(rows), workspace_(workspace) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        totals_ = totals;
        out_ = allocate_column(c_, rows_, totals, buffer);
        workspace_.output_allocated(buffer->bytes);
        return out_;
    }
    const region_union::Output& out() const { return out_; }
    const region_union::Totals& totals() const { return totals_; }
    std::unique_ptr<Buffer> buffer;

  private:
    Context* c_;
    uint64_t rows_;
    ContextWorkspace& workspace_;
    region_union::Totals totals_{};
    region_union::Output out_{};
};

[[noreturn]] void refused(const char* subject, uint64_t value, const char* reason,
                          cugeo_geometry_cuda_status status) {
    char message[320]{};
    std::snprintf(message, sizeof(message), "grouped union %s %llu: %s", subject,
                  static_cast<unsigned long long>(value), reason);
    throw Failure(status, message);
}

}  // namespace

cugeo_geometry_cuda_status geometry_union_groups_device(void* context, void* members_resource,
                                          const cugeo_geometry_cuda_cuda_geometry_union_groups_desc* request,
                                          void** out, cugeo_geometry_cuda_stats* stats,
                                          cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        auto* members = static_cast<Geometry*>(members_resource);
        const auto& in = *request;
        assurance(members->identity);
        assurance(in.identity);
        require(in.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "a grouped union output has one uniform label");
        require(members->identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
                    members->identity.srid == in.identity.srid,
                CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "grouped union members and output differ in SRID");
        require(in.identity.assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID ||
                    members->identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "a VALID grouped union output needs VALID members (a lone polygon is "
                "returned unchanged)");
        const uint64_t groups = in.group_count;
        require(in.group_offsets != nullptr && in.group_offsets_bytes == mul(add(groups, 1), 8) &&
                    reinterpret_cast<uintptr_t>(in.group_offsets) % 8 == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "grouped union offset span/extent mismatch");
        device_span(c, in.group_offsets, in.group_offsets_bytes);
        require(in.device_ordinal == c->options.device_ordinal && in.cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "grouped union context/device mismatch");
        stream_owner(c, in.producer_stream);
        ProducerEvent ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Operands operand_owner(c, stats);
        operand_owner.use(members, nullptr, CUGEO_GEOMETRY_CUDA_REGION);
        require(members->kind == CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "a grouped union reads region geometry");

        auto geometry = std::make_unique<Geometry>();
        geometry->kind = CUGEO_GEOMETRY_CUDA_REGION;
        geometry->allocation_evidence = c->owned_evidence();
        geometry->rows = groups;
        geometry->identity = in.identity;
        ContextWorkspace workspace(c, stats);
        uint32_t family_mask = 0, present_family_mask = 0;
        region_union::Totals totals{};
        region_union::Output output{};
        {
            Drain drain{c};
            const auto column = geometry::column_of(operand_owner.zones(members));
            segments::Readback read(workspace);
            launched(grouped_region_union::check(column, in.group_offsets, groups, read.word(0),
                                                 workspace),
                     "grouped union check launch failed");
            read.fetch();
            if (read[0] != UINT64_MAX)
                refused("offset position", read[0],
                        "the offset is outside the monotone membership domain",
                        CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
            if (read[1] != UINT64_MAX)
                refused("member row", read[1],
                        "the member is not an XY Polygon or MultiPolygon (only polygonal "
                        "members are unioned)",
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
            auto* lone = static_cast<uint64_t*>(workspace.allocate(mul(groups, 8)));
            launched(grouped_region_union::lone_parts(column, in.group_offsets, groups, lone,
                                                      read.word(3), workspace),
                     "grouped union lone part launch failed");
            ColumnSink sink(c, groups, workspace);
            region_union::Options options;
            options.renode = region_union::Renode::kSnapRounding;
            const auto result = grouped_region_union::run(column, in.group_offsets, groups,
                                                          workspace, sink, options, lone);
            stats->kernel_launches += workspace.launches;
            stats->primitive_calls += workspace.primitive_calls;
            workspace.launches = workspace.primitive_calls = 0;
            launched(result.cuda_status, "grouped union engine launch failed");
            require(!result.exceeds_points, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "a grouped union group's curves exceed the union engine's 2^31-point "
                    "segment index");
            if (result.failure != region_union::kNone) {
                char reason[256]{};
                std::snprintf(reason, sizeof(reason), "%s, even snap-rounded",
                              failure_reason(result.failure));
                refused("group", result.failed_row, reason, CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
            }
            require(sink.buffer != nullptr, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "grouped union engine published no output column");
            totals = sink.totals();
            output = sink.out();
            read.fetch();
            // Kept until the drain: a context buffer's release is not stream
            // ordered and the placement below reads it.
            std::unique_ptr<Buffer> united = std::move(sink.buffer);
            if (read[3] != 0) {
                const auto united_column = geometry::column_of(
                    {output.coordinates, output.row_parts, output.part_rings,
                     output.ring_coordinates, output.states, output.families, output.dimensions,
                     nullptr, nullptr, groups, totals.parts, totals.rings, totals.vertices,
                     identity(in.identity)});
                const uint64_t width = add(groups, 1);
                auto* bases = static_cast<uint64_t*>(workspace.allocate(mul(3, mul(width, 8))));
                launched(grouped_region_union::size_lone(column, united_column, lone, groups,
                                                         bases, workspace),
                         "grouped union lone sizing launch failed");
                for (uint64_t level = 0; level < 3; ++level)
                    launched(int(cudaMemcpyAsync(read.word(4 + level),
                                                 bases + level * width + groups, 8,
                                                 cudaMemcpyDeviceToDevice, workspace.stream)),
                             "grouped union lone totals copy failed");
                read.fetch();
                totals = {read[4], read[5], read[6]};
                output = allocate_column(c, groups, totals, geometry->buffer);
                workspace.output_allocated(geometry->buffer->bytes);
                launched(grouped_region_union::place_lone(column, united_column, lone, groups,
                                                          bases, totals, output, workspace),
                         "grouped union lone placement launch failed");
            } else {
                geometry->buffer = std::move(united);
            }
            launched(read.fill(2, 1, 0), "grouped union family mask clear failed");
            launched(read.fill(7, 1, 0), "grouped union present family mask clear failed");
            launched(grouped_region_union::type_empty(
                         column, in.group_offsets, groups, output.states, output.families,
                         reinterpret_cast<uint32_t*>(read.word(2)),
                         reinterpret_cast<uint32_t*>(read.word(7)), workspace),
                     "grouped union empty typing launch failed");
            stats->kernel_launches += workspace.launches;
            stats->primitive_calls += workspace.primitive_calls;
            read.fetch();
            family_mask = uint32_t(read[2]);
            present_family_mask = uint32_t(read[7]);
            united.reset();
            drain.retire();
        }
        geometry->parts = totals.parts;
        geometry->rings = totals.rings;
        geometry->vertices = totals.vertices;
        geometry->zones = {output.coordinates,      output.row_parts, output.part_rings,
                           output.ring_coordinates, output.states,    output.families,
                           output.dimensions,       nullptr,          nullptr,
                           groups,                  totals.parts,     totals.rings,
                           totals.vertices,         identity(in.identity)};
        // The union engine's parts each hold a shell (region_union.h Output).
        geometry->empty_parts = 0;
        geometry->family_mask = family_mask;
        geometry->axes_mask = groups ? 1u << CUGEO_GEOMETRY_CUDA_XY : 0u;
        geometry->present_family_mask = present_family_mask;
        geometry->present_axes_mask = present_family_mask ? 1u << CUGEO_GEOMETRY_CUDA_XY : 0u;
        stats->output_count = groups;
        stats->retained_bytes = geometry->buffer ? geometry->buffer->bytes : 0;
        stats->scratch_bytes = workspace.scratch_peak();
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        *out = geometry.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
