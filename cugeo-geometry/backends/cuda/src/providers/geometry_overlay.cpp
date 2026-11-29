// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of cugeo_geometry_cuda_geometry_overlay_device: span,
// stream, identity and operation validation, the sequencing of the overlay
// passes around the region union engine on the context stream, refusals by
// row, and publication of the overlaid geometry.
// Does not own: the public boundary (api/geometry_functions.cpp), the passes
// (device/region_overlay*.cu) or the engine (device/region_union.cu).
#include "srid_labels.hpp"

#include "../device/geometry_gather.h"
#include "../device/region_overlay.h"
#include "../device/segments/readback.h"
#include "../geometry/zones_view.h"
#include "region_union_workspace.hpp"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

namespace ov = cugeo_geometry_cuda::overlay;

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

// The routine name the reference's mixed-SRID error carries for the
// operation.
const char* mixed_srid_routine(uint32_t operation) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION: return "lwgeom_intersection_prec";
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE: return "lwgeom_difference_prec";
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION: return "lwgeom_union_prec";
        default: return "lwgeom_symdifference_prec";
    }
}

const char* operation_name(uint32_t operation) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION: return "intersection";
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE: return "difference";
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION: return "union";
        default: return "symmetric difference";
    }
}

[[noreturn]] void refused(uint32_t operation, uint64_t row, const char* reason,
                          cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
    char message[320]{};
    std::snprintf(message, sizeof(message), "%s of row %llu: %s", operation_name(operation),
                  static_cast<unsigned long long>(row), reason);
    throw Failure(status, message);
}

// The engine's rows as workspace scratch (the assembly copies them out).
class ScratchSink final : public region_union::OutputSink {
  public:
    ScratchSink(region_union::Workspace& workspace, uint64_t rows)
        : workspace_(workspace), rows_(rows) {}
    region_union::Output allocate(const region_union::Totals& totals) override {
        totals_ = totals;
        auto get = [&](uint64_t bytes) { return workspace_.allocate(bytes ? bytes : 1); };
        output_ = {static_cast<uint8_t*>(get(rows_)),
                   static_cast<uint8_t*>(get(rows_)),
                   static_cast<uint8_t*>(get(rows_)),
                   static_cast<uint64_t*>(get(mul(add(rows_, 1), 8))),
                   static_cast<uint64_t*>(get(mul(add(totals.parts, 1), 8))),
                   static_cast<uint64_t*>(get(mul(add(totals.rings, 1), 8))),
                   static_cast<double*>(get(mul(totals.vertices, 32)))};
        return output_;
    }
    ov::GeometryColumn column() const {
        return {output_.coordinates, output_.row_parts, output_.part_rings,
                output_.ring_coordinates, output_.states, output_.families,
                output_.dimensions, rows_, totals_.parts, totals_.rings,
                totals_.vertices};
    }

  private:
    region_union::Workspace& workspace_;
    uint64_t rows_;
    region_union::Totals totals_{};
    region_union::Output output_{};
};

void row_span(Context* c, const uint64_t* rows, uint64_t bytes, uint64_t count,
              const char* subject) {
    if (rows == nullptr) {
        require(bytes == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, subject);
        return;
    }
    require(bytes == mul(count, 8) && reinterpret_cast<uintptr_t>(rows) % 8 == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, subject);
    device_span(c, rows, bytes);
}

}  // namespace

cugeo_geometry_cuda_status geometry_overlay_device(void* context, void* left_resource, void* right_resource,
                                     const cugeo_geometry_cuda_cuda_geometry_overlay_desc* request, void** out,
                                     cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const bool sample_residency = stats != nullptr;
        if (!stats) stats = &local;
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        const auto& left = *static_cast<Geometry*>(left_resource);
        const auto& right = *static_cast<Geometry*>(right_resource);
        const auto& in = *request;
        require(in.operation >= CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION &&
                    in.operation <= CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown geometry overlay");
        assurance(left.identity);
        assurance(right.identity);
        assurance(in.identity);
        const bool per_value=left.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
            right.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        if (!per_value) {
        if (left.identity.srid != right.identity.srid) {
            char message[160]{};
            std::snprintf(message, sizeof(message),
                          "%s: Operation on mixed SRID geometries (%d != %d)",
                          mixed_srid_routine(in.operation), int(left.identity.srid),
                          int(right.identity.srid));
            throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
        }
        require(left.identity.srid == in.identity.srid, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                "geometry overlay operands and output differ in SRID");
        }
        const uint64_t rows = in.count;
        require(rows < CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "geometry overlay row count exceeds the scan domain");
        row_span(c, in.left_rows, in.left_rows_bytes, rows,
                 "geometry overlay left row span/extent mismatch");
        row_span(c, in.right_rows, in.right_rows_bytes, rows,
                 "geometry overlay right row span/extent mismatch");
        require(in.left_rows || rows <= left.rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry overlay count exceeds the left operand's rows");
        require(in.right_rows || rows <= right.rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry overlay count exceeds the right operand's rows");
        require(in.contacts_bytes == (in.contacts != nullptr ? rows : 0), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry overlay contact span/extent mismatch");
        if (in.contacts != nullptr) device_span(c, in.contacts, in.contacts_bytes);

        require(in.device_ordinal == c->options.device_ordinal && in.cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "geometry overlay context/device mismatch");
        stream_owner(c, in.producer_stream);
        ProducerEvent ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = sample_residency ? c->residency() : 0;
        AllocationPlan plan(c, stats);
        Operands operand_owner(c, stats);
        auto *normalized_left = static_cast<Geometry *>(left_resource);
        auto *normalized_right = static_cast<Geometry *>(right_resource);
        operand_owner.pairs(normalized_left, normalized_right, rows, in.left_rows, in.right_rows, 0, 1, 0, 1,
                            nullptr, in.producer_stream,false,false,false,CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_REGION);
        const RegionSource left_source = region_source(c, normalized_left, stats);
        const RegionSource right_source = region_source(c, normalized_right, stats);

        auto geometry = std::make_unique<Geometry>();
        geometry->kind = CUGEO_GEOMETRY_CUDA_REGION;
        geometry->allocation_evidence = c->owned_evidence();
        geometry->rows = rows;
        geometry->identity = in.identity;
        if (per_value) {
            const auto a=operand_owner.zones(normalized_left,left_source.zones);
            const auto b=operand_owner.zones(normalized_right,right_source.zones);
            const bool output_per_value=in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
            geometry->label_storage=std::make_unique<Buffer>(c,output_per_value ? mul(rows,4) : 0);
            auto* labels=output_per_value && rows ? at<int32_t>(*geometry->label_storage,0) : nullptr;
            Buffer control(c,sizeof(cugeo_geometry_cuda_srid_pair_control));
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_srid_pair_labels(
                {a.states,a.row_srid,left.identity.srid,0,0,left.rows,in.left_rows,a.operand_rows},
                {b.states,b.row_srid,right.identity.srid,0,0,right.rows,in.right_rows,b.operand_rows},
                rows,in.identity.srid,output_per_value,labels,
                static_cast<cugeo_geometry_cuda_srid_pair_control*>(control.address),c->stream),"overlay SRID label guard failed");
            cugeo_geometry_cuda_srid_pair_control host{};
            download(c,&host,control.address,sizeof(host));drain.retire();
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host));++stats->scalar_reads;
            stats->kernel_launches+=rows ? 1 : 0;
            require(host.invalid==UINT64_MAX,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geometry overlay row outside its operand");
            if (host.mixed!=UINT64_MAX) {
                const auto l=in.left_rows ? observed_value(c,in.left_rows,uint64_t(host.mixed),stats) : uint64_t(host.mixed);
                const auto r=in.right_rows ? observed_value(c,in.right_rows,uint64_t(host.mixed),stats) : uint64_t(host.mixed);
                const auto ls=observed_label(c,a.row_srid,left.identity.srid,l,stats,a.operand_rows);
                const auto rs=observed_label(c,b.row_srid,right.identity.srid,r,stats,b.operand_rows);
                require(ls!=rs,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"geometry overlay operands and output differ in SRID");
                char message[160]{};
                std::snprintf(message,sizeof(message),"%s: Operation on mixed SRID geometries (%d != %d)",
                              mixed_srid_routine(in.operation),int(ls),int(rs));
                throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
            }
            geometry->zones.row_srid=labels;
        }
        ContextWorkspace workspace(c, stats);
        const auto stream = workspace.stream;
        auto* launches = &stats->kernel_launches;
        // families, axes, present families, present axes, present Point axes
        uint32_t masks[5] = {0, 0, 0, 0, 0};
        {
            Drain drain{c};
            const ov::Operands operands{geometry::column_of(operand_owner.zones(normalized_left, left_source.zones)),
                                        geometry::column_of(operand_owner.zones(normalized_right, right_source.zones)), in.left_rows,
                                        in.right_rows, rows};
            auto* left_boxes = static_cast<double*>(workspace.allocate(mul(geometry::column_of(left_source.zones).storage_rows(), 32)));
            auto* right_boxes = static_cast<double*>(workspace.allocate(mul(geometry::column_of(right_source.zones).storage_rows(), 32)));
            auto* plans = static_cast<ov::Plan*>(workspace.allocate(mul(rows, sizeof(ov::Plan))));
            auto* row_rings = static_cast<uint64_t*>(workspace.allocate(mul(add(rows, 1), 8)));
            // The plan's control (words 0 and 1) and the ring total (word 2)
            // in one read.
            segments::Readback read(workspace);
            static_assert(sizeof(ov::Control) == 2 * sizeof(uint64_t));
            auto* control = reinterpret_cast<ov::Control*>(read.word(0));
            launched(read.fill(0, 1, 0xff), "geometry overlay plan launch failed");
            ov::OperandFacts facts;
            launched(ov::operand_facts(operands, facts, workspace, launches), "geometry overlay plan launch failed");
            launched(ov::row_boxes(operands, facts, left_boxes, right_boxes, stream,
                                       launches),
                     "geometry overlay plan launch failed");
            ov::release_referenced(facts, workspace);
            launched(ov::plan_rows(operands, in.operation, left_boxes, right_boxes, plans,
                                       row_rings, control, stream, launches),
                     "geometry overlay plan launch failed");
            int ring_scan = segments::exclusive_sum(row_rings, rows + 1, workspace);
            if (ring_scan == 0) ring_scan = read.copy(2, row_rings + rows);
            // A failed scan is reported before the read, so an error the
            // scan returns (a launch or immediate CUDA error) is not masked
            // by the download's; a fault surfacing only asynchronously is
            // still reported by the download.
            launched(ring_scan, "geometry overlay ring scan failed");
            read.fetch();
            const ov::Control planned{read[0], read[1]};
            if (planned.refusal != UINT64_MAX) {
                const uint64_t row = planned.refusal >> 4;
                const auto refusal = static_cast<uint32_t>(planned.refusal & 15u);
                if (refusal == ov::kRowRange)
                    refused(in.operation, row, "a row id is outside its operand",
                            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
                if (refusal == ov::kDimension)
                    refused(in.operation, row,
                            "an operand has Z or M coordinates (GEOS interpolates them; "
                            "only XY operands are overlaid)");
                char reason[160]{};
                std::snprintf(reason, sizeof(reason),
                              "an operand is a %s, not a Polygon or MultiPolygon (only "
                              "polygonal operands are overlaid)",
                              region_family_name(static_cast<uint8_t>(refusal & 7u)));
                refused(in.operation, row, reason);
            }
            const uint64_t rings = read[2];
            // The reference clips the operands of an intersection or a difference.
            double* clips = nullptr;
            if (rings && (in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION ||
                           in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE)) {
                clips = static_cast<double*>(workspace.allocate(mul(rows, 32)));
                launched(ov::clip_boxes(operands, facts, in.operation, left_boxes, right_boxes,
                                        row_rings, clips, stream, launches),
                         "geometry overlay clip launch failed");
            }
            ov::Curves built;
            launched(ov::build_curves(operands, facts, clips, row_rings, rings, built, workspace,
                                      launches, segments::kStreamPoints, &read),
                     "geometry overlay curve build failed");
            ov::release(facts, workspace);
            auto* curve_points = built.curve_points;
            auto* weights = built.weights;
            auto* xy = built.xy;
            const uint64_t points = built.points;

            // A caller's contact span asks only which rows have lines or points.
            auto* marks = in.contacts == nullptr ? nullptr
                                                 : static_cast<uint32_t*>(workspace.allocate(
                                                       rows ? mul(rows, 4) : 4));
            ov::LowerParts lower(in.operation, rows, workspace, marks);
            const region_union::Curves engine_in{xy,      curve_points, built.row_curves, weights,
                                                 nullptr, rows,         built.curves,     points};
            ScratchSink sink(workspace, rows);
            region_union::Options options;
            options.ordering = ov::kOrdering;
            options.renode = region_union::Renode::kSnapRounding;
            const auto result =
                region_union::run(engine_in, region_union::Selection{ov::rule_of(in.operation)}, workspace, sink,
                                  planned.overlay_rows ? &lower : nullptr, options);
            launched(result.cuda_status, "geometry overlay engine launch failed");
            // One row over the index width alone (a column over it runs a
            // range of rows at a time inside the engine).
            require(!result.exceeds_points, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "a geometry overlay row's curves exceed the union engine's 2^31-point "
                    "segment index");
            if (result.failure != region_union::kNone) {
                char reason[256]{};
                std::snprintf(reason, sizeof(reason), "%s%s",
                              failure_reason(result.failure),
                              result.failure == region_union::kInvalidOperand
                                  ? "; overlaying invalid polygons is not implemented"
                                  : ", even snap-rounded");
                refused(in.operation, result.failed_row, reason);
            }
            ov::LowerColumn lowered;
            if (in.contacts != nullptr)
                launched(lower.contacts(sink.column().row_parts, in.contacts),
                         "geometry overlay contact launch failed");
            else
                launched(lower.collect(sink.column().row_parts, lowered),
                         "geometry overlay line and point collection failed");
            // Lines or points make the output WKB (every row); with the
            // caller's contact span the polygonal parts stay a region column.
            const bool wkb = lowered.count != 0;
            // The rows' counts, then their totals, masks and the output's
            // ringless parts read together.
            struct Tail {
                ov::Counts totals;
                uint32_t masks[6];  // the five count_rows writes, then padding
                uint64_t empty_parts;
            };
            static_assert(sizeof(Tail) == sizeof(ov::Counts) + 32 && sizeof(masks) == 20);
            auto* counts = static_cast<ov::Counts*>(
                workspace.allocate(add(mul(add(rows, 1), sizeof(ov::Counts)), 32)));
            auto* mask = reinterpret_cast<uint32_t*>(counts + rows + 1);
            auto* empty_parts = reinterpret_cast<uint64_t*>(mask + 6);
            launched(cudaMemsetAsync(mask, 0, 32, stream), "geometry overlay row count failed");
            const ov::Sources sources{{operands.left, operands.right, sink.column()},
                                      left.empty_parts != 0 || right.empty_parts != 0};
            const int counted =
                ov::count_rows(sources, plans, rows, counts, mask, empty_parts, stream, launches);
            launched(counted, "geometry overlay row count failed");
            launched(ov::scan_counts(counts, rows + 1, workspace), "geometry overlay row scan failed");
            Tail tail{};
            workspace.download(&tail, counts + rows, sizeof(tail));
            const ov::Counts totals = tail.totals;
            for (int k = 0; k < 5; ++k) masks[k] = tail.masks[k];
            Layout layout;
            const auto co = layout.slot(mul(totals.vertices, 32)), st = layout.slot(rows),
                       fa = layout.slot(rows), di = layout.slot(rows),
                       rp = layout.slot(mul(add(rows, 1), 8)),
                       pr = layout.slot(mul(add(totals.parts, 1), 8)),
                       rc = layout.slot(mul(add(totals.rings, 1), 8));
            // A WKB output's region column is scratch.
            uint8_t* base = nullptr;
            if (wkb) {
                base = static_cast<uint8_t*>(workspace.allocate(layout.bytes));
            } else {
                geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
                workspace.output_allocated(geometry->buffer->bytes);
                base = static_cast<uint8_t*>(geometry->buffer->address);
            }
            const auto at_ = [&](uint64_t offset) { return base + offset; };
            const ov::Columns columns{at_(st),
                                      at_(fa),
                                      at_(di),
                                      reinterpret_cast<uint64_t*>(at_(rp)),
                                      reinterpret_cast<uint64_t*>(at_(pr)),
                                      reinterpret_cast<uint64_t*>(at_(rc)),
                                      reinterpret_cast<double*>(at_(co))};
            launched(ov::fill_rows(sources, plans, rows, counts, columns, stream, launches),
                     "geometry overlay row fill failed");
            if (wkb) {
                const ov::GeometryColumn assembled{columns.coordinates, columns.row_parts,
                                                   columns.part_rings, columns.ring_coordinates,
                                                   columns.states, columns.families,
                                                   columns.dimensions, rows, totals.parts,
                                                   totals.rings, totals.vertices};
                auto* offsets = static_cast<uint64_t*>(workspace.allocate(mul(add(rows, 2), 8)));
                auto* claims = static_cast<uint64_t*>(workspace.allocate(mul(add(rows, 1), 8)));
                auto* part_offsets =
                    static_cast<uint64_t*>(workspace.allocate(mul(add(lowered.count, 1), 8)));
                launched(ov::wkb_offsets(assembled, lowered, offsets, claims, part_offsets,
                                         workspace),
                         "geometry overlay WKB sizing failed");
                uint64_t wkb_totals[2]{};  // payload bytes, NaN-Point claims
                workspace.download(wkb_totals, offsets + rows, sizeof(wkb_totals));
                const uint64_t payload_bytes = wkb_totals[0];
                require(payload_bytes <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY,
                        "geometry overlay WKB exceeds Int64 extent");
                cugeo_geometry_cuda_cpp_wkb_view view{};
                view.rows = rows;
                view.offsets_bytes = mul(add(rows, 1), 8);
                view.payload_bytes = payload_bytes;
                view.states_bytes = view.dimensions_bytes = view.families_bytes = rows;
                view.nan_points_bytes = mul(wkb_totals[1], 8);
                Layout out;
                const auto o = out.slot(view.offsets_bytes), n = out.slot(view.nan_points_bytes),
                           p = out.slot(payload_bytes), s = out.slot(rows), d = out.slot(rows),
                           f = out.slot(rows);
                auto buffer = std::make_unique<Buffer>(c, out.bytes);
                workspace.output_allocated(buffer->bytes);
                view.offsets = at<int64_t>(*buffer, o);
                view.payload = at<uint8_t>(*buffer, p);
                view.states = at<uint8_t>(*buffer, s);
                view.dimensions = at<uint8_t>(*buffer, d);
                view.families = at<uint8_t>(*buffer, f);
                auto* nan_points = view.nan_points_bytes ? at<uint64_t>(*buffer, n) : nullptr;
                view.nan_points = nan_points;
                launched(cudaMemcpyAsync(at<int64_t>(*buffer, o), offsets, view.offsets_bytes,
                                         cudaMemcpyDeviceToDevice, stream),
                         "geometry overlay WKB offsets failed");
                launched(ov::wkb_write(assembled, lowered, offsets, claims, part_offsets,
                                       at<uint8_t>(*buffer, p), at<uint8_t>(*buffer, s),
                                       at<uint8_t>(*buffer, f), at<uint8_t>(*buffer, d),
                                       nan_points, stream, launches),
                         "geometry overlay WKB write failed");
                const auto summary =
                    validate_wkb(c, *buffer, view, in.identity.srid, stats, true);
                drain.settled();
                auto labels=std::move(geometry->label_storage);
                geometry = std::make_unique<Geometry>(std::move(buffer), view, summary,
                                                      in.identity);
                geometry->label_storage=std::move(labels);
                masks[0] = geometry->family_mask;
                masks[1] = geometry->axes_mask;
                masks[2] = geometry->present_family_mask;
                masks[3] = geometry->present_axes_mask;
                masks[4] = geometry->present_point_axes_mask;
            } else {
                drain.retire();
                auto& b = *geometry->buffer;
                geometry->empty_parts = tail.empty_parts;
                geometry->parts = totals.parts;
                geometry->rings = totals.rings;
                geometry->vertices = totals.vertices;
                geometry->zones = {at<double>(b, co),   at<uint64_t>(b, rp), at<uint64_t>(b, pr),
                                   at<uint64_t>(b, rc), at<uint8_t>(b, st),  at<uint8_t>(b, fa),
                                   at<uint8_t>(b, di),  nullptr,             nullptr,
                                   rows,                totals.parts,        totals.rings,
                                   totals.vertices,     identity(in.identity)};
            }
            stats->kernel_launches += workspace.launches;
            stats->primitive_calls += workspace.primitive_calls;
        }
        geometry->family_mask = masks[0];
        geometry->axes_mask = masks[1];
        geometry->present_family_mask = masks[2];
        geometry->present_axes_mask = masks[3];
        geometry->present_point_axes_mask = masks[4];
        stats->output_count = rows;
        stats->retained_bytes = geometry->buffer->bytes;
        stats->scratch_bytes = workspace.scratch_peak();
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = sample_residency ? c->observed_residency() : 0;
        if (geometry->label_storage && in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
            auto* labels=rows ? at<int32_t>(*geometry->label_storage,0) : nullptr;
            if (geometry->wkb) geometry->wkb->view.row_srid=labels;
            else geometry->zones.row_srid=labels;
        }
        if (geometry->label_storage) stats->retained_bytes=add(stats->retained_bytes,geometry->label_storage->bytes);
        *out = geometry.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
