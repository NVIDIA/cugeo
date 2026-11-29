// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of cugeo_geometry_cuda_geometry_make_valid_device:
// span, stream and identity validation, the request's admission from the
// input's row facts before any row is read, the demanded rows of a WKB input
// normalized and of a Point layout viewed as region rows, the MakeValid run
// on the context stream, refusals by output row and class, and publication
// of the repaired rows as WKB storage after its structural validation.
// Does not own: the public boundary (api/geometry_functions.cpp) or the
// passes (device/make_valid*.cu).
#include "cuda_cpp_internal.hpp"

#include "../device/geometry_gather.h"
#include "../device/make_valid.h"
#include "region_union_workspace.hpp"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

namespace mv = cugeo_geometry_cuda::make_valid;

[[noreturn]] void refused(uint64_t row, const char* reason, cugeo_geometry_cuda_status status) {
    char message[320]{};
    std::snprintf(message, sizeof(message), "make valid of row %llu: %s",
                  static_cast<unsigned long long>(row), reason);
    throw Failure(status, message);
}

[[noreturn]] void refuse(const mv::Outcome& outcome) {
    const uint64_t row = outcome.refused_row;
    switch (outcome.refusal) {
        case mv::kRowRange:
            refused(row, "a row id is outside the input", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        case mv::kFamily:
            refused(row, "the row is not a Polygon or MultiPolygon (only polygonal rows are "
                         "repaired)",
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        case mv::kDimension:
            refused(row, "the row has Z or M coordinates (only XY rows are repaired)",
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        case mv::kRing:
            refused(row, "a ring has no point or is not closed", CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        case mv::kCoordinate:
            refused(row,
                    "a coordinate is not finite or lies outside the exact predicates' range",
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        case mv::kNoding:
            refused(row,
                    "GEOS nodes the row's rings only by snapping (its floating-point noding "
                    "fails validation)",
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        case mv::kPoints:
            refused(row,
                    "the demanded rows' rings exceed 2^31 - 1 points, as read or once noded",
                    CUGEO_GEOMETRY_CUDA_CAPACITY);
        default:
            refused(row, "unknown refusal", CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
    }
}

mv::Facts facts(const Geometry& g) {
    if (g.wkb) return {g.rows, g.wkb->view.states, g.wkb->view.families, g.wkb->view.dimensions};
    if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) return {g.rows, g.points.states, nullptr, g.points.dimensions};
    return {g.rows, g.zones.states, g.zones.families, g.zones.dimensions};
}

}  // namespace

cugeo_geometry_cuda_status geometry_make_valid_device(void* context, void* resource,
                                        const cugeo_geometry_cuda_cuda_geometry_make_valid_desc* request,
                                        void** out, cugeo_geometry_cuda_stats* stats,
                                        cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        const auto& input = *static_cast<Geometry*>(resource);
        const auto& in = *request;
        assurance(input.identity);
        assurance(in.identity);
        require(input.identity.srid == in.identity.srid && input.identity.srid_mode == in.identity.srid_mode, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                "a repaired geometry keeps its input's SRID");
        const uint64_t rows = in.count;
        require(rows < CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "make valid row count exceeds the scan domain");
        if (in.rows == nullptr) {
            require(in.rows_bytes == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "make valid row span/extent mismatch");
            require(rows <= input.rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "make valid count exceeds the input's rows");
        } else {
            require(in.rows_bytes == mul(rows, 8) && reinterpret_cast<uintptr_t>(in.rows) % 8 == 0,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "make valid row span/extent mismatch");
            device_span(c, in.rows, in.rows_bytes);
        }
        require(in.selected_bytes == (in.selected != nullptr ? rows : 0), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "make valid selection span/extent mismatch");
        if (in.selected != nullptr) device_span(c, in.selected, in.selected_bytes);
        require(in.device_ordinal == c->options.device_ordinal && in.cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "make valid context/device mismatch");
        stream_owner(c, in.producer_stream);
        Event ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        ContextWorkspace workspace(c, stats);
        mv::Request run_request;
        run_request.rows = in.rows;
        run_request.selected = in.selected;
        run_request.count = rows;
        {
            Drain drain{c};
            mv::Outcome admitted;
            launched(mv::admit(run_request, facts(input), workspace, admitted),
                     "make valid admission launch failed");
            stats->kernel_launches += workspace.launches;
            workspace.launches = 0;
            drain.settled();
            if (admitted.refusal != mv::kNoRefusal) refuse(admitted);
        }
        // Admitted WKB rows are XY Polygons and MultiPolygons of certified
        // storage, whose rings have 4 or more points and are closed, so
        // normalization refuses none of them.
        Operands operand_owner(c, stats);
        auto* normalized = static_cast<Geometry*>(resource);
        Geometry* absent = nullptr;
        operand_owner.pairs(normalized, absent, rows, in.rows, nullptr, 0, 1, 0, UINT64_MAX,
                            in.selected, in.producer_stream, false, false, false, CUGEO_GEOMETRY_CUDA_REGION,
                            CUGEO_GEOMETRY_CUDA_REGION);
        const RegionSource source = region_source(c, normalized, stats);

        std::unique_ptr<Geometry> result;
        {
            Drain drain{c};
            run_request.column =
                geometry::column_of(operand_owner.zones(normalized, source.zones));
            mv::Run run(run_request, workspace);
            const int executed = run.execute();
            stats->kernel_launches += workspace.launches;
            stats->primitive_calls += workspace.primitive_calls;
            workspace.launches = workspace.primitive_calls = 0;
            launched(executed, "make valid launch failed");
            const mv::Outcome& outcome = run.outcome();
            if (outcome.refusal != mv::kNoRefusal) refuse(outcome);
            require(outcome.payload_bytes <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "make valid payload exceeds the Int64 offsets");
            cugeo_geometry_cuda_cpp_wkb_view view{};
            view.rows = rows;
            view.offsets_bytes = mul(add(rows, 1), 8);
            view.payload_bytes = outcome.payload_bytes;
            view.states_bytes = view.dimensions_bytes = view.families_bytes = rows;
            Layout layout;
            const auto offsets = layout.slot(view.offsets_bytes),
                       payload = layout.slot(view.payload_bytes), states = layout.slot(rows),
                       dimensions = layout.slot(rows), families = layout.slot(rows);
            auto output = std::make_unique<Buffer>(c, layout.bytes);
            workspace.output_allocated(output->bytes);
            view.offsets = at<int64_t>(*output, offsets);
            view.payload = at<uint8_t>(*output, payload);
            view.states = at<uint8_t>(*output, states);
            view.dimensions = at<uint8_t>(*output, dimensions);
            view.families = at<uint8_t>(*output, families);
            const int written = run.write({at<int64_t>(*output, offsets),
                                           at<uint8_t>(*output, payload),
                                           at<uint8_t>(*output, states),
                                           at<uint8_t>(*output, families),
                                           at<uint8_t>(*output, dimensions)});
            stats->kernel_launches += workspace.launches;
            launched(written, "make valid write failed");
            const auto summary = validate_wkb(c, *output, view, in.identity.srid, stats, true);
            drain.settled();
            result = std::make_unique<Geometry>(std::move(output), view, summary, in.identity);
            stats->scratch_bytes = workspace.scratch_peak();
        }
        { Drain labels{c};enqueue_labels(c,input,*result,stats,in.rows);labels.retire(); }
        stats->retained_bytes = pin_bytes({result->buffer.get(),result->label_storage.get()});
        stats->output_count = rows;
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
