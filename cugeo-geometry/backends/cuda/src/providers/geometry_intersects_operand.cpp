// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND's WKB view of the input, its
// one plan readback, the image's storage, validation and source families, and
// the route of an input with no row to image straight to the normalization.
// Does not own: the device passes (device/intersects_operand.h) or the
// region-layout normalization (wkb_operand.hpp).
#include "geometry_intersects_operand.hpp"

#include "../device/intersects_operand.h"
#include "region_union_workspace.hpp"
#include "wkb_operand.hpp"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {

std::unique_ptr<Geometry> derive_intersects_operand(Context* c, const Geometry& input,
                                                    const uint8_t* selected, uint32_t flags,
                                                    const cugeo_geometry_cuda_geometry_identity& output_identity,
                                                    cugeo_geometry_cuda_stats* stats) {
    require(!input.import_failure, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "an Intersects operand reads an inspected geometry");
    const auto rows = input.rows;
    WkbImage image{};
    cugeo_geometry_cuda_cpp_intersects_operand_request request{};
    if (input.wkb) {
        request.input = input.wkb->view;
    } else {
        image = wkb_image(c, input, stats);
        request.input = image.view;
    }
    request.selected = selected;
    request.source_families = input.source_family_codes();
    request.source_rows = input.zones.operand_rows;
    struct {
        uint64_t payload_bytes;
        cugeo_geometry_cuda_cpp_intersects_operand_facts facts;
    } packet{};
    static_assert(sizeof(packet) == 8 + sizeof(cugeo_geometry_cuda_cpp_intersects_operand_facts));
    // The facts follow the plan's last word, the scanned payload size, so one
    // read returns the packet.
    Buffer scratch(c, add(mul(add(rows, 1), 8), sizeof(packet.facts)));
    auto* plan = at<uint64_t>(scratch, 0);
    {
        ContextWorkspace workspace(c, stats);
        Counted counted{workspace, stats};
        Drain drain{c};
        launched(cugeo_geometry_cuda_cpp_intersects_operand_plan(
                     request, plan,
                     reinterpret_cast<cugeo_geometry_cuda_cpp_intersects_operand_facts*>(plan + rows + 1),
                     c->stream, &stats->kernel_launches),
                 "intersects operand plan failed");
        launched(segments::exclusive_sum(plan, add(rows, 1), workspace),
                 "intersects operand scan failed");
        download(c, &packet, plan + rows, sizeof(packet));
        drain.retire();
    }
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(packet));
    ++stats->scalar_reads;
    const auto& facts = packet.facts;
    char message[160]{};
    if (flags == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS && facts.imaged_row != UINT64_MAX) {
        std::snprintf(message, sizeof(message),
                      "Intersects operand of row %llu: not a Point, LineString, Polygon or "
                      "MultiPolygon to copy as stored",
                      static_cast<unsigned long long>(facts.imaged_row));
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
    }
    if (facts.unrepresentable_row != UINT64_MAX) {
        std::snprintf(message, sizeof(message),
                      "Intersects operand of row %llu: a vertex or member count exceeds UInt32",
                      static_cast<unsigned long long>(facts.unrepresentable_row));
        throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY, message);
    }
    const auto stream = static_cast<CUstream>(c->stream);
    if (facts.imaged_row == UINT64_MAX && input.wkb && input.buffer) {
        auto operand = wkb_operand(c, input, selected, stream, stats, {}, nullptr, nullptr,
                                   nullptr, CUGEO_GEOMETRY_CUDA_REGION, nullptr, true);
        operand->identity = output_identity;
        operand->zones.identity = identity(output_identity);
        return operand;
    }
    const auto payload_bytes = packet.payload_bytes;
    require(payload_bytes <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY,
            "intersects operand payload exceeds the Int64 offsets");
    cugeo_geometry_cuda_cpp_wkb_view view{};
    view.rows = rows;
    view.offsets_bytes = mul(add(rows, 1), 8);
    view.payload_bytes = payload_bytes;
    view.states_bytes = view.dimensions_bytes = view.families_bytes = rows;
    Layout layout;
    const auto offsets = layout.slot(view.offsets_bytes), payload = layout.slot(payload_bytes),
               states = layout.slot(rows), dimensions = layout.slot(rows),
               families = layout.slot(rows);
    auto output = std::make_unique<Buffer>(c, layout.bytes);
    auto source_families = std::make_unique<Buffer>(c, rows);
    view.offsets = at<int64_t>(*output, offsets);
    view.payload = at<uint8_t>(*output, payload);
    view.states = at<uint8_t>(*output, states);
    view.dimensions = at<uint8_t>(*output, dimensions);
    view.families = at<uint8_t>(*output, families);
    {
        Drain drain{c};
        launched(cugeo_geometry_cuda_cpp_intersects_operand_write(request, plan, view,
                                                    at<uint8_t>(*source_families, 0), c->stream,
                                                    &stats->kernel_launches),
                 "intersects operand write failed");
        drain.retire();
    }
    const auto summary = validate_wkb(c, *output, view, output_identity.srid, stats, true);
    const Geometry wkb(std::move(output), view, summary, output_identity);
    auto operand = wkb_operand(c, wkb, nullptr, stream, stats, {}, nullptr, nullptr, nullptr,
                               CUGEO_GEOMETRY_CUDA_REGION, nullptr, true);
    operand->zones.source_families = at<uint8_t>(*source_families, 0);
    operand->source_families = std::move(source_families);
    return operand;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
