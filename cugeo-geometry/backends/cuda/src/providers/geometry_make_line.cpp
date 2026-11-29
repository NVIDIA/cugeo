// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"
#include "region_union_workspace.hpp"
#include "srid_labels.hpp"
#include "../device/geometry_make_line.h"
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_status geometry_make_line_device(void* context, void* left_resource, void* right_resource,
    const cugeo_geometry_cuda_cuda_geometry_make_line_desc* request, void** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context); Scope scope(c);
        auto& left = *static_cast<Geometry*>(left_resource);
        auto& right = *static_cast<Geometry*>(right_resource);
        const auto& in = *request;
        assurance(in.identity);
        require(in.cuda_context == c->context && in.device_ordinal == c->options.device_ordinal,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "MakeLine context/device mismatch");
        require(in.count < uint64_t(INT32_MAX) * 32, CUGEO_GEOMETRY_CUDA_CAPACITY, "MakeLine scan domain exceeded");
        mul(in.count, 41);
        const auto rows = [&](const uint64_t* map, uint64_t bytes, uint64_t extent) {
            require(map ? (reinterpret_cast<uintptr_t>(map) % 8 == 0 && bytes == mul(in.count, 8))
                        : (bytes == 0 && in.count <= extent),
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "MakeLine row map span/extent mismatch");
            device_span(c, map, bytes);
        };
        rows(in.left_rows, in.left_rows_bytes, left.rows);
        rows(in.right_rows, in.right_rows_bytes, right.rows);
        stream_owner(c, in.producer_stream);
        Event ready; driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        resolve_extraction(c, left, diagnostic); resolve_extraction(c, right, diagnostic);
        stats->runtime_baseline = c->residency(); AllocationPlan allocation(c, stats);
        ContextWorkspace workspace(c, stats); Counted counted{workspace, stats};
        const make_line::Input input{export_geometry_view(left), export_geometry_view(right),
                                    in.left_rows, in.right_rows, in.count};
        Buffer planning(c, mul(add(in.count, 4), 8));
        auto* offsets = at<uint64_t>(planning, 0);
        auto* control = offsets + in.count + 1;
        uint64_t facts[4]{};
        {
            Drain drain{c};
            launched(make_line::plan(input, offsets, control, workspace), "MakeLine plan failed");
            workspace.download(facts, offsets + in.count, sizeof(facts)); drain.settled();
        }
        require(facts[1] == UINT64_MAX, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "MakeLine operand row is out of range");
        require(facts[2] == UINT64_MAX, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "MakeLine requires XY Point operands");
        const auto mixed = [&](int32_t l, int32_t r) {
            require(l != r, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "MakeLine output and operands differ in SRID");
            char message[192];
            std::snprintf(message, sizeof(message),
                "LWGEOM_makeline: Operation on mixed SRID geometries (Point, %d) != (Point, %d)",
                int(l), int(r));
            throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
        };
        const bool output_per_value = in.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        const bool per_value = output_per_value || left.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
                               right.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        if (!per_value && facts[3] &&
            (left.identity.srid != right.identity.srid || in.identity.srid != left.identity.srid))
            mixed(left.identity.srid, right.identity.srid);
        Layout layout;
        const auto os = layout.slot(mul(add(in.count, 1), 8)), payload = layout.slot(facts[0]),
                   states = layout.slot(in.count), dims = layout.slot(in.count), families = layout.slot(in.count),
                   labels = layout.slot(output_per_value ? mul(in.count, 4) : 0);
        auto storage = std::make_unique<Buffer>(c, layout.bytes);
        int32_t* row_srid = output_per_value && in.count ? at<int32_t>(*storage, labels) : nullptr;
        if (per_value) {
            Buffer control(c, sizeof(cugeo_geometry_cuda_srid_pair_control));
            cugeo_geometry_cuda_srid_pair_control host{};
            {
                Drain drain{c};
                launched(cugeo_geometry_cuda_cpp_srid_pair_labels(
                    {input.left.states, input.left.row_srid, left.identity.srid, 0, 0, left.rows, in.left_rows},
                    {input.right.states, input.right.row_srid, right.identity.srid, 0, 0, right.rows, in.right_rows},
                    in.count, in.identity.srid, output_per_value, row_srid,
                    static_cast<cugeo_geometry_cuda_srid_pair_control*>(control.address), c->stream),
                    "MakeLine SRID label guard failed");
                download(c, &host, control.address, sizeof(host)); drain.retire();
            }
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host)); ++stats->scalar_reads;
            stats->kernel_launches += in.count ? 1 : 0;
            require(host.invalid == UINT64_MAX, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "MakeLine operand label outside 0..999999");
            if (host.mixed != UINT64_MAX) {
                const auto l = in.left_rows ? observed_value(c, in.left_rows, uint64_t(host.mixed), stats) : uint64_t(host.mixed);
                const auto r = in.right_rows ? observed_value(c, in.right_rows, uint64_t(host.mixed), stats) : uint64_t(host.mixed);
                mixed(observed_label(c, input.left.row_srid, left.identity.srid, l, stats),
                      observed_label(c, input.right.row_srid, right.identity.srid, r, stats));
            }
        }
        cugeo_geometry_cuda_cpp_wkb_view view{};
        view.rows = in.count; view.offsets = at<int64_t>(*storage, os);
        view.offsets_bytes = mul(add(in.count, 1), 8);
        view.payload = facts[0] ? at<uint8_t>(*storage, payload) : nullptr; view.payload_bytes = facts[0];
        view.states = in.count ? at<uint8_t>(*storage, states) : nullptr;
        view.dimensions = in.count ? at<uint8_t>(*storage, dims) : nullptr;
        view.families = in.count ? at<uint8_t>(*storage, families) : nullptr;
        view.states_bytes = view.dimensions_bytes = view.families_bytes = in.count;
        view.row_srid = row_srid;
        std::unique_ptr<Geometry> result;
        {
            Drain drain{c};
            driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(view.offsets),
                reinterpret_cast<CUdeviceptr>(offsets), view.offsets_bytes, static_cast<CUstream>(c->stream)));
            launched(make_line::write(input, view, workspace), "MakeLine assembly failed");
            result = make_wkb(c, storage, view, in.identity, static_cast<CUstream>(c->stream), stats);
            drain.settled();
        }
        stats->output_count = in.count; stats->retained_bytes = result->buffer->bytes;
        stats->context_owned_device_bytes = c->owned - planning.bytes;
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}
}
