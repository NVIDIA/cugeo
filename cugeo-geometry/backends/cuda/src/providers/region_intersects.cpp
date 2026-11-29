// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../device/region_intersects.h"

#include <cuda_runtime_api.h>

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

[[noreturn]] void region_filter_error(const cugeo_geometry_cuda_region_intersects_control& control) {
    char message[192]{};
    const auto row = static_cast<unsigned long long>(control.error_row);
    switch (control.error) {
      case CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_BAD_STATE:
        std::snprintf(message, sizeof(message),
                      "invalid region state at source row %llu", row);
        throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
      case CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_LITERAL:
        std::snprintf(message, sizeof(message),
                      "literal row %llu is not a nonempty XY Polygon", row);
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
      case CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_ROW:
        std::snprintf(message, sizeof(message),
                      "source row %llu is not an XY Polygon or MultiPolygon", row);
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
      case CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_NUMERIC:
        std::snprintf(message, sizeof(message),
                      "source row %llu exceeds exact region Intersects numeric envelope", row);
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
      case CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_CRS_MISMATCH:
        std::snprintf(message, sizeof(message),
                      "ST_Intersects: mixed SRID at source row %llu", row);
        throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
      default:
        throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                      "region Intersects returned an unknown device error");
    }
}

}  // namespace

cugeo_geometry_cuda_status filter_literal_region_intersects(
    void* context,
    void* literal_resource,
    void* rows_resource,
    const cugeo_geometry_cuda_literal_region_intersects_request* request,
    void** out,
    cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* literal = static_cast<Geometry*>(literal_resource);
        auto* rows = static_cast<Geometry*>(rows_resource);
        Scope scope(c);
        Operands operands(c, stats);
        const auto demand_count = request->row_count ? request->row_count : 1;
        const auto first_row = request->row_count ? request->first_row : UINT64_MAX;
        operands.pairs(literal, rows, demand_count, nullptr, nullptr, request->literal_row, 0,
                       first_row, 1, nullptr, static_cast<CUstream>(c->stream),
                       false, true, false, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_REGION);
        launched(cugeo_geometry_cuda_cpp_region_intersects_ready(),
                 "region Intersects readiness/local-memory check failed");

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS, request->row_count);
        Buffer control_buffer(c, sizeof(cugeo_geometry_cuda_region_intersects_control));
        Drain drain{c};
        auto* control = static_cast<cugeo_geometry_cuda_region_intersects_control*>(
            control_buffer.address);
        const cugeo_geometry_cuda_region_intersects_request internal{
            request->literal_row, request->first_row, request->row_count};
        const geometry::ZonesView literal_view{operands.zones(literal)};
        const geometry::ZonesView rows_view{operands.zones(rows)};
        const auto launch_status = cugeo_geometry_cuda_cpp_region_intersects_launch(
            &literal_view, &rows_view, &internal, nullptr,
            static_cast<uint8_t*>(result->values), control, c->stream);
        require(launch_status != CUGEO_GEOMETRY_CUDA_CAPACITY, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "region Intersects launch failed");
        require(launch_status == CUGEO_GEOMETRY_CUDA_SUCCESS, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "region Intersects launch failed");
        stats->kernel_launches = add(stats->kernel_launches, request->row_count ? 3 : 1);
        if (request->row_count) {
            launched(cudaMemsetAsync(result->validity, 1, request->row_count,
                                     static_cast<cudaStream_t>(c->stream)),
                     "region Intersects validity initialization failed");
        }

        cugeo_geometry_cuda_region_intersects_control host{};
        download(c, &host, control, sizeof(host));
        drain.retire();
        stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
        stats->scalar_reads = add(stats->scalar_reads, 1);
        if (host.error != CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK) region_filter_error(host);

        result->length = request->row_count;
        result->all_valid = true;
        stats->candidate_pairs = host.processed_rows;
        stats->refinement_pairs = host.refinement_rows;
        stats->matched_pairs = host.selected_rows;
        stats->output_count = result->length;
        stats->retained_bytes = result->buffer->bytes;
        stats->scratch_bytes = control_buffer.bytes;
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&control_buffer});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
