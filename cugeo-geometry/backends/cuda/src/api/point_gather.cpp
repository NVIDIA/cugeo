// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_gather_point_coordinates_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    const cugeo_geometry_cuda_cuda_row_selection_desc* selection, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        owner(context, points);
        descriptor(selection);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point coordinate gather output");
        require(!selection->flags && !selection->reserved0 &&
                    !selection->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown point coordinate gather flags or reserved field");
        require(operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "point coordinate gather requires Point geometry");
        require(context->provider->gather_point_coordinates_device,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device point coordinate gather");

        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->gather_point_coordinates_device(
                context->state, points->state, selection, &result->state,
                &local, diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
