// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_selected_region_pairs_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    cugeo_geometry_cuda_operation operation, const cugeo_geometry_cuda_cuda_region_pair_selection_desc* selection,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        owner(context, static_cast<Resource*>(left));
        owner(context, static_cast<Resource*>(right));
        descriptor(selection); stats_init(stats);
        require(out && !selection->flags && !selection->reserved0 && !selection->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid region selection output/flags/reserved");
        require((operation == CUGEO_GEOMETRY_CUDA_INTERSECTS &&
                     (left->geometry_kind == CUGEO_GEOMETRY_CUDA_POINT || left->geometry_kind == CUGEO_GEOMETRY_CUDA_REGION) &&
                     (right->geometry_kind == CUGEO_GEOMETRY_CUDA_POINT || right->geometry_kind == CUGEO_GEOMETRY_CUDA_REGION)) ||
                    (operation == CUGEO_GEOMETRY_CUDA_CONTAINS && left->geometry_kind == CUGEO_GEOMETRY_CUDA_REGION &&
                     right->geometry_kind == CUGEO_GEOMETRY_CUDA_REGION),
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "selected Region predicate or layout is unsupported");
        require(context->provider->evaluate_selected_region_pairs_device,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider lacks selected Region predicates");
        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->evaluate_selected_region_pairs_device(
                context->state, left->state, right->state, operation, selection,
                &result->state, stats ? &local : nullptr, diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
