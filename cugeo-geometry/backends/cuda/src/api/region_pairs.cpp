// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_evaluate_region_pairs_device (descriptor
// and ownership checks, provider dispatch, result publication).
// Does not own: span, stream, index and error validation or the device passes
// (providers/region_pairs.cpp, device/region_pairs.cu).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_region_pairs_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
    const cugeo_geometry_cuda_cuda_region_pairs_desc* request, cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && left && right, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context or region pair index");
        owner(context, left);
        owner(context, right);
        descriptor(request);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing region pair output");
        require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown region pair flags or reserved field");
        require(context->provider->evaluate_region_pairs_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device region pairs");
        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->evaluate_region_pairs_device(
                context->state, left->state, right->state, request, &result->state, &local,
                diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
