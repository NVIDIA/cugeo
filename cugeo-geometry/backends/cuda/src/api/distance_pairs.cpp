// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_measure_distance_pairs_device (descriptor
// and ownership checks, provider dispatch).
// Does not own: span, stream, identity and error validation or the device pass
// (providers/distance_pairs.cpp, device/distance_pairs.cu).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_measure_distance_pairs_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_distance_pairs_desc* request, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && left && right, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context or distance operand geometry");
        descriptor(request);
        stats_init(stats);
        require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown distance pair flags or reserved field");
        require(request->distance_mode <= CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown distance mode");
        owner(context, static_cast<Resource*>(left));
        owner(context, static_cast<Resource*>(right));
        require(context->provider->measure_distance_pairs_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device distance pairs");
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->measure_distance_pairs_device(
                context->state, left->state, right->state, request, &local, diagnostic);
        }
        stats_copy(stats, local);
        return status;
    });
}
