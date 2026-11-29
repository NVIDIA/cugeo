// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_collect_groups_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* members,
    const cugeo_geometry_cuda_cuda_geometry_collect_groups_desc* request, cugeo_geometry_cuda_geometry** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && members && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, members or collection output");
        descriptor(request);
        stats_init(stats);
        require(!request->flags && !request->reserved0 && !request->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero collection flags or reserved field");
        for (auto word : request->reserved)
            require(!word, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero collection reserved field");
        owner(context, static_cast<Resource*>(members));
        require(context->provider->geometry_collect_groups_device,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider does not implement grouped collection");
        auto result = std::make_unique<cugeo_geometry_cuda_geometry>(context, CUGEO_GEOMETRY_CUDA_WKB, request->group_count);
        auto local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_collect_groups_device(
                context->state, members->state, request, &result->state, &local, diagnostic);
            if (!status)
                status = context->provider->geometry_info(context->state, result->state, &info,
                                                           diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        result->operand_kind = cugeo_geometry_cuda_geometry_operand_kind(info.kind, info.family_mask);
        result->executable = true;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
