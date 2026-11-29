// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_geometry_to_geography_device (descriptor,
// ownership and kind checks, the zero-row relabel, provider dispatch and
// handle publication with its operand gates).
// Does not own: the stream-ordered copy and its Geography normalization
// (providers/geometry_relabel.cpp).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_to_geography_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* input,
    const cugeo_geometry_cuda_cuda_geometry_relabel_desc* request, cugeo_geometry_cuda_geometry** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && input && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing geography construction operand");
        descriptor(request);
        stats_init(stats);
        require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown geography construction flags or reserved field");
        owner(context, static_cast<Resource*>(input));
        require(input->geometry_kind == CUGEO_GEOMETRY_CUDA_POINT || input->geometry_kind == CUGEO_GEOMETRY_CUDA_REGION ||
                    input->geometry_kind == CUGEO_GEOMETRY_CUDA_WKB,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "geography construction requires Point, Region or WKB storage");
        if (input->rows == 0)
            return cugeo_geometry_cuda_geometry_relabel_device(context, input, request, out, stats, diagnostic);
        require(context->provider->geometry_to_geography_device && context->provider->geometry_info,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider does not implement device geography construction");
        auto geography = std::make_unique<cugeo_geometry_cuda_geometry>(context, input->geometry_kind, input->rows);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_to_geography_device(
                context->state, input->state, request, &geography->state, &local, diagnostic);
            if (!status) status = publish_operand_gates(context, geography.get(), diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = geography.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
