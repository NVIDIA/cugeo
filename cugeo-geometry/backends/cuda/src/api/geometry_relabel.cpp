// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_geometry_relabel_device (descriptor,
// ownership and pending checks, provider dispatch, handle publication with
// the input's kind, rows and executable gate).
// Does not own: span, stream and identity validation or storage binding
// (providers/geometry_relabel.cpp).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_relabel_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
    const cugeo_geometry_cuda_cuda_geometry_relabel_desc* request, cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && geometry && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, input geometry or relabeled geometry output");
        descriptor(request);
        stats_init(stats);
        require(!(request->flags & ~CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE) && !request->reserved0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown geometry relabel flags or reserved field");
        owner(context, static_cast<Resource*>(geometry));
        require(context->provider->geometry_relabel_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device geometry relabels");
        auto relabeled =
            std::make_unique<cugeo_geometry_cuda_geometry>(context, geometry->geometry_kind, geometry->rows);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_relabel_device(
                context->state, geometry->state, request, &relabeled->state, &local, diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        if (request->flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE) {
            retain(geometry);
            std::shared_ptr<Resource> keep(geometry, [](Resource* input) {
                cugeo_geometry_cuda_geometry_release(static_cast<cugeo_geometry_cuda_geometry*>(input));
            });
            relabeled->inputs.push_back(std::move(keep));
        }
        relabeled->operand_kind = geometry->operand_kind.load();
        relabeled->executable = geometry->executable;
        *out = relabeled.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
