// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_geometry_fill_device (descriptor and
// kind checks, provider dispatch, the executable gate, handle publication).
// Does not own: shape validation, allocation, the fill or GPU validation
// (providers/geometry_fill.cpp).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_fill_device(cugeo_geometry_cuda_context* context,
                                                   const cugeo_geometry_cuda_cuda_geometry_desc* shape,
                                                   cugeo_geometry_cuda_geometry_fill_fn fill, void* fill_state,
                                                   cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
                                                   cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && out && fill, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, geometry output or fill");
        descriptor(shape);
        require(shape->geometry.struct_size == sizeof(cugeo_geometry_cuda_geometry_desc), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "embedded geometry descriptor requires exact size");
        descriptor(&shape->geometry);
        stats_init(stats);
        require(!shape->flags &&
                    !(shape->geometry.flags & ~CUGEO_GEOMETRY_CUDA_GEOMETRY_STORAGE_EXPLICIT_SRID) &&
                    (!shape->geometry.flags || shape->geometry.kind == CUGEO_GEOMETRY_CUDA_WKB),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown device geometry flags or non-WKB SRID policy");
        require(shape->geometry.kind == CUGEO_GEOMETRY_CUDA_POINT || shape->geometry.kind == CUGEO_GEOMETRY_CUDA_REGION ||
                    shape->geometry.kind == CUGEO_GEOMETRY_CUDA_WKB,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported geometry kind");
        require(context->provider->geometry_fill && context->provider->geometry_info,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider does not implement geometry fill");
        auto geometry = std::make_unique<cugeo_geometry_cuda_geometry>(context, shape->geometry.kind,
                                                         shape->geometry.rows);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_fill(context->state, shape, fill, fill_state,
                                                      &geometry->state, &local, diagnostic);
            if (!status) status = publish_operand_gates(context, geometry.get(), diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = geometry.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
