// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_geometry_gather_device (descriptor,
// ownership and kind checks, the output kind, provider dispatch, handle
// publication).
// Does not own: span, identity and row validation or the device copy
// (providers/geometry_gather.cpp, device/geometry_gather.cu).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_gather_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* const* sources,
    uint32_t source_count, const cugeo_geometry_cuda_cuda_geometry_gather_desc* selection,
    cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context or geometry gather output");
        require(sources && source_count, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry gather needs at least one source geometry");
        descriptor(selection);
        stats_init(stats);
        require(cugeo_geometry_cuda_gather_flags_admitted(
                    selection, CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT | CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown geometry gather flags or reserved field");
        const bool region_layout = selection->flags & CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
        const bool point_layout = selection->flags & CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
        require(!(region_layout && point_layout), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry gather asks for both the region and the Point layout");
        std::vector<void*> states(source_count);
        // Row copies also admit sources that prepared-operand consumers refuse.
        bool executable = true;
        bool wkb = false;
        for (uint32_t i = 0; i < source_count; ++i) {
            owner(context, static_cast<Resource*>(sources[i]));
            wkb = wkb || sources[i]->geometry_kind == CUGEO_GEOMETRY_CUDA_WKB;
        }
        require(!wkb || !selection->flags, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "WKB gather has no normalized layout promotion");
        for (uint32_t i = 0; i < source_count; ++i) {
            executable = executable && (point_layout || sources[i]->executable);
            require(wkb || region_layout || point_layout ||
                        sources[i]->geometry_kind == sources[0]->geometry_kind,
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                    "geometry gather sources mix Point and region kinds");
            states[i] = sources[i]->state;
        }
        require(context->provider->geometry_gather_device,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device geometry gather");

        auto geometry = std::make_unique<cugeo_geometry_cuda_geometry>(
            context,
            wkb            ? CUGEO_GEOMETRY_CUDA_WKB
            : region_layout ? CUGEO_GEOMETRY_CUDA_REGION
            : point_layout ? CUGEO_GEOMETRY_CUDA_POINT
                           : sources[0]->geometry_kind,
            selection->count);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_gather_device(
                context->state, states.data(), source_count, selection,
                &geometry->state, stats ? &local : nullptr, diagnostic);
            if (!status && geometry->geometry_kind == CUGEO_GEOMETRY_CUDA_WKB) {
                cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                status = context->provider->geometry_info(context->state, geometry->state, &info, diagnostic);
                if (!status) {
                    geometry->operand_kind = cugeo_geometry_cuda_geometry_operand_kind(info.kind, info.family_mask);
                    executable = !(info.family_mask & (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
                }
            }
        }
        stats_copy(stats, local);
        if (status) return status;
        geometry->executable = executable;
        *out = geometry.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
