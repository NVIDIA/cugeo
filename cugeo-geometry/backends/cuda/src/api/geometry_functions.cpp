// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundaries of cugeo_geometry_cuda_geometry_measure_device,
// cugeo_geometry_cuda_geometry_derive_device, cugeo_geometry_cuda_geometry_overlay_device,
// cugeo_geometry_cuda_geometry_make_valid_device, cugeo_geometry_cuda_geometry_collection_extract_device
// and cugeo_geometry_cuda_geometry_union_groups_device (descriptor and ownership checks,
// provider dispatch, handle publication).
// Does not own: span, stream, identity and parameter validation or the device
// passes (providers/geometry_functions.cpp, providers/geometry_overlay.cpp,
// providers/geometry_make_valid.cpp, providers/geometry_collection_extract.cpp,
// providers/geometry_union_groups.cpp).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_measure_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
    const cugeo_geometry_cuda_cuda_geometry_measure_desc* request, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && geometry, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context or measured geometry");
        descriptor(request);
        stats_init(stats);
        require(!request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero geometry measure reserved field");
        require(!request->flags || (request->flags == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES &&
                                    request->measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geometry measure flags the measure does not admit");
        // Every family is measured and derived row by row (MultiPoint and
        // MultiLineString included).
        owner(context, static_cast<Resource*>(geometry));
        require(context->provider->geometry_measure_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device geometry measures");
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_measure_device(context->state, geometry->state,
                                                                request, &local, diagnostic);
        }
        stats_copy(stats, local);
        return status;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_derive_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
    const cugeo_geometry_cuda_cuda_geometry_derive_desc* request, cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && geometry && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, input geometry or derived geometry output");
        descriptor(request);
        stats_init(stats);
        require((request->flags == 0 ||
                 (request->flags == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS &&
                  request->operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND) ||
                 (request->flags == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL &&
                  request->operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID)) &&
                    !request->reserved0 && !request->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown geometry derivation flags or reserved field");
        // Every family is measured and derived row by row (MultiPoint and
        // MultiLineString included).
        owner(context, static_cast<Resource*>(geometry));
        require(context->provider->geometry_derive_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device geometry derivations");
        const auto kind =
            request->operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        auto derived = std::make_unique<cugeo_geometry_cuda_geometry>(context, kind, geometry->rows);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_derive_device(
                context->state, geometry->state, request, &derived->state, &local, diagnostic);
            if (!status && request->operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY) {
                cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                status = context->provider->geometry_info(context->state, derived->state, &info,
                                                          diagnostic);
                if (!status) {
                    derived->geometry_kind = info.kind;
                    derived->operand_kind = cugeo_geometry_cuda_geometry_operand_kind(info.kind, info.family_mask);
                }
            }
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = derived.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_overlay_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_geometry_overlay_desc* request, cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && left && right && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, operand geometry or overlay output");
        descriptor(request);
        stats_init(stats);
        require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown geometry overlay flags or reserved field");
        for (const auto word : request->reserved)
            require(!word, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero geometry overlay reserved field");
        owner(context, static_cast<Resource*>(left));
        owner(context, static_cast<Resource*>(right));
        require(context->provider->geometry_overlay_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device geometry overlays");
        auto overlaid = std::make_unique<cugeo_geometry_cuda_geometry>(context, CUGEO_GEOMETRY_CUDA_REGION, request->count);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_overlay_device(
                context->state, left->state, right->state, request, &overlaid->state, stats ? &local : nullptr,
                diagnostic);
            // A result with lines or points is WKB storage.
            if (!status) {
                cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                status = context->provider->geometry_info(context->state, overlaid->state, &info,
                                                          diagnostic);
                if (!status) {
                    overlaid->geometry_kind = info.kind;
                    overlaid->operand_kind = info.kind == CUGEO_GEOMETRY_CUDA_WKB
                        ? cugeo_geometry_cuda_geometry_operand_kind(info.kind, info.family_mask)
                        : info.kind;
                }
            }
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = overlaid.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_make_valid_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* input,
    const cugeo_geometry_cuda_cuda_geometry_make_valid_desc* request, cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && input && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, input geometry or repaired geometry output");
        descriptor(request);
        stats_init(stats);
        require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown make valid flags or reserved field");
        for (const auto word : request->reserved)
            require(!word, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero make valid reserved field");
        owner(context, static_cast<Resource*>(input));
        require(context->provider->geometry_make_valid_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device make valid");
        auto repaired = std::make_unique<cugeo_geometry_cuda_geometry>(context, CUGEO_GEOMETRY_CUDA_WKB, request->count);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_make_valid_device(
                context->state, input->state, request, &repaired->state, &local, diagnostic);
            if (!status) {
                cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                status = context->provider->geometry_info(context->state, repaired->state, &info,
                                                          diagnostic);
                if (!status)
                    repaired->operand_kind = cugeo_geometry_cuda_geometry_operand_kind(info.kind, info.family_mask);
            }
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = repaired.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_collection_extract_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* input,
    const cugeo_geometry_cuda_cuda_geometry_collection_extract_desc* request, cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && input && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, input geometry or extracted geometry output");
        descriptor(request);
        stats_init(stats);
        require(request->family >= 1 && request->family <= 3, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "collection extract family must be 1 (Point), 2 (LineString) or 3 (Polygon)");
        require(!request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero collection extract reserved field");
        for (const auto word : request->reserved)
            require(!word, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero collection extract reserved field");
        same_owner(context, static_cast<Resource*>(input));
        require(context->provider->geometry_collection_extract_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement device collection extract");
        auto extracted = std::make_unique<cugeo_geometry_cuda_geometry>(context, CUGEO_GEOMETRY_CUDA_WKB, request->count);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_collection_extract_device(
                context->state, input->state, request, &extracted->state, &local, diagnostic);
            if (!status) {
                extracted->pending=true;
                extracted->inspect_pending=true;
                extracted->operand_kind=request->family==3 ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_ANY;
                retain(input);
                std::shared_ptr<Resource> keep(input,[](Resource* p) { cugeo_geometry_cuda_geometry_release(static_cast<cugeo_geometry_cuda_geometry*>(p)); });
                extracted->inputs.push_back(std::move(keep));
            }
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = extracted.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_union_groups_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* members,
    const cugeo_geometry_cuda_cuda_geometry_union_groups_desc* request, cugeo_geometry_cuda_geometry** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context && members && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing context, member geometry or grouped union output");
        descriptor(request);
        stats_init(stats);
        require(!request->flags && !request->reserved0 && !request->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown grouped union flags or reserved field");
        for (const auto word : request->reserved)
            require(!word, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero grouped union reserved field");
        owner(context, static_cast<Resource*>(members));
        require(operation_kind(members, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "a grouped union reads region geometry");
        require(context->provider->geometry_union_groups_device, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement grouped geometry unions");
        auto united = std::make_unique<cugeo_geometry_cuda_geometry>(context, CUGEO_GEOMETRY_CUDA_REGION, request->group_count);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_union_groups_device(
                context->state, members->state, request, &united->state, &local, diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = united.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
