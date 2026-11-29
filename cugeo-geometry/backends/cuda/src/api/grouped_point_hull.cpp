// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc* groups, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        owner(context, points);
        descriptor(groups);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing grouped Point hull-area output");
        require(!groups->flags && !groups->reserved0 && !groups->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown grouped Point hull-area flags or reserved field");
        require(operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "grouped Point hull area requires Point geometry");
        require(context->provider->grouped_point_hull_areas_device,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement grouped Point hull area");

        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->grouped_point_hull_areas_device(
                context->state, points->state, groups, &result->state, &local,
                diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_select_grouped_point_hull_vertices_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc* groups, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        owner(context, points);
        descriptor(groups);
        stats_init(stats);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing grouped Point hull vertex output");
        require(!groups->flags && !groups->reserved0 && !groups->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown grouped Point hull vertex flags or reserved field");
        require(operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "grouped Point hull vertex selection requires Point geometry");
        require(context->provider->grouped_point_hull_vertices_device,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement grouped Point hull vertex selection");

        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->grouped_point_hull_vertices_device(
                context->state, points->state, groups, &result->state, &local,
                diagnostic);
        }
        stats_copy(stats, local);
        if (status) return status;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_grouped_point_hull_areas_host(
    cugeo_geometry_cuda_result* result, double* areas, uint8_t* validity, uint64_t capacity,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(result, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing result");
        require(result->provider->result_copy, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement grouped Point hull-area host export");
        std::lock_guard<std::mutex> lock(result->owner->mutex);
        return result->provider->result_copy(
            result->owner->state, result->state,
            CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS, areas, validity, nullptr,
            capacity, diagnostic);
    });
}

extern "C" cugeo_geometry_cuda_status
cugeo_geometry_cuda_result_borrow_grouped_point_hull_areas_device(
    cugeo_geometry_cuda_result* result, CUstream consumer,
    cugeo_geometry_cuda_cuda_grouped_point_hull_area_result_view* view,
    cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(result && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing result or lease output");
        descriptor(view);
        require(!view->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "nonzero reserved field");

        auto lease = std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        cugeo_geometry_cuda_cuda_result_view internal = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
            status = result->provider->result_info(
                result->owner->state, result->state, &info, diagnostic);
            if (!status) {
                require(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                        "result does not contain grouped Point hull areas");
                status = lease->borrow([&](void** private_lease) {
                    return result->provider->result_borrow(
                        result->owner->state, result->state, consumer,
                        &internal, private_lease, diagnostic);
                });
            }
        }
        if (status) return status;
        view->kind = internal.kind;
        view->provider = internal.provider;
        view->capacity = internal.capacity;
        view->length = internal.length;
        view->areas = static_cast<const double*>(internal.values);
        view->validity = internal.validity;
        view->cuda_context = internal.cuda_context;
        view->device_ordinal = internal.device_ordinal;
        *out = lease.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
