// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "request_metadata.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_reduce_prepared_point_regions_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_cuda_point_region_reduction_desc* request, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        point_region_reduction_metadata(context, points, index, request);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-region reduction output");
        if (telemetry) output_descriptor(telemetry);
        stats_init(stats);
        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_point_region_reduction_telemetry local_telemetry =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_reduction_telemetry);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->reduce_prepared_point_regions(
                context->state, points->state, index->state, request, nullptr,
                &result->state, &local_telemetry, &local_stats, diagnostic);
        }
        if (telemetry) {
            const auto size = telemetry->struct_size;
            *telemetry = local_telemetry;
            telemetry->struct_size = size;
        }
        stats_copy(stats, local_stats);
        if (status) return status;
        *out = result.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_region_reductions_host(
    cugeo_geometry_cuda_result* result, uint64_t* region_rows, int64_t* values,
    uint64_t* valid_counts, uint8_t* validity, uint64_t accumulator_count,
    uint64_t region_capacity, cugeo_geometry_cuda_diagnostic* diagnostic) {
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(result, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing result");
        require(result->provider->result_copy_point_region_reductions,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement point-region reduction host export");
        std::lock_guard<std::mutex> lock(result->owner->mutex);
        return result->provider->result_copy_point_region_reductions(
            result->owner->state, result->state, region_rows, values,
            valid_counts, validity, accumulator_count, region_capacity,
            diagnostic);
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_region_reductions_device(
    cugeo_geometry_cuda_result* result, CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_reduction_result_view* view,
    cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(result && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing result or lease output");
        descriptor(view);
        require(!view->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "nonzero reserved field");
        require(result->provider->result_borrow_point_region_reductions,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement point-region reduction device export");
        auto lease = std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        cugeo_geometry_cuda_cuda_point_region_reduction_result_view internal =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_result_view);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
            status = result->provider->result_info(
                result->owner->state, result->state, &info, diagnostic);
            if (!status) {
                require(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                        "result does not contain point-region reductions");
                status = lease->borrow([&](void** private_lease) {
                    return result->provider
                        ->result_borrow_point_region_reductions(
                            result->owner->state, result->state, consumer,
                            &internal, private_lease, diagnostic);
                });
            }
            if (!status) {
                void* expected_context = nullptr;
                int32_t expected_device = -1;
                status = result->provider->context_identity(
                    result->owner->state, &expected_context, &expected_device,
                    diagnostic);
                const bool shape =
                    !status && internal.struct_size == sizeof(internal) &&
                    internal.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS &&
                    internal.provider == result->provider->provider &&
                    internal.length <= internal.capacity &&
                    internal.accumulator_count > 0 &&
                    internal.accumulator_count <=
                        CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS &&
                    internal.length <=
                        UINT64_MAX / internal.accumulator_count &&
                    internal.capacity <=
                        UINT64_MAX / internal.accumulator_count &&
                    internal.cuda_context == expected_context &&
                    internal.device_ordinal == expected_device &&
                    !internal.reserved0;
                const bool pointers =
                    (!internal.length || internal.region_rows) &&
                    (!internal.length || !internal.accumulator_count ||
                     (internal.values && internal.valid_counts &&
                      internal.validity));
                bool reserved = true;
                for (const auto word : internal.reserved) reserved &= !word;
                if (!shape || !pointers || !reserved) {
                    lease->retire_unpublished();
                    require(false, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "provider point-region reduction result-view ABI");
                }
            }
        }
        if (status) return status;
        const auto size = view->struct_size;
        *view = internal;
        view->struct_size = size;
        *out = lease.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
