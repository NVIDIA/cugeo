// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "request_metadata.hpp"

namespace {
void point_region_classification_metadata(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_cuda_point_region_classification_desc* request) {
    descriptor(request);
    require(!request->flags && !request->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown point-region classification flags or reserved field");
    require(request->spatial.struct_size == sizeof(request->spatial),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "embedded prepared request requires exact structure size");
    // Topology only: the embedded request must carry an inactive radius.
    prepared_metadata(context, points, index, &request->spatial, false, false,
                      false);
    require(request->spatial.operand_order == CUGEO_GEOMETRY_CUDA_POINT_REGION &&
                request->spatial.consumer == CUGEO_GEOMETRY_CUDA_COUNT_ROWS,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "classification requires Point-to-Region CountRows spatial metadata");
    require(context->provider->classify_prepared_point_regions,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement prepared point-region classification");
}
}  // namespace

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_classify_prepared_point_regions_device(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_cuda_point_region_classification_desc* request,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        point_region_classification_metadata(context, points, index, request);
        require(out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-region classification output");
        if (telemetry) output_descriptor(telemetry);
        stats_init(stats);
        auto result = std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_point_region_reduction_telemetry local_telemetry =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_reduction_telemetry);
        cugeo_geometry_cuda_stats local_stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->classify_prepared_point_regions(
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

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
    cugeo_geometry_cuda_result* result, CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_classification_result_view* view,
    cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out = nullptr;
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(result && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing result or lease output");
        descriptor(view);
        require(!view->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "nonzero reserved field");
        require(result->provider->result_borrow_point_region_classifications,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement point-region classification device export");
        auto lease = std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        cugeo_geometry_cuda_cuda_point_region_classification_result_view internal =
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(
                cugeo_geometry_cuda_cuda_point_region_classification_result_view);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            cugeo_geometry_cuda_result_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
            status = result->provider->result_info(
                result->owner->state, result->state, &info, diagnostic);
            if (!status) {
                require(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS,
                        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                        "result does not contain point-region classifications");
                status = lease->borrow([&](void** private_lease) {
                    return result->provider
                        ->result_borrow_point_region_classifications(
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
                    internal.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS &&
                    internal.provider == result->provider->provider &&
                    internal.point_count == info.length &&
                    internal.multi_point_count <= internal.point_count &&
                    internal.multi_match_count >= 2 * internal.multi_point_count &&
                    internal.cuda_context == expected_context &&
                    internal.device_ordinal == expected_device &&
                    !internal.reserved0;
                const bool pointers =
                    (!internal.point_count ||
                     (internal.match_counts && internal.first_regions)) &&
                    (!internal.multi_point_count ||
                     (internal.multi_points && internal.multi_offsets &&
                      internal.multi_regions));
                bool reserved = true;
                for (const auto word : internal.reserved) reserved &= !word;
                if (!shape || !pointers || !reserved) {
                    lease->retire_unpublished();
                    require(false, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "provider point-region classification result-view ABI");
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
