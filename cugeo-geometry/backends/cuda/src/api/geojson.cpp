// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_geojson_device(cugeo_geometry_cuda_context* c, const cugeo_geometry_cuda_cuda_geojson_column_desc* input,
                                                             cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
                                                             cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(c && out, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing context or geometry output");
        descriptor(input);
        stats_init(stats);
        require(!(input->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_GEOJSON_OFFSETS_INT64 | CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL |
                                           CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS)) &&
                    !input->reserved0 && !input->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown GeoJSON column flags or reserved field");
        require(input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID ||
                    input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unsupported GeoJSON validity encoding");
        require(c->provider->geometry_decode_geojson, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider GeoJSON decode unavailable");
        // The provider chooses the layout; the handle's kind and the
        // executable gate are set exactly as WKB and WKT decode set them.
        auto geometry = std::make_unique<cugeo_geometry_cuda_geometry>(c, CUGEO_GEOMETRY_CUDA_POINT, input->rows);
        cugeo_geometry_cuda_stats s = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->geometry_decode_geojson(c->state, input, &geometry->state, &s, d);
            if (!status) {
                cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                status = c->provider->geometry_info(c->state, geometry->state, &info, d);
                if (!status) {
                    geometry->geometry_kind = info.kind;
                    geometry->executable =
                        !(info.family_mask & (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
                }
            }
        }
        stats_copy(stats, s);
        if (status) return status;
        *out = geometry.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geojson_frame_device(cugeo_geometry_cuda_context* c, const cugeo_geometry_cuda_cuda_geojson_frame_desc* input,
                                                   cugeo_geometry_cuda_geojson_frame_report* report, cugeo_geometry_cuda_stats* stats,
                                                   cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(c && report, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing context or GeoJSON frame report");
        // The report is cleared before any other check, so every failure
        // below leaves it zeroed rather than stale.
        output_descriptor(report);
        const auto size = report->struct_size;
        *report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geojson_frame_report);
        report->struct_size = size;
        report->error_feature = UINT64_MAX;
        descriptor(input);
        stats_init(stats);
        require(!input->flags && !input->reserved0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown GeoJSON frame flags or reserved field");
        require(input->mode == CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION || input->mode == CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unsupported GeoJSON frame mode");
        require(c->provider->geojson_frame, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider GeoJSON framing unavailable");
        cugeo_geometry_cuda_stats s = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->geojson_frame(c->state, input, report, &s, d);
        }
        stats_copy(stats, s);
        return status;
    });
}
