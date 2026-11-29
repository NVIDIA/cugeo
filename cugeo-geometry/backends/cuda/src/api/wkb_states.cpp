// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the public boundary of cugeo_geometry_cuda_geometry_wkb_states_device (descriptor
// checks, report reset, provider dispatch).
// Does not own: column validation, the scan or failure reporting
// (providers/wkb_states.cpp).
#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_wkb_states_device(cugeo_geometry_cuda_context* context,
                                                         const cugeo_geometry_cuda_cuda_wkb_column_desc* column,
                                                         const cugeo_geometry_cuda_cuda_wkb_states_desc* out,
                                                         cugeo_geometry_cuda_stats* stats,
                                                         cugeo_geometry_cuda_diagnostic* diagnostic) {
    return boundary(diagnostic, [&]() -> cugeo_geometry_cuda_status {
        require(context != nullptr, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing context");
        descriptor(column);
        descriptor(out);
        stats_init(stats);
        // Cleared first, so every failure below leaves it zeroed, not stale.
        if (auto* report = column->report) {
            output_descriptor(report);
            const auto size = report->struct_size;
            *report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
            report->struct_size = size;
        }
        require(!(column->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 | CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY |
                                            CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID | CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID | CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX |
                                            CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED |
                                            CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID)) &&
                    !column->reserved0 && !out->flags && !out->reserved0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown WKB column flags or reserved field");
        wkb_srid_flags(column->flags, column->identity.srid_mode);
        require(!(column->flags & CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX), CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "WKB row states read binary WKB, not hexadecimal text");
        require(column->kind == CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "WKB row states read every family: the kind must be CUGEO_GEOMETRY_CUDA_ANY");
        require(column->validity_encoding == CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID ||
                    column->validity_encoding == CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unsupported WKB validity encoding");
        require(context->provider->geometry_wkb_states != nullptr, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider WKB row states unavailable");
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status = context->provider->geometry_wkb_states(context->state, column, out, &local,
                                                            diagnostic);
        }
        stats_copy(stats, local);
        return status;
    });
}
