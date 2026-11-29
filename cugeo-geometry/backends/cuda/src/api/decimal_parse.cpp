// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_decimal_parse_binary64_device(cugeo_geometry_cuda_context* c, const cugeo_geometry_cuda_cuda_decimal_column_desc* input,
                                                            cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(c, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing context");
        descriptor(input);
        stats_init(stats);
        // The report is cleared before any other check, so every failure
        // below leaves it zeroed rather than stale.
        if (auto* report = input->report) {
            output_descriptor(report);
            const auto size = report->struct_size;
            *report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
            report->struct_size = size;
        }
        require(!(input->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_DECIMAL_OFFSETS_INT64 | CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED)) &&
                    !input->reserved0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown decimal column flags or reserved field");
        for (auto word : input->reserved) require(!word, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "nonzero decimal column reserved field");
        require(input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID ||
                    input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unsupported decimal validity encoding");
        require(c->provider->decimal_parse_binary64, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider decimal parse unavailable");
        cugeo_geometry_cuda_stats s = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->decimal_parse_binary64(c->state, input, &s, d);
        }
        stats_copy(stats, s);
        return status;
    });
}
