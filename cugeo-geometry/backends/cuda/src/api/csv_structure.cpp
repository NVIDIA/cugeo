// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_csv_structure_device(cugeo_geometry_cuda_context* c, const cugeo_geometry_cuda_cuda_csv_structure_desc* input,
                                                   cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        require(c, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing context");
        descriptor(input);
        stats_init(stats);
        // The report is cleared before any other check, so every failure
        // below leaves it zeroed rather than stale.
        require(input->report, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing CSV structure report");
        output_descriptor(input->report);
        {
            auto* report = input->report;
            const auto size = report->struct_size;
            *report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_report);
            report->struct_size = size;
        }
        require(!input->flags && !input->reserved0 && !input->reserved1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown CSV structure flags or reserved field");
        const auto line = [](uint8_t b) { return b == '\n' || b == '\r'; };
        require(input->delimiter != input->quote && !line(input->delimiter) && !line(input->quote), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "CSV delimiter and quote must be distinct and not line ends");
        require(c->provider->csv_structure, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider CSV structure unavailable");
        cugeo_geometry_cuda_stats s = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status = c->provider->csv_structure(c->state, input, &s, d);
        }
        stats_copy(stats, s);
        return status;
    });
}
