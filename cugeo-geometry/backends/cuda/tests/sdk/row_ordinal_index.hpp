// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Indexes keyed by row ordinal (CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS) for tests whose
// subject is not the group key: every prepare checks the api.h contract that
// the index's key version is the geometry's identity, and a mismatch ends the
// test process with a failure.

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/api.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace row_ordinal_index {

// The descriptor keying each of `rows` rows by its row ordinal.
inline cugeo_geometry_cuda_group_keys keys(uint64_t rows) {
    cugeo_geometry_cuda_group_keys out = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);
    out.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    out.rows = rows;
    return out;
}

// Fails the test unless `index`'s key version is `geometry`'s identity.
inline void check_version(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_index* index) {
    cugeo_geometry_cuda_geometry_info geometry_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_index_info index_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_index_info);
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    if (cugeo_geometry_cuda_geometry_get_info(context, geometry, &geometry_info, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS ||
        cugeo_geometry_cuda_index_get_info(index, &index_info, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        std::fprintf(stderr, "row-ordinal index: info query failed: %s\n", diagnostic.message);
        std::exit(EXIT_FAILURE);
    }
    if (index_info.key_version_hi != geometry_info.identity.hi ||
        index_info.key_version_lo != geometry_info.identity.lo) {
        std::fprintf(stderr, "row-ordinal index: key version is not the geometry's identity\n");
        std::exit(EXIT_FAILURE);
    }
}

inline uint64_t rows_of(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry) {
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    if (cugeo_geometry_cuda_geometry_get_info(context, geometry, &info, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        std::fprintf(stderr, "row-ordinal index: geometry info failed: %s\n", diagnostic.message);
        std::exit(EXIT_FAILURE);
    }
    return info.rows;
}

// cugeo_geometry_cuda_index_prepare over every row of `geometry`, keyed by row ordinal.
inline cugeo_geometry_cuda_status prepare(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_index** out,
                            cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
    const auto group_keys = keys(rows_of(context, geometry));
    const auto status = cugeo_geometry_cuda_index_prepare(context, geometry, &group_keys, out, stats, diagnostic);
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) check_version(context, geometry, *out);
    return status;
}

// cugeo_geometry_cuda_index_prepare_selected over `selection`'s rows of `geometry`, keyed by
// the original row ordinal.
inline cugeo_geometry_cuda_status prepare_selected(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
                                     cugeo_geometry_cuda_result* selection, cugeo_geometry_cuda_index** out,
                                     cugeo_geometry_cuda_selected_index_telemetry* telemetry, cugeo_geometry_cuda_stats* stats,
                                     cugeo_geometry_cuda_diagnostic* diagnostic) {
    const auto group_keys = keys(rows_of(context, geometry));
    const auto status = cugeo_geometry_cuda_index_prepare_selected(context, geometry, selection, &group_keys, out,
                                                     telemetry, stats, diagnostic);
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) check_version(context, geometry, *out);
    return status;
}

// cugeo::geometry::cuda::prepare over every row of `regions`, keyed by row ordinal.
inline cugeo::geometry::cuda::index prepare(const cugeo::geometry::cuda::context& context,
                                   const cugeo::geometry::cuda::geometry& regions) {
    auto out = cugeo::geometry::cuda::prepare(context, regions, keys(rows_of(context.get(), regions.get())));
    check_version(context.get(), regions.get(), out.get());
    return out;
}

}  // namespace row_ordinal_index
