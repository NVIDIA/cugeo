// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the Intersects CountRows prepared request over every point row and the
// whole prepared index, for tests that need grouped Intersects counts.
// Does not own: prepared-request validation (src/api) or other consumers.
#pragma once
#include "cugeo/geometry/cuda/api.hpp"

namespace cugeo::geometry::cuda::test {
inline cugeo_geometry_cuda_prepared_request count_rows_request(const cugeo::geometry::cuda::context& c,
                                                 const cugeo::geometry::cuda::geometry& points,
                                                 const cugeo::geometry::cuda::index& index) {
    const auto metadata = cugeo::geometry::cuda::info(index);
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_count = cugeo::geometry::cuda::info(c, points).rows;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    return request;
}
inline cugeo::geometry::cuda::result count_rows(const cugeo::geometry::cuda::context& c,
                                       const cugeo::geometry::cuda::geometry& points,
                                       const cugeo::geometry::cuda::index& index) {
    return cugeo::geometry::cuda::execute_prepared(c, points, index, count_rows_request(c, points, index));
}
inline cugeo::geometry::cuda::job submit_count_rows(const cugeo::geometry::cuda::context& c,
                                           const cugeo::geometry::cuda::geometry& points,
                                           const cugeo::geometry::cuda::index& index) {
    return cugeo::geometry::cuda::submit_prepared(c, points, index, count_rows_request(c, points, index));
}
}  // namespace cugeo::geometry::cuda::test
