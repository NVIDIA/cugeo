// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDF_MEMBER_BUCKET_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_MEMBER_BUCKET_HD
#endif

// Spill bucket of a member label among 2^bucket_bits buckets: the top bits of
// a Fibonacci hash, so labels that cluster in value (heavy customers with
// adjacent labels, for example) spread over buckets.
inline CUGEO_GEOMETRY_CUDF_MEMBER_BUCKET_HD std::uint32_t grouped_point_member_bucket(
    std::int32_t label, std::uint32_t bucket_bits) noexcept
{
  return bucket_bits == 0
             ? 0U
             : static_cast<std::uint32_t>(
                   (static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(label)) *
                    0x9E3779B97F4A7C15ULL) >>
                   (64U - bucket_bits));
}

// Orders member rows by grouped_point_member_bucket(label, bucket_bits).
// `order` receives the stable row permutation and `bucket_offsets`
// (2^bucket_bits + 1 entries) the first ordered row of every bucket. Scratch
// is caller-owned and sized by query_grouped_point_member_bucket_scratch.
// Rows must fit INT32 and bucket_bits must not exceed 16.
cugeo_geometry_cudf_status query_grouped_point_member_bucket_scratch(
    std::uint64_t rows, std::uint32_t bucket_bits,
    std::uint64_t* bytes) noexcept;
cugeo_geometry_cudf_status launch_grouped_point_member_bucket_order(
    std::int32_t const* labels, std::uint64_t rows, std::uint32_t bucket_bits,
    void* scratch, std::uint64_t scratch_bytes, std::int32_t* order,
    std::uint64_t* bucket_offsets, CUstream stream) noexcept;

}
