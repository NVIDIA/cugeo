// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"

#include <cstdint>
#include <limits>
#include <string>

namespace cugeo::geometry::cudf::detail {

// Largest exact SQL COUNT/Int64 value a count may produce.
inline constexpr std::uint64_t kMaximumSignedCount =
    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

// A COUNT result above INT64_MAX: PostgreSQL's "bigint out of range"
// (22003), CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE. The total is the same however the
// input is partitioned, so this is never a resource refusal.
[[noreturn]] inline void throw_count_out_of_range(char const* subject)
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
                    std::string{"bigint out of range: "} + subject);
}

// `count` as the PostgreSQL Int64 COUNT result it must be.
[[nodiscard]] inline std::int64_t signed_count(std::uint64_t count, char const* subject)
{
  if (count > kMaximumSignedCount) throw_count_out_of_range(subject);
  return static_cast<std::int64_t>(count);
}

// Merges one input chunk's exact count into a running total that must stay
// representable as a PostgreSQL Int64 count. Every streamed merge of COUNT
// state goes through this check, so a merge fails closed with
// CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE instead of wrapping.
[[nodiscard]] inline std::uint64_t checked_signed_count_merge(
    std::uint64_t total, std::uint64_t chunk, char const* subject)
{
  if (total > kMaximumSignedCount || chunk > kMaximumSignedCount - total) {
    throw_count_out_of_range(subject);
  }
  return total + chunk;
}

}
