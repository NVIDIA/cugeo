// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Bit flags OR-ed into the caller-owned, caller-zeroed error word.
inline constexpr std::uint32_t kIntervalAverageInvalidCount = 1U;
inline constexpr std::uint32_t kIntervalAverageOverflow = 2U;
inline constexpr std::uint32_t kIntervalAverageDurationRange = 4U;

// Finalizes PostgreSQL interval AVG for every group on the device through the
// shared interval_average_core.hpp authority (bit-identical to the host
// finalize_interval_average + interval_total_microseconds pair). Inputs are
// the exact Decimal128(scale 0) microsecond and whole-day sums and the INT64
// non-NULL count per group. Outputs are Duration(us) payloads (zero for NULL
// or failed rows, so the column is fully defined) and a Bool8 validity byte.
// Nothing is synchronized; the caller reads `errors` after its own fence.
// A launch error already pending on the calling thread is reported before
// any enqueue and left in place for its owner.
cugeo_geometry_cudf_status launch_interval_average_finalize(
    __int128_t const* microsecond_sums, __int128_t const* whole_day_sums,
    std::int64_t const* counts, std::uint64_t rows,
    std::int64_t* microseconds, bool* valid, std::uint32_t* errors,
    CUstream stream) noexcept;

}
