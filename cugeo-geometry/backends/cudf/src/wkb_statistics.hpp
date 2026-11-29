// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Statistics bound well-formed WKB families and axes; coverage does not prove row validity.

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace cudf::io::parquet {
struct FileMetaData;
}

namespace cugeo::geometry::cudf::detail {

// The families and axes of every well-formed WKB header (either byte
// order; ISO 2D/Z/M/ZM type codes and EWKB flag combinations) that a value v
// with min <= v <= max (unsigned lexicographic byte order, the Parquet
// TYPE_ORDER of BYTE_ARRAY) can start with. A value starting with any other
// five bytes is malformed WKB, which every decode rejects whatever its
// family, so such headers bound nothing. Both masks are 0 when no header fits.
struct WkbHeaderFacts final {
  std::uint32_t family_mask{};
  // Bits 0..3: XY, XYZ, XYM, XYZM.
  std::uint32_t axes_mask{};
};

[[nodiscard]] WkbHeaderFacts wkb_headers_between(
    std::span<std::uint8_t const> min, std::span<std::uint8_t const> max) noexcept;

struct WkbStatistics final {
  // Union of the families and axes bounded by every covered row group.
  WkbHeaderFacts bounds{};
  // CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_*.
  std::uint32_t coverage{};
};

// Folds the row-group statistics of top-level column `name` over every file
// of a dataset. A row group is covered when its chunk has TYPE_ORDER
// min_value/max_value statistics, or when every value is NULL; coverage is
// COMPLETE when every row group is covered, PARTIAL when some are, NONE
// otherwise.
[[nodiscard]] WkbStatistics wkb_statistics(
    std::vector<::cudf::io::parquet::FileMetaData> const& footers,
    std::string_view name);

}
