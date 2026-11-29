// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_statistics.hpp"

#include "cugeo/geometry/cudf/api.h"

#include <cudf/io/parquet_schema.hpp>

#include <algorithm>
#include <array>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::size_t kHeaderBytes = 5;

// The 40-bit integer of the first min(5, size) bytes of `bytes`, padded with
// zero bytes: byte-wise order of 5-byte prefixes is integer order.
std::uint64_t prefix_value(std::span<std::uint8_t const> bytes) noexcept {
  std::uint64_t value{};
  for (std::size_t index = 0; index < kHeaderBytes; ++index) {
    value = (value << 8) | (index < bytes.size() ? bytes[index] : 0u);
  }
  return value;
}

std::uint64_t header_value(std::uint8_t order, std::uint32_t type) noexcept {
  std::uint64_t value = order;
  for (std::size_t index = 0; index < 4; ++index) {
    auto const shift = order == 1 ? 8 * index : 8 * (3 - index);
    value = (value << 8) | ((type >> shift) & 0xffu);
  }
  return value;
}

struct Header final {
  std::uint64_t value;
  std::uint32_t family;
  std::uint32_t axes;
};

// Every well-formed WKB header: both byte orders, the seven OGC families,
// ISO 2D/Z/M/ZM codes and the EWKB Z/M/SRID flag combinations.
std::vector<Header> well_formed_headers() {
  constexpr std::array<std::uint32_t, 7> families{
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT,        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
      CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,      CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
      CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
      CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION};
  std::vector<Header> headers;
  for (std::uint8_t order = 0; order <= 1; ++order) {
    for (std::uint32_t code = 1; code <= families.size(); ++code) {
      auto const family = families[code - 1];
      for (std::uint32_t iso = 0; iso <= 3000; iso += 1000)
        headers.push_back({header_value(order, code + iso), family, 1u << (iso / 1000)});
      for (std::uint32_t flags = 1; flags < 8; ++flags) {
        auto const type = code | ((flags & 1u) << 31) | ((flags & 2u) << 29) |
                          ((flags & 4u) << 27);
        headers.push_back({header_value(order, type), family, 1u << (flags & 3u)});
      }
    }
  }
  return headers;
}

}

WkbHeaderFacts wkb_headers_between(std::span<std::uint8_t const> min,
                                   std::span<std::uint8_t const> max) noexcept {
  // A value v with prefix h (5 bytes) satisfies min <= v iff min's first
  // min(5, |min|) bytes are <= h's (v may extend h with any bytes), and
  // v <= max for the smallest such v (h itself) iff h <= max: when max is
  // shorter than 5 bytes, h <= max iff h < max padded with zeros.
  if (max.empty()) return {};
  auto const low = prefix_value(min);
  auto const max_prefix = prefix_value(max);
  if (max.size() < kHeaderBytes && max_prefix == 0) return {};
  auto const high = max.size() >= kHeaderBytes ? max_prefix : max_prefix - 1;
  static auto const headers = well_formed_headers();
  WkbHeaderFacts result;
  for (auto const& header : headers) {
    if (header.value >= low && header.value <= high) {
      result.family_mask |= header.family;
      result.axes_mask |= header.axes;
    }
  }
  return result;
}

WkbStatistics wkb_statistics(
    std::vector<::cudf::io::parquet::FileMetaData> const& footers,
    std::string_view name) {
  WkbStatistics result;
  std::uint64_t row_groups{};
  std::uint64_t covered{};
  for (auto const& footer : footers) {
    for (auto const& group : footer.row_groups) {
      ++row_groups;
      auto const chunk = std::find_if(
          group.columns.begin(), group.columns.end(), [&](auto const& column) {
            auto const& path = column.meta_data.path_in_schema;
            return path.size() == 1 && path.front() == name;
          });
      if (chunk == group.columns.end()) continue;
      auto const leaf = static_cast<std::size_t>(chunk - group.columns.begin());
      auto const& meta = chunk->meta_data;
      auto const& statistics = meta.statistics;
      if (meta.num_values == 0 ||
          (statistics.null_count.has_value() &&
           *statistics.null_count == meta.num_values)) {
        ++covered;
        continue;
      }
      // min_value/max_value follow the column order; only TYPE_ORDER
      // (unsigned lexicographic for BYTE_ARRAY) bounds the bytes. The
      // deprecated signed min/max are never read.
      auto const type_order =
          footer.column_orders.has_value() && leaf < footer.column_orders->size() &&
          (*footer.column_orders)[leaf].type ==
              ::cudf::io::parquet::ColumnOrder::TYPE_ORDER;
      if (meta.type != ::cudf::io::parquet::Type::BYTE_ARRAY || !type_order ||
          !statistics.min_value.has_value() || !statistics.max_value.has_value())
        continue;
      ++covered;
      auto const bound = wkb_headers_between(*statistics.min_value, *statistics.max_value);
      result.bounds.family_mask |= bound.family_mask;
      result.bounds.axes_mask |= bound.axes_mask;
    }
  }
  result.coverage = covered == 0 ? CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_NONE
                    : covered == row_groups
                        ? CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE
                        : CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_PARTIAL;
  if (row_groups == 0) result.coverage = CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE;
  return result;
}

}
