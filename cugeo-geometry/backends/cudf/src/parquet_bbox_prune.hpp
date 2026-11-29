// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Conservative GeoParquet row-group pruning from Parquet column-chunk
// statistics. Dependency-free so the decision rules are testable without
// libcudf; parquet_source.cpp extracts the statistics from the footers it
// parsed at open.
//
// A row group is described by four bounds taken from its column-chunk
// statistics: the minimum of the per-row lower-x leaf, the minimum of the
// per-row lower-y leaf, the maximum of the per-row upper-x leaf and the
// maximum of the per-row upper-y leaf. For a GeoParquet 1.1 covering these
// are bbox.xmin/ymin/xmax/ymax; for native point encoding they are x, y, x, y.
// Every non-empty geometry in the group then lies inside those bounds, so a
// group whose bounds are disjoint from the query envelope holds no row that
// can satisfy a predicate implying envelope intersection.
//
// Pruning is only ever a candidate reduction: the exact predicate still runs
// on the decoded geometry of every kept row. Any doubt keeps the group: a
// missing bound (no statistics, no min/max, an unknown leaf, a non-floating
// physical type, a malformed value or NaN) keeps it, and partial statistics
// (fewer than all four bounds) keep it too, as do inverted bounds (a lower
// bound above its upper bound, e.g. an all-empty group written as +inf/-inf
// or a writer that swapped the leaves), and statistics whose sort order the
// footer does not declare as the type-defined order (see bbox_stat_bytes).

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>

namespace cugeo::geometry::cudf::detail {

enum class BboxStatPhysical : std::uint8_t { Float, Double, Other };

// Decode one little-endian Parquet FLOAT/DOUBLE statistic. Returns nullopt for
// any other physical type, a wrong byte width or NaN. FLOAT bounds are widened
// outward by one float ulp (`lower` selects the direction) so a writer that
// rounded a float32 covering to nearest instead of outward stays conservative.
inline std::optional<double> decode_bbox_stat(BboxStatPhysical physical,
                                              std::span<std::uint8_t const> bytes,
                                              bool lower) noexcept {
  static_assert(std::endian::native == std::endian::little,
                "Parquet statistics are little-endian");
  if (physical == BboxStatPhysical::Double && bytes.size() == sizeof(double)) {
    double value{};
    std::memcpy(&value, bytes.data(), sizeof value);
    if (std::isnan(value)) return std::nullopt;
    return value;
  }
  if (physical == BboxStatPhysical::Float && bytes.size() == sizeof(float)) {
    float value{};
    std::memcpy(&value, bytes.data(), sizeof value);
    if (std::isnan(value)) return std::nullopt;
    auto const widened = std::nextafter(
        value, lower ? -std::numeric_limits<float>::infinity()
                     : std::numeric_limits<float>::infinity());
    return static_cast<double>(widened);
  }
  return std::nullopt;
}

// The footer's declared sort order for one leaf column's min_value/max_value
// (Parquet FileMetaData.column_orders).
enum class BboxStatOrder : std::uint8_t {
  // column_orders absent: a legacy writer. min_value/max_value are undefined
  // without a declared order, so only the deprecated min/max are used; for
  // FLOAT/DOUBLE their legacy signed comparison is the numeric order.
  Absent,
  // TypeDefinedOrder: min_value/max_value are numeric for FLOAT/DOUBLE; the
  // deprecated min/max (same numeric order for floats) are the fallback.
  TypeDefined,
  // Any other or unknown order, or a column_orders list that does not cover
  // the leaf: no statistic is trusted and the group is kept.
  Other,
};

// The order of leaf `leaf`'s min_value/max_value in `footer`, a Parquet
// FileMetaData whose column_orders has one entry per leaf in column-chunk
// order.
template <class Footer>
BboxStatOrder footer_stat_order(Footer const& footer, std::size_t leaf) noexcept {
  auto const& orders = footer.column_orders;
  if (!orders.has_value()) return BboxStatOrder::Absent;
  using Order = std::remove_cvref_t<decltype((*orders)[0])>;
  return leaf < orders->size() && (*orders)[leaf].type == Order::TYPE_ORDER
             ? BboxStatOrder::TypeDefined
             : BboxStatOrder::Other;
}

// The statistic bytes to decode for one bound, or nullopt to keep the group.
// `value` is min_value/max_value and `legacy` the deprecated min/max.
template <class Bytes>
std::optional<std::span<std::uint8_t const>> bbox_stat_bytes(
    BboxStatOrder order, std::optional<Bytes> const& value,
    std::optional<Bytes> const& legacy) noexcept {
  auto const span = [](Bytes const& bytes) {
    return std::span<std::uint8_t const>{bytes.data(), bytes.size()};
  };
  switch (order) {
    case BboxStatOrder::TypeDefined:
      if (value.has_value()) return span(*value);
      if (legacy.has_value()) return span(*legacy);
      return std::nullopt;
    case BboxStatOrder::Absent:
      if (legacy.has_value()) return span(*legacy);
      return std::nullopt;
    case BboxStatOrder::Other: return std::nullopt;
  }
  return std::nullopt;
}

// Query envelope planned by the caller. Finite, xmin <= xmax, ymin <= ymax.
struct BboxEnvelope final {
  double xmin{}, ymin{}, xmax{}, ymax{};
};

inline bool valid_bbox_envelope(BboxEnvelope const& envelope) noexcept {
  return std::isfinite(envelope.xmin) && std::isfinite(envelope.ymin) &&
         std::isfinite(envelope.xmax) && std::isfinite(envelope.ymax) &&
         envelope.xmin <= envelope.xmax && envelope.ymin <= envelope.ymax;
}

// One row group's bounds: {lower x, lower y, upper x, upper y}.
using RowGroupBboxBounds = std::array<std::optional<double>, 4>;

// Whether a row group may hold a row whose geometry intersects `envelope`.
// Only a group with all four bounds present, not inverted, can be pruned.
inline bool row_group_may_intersect(RowGroupBboxBounds const& bounds,
                                    BboxEnvelope const& envelope) noexcept {
  for (auto const& bound : bounds)
    if (!bound.has_value()) return true;
  auto const lower_x = *bounds[0];
  auto const lower_y = *bounds[1];
  auto const upper_x = *bounds[2];
  auto const upper_y = *bounds[3];
  // Inverted bounds cannot describe a nonempty extent this reader trusts.
  if (lower_x > upper_x || lower_y > upper_y) return true;
  return !(lower_x > envelope.xmax || upper_x < envelope.xmin ||
           lower_y > envelope.ymax || upper_y < envelope.ymin);
}

}
