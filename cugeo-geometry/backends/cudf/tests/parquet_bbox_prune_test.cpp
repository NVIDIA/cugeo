// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Dependency-free decision rules for GeoParquet row-group bbox pruning.
#include "parquet_bbox_prune.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::BboxEnvelope;
using cugeo::geometry::cudf::detail::BboxStatOrder;
using cugeo::geometry::cudf::detail::BboxStatPhysical;
using cugeo::geometry::cudf::detail::bbox_stat_bytes;
using cugeo::geometry::cudf::detail::decode_bbox_stat;
using cugeo::geometry::cudf::detail::row_group_may_intersect;
using cugeo::geometry::cudf::detail::RowGroupBboxBounds;
using cugeo::geometry::cudf::detail::valid_bbox_envelope;

template <class T>
std::vector<std::uint8_t> le(T value) {
  std::vector<std::uint8_t> bytes(sizeof value);
  std::memcpy(bytes.data(), &value, sizeof value);
  return bytes;
}

}

int main() {
  // Statistic decoding.
  assert(decode_bbox_stat(BboxStatPhysical::Double, le(1.5), true) == 1.5);
  assert(decode_bbox_stat(BboxStatPhysical::Double, le(-2.25), false) == -2.25);
  assert(!decode_bbox_stat(BboxStatPhysical::Double, le(1.5f), true));
  assert(!decode_bbox_stat(BboxStatPhysical::Float, le(1.5), true));
  assert(!decode_bbox_stat(BboxStatPhysical::Other, le(1.5), true));
  assert(!decode_bbox_stat(BboxStatPhysical::Double, {}, true));
  assert(!decode_bbox_stat(BboxStatPhysical::Double,
                           le(std::numeric_limits<double>::quiet_NaN()), true));
  assert(!decode_bbox_stat(BboxStatPhysical::Float,
                           le(std::numeric_limits<float>::quiet_NaN()), false));
  // Float bounds widen outward by one float ulp.
  auto const lower = decode_bbox_stat(BboxStatPhysical::Float, le(1.0f), true);
  auto const upper = decode_bbox_stat(BboxStatPhysical::Float, le(1.0f), false);
  assert(lower && *lower < 1.0 &&
         *lower == static_cast<double>(std::nextafter(1.0f, 0.0f)));
  assert(upper && *upper > 1.0 &&
         *upper == static_cast<double>(std::nextafter(1.0f, 2.0f)));

  // Envelope validity.
  assert(valid_bbox_envelope({0, 0, 0, 0}));
  assert(valid_bbox_envelope({-1, -2, 3, 4}));
  assert(!valid_bbox_envelope({1, 0, 0, 1}));
  assert(!valid_bbox_envelope({0, 1, 1, 0}));
  assert(!valid_bbox_envelope({std::nan(""), 0, 1, 1}));
  assert(!valid_bbox_envelope({0, 0, std::numeric_limits<double>::infinity(), 1}));

  BboxEnvelope const envelope{10, 20, 30, 40};
  auto group = [](double x0, double y0, double x1, double y1) {
    return RowGroupBboxBounds{x0, y0, x1, y1};
  };
  // Overlap, containment and touching edges keep the group.
  assert(row_group_may_intersect(group(0, 0, 100, 100), envelope));
  assert(row_group_may_intersect(group(15, 25, 16, 26), envelope));
  assert(row_group_may_intersect(group(30, 40, 50, 60), envelope));
  assert(row_group_may_intersect(group(0, 0, 10, 20), envelope));
  // Disjoint on any one axis prunes.
  assert(!row_group_may_intersect(group(31, 0, 50, 100), envelope));
  assert(!row_group_may_intersect(group(0, 0, 9.999, 100), envelope));
  assert(!row_group_may_intersect(group(0, 41, 100, 50), envelope));
  assert(!row_group_may_intersect(group(0, 0, 100, 19.5), envelope));
  // Missing statistics keep the group.
  assert(row_group_may_intersect(RowGroupBboxBounds{}, envelope));
  // Partial statistics keep the group even when the present bounds alone
  // would prove disjointness.
  for (int missing = 0; missing < 4; ++missing) {
    auto partial = group(100, 100, 200, 200);
    assert(!row_group_may_intersect(partial, envelope));
    partial[static_cast<std::size_t>(missing)] = std::nullopt;
    assert(row_group_may_intersect(partial, envelope));
  }
  // Inverted bounds keep the group, including the all-empty +inf/-inf form,
  // even where the present values alone would look disjoint.
  auto const inf = std::numeric_limits<double>::infinity();
  assert(row_group_may_intersect(group(50, 0, 40, 100), envelope));
  assert(row_group_may_intersect(group(0, 90, 100, 80), envelope));
  assert(row_group_may_intersect(group(inf, inf, -inf, -inf), envelope));
  assert(row_group_may_intersect(group(200, 200, 100, 100), envelope));
  // A degenerate (single point) group is not inverted and still prunes.
  assert(!row_group_may_intersect(group(5, 5, 5, 5), envelope));

  // Statistic selection by the footer's declared column order.
  using Bytes = std::vector<std::uint8_t>;
  std::optional<Bytes> const typed = le(1.0);
  std::optional<Bytes> const legacy = le(2.0);
  std::optional<Bytes> const none;
  auto decoded = [](std::optional<std::span<std::uint8_t const>> bytes) {
    return bytes ? decode_bbox_stat(BboxStatPhysical::Double, *bytes, true)
                 : std::optional<double>{};
  };
  // TypeDefinedOrder: min_value/max_value, then the deprecated fields.
  assert(decoded(bbox_stat_bytes(BboxStatOrder::TypeDefined, typed, legacy)) == 1.0);
  assert(decoded(bbox_stat_bytes(BboxStatOrder::TypeDefined, none, legacy)) == 2.0);
  assert(!bbox_stat_bytes(BboxStatOrder::TypeDefined, none, none));
  // No column_orders: only the legacy deprecated fields.
  assert(decoded(bbox_stat_bytes(BboxStatOrder::Absent, typed, legacy)) == 2.0);
  assert(!bbox_stat_bytes(BboxStatOrder::Absent, typed, none));
  // Any other order trusts nothing.
  assert(!bbox_stat_bytes(BboxStatOrder::Other, typed, legacy));
  return 0;
}
