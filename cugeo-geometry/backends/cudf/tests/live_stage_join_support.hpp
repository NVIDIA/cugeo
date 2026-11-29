// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "live_stage_support.hpp"
#include "stage_program_builder.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;


struct Rect final {
  double x0{}, y0{}, x1{}, y1{};
};
struct HostPolygon final {
  Rect outer;
  std::vector<Rect> holes;
};
using HostZone = std::vector<HostPolygon>;  // a (Multi)Polygon

struct WkbReader final {
  std::vector<std::uint8_t> bytes;
  std::size_t at{};
  std::uint32_t u32() {
    CHECK(at + 4 <= bytes.size(), "wkb u32");
    std::uint32_t value{};
    std::memcpy(&value, bytes.data() + at, 4);
    at += 4;
    return value;
  }
  double f64() {
    CHECK(at + 8 <= bytes.size(), "wkb f64");
    double value{};
    std::memcpy(&value, bytes.data() + at, 8);
    at += 8;
    return value;
  }
  void byte_order() {
    CHECK(at < bytes.size() && bytes[at] == 1, "little-endian wkb");
    ++at;
  }
  Rect ring() {
    auto const points = u32();
    CHECK(points == 5, "rectangle ring");
    std::vector<std::pair<double, double>> xy;
    for (std::uint32_t i = 0; i < points; ++i) {
      auto const x = f64();
      xy.emplace_back(x, f64());
    }
    Rect rect{xy[0].first, xy[0].second, xy[0].first, xy[0].second};
    for (auto const& [x, y] : xy) {
      rect.x0 = std::min(rect.x0, x);
      rect.y0 = std::min(rect.y0, y);
      rect.x1 = std::max(rect.x1, x);
      rect.y1 = std::max(rect.y1, y);
    }
    for (auto const& [x, y] : xy) {
      CHECK((x == rect.x0 || x == rect.x1) && (y == rect.y0 || y == rect.y1),
            "axis-aligned rectangle ring");
    }
    return rect;
  }
  HostPolygon polygon_body() {
    auto const rings = u32();
    CHECK(rings >= 1, "polygon rings");
    HostPolygon polygon;
    polygon.outer = ring();
    for (std::uint32_t i = 1; i < rings; ++i) polygon.holes.push_back(ring());
    return polygon;
  }
};

HostZone parse_zone(char const* hex) {
  WkbReader reader{*unhex(hex)};
  reader.byte_order();
  auto const type = reader.u32();
  HostZone zone;
  if (type == 3) {
    zone.push_back(reader.polygon_body());
  } else {
    CHECK(type == 6, "Polygon or MultiPolygon wkb");
    auto const parts = reader.u32();
    for (std::uint32_t i = 0; i < parts; ++i) {
      reader.byte_order();
      CHECK(reader.u32() == 3, "MultiPolygon part");
      zone.push_back(reader.polygon_body());
    }
  }
  return zone;
}

enum class Where : std::uint8_t { kExterior, kBoundary, kInterior };

bool on_boundary(Rect const& r, double x, double y) {
  auto const inside_x = x >= r.x0 && x <= r.x1;
  auto const inside_y = y >= r.y0 && y <= r.y1;
  return (inside_y && (x == r.x0 || x == r.x1)) || (inside_x && (y == r.y0 || y == r.y1));
}
bool strictly_inside(Rect const& r, double x, double y) {
  return x > r.x0 && x < r.x1 && y > r.y0 && y < r.y1;
}

Where locate(HostZone const& zone, double x, double y) {
  auto result = Where::kExterior;
  for (auto const& polygon : zone) {
    auto where = Where::kExterior;
    if (on_boundary(polygon.outer, x, y)) {
      where = Where::kBoundary;
    } else if (strictly_inside(polygon.outer, x, y)) {
      where = Where::kInterior;
      for (auto const& hole : polygon.holes) {
        if (on_boundary(hole, x, y)) where = Where::kBoundary;
        if (strictly_inside(hole, x, y)) where = Where::kExterior;
      }
    }
    if (where == Where::kInterior) return where;
    if (where == Where::kBoundary) result = where;
  }
  return result;
}

double rect_distance(Rect const& r, double x, double y) {
  auto const dx = std::max({r.x0 - x, 0.0, x - r.x1});
  auto const dy = std::max({r.y0 - y, 0.0, y - r.y1});
  return std::sqrt(dx * dx + dy * dy);
}

double distance(HostZone const& zone, double x, double y) {
  if (locate(zone, x, y) != Where::kExterior) return 0.0;
  auto best = std::numeric_limits<double>::infinity();
  for (auto const& polygon : zone) {
    if (!strictly_inside(polygon.outer, x, y) && !on_boundary(polygon.outer, x, y)) {
      best = std::min(best, rect_distance(polygon.outer, x, y));
      continue;
    }
    // Inside a hole's open interior: the distance to that hole's boundary.
    for (auto const& hole : polygon.holes) {
      if (strictly_inside(hole, x, y)) {
        best = std::min({best, x - hole.x0, hole.x1 - x, y - hole.y0, hole.y1 - y});
      }
    }
  }
  return best;
}

[[maybe_unused]] std::vector<std::pair<double, double>> corners(Rect const& r) {
  return {{r.x0, r.y0}, {r.x1, r.y0}, {r.x1, r.y1}, {r.x0, r.y1}};
}

[[maybe_unused]] std::vector<Rect> rings(HostZone const& zone) {
  std::vector<Rect> out;
  for (auto const& polygon : zone) {
    out.push_back(polygon.outer);
    out.insert(out.end(), polygon.holes.begin(), polygon.holes.end());
  }
  return out;
}

// Closed regions a and b share a point. Their intersection, when not empty,
// holds its lexicographically least point, which is a ring vertex of either
// or a crossing of a horizontal edge of one with a vertical edge of the
// other (every edge is axis-aligned), so testing those points is exact.
[[maybe_unused]] bool regions_intersect(HostZone const& a, HostZone const& b) {
  std::vector<std::pair<double, double>> candidates;
  for (auto const* zone : {&a, &b}) {
    for (auto const& r : rings(*zone)) {
      auto const c = corners(r);
      candidates.insert(candidates.end(), c.begin(), c.end());
    }
  }
  for (auto const& [first, second] : {std::pair{&a, &b}, std::pair{&b, &a}}) {
    for (auto const& h : rings(*first)) {
      for (auto const& v : rings(*second)) {
        // Horizontal edges y = h.y0, h.y1 of `first`, vertical x = v.x0, v.x1 of `second`.
        for (auto const y : {h.y0, h.y1}) {
          for (auto const x : {v.x0, v.x1}) {
            if (x >= h.x0 && x <= h.x1 && y >= v.y0 && y <= v.y1) candidates.emplace_back(x, y);
          }
        }
      }
    }
  }
  return std::any_of(candidates.begin(), candidates.end(), [&](auto const& p) {
    return locate(a, p.first, p.second) != Where::kExterior &&
           locate(b, p.first, p.second) != Where::kExterior;
  });
}

// The distance of two regions: 0 when they share a point, else the least
// distance between their edges. Every edge is axis-aligned, so an edge pair's
// distance is the hypot of the gaps between its two boxes.
[[maybe_unused]] double region_distance(HostZone const& a, HostZone const& b) {
  if (regions_intersect(a, b)) return 0;
  auto edges = [](Rect const& r) {
    return std::vector<Rect>{{r.x0, r.y0, r.x1, r.y0}, {r.x0, r.y1, r.x1, r.y1},
                             {r.x0, r.y0, r.x0, r.y1}, {r.x1, r.y0, r.x1, r.y1}};
  };
  double best = std::numeric_limits<double>::infinity();
  for (auto const& r : rings(a)) {
    for (auto const& s : rings(b)) {
      for (auto const& e : edges(r)) {
        for (auto const& f : edges(s)) {
          auto const gx = std::max({0.0, f.x0 - e.x1, e.x0 - f.x1});
          auto const gy = std::max({0.0, f.y0 - e.y1, e.y0 - f.y1});
          best = std::min(best, std::hypot(gx, gy));
        }
      }
    }
  }
  return best;
}

// A trip row: its id and its pickup Point (nullopt: NULL or EMPTY).
struct HostTrip final {
  std::int64_t id{};
  std::optional<std::pair<double, double>> pickup;
};

std::vector<HostTrip> host_trips() {
  std::vector<HostTrip> trips;
  for (std::size_t i = 0; i < oracle::kTripRows; ++i) {
    HostTrip trip{*oracle::kTripId[i], std::nullopt};
    auto const x = wkb_point_ordinate(oracle::kTripPickupWkb[i], 0);
    auto const y = wkb_point_ordinate(oracle::kTripPickupWkb[i], 1);
    if (x.has_value() && y.has_value()) trip.pickup = std::pair{*x, *y};
    trips.push_back(trip);
  }
  return trips;
}


// The join predicate as SQL writes it: `name(first, second)` where `first`
// is the region (zone boundary) when `region_first`.
struct Predicate final {
  char const* name{};
  bool region_first{};
  std::optional<double> radius;  // spatial:dwithin
  bool null_radius{};            // spatial:dwithin with a NULL FLOAT64 radius
};

// What consumes the join (oracle cases name their SQL shape):
// kGroupedCount  AGGREGATE zone_id, COUNT(*)            (zone_id, n)
// kPairs         PROJECT                               (trip id, zone_id)
// kValues        AGGREGATE zone_id, COUNT(*), SUM(passengers), MAX(fare)
// kProject       PROJECT trip id, zone_id, name, ST_X(pickup), passengers
// kKeylessCount  AGGREGATE COUNT(*)                     (SCALAR)
// kTopKZoneDesc  TOP_K zone_id DESC LIMIT 7 over PAIRS -> PROJECT (id, zone_id)
// kSortTrip      PROJECT (id, zone_id) over PAIRS -> SORT id ASC
// kTwoConsumers  grouped count and keyless count of one join, constant-joined
// kFilterCross   FILTER zone_id < passengers over PAIRS -> AGGREGATE zone_id,
//                COUNT(*), SUM(passengers)
// kNameCount     AGGREGATE name (Text key), COUNT(*)
// kLimit3        PROJECT (id, zone_id) over PAIRS -> LIMIT 3
enum class Consumer : std::uint8_t {
  kGroupedCount,
  kPairs,
  kValues,
  kProject,
  kKeylessCount,
  kTopKZoneDesc,
  kSortTrip,
  kTwoConsumers,
  kFilterCross,
  kNameCount,
  kLimit3,
};

struct JoinCase final {
  JoinCase(char const* l, Predicate p, bool left, std::vector<std::int64_t> trips = {},
           std::vector<std::int64_t> zones = {}, Consumer c = Consumer::kGroupedCount)
      : label(l),
        predicate(p),
        zones_left(left),
        trip_ids(std::move(trips)),
        zone_ids(std::move(zones)),
        consumer(c) {}
  char const* label{};
  Predicate predicate;
  bool zones_left{};  // FROM zone JOIN trip (else FROM trip JOIN zone)
  std::vector<std::int64_t> trip_ids;  // Point-side FILTER id IN (...); empty: none
  std::vector<std::int64_t> zone_ids;  // region-side FILTER zone_id IN (...)
  Consumer consumer{Consumer::kGroupedCount};
  bool residual{};  // ON predicate AND zone_id = 1 (a residual conjunct)
  bool reorder{};   // both inputs SORTed by id DESC before the join
};

constexpr std::uint32_t kOutZoneId = 900;
constexpr std::uint32_t kOutCount = 901;
constexpr std::uint32_t kOutTripId = 902;
constexpr std::uint32_t kOutSum = 903;
constexpr std::uint32_t kOutMax = 904;
constexpr std::uint32_t kOutName = 905;
constexpr std::uint32_t kOutX = 906;
constexpr std::uint32_t kOutPassengers = 907;
constexpr std::uint32_t kOutTotal = 908;

std::uint64_t id_filter(StageProgramBuilder& b, std::uint64_t input, std::uint32_t field,
                        std::vector<std::int64_t> const& ids) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> list{b.field_in(input, field)};
  for (auto const id : ids) list.push_back(b.literal(sb::int64(false), true, sb::signed_bits(id)));
  return b.filter(input, sb::compare(b, "core:in_list", "int64", std::move(list)));
}

std::uint64_t keyless_count(StageProgramBuilder& b, std::uint64_t input,
                            std::uint32_t out = kOutCount) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  return b.aggregate(input, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                     {{out, "n", sb::int64(false)}});
}

std::uint64_t grouped_count(StageProgramBuilder& b, std::uint64_t joined) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const key = b.field_in(joined, zone::kZoneId);
  return b.aggregate(
      joined, {key}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
      {{kOutZoneId, "zone_id", sb::int64(false)}, {kOutCount, "n", sb::int64(false)}});
}

std::uint64_t project_pairs(StageProgramBuilder& b, std::uint64_t joined) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const trip_id = b.field_in(joined, trip::kId);
  auto const zone_id = b.field_in(joined, zone::kZoneId);
  return b.project(joined, {trip_id, zone_id},
                   {{kOutTripId, "trip_id", sb::int64(false)},
                    {kOutZoneId, "zone_id", sb::int64(false)}});
}

void build_join(StageProgramBuilder& b, JoinCase const& c,
                std::uint64_t join_kind = CUGEO_GEOMETRY_CUDF_JOIN_INNER) {
  auto trips = b.read(sb::kTrip, sb::kTripRows,
                      sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kFare,
                                       trip::kPassengers}));
  auto zones = b.read(sb::kZone, sb::kZoneRows,
                      sb::zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
  if (!c.trip_ids.empty()) trips = id_filter(b, trips, trip::kId, c.trip_ids);
  if (!c.zone_ids.empty()) zones = id_filter(b, zones, zone::kZoneId, c.zone_ids);
  if (c.reorder) {
    // Reordered (not dense) frames: a selected index over every region and
    // a compacted Point domain.
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    trips = b.sort(trips, {{b.field_in(trips, trip::kId), true, false}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    zones = b.sort(zones, {{b.field_in(zones, zone::kZoneId), true, false}});
  }
  auto const left = c.zones_left ? zones : trips;
  auto const right = c.zones_left ? trips : zones;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const point = sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), sb::kPointFamily);
  auto const region =
      sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb), sb::kRegionFamilies);
  auto const first = c.predicate.region_first ? region : point;
  auto const second = c.predicate.region_first ? point : region;
  std::uint64_t condition{};
  if (c.predicate.radius.has_value() || c.predicate.null_radius) {
    auto const radius = c.predicate.null_radius
                            ? b.literal(sb::float64(true), false, 0)
                            : b.literal(sb::float64(false), true,
                                        sb::float_bits(*c.predicate.radius));
    condition = sb::dwithin(b, first, second, radius);
  } else {
    condition = sb::spatial_predicate(b, c.predicate.name, first, second);
  }
  if (c.residual) {
    auto const one = b.literal(sb::int64(false), true, sb::signed_bits(1));
    condition = sb::and_(b, condition,
                         sb::compare(b, "core:equal", "int64",
                                     {b.field_in(zones, zone::kZoneId), one}));
  }
  auto const joined = b.join(left, right, condition, join_kind);
  switch (c.consumer) {
    case Consumer::kGroupedCount:
      b.result(grouped_count(b, joined));
      return;
    case Consumer::kPairs:
      b.result(project_pairs(b, joined));
      return;
    case Consumer::kValues: {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const key = b.field_in(joined, zone::kZoneId);
      auto const counted = b.aggregate(
          joined, {key},
          {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
           {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)},
           {sb::AggKind::MAX, b.field_in(joined, trip::kFare), sb::decimal(15, 2, true)}},
          {{kOutZoneId, "zone_id", sb::int64(false)},
           {kOutCount, "n", sb::int64(false)},
           {kOutSum, "passengers", sb::int64(true)},
           {kOutMax, "fare", sb::decimal(15, 2, true)}});
      b.result(counted);
      return;
    }
    case Consumer::kProject: {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const pickup =
          sb::geom_from_wkb(b, b.field_in(joined, trip::kPickupWkb), sb::kPointFamily);
      auto const x = sb::st_x(b, pickup);
      auto const projected = b.project(
          joined,
          {b.field_in(joined, trip::kId), b.field_in(joined, zone::kZoneId),
           b.field_in(joined, zone::kName), x, b.field_in(joined, trip::kPassengers)},
          {{kOutTripId, "trip_id", sb::int64(false)},
           {kOutZoneId, "zone_id", sb::int64(false)},
           {kOutName, "name", sb::text(false)},
           {kOutX, "x", b.occurrence_type(x)},
           {kOutPassengers, "passengers", sb::int32(true)}});
      b.result(projected);
      return;
    }
    case Consumer::kKeylessCount:
      b.result(keyless_count(b, joined));
      return;
    case Consumer::kTopKZoneDesc: {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      auto const top = b.top_k(joined, {{b.field_in(joined, zone::kZoneId), true, false}}, 7);
      b.result(project_pairs(b, top));
      return;
    }
    case Consumer::kSortTrip: {
      auto const projected = project_pairs(b, joined);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.sort(projected, {{b.field_in(projected, kOutTripId), false, false}}));
      return;
    }
    case Consumer::kFilterCross: {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const filtered = b.filter(
          joined, sb::compare(b, "core:less_than", "int64",
                              {b.field_in(joined, zone::kZoneId),
                               sb::to_int64(b, b.field_in(joined, trip::kPassengers))}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      b.result(b.aggregate(
          filtered, {b.field_in(filtered, zone::kZoneId)},
          {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
           {sb::AggKind::SUM, b.field_in(filtered, trip::kPassengers), sb::int64(true)}},
          {{kOutZoneId, "zone_id", sb::int64(false)},
           {kOutCount, "n", sb::int64(false)},
           {kOutSum, "passengers", sb::int64(true)}}));
      return;
    }
    case Consumer::kNameCount:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      b.result(b.aggregate(
          joined, {b.field_in(joined, zone::kName)},
          {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
          {{kOutName, "name", sb::text(false)}, {kOutCount, "n", sb::int64(false)}}));
      return;
    case Consumer::kLimit3: {
      auto const projected = project_pairs(b, joined);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.limit(projected, 3));
      return;
    }
    case Consumer::kTwoConsumers: {
      auto const grouped = grouped_count(b, joined);
      auto const total = keyless_count(b, joined, kOutTotal);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.constant_join(grouped, total));
      return;
    }
  }
}


using PairBag = std::vector<std::pair<std::int64_t, std::int64_t>>;  // (trip, zone)

bool matches(Predicate const& p, HostZone const& zone, double x, double y) {
  if (p.radius.has_value()) return distance(zone, x, y) <= *p.radius;
  auto const where = locate(zone, x, y);
  std::string const name = p.name;
  if (name == "spatial:intersects") return where != Where::kExterior;
  if (name == "spatial:covers" && p.region_first) return where != Where::kExterior;
  if (name == "spatial:covered_by" && !p.region_first) return where != Where::kExterior;
  if (name == "spatial:contains" && p.region_first) return where == Where::kInterior;
  if (name == "spatial:within" && !p.region_first) return where == Where::kInterior;
  CHECK(false, "no host semantics for %s (region first %d)", p.name, p.region_first);
  return false;
}

PairBag expected_pairs(JoinCase const& c) {
  std::vector<HostZone> zones;
  for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
    zones.push_back(parse_zone(oracle::kZoneBoundaryWkb[z]));
  }
  auto selected = [](std::vector<std::int64_t> const& ids, std::int64_t id) {
    return ids.empty() || std::find(ids.begin(), ids.end(), id) != ids.end();
  };
  PairBag pairs;
  for (auto const& trip : host_trips()) {
    if (!selected(c.trip_ids, trip.id) || !trip.pickup.has_value()) continue;
    for (std::size_t z = 0; z < zones.size(); ++z) {
      if (!selected(c.zone_ids, oracle::kZoneId[z])) continue;
      if (matches(c.predicate, zones[z], trip.pickup->first, trip.pickup->second)) {
        pairs.emplace_back(trip.id, oracle::kZoneId[z]);
      }
    }
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

std::map<std::int64_t, std::int64_t> grouped_counts(PairBag const& pairs) {
  std::map<std::int64_t, std::int64_t> counts;
  for (auto const& [trip, zone_id] : pairs) ++counts[zone_id];
  return counts;
}

std::map<std::int64_t, std::int64_t> native_counts(Run const& run) {
  CHECK(run.result.has_value() && run.result->columns.size() == 2, "grouped count shape");
  std::map<std::int64_t, std::int64_t> counts;
  auto const& result = *run.result;
  for (std::size_t row = 0; row < result.rows; ++row) {
    auto const zone_id = result.columns[0].integer(row);
    CHECK(counts.count(zone_id) == 0, "one group per zone");
    counts[zone_id] = result.columns[1].integer(row);
  }
  return counts;
}

PairBag native_pairs(Run const& run) {
  CHECK(run.result.has_value() && run.result->columns.size() == 2, "pair shape");
  PairBag pairs;
  for (std::size_t row = 0; row < run.result->rows; ++row) {
    pairs.emplace_back(run.result->columns[0].integer(row), run.result->columns[1].integer(row));
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

std::string describe(std::map<std::int64_t, std::int64_t> const& counts) {
  std::string text;
  for (auto const& [zone_id, count] : counts) {
    text += std::to_string(zone_id) + ":" + std::to_string(count) + " ";
  }
  return text;
}


struct Tables final {
  cugeo_geometry_cudf_table* trip{};
  cugeo_geometry_cudf_table* zone{};
  Chunks chunks;
};

struct Observed final {
  Run run;
  stage::StageRuntimeTestHooks hooks;
};

Observed run_case(Executor& ex, Tables& t, JoinCase const& c, bool streamed,
                  std::uint64_t page_capacity = 0,
                  std::uint64_t join_kind = CUGEO_GEOMETRY_CUDF_JOIN_INNER) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = page_capacity;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build_join(b, c, join_kind);
  std::vector<Input> inputs{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
  auto run = ex.run(b, inputs, streamed ? &t.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

cugeo_geometry_cudf_table* import_zone_rows(Context const& context, std::size_t begin, std::size_t end,
                              bool device_columns) {
  TableImport table(context, end - begin);
  if (device_columns) table.device_columns();
  std::vector<std::optional<std::int64_t>> ids;
  for (std::size_t z = begin; z < end; ++z) ids.emplace_back(oracle::kZoneId[z]);
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  table.text(zone::kName, "name", sb::text(false), slice(oracle::kZoneName, begin, end));
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", false,
                 decode_wkb(context, slice(oracle::kZoneBoundaryWkb, begin, end), CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(sb::kZone, sb::kZoneRows);
}

cugeo_geometry_cudf_table* import_zone_rows(Context const& context, std::size_t begin, std::size_t end) {
  return import_zone_rows(context, begin, end, false);
}

// A per-pair predicate ran over device row maps: some per-pair predicate call
// evaluated pairs, and their stats report no host-to-device byte. The SDK
// guarantees it: cugeo_geometry_cuda_evaluate_pairing_device reads its maps in place and
// copies no map between host and device
// (cugeo/geometry/cuda/cuda_interop/geometry_operations.h,
// cugeo-geometry-cuda contracts/point-region-semantics.md), and
// cugeo_geometry_cuda_measure_distance_pairs_device and
// cugeo_geometry_cuda_evaluate_selected_region_pairs_device copy nothing from the host
// (cugeo-geometry-cuda contracts/distance-pairs.md and region-pair-predicates.md).
void expect_device_maps(Observed const& o, char const* what) {
  auto const& pairs = o.hooks.pair_predicates;
  CHECK(pairs.calls > 0 && pairs.pairs > 0, "[%s] no per-pair predicate call", what);
  CHECK(pairs.h2d_bytes == 0, "[%s] per-pair predicates copied %llu bytes to the device", what,
        static_cast<unsigned long long>(pairs.h2d_bytes));
}

void expect_refused(char const* check, Run const& run,
                    stage::StageRuntimeTestHooks const& hooks, char const* reason,
                    bool before_device_work) {
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, run, check);
  expect_names(check, run, reason);
  if (before_device_work) {
    CHECK(hooks.chunks == 0 && hooks.spatial_join_runs == 0,
          "[%s] refused before any device work (chunks %llu, runs %llu)", check,
          static_cast<unsigned long long>(hooks.chunks),
          static_cast<unsigned long long>(hooks.spatial_join_runs));
  }
}

template <class Build>
Observed run_program(Executor& ex, std::vector<Input> inputs, Chunks* chunks, Build&& build) {
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  auto run = ex.run(b, std::move(inputs), chunks);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

// READ trip, READ zone, SPATIAL_JOIN within(pickup, boundary) (trip left).
std::uint64_t within_join(StageProgramBuilder& b, std::uint64_t trips, std::uint64_t zones) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const point = sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), sb::kPointFamily);
  auto const region =
      sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb), sb::kRegionFamilies);
  return b.join(trips, zones, sb::spatial_predicate(b, "spatial:within", point, region),
                CUGEO_GEOMETRY_CUDF_JOIN_INNER);
}

constexpr std::uint32_t kZoneD = 50;    // second zone Read: zone_id
constexpr std::uint32_t kRegionD = 52;  // second zone Read: boundary geometry
constexpr std::uint32_t kOutZoneD = 910;
constexpr char const* kSj2Literal = "POLYGON ((8.5 8.5, 9.5 8.5, 9.5 9.5, 8.5 9.5, 8.5 8.5))";
constexpr char const* kQ3Literal = "POLYGON ((3 3, 7 3, 7 7, 3 7, 3 3))";

using Program = std::function<void(StageProgramBuilder&)>;

// Programs that read only the trip input bind only it (the execution's input
// inventory must equal the program's).
bool g_trip_only = false;

Observed run_built(Executor& ex, Tables& t, bool streamed, std::uint64_t capacity,
                   Program const& build, std::uint64_t fail_call = 0,
                   stage::StageRuntimeTestHooks* keep = nullptr) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  hooks.faults.fail_spatial_call = fail_call;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  std::vector<Input> inputs{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
  if (g_trip_only) inputs.erase(inputs.begin());
  auto run = ex.run(b, inputs, streamed ? &t.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  if (keep != nullptr) *keep = hooks;
  return {std::move(run), hooks};
}

// `build` equals oracle case `name` resident and streamed (unless
// `resident_only`), at the budget-derived page capacity and at 1 and 3.
void expect_oracle(Executor& ex, Tables& t, char const* name, std::string const& label,
                   Program const& build, bool resident_only = false,
                   std::function<void(Observed const&, bool)> const& also = {}) {
  for (auto const streamed : {false, true}) {
    if (streamed && resident_only) continue;
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      auto const observed = run_built(ex, t, streamed, capacity, build);
      auto const check = label + (streamed ? " streamed" : " resident") + " capacity " +
                         std::to_string(capacity);
      compare_or_status(check, observed.run, find_case(name));
      if (also && observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) also(observed, streamed);
      ++g_checks;
    }
  }
}

// A WKB field a program reads must be decoded by it (the binding admits
// decoded geometry storage only), so the dropoff is read only where used.
std::uint64_t all_trips(StageProgramBuilder& b, bool dropoff = false) {
  if (!dropoff) {
    return b.read(sb::kTrip, sb::kTripRows,
                  sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kTip, trip::kPassengers}));
  }
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb, trip::kTip,
                                 trip::kPassengers}));
}
std::uint64_t all_zones(StageProgramBuilder& b) {
  return b.read(sb::kZone, sb::kZoneRows,
                sb::zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
}
std::uint64_t pickup_of(StageProgramBuilder& b, std::uint64_t relation) {
  return sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
}
std::uint64_t dropoff_of(StageProgramBuilder& b, std::uint64_t relation) {
  return sb::geom_from_wkb(b, b.field_in(relation, trip::kDropoffWkb), sb::kPointFamily);
}
std::uint64_t boundary_of(StageProgramBuilder& b, std::uint64_t relation) {
  return sb::geom_from_wkb(b, b.field_in(relation, zone::kBoundaryWkb), sb::kRegionFamilies);
}
// A second zone Read minting zone_id as 50 and its geometry as 52.
std::uint64_t destination_zones(StageProgramBuilder& b) {
  auto const zones =
      b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g = boundary_of(b, zones);
  return b.project(zones, {b.field_in(zones, zone::kZoneId), g},
                   {{kZoneD, "zone_id2", sb::int64(false)},
                    {kRegionD, "region2", b.occurrence_type(g)}});
}
std::uint64_t radius(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}

}

#pragma GCC diagnostic pop
