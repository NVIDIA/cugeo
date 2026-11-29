// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// LEFT, EQUI and empty expectations use the independent axis-aligned rectangle
// model in live_stage_join_support.hpp.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kOther = 42;    // the second join's fresh-Read geometry
constexpr std::uint32_t kDerived = 43;  // a PROJECT's geometry over the PAIRS
constexpr std::uint32_t kZoneA = 60;
constexpr std::uint32_t kTripA = 61;
constexpr std::uint32_t kZoneB = 70;
constexpr std::uint32_t kTripB = 71;

// Where the flag sits: on the join itself, or on a PROJECT over its PAIRS.
enum class At : std::uint8_t { kJoin, kProject };

char const* at_name(At at) { return at == At::kJoin ? "join" : "project"; }

// Page capacities: the budget's (0), one pair per page (1, the region chain
// then runs 569 pages) and a page splitting the pairs unevenly (3). A page
// costs tens of milliseconds here, so the flag on a PROJECT, whose collection
// differs from the join's only in how a page's rows are computed, and the
// LEFT join run at 0 and 3 only.
std::vector<std::uint64_t> const kCapacities{0, 1, 3};
std::vector<std::uint64_t> const kFewCapacities{0, 3};

std::vector<std::uint64_t> const& capacities(At at) {
  return at == At::kJoin ? kCapacities : kFewCapacities;
}

// FROM zone z JOIN trip t ON ST_Within(t.pickup, z.boundary), its stage
// materialized when `at` is kJoin. `zone_ids` restricts the zones.
std::uint64_t first_join(StageProgramBuilder& b, At at,
                         std::vector<std::int64_t> const& zone_ids = {}) {
  auto const trips =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  auto zones =
      b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
  if (!zone_ids.empty()) zones = id_filter(b, zones, zone::kZoneId, zone_ids);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  if (at == At::kJoin) b.materialize();
  auto const point = pickup_of(b, trips);
  auto const region = sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb),
                                        sb::kRegionFamilies);
  return b.join(zones, trips, sb::spatial_predicate(b, "spatial:within", point, region),
                CUGEO_GEOMETRY_CUDF_JOIN_INNER);
}

// The first join's region (or Point) geometry: decoded in the second join,
// or minted as field 43 by a materialized PROJECT over the PAIRS.
std::pair<std::uint64_t, std::uint64_t> derived_side(StageProgramBuilder& b,
                                                     std::uint64_t first, At at, bool region) {
  auto const decode = [&](std::uint64_t relation) {
    return region ? sb::geom_from_wkb(b, b.field_in(relation, zone::kBoundaryWkb),
                                      sb::kRegionFamilies)
                  : pickup_of(b, relation);
  };
  if (at == At::kJoin) return {first, 0};
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.materialize();
  auto const g = decode(first);
  return {b.project(first, {g}, {{kDerived, "derived", b.occurrence_type(g)}}), kDerived};
}

std::uint64_t derived_geometry(StageProgramBuilder& b, std::uint64_t derived,
                               std::uint32_t projected, bool region) {
  if (projected != 0) return b.field_in(derived, projected);
  return region ? sb::geom_from_wkb(b, b.field_in(derived, zone::kBoundaryWkb),
                                    sb::kRegionFamilies)
                : pickup_of(b, derived);
}

// A fresh trip Read minting its pickup as field 42.
std::uint64_t fresh_trips(StageProgramBuilder& b) {
  auto const again = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g = pickup_of(b, again);
  return b.project(again, {g}, {{kOther, "pickup2", b.occurrence_type(g)}});
}

// ... JOIN trip t2 ON ST_Intersects(t2.pickup, z.boundary), the region side
// materialized; `join_kind` LEFT preserves t2 (written t2 LEFT JOIN ...).
void region_chain(StageProgramBuilder& b, At at, std::uint64_t join_kind = CUGEO_GEOMETRY_CUDF_JOIN_INNER,
                  std::vector<std::int64_t> const& zone_ids = {}) {
  auto const first = first_join(b, at, zone_ids);
  auto const [derived, projected] = derived_side(b, first, at, true);
  auto const other = fresh_trips(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const condition = sb::spatial_predicate(b, "spatial:intersects", b.field_in(other, kOther),
                                               derived_geometry(b, derived, projected, true));
  auto const second = join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT
                          ? b.join(other, derived, condition, CUGEO_GEOMETRY_CUDF_JOIN_LEFT)
                          : b.join(derived, other, condition, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.result(keyless_count(b, second));
}

std::int64_t scalar_count(Run const& run) {
  CHECK(run.result.has_value() && run.result->rows == 1 && run.result->columns.size() == 1,
        "keyless count shape");
  return run.result->columns[0].integer(0);
}

std::vector<HostZone> host_zones() {
  std::vector<HostZone> zones;
  for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
    zones.push_back(parse_zone(oracle::kZoneBoundaryWkb[z]));
  }
  return zones;
}

// The first join's pairs as zone indexes (one per matched trip).
std::vector<std::size_t> host_first_zones(std::vector<std::int64_t> const& zone_ids = {}) {
  auto const zones = host_zones();
  Predicate const within{"spatial:within", false, std::nullopt, false};
  std::vector<std::size_t> matched;
  for (auto const& t : host_trips()) {
    if (!t.pickup.has_value()) continue;
    for (std::size_t z = 0; z < zones.size(); ++z) {
      if (!zone_ids.empty() &&
          std::find(zone_ids.begin(), zone_ids.end(), oracle::kZoneId[z]) == zone_ids.end()) {
        continue;
      }
      if (matches(within, zones[z], t.pickup->first, t.pickup->second)) matched.push_back(z);
    }
  }
  return matched;
}

// COUNT(*) of t2 LEFT JOIN (pairs) ON ST_Intersects(t2.pickup, z.boundary).
std::int64_t host_left_count() {
  auto const zones = host_zones();
  auto const first = host_first_zones();
  Predicate const intersects{"spatial:intersects", false, std::nullopt, false};
  std::int64_t total = 0;
  for (auto const& t2 : host_trips()) {
    std::int64_t hits = 0;
    if (t2.pickup.has_value()) {
      for (auto const z : first) {
        hits += matches(intersects, zones[z], t2.pickup->first, t2.pickup->second) ? 1 : 0;
      }
    }
    total += hits == 0 ? 1 : hits;
  }
  return total;
}

template <class Build>
Observed run_at(Executor& ex, Tables& t, bool streamed, std::uint64_t capacity, Build&& build) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  std::vector<Input> inputs{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
  auto run = ex.run(b, inputs, streamed ? &t.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

std::string label(char const* name, At at, bool streamed, std::uint64_t capacity) {
  return std::string{name} + " at " + at_name(at) + (streamed ? " streamed" : " resident") +
         " capacity " + std::to_string(capacity);
}

void region_side(Executor& ex, Tables& t) {
  for (auto const at : {At::kJoin, At::kProject}) {
    for (auto const capacity : capacities(at)) {
      auto const observed =
          run_at(ex, t, false, capacity, [&](StageProgramBuilder& b) { region_chain(b, at); });
      auto const check = label("chained region side", at, false, capacity);
      compare_or_status(check, observed.run, find_case("sj2_chain_region"));
      // One region index per join: the collected region side is indexed once.
      CHECK(observed.hooks.spatial_join_index_preparations == 2, "[%s] %llu preparations",
            check.c_str(),
            static_cast<unsigned long long>(observed.hooks.spatial_join_index_preparations));
      ++g_checks;
    }
    // Streamed, the second join is driven by the trip stream too, and its
    // collected region side exists only once that stream ends.
    auto const observed =
        run_at(ex, t, true, 0, [&](StageProgramBuilder& b) { region_chain(b, at); });
    expect_refused(label("chained region side", at, true, 0).c_str(), observed.run,
                   observed.hooks, "stream contract: the resident side depends on the streamed input",
                   true);
  }
}

void point_side(Executor& ex, Tables& t) {
  for (auto const at : {At::kJoin, At::kProject}) {
    for (auto const streamed : {false, true}) {
      for (auto const capacity : capacities(at)) {
        auto const observed = run_at(ex, t, streamed, capacity, [&](StageProgramBuilder& b) {
          auto const first = first_join(b, at);
          auto const [derived, projected] = derived_side(b, first, at, false);
          auto const zones = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kBoundaryWkb}));
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const g = sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb),
                                           sb::kRegionFamilies);
          auto const other = b.project(zones, {g}, {{kOther, "region2", b.occurrence_type(g)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
          auto const second = b.join(
              derived, other,
              sb::spatial_predicate(b, "spatial:intersects",
                                    derived_geometry(b, derived, projected, false),
                                    b.field_in(other, kOther)),
              CUGEO_GEOMETRY_CUDF_JOIN_INNER);
          b.result(keyless_count(b, second));
        });
        compare_or_status(label("chained point side", at, streamed, capacity), observed.run,
                          find_case("sj2_chain_point"));
        ++g_checks;
      }
    }
  }
}

void left_join(Executor& ex, Tables& t) {
  auto const expected = host_left_count();
  for (auto const at : {At::kJoin, At::kProject}) {
    for (auto const capacity : kFewCapacities) {
      auto const observed = run_at(ex, t, false, capacity, [&](StageProgramBuilder& b) {
        region_chain(b, at, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
      });
      auto const check = label("LEFT join region side", at, false, capacity);
      expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, observed.run, check);
      if (observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        auto const got = scalar_count(observed.run);
        CHECK(got == expected, "[%s] %lld rows, expected %lld", check.c_str(),
              static_cast<long long>(got), static_cast<long long>(expected));
      }
    }
  }
}

// SELECT a.zone, COUNT(*) FROM (pairs a) JOIN (pairs b) ON a.zone = b.zone
// GROUP BY a.zone, the right projection materialized.
void equi_join(Executor& ex, Tables& t) {
  std::map<std::int64_t, std::int64_t> expected;
  for (auto const z : host_first_zones()) ++expected[oracle::kZoneId[z]];
  for (auto& [zone_id, count] : expected) count *= count;
  auto const projected = [](StageProgramBuilder& b, std::uint64_t pairs, std::uint32_t zone_out,
                            std::uint32_t trip_out, bool materialized) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    if (materialized) b.materialize();
    return b.project(pairs, {b.field_in(pairs, zone::kZoneId), b.field_in(pairs, trip::kId)},
                     {{zone_out, "zone", sb::int64(false)}, {trip_out, "trip", sb::int64(false)}});
  };
  for (auto const capacity : kCapacities) {
    auto const observed = run_at(ex, t, false, capacity, [&](StageProgramBuilder& b) {
      auto const a = projected(b, first_join(b, At::kProject), kZoneA, kTripA, false);
      auto const right = projected(b, first_join(b, At::kProject), kZoneB, kTripB, true);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const joined = b.join(
          a, right,
          sb::compare(b, "core:equal", "int64", {b.field_in(a, kZoneA), b.field_in(right, kZoneB)}),
          CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      b.result(b.aggregate(joined, {b.field_in(joined, kZoneA)},
                           {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                           {{kOutZoneId, "zone_id", sb::int64(false)},
                            {kOutCount, "n", sb::int64(false)}}));
    });
    auto const check = std::string{"EQUI_JOIN of two pair joins capacity "} +
                       std::to_string(capacity);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, observed.run, check);
    if (observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      auto const got = native_counts(observed.run);
      CHECK(got == expected, "[%s] %s expected %s", check.c_str(), describe(got).c_str(),
            describe(expected).c_str());
    }
  }
}

// No trip lies within zone 999: the materialized relation is empty.
void empty(Executor& ex, Tables& t) {
  CHECK(host_first_zones({999}).empty(), "zone 999 matches no trip");
  for (auto const at : {At::kJoin, At::kProject}) {
    for (auto const join_kind : {std::uint64_t{CUGEO_GEOMETRY_CUDF_JOIN_INNER}, std::uint64_t{CUGEO_GEOMETRY_CUDF_JOIN_LEFT}}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}}) {
        auto const observed = run_at(ex, t, false, capacity, [&](StageProgramBuilder& b) {
          region_chain(b, at, join_kind, {999});
        });
        auto const check = label(join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT ? "empty LEFT" : "empty", at,
                                 false, capacity);
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, observed.run, check);
        if (observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          // INNER: no pairs; LEFT: every t2 once.
          auto const want = join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT
                                ? static_cast<std::int64_t>(oracle::kTripRows)
                                : std::int64_t{0};
          auto const got = scalar_count(observed.run);
          CHECK(got == want, "[%s] %lld rows, expected %lld", check.c_str(),
                static_cast<long long>(got), static_cast<long long>(want));
        }
      }
    }
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  tables.zone = import_zone(context);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("region_side", [&] { region_side(executor, tables); });
    sections("point_side", [&] { point_side(executor, tables); });
    sections("left_join", [&] { left_join(executor, tables); });
    sections("equi_join", [&] { equi_join(executor, tables); });
    sections("empty", [&] { empty(executor, tables); });
  }
  sections.finish();
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("materialized stages (PostgreSQL oracle, host model): %d checks PASS\n", g_checks);
  return 0;
}
