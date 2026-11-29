// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

Predicate const kWithin{"spatial:within", false, std::nullopt};
Predicate const kIntersects{"spatial:intersects", false, std::nullopt};

std::vector<HostZone> host_zones() {
  std::vector<HostZone> zones;
  for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
    zones.push_back(parse_zone(oracle::kZoneBoundaryWkb[z]));
  }
  return zones;
}

std::string label(char const* what, bool streamed, std::uint64_t capacity) {
  return std::string{what} + (streamed ? " streamed" : " resident") + " capacity " +
         std::to_string(capacity);
}

std::uint64_t trip_points(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
}
std::uint64_t zone_regions(StageProgramBuilder& b) {
  return b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
}


// J1 = within(trip, zone) with COUNT(J1) joined back to its pairs (two
// passes); a second root J2 (the same join) is counted and joined in, so J2
// is finished lazily inside J1's pass 1. Expected: the grouped count of J1.
void pass_through_constant_side(Executor& ex, Tables& t) {
  JoinCase const within{"within", kWithin, false};
  auto const want = grouped_counts(expected_pairs(within));
  Program const build = [](StageProgramBuilder& b) {
    auto const j1 = within_join(b, trip_points(b), zone_regions(b));
    auto const c1 = keyless_count(b, j1, kOutTotal);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const cj1 = b.constant_join(j1, c1);
    auto const j2 = within_join(b, trip_points(b), zone_regions(b));
    auto const c2 = keyless_count(b, j2, 911);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(grouped_count(b, b.constant_join(cj1, c2)));
  };
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                              std::uint64_t{7}}) {
    auto const o = run_built(ex, t, false, capacity, build);
    auto const check = label("P1 nested root through a constant side", false, capacity);
    CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(), o.run.status,
          o.run.message.c_str());
    auto const got = native_counts(o.run);
    CHECK(got == want, "[%s] got %s want %s", check.c_str(), describe(got).c_str(),
          describe(want).c_str());
    // J1 twice (two passes), J2 once, over one index of the zone geometry
    // both read (stage_region_index.hpp, IndexSharing::kShare).
    CHECK(o.hooks.spatial_join_runs == 3 && o.hooks.spatial_join_index_preparations == 1,
          "[%s] runs %llu preparations %llu", check.c_str(),
          static_cast<unsigned long long>(o.hooks.spatial_join_runs),
          static_cast<unsigned long long>(o.hooks.spatial_join_index_preparations));
    ++g_checks;
  }
  // Streamed, J1 is stream-driven: its cycle needs a second stream pass (25,
  // before any device work). The stream contract admits no streamed variant.
  auto const streamed = run_built(ex, t, true, 1, build);
  expect_refused("P1 streamed", streamed.run, streamed.hooks,
                 "needs a second pass over the streamed input", true);
}

// The nested root reached through a chained join's region side: J3 chains
// below J1's pass-1 pages (the CONSTANT_JOIN row side) and its region side is
// a PROJECT over SORT(J2 pairs) (repeated region rows), so J2 finishes inside
// J3's first run, inside J1's pass 1. Grouped by J2's zone.
void pass_through_chained_region_side(Executor& ex, Tables& t) {
  auto const zones = host_zones();
  auto const trips = host_trips();
  std::map<std::int64_t, std::int64_t> want;
  for (std::size_t z2 = 0; z2 < zones.size(); ++z2) {
    std::int64_t mult = 0;  // J2 pairs of zone z2 (its repeated region rows)
    std::int64_t weighted = 0;
    for (auto const& tr : trips) {
      if (!tr.pickup) continue;
      auto const [x, y] = *tr.pickup;
      if (matches(kWithin, zones[z2], x, y)) ++mult;
      if (!matches(kIntersects, zones[z2], x, y)) continue;
      for (auto const& z : zones) {
        if (matches(kWithin, z, x, y)) ++weighted;  // J1 pairs of this trip
      }
    }
    if (mult * weighted != 0) want[oracle::kZoneId[z2]] = mult * weighted;
  }
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                              std::uint64_t{7}}) {
    auto const o = run_built(ex, t, false, capacity, [](StageProgramBuilder& b) {
      auto const j1 = within_join(b, trip_points(b), zone_regions(b));
      auto const c1 = keyless_count(b, j1, kOutTotal);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const cj1 = b.constant_join(j1, c1);
      auto const j2 = within_join(b, trip_points(b), zone_regions(b));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const sorted = b.sort(j2, {{b.field_in(j2, trip::kId), true, false}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const g = boundary_of(b, sorted);
      auto const regions = b.project(sorted, {b.field_in(sorted, zone::kZoneId), g},
                                     {{kZoneD, "zone_id2", sb::int64(false)},
                                      {kRegionD, "region2", b.occurrence_type(g)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const j3 = b.join(cj1, regions,
                             sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, cj1),
                                                   b.field_in(regions, kRegionD)),
                             CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      b.result(b.aggregate(j3, {b.field_in(j3, kZoneD)},
                           {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                           {{kOutZoneD, "zd", sb::int64(false)},
                            {kOutCount, "n", sb::int64(false)}}));
    });
    auto const check = label("P1 nested root through a chained region side", false, capacity);
    CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(), o.run.status,
          o.run.message.c_str());
    auto const got = native_counts(o.run);
    CHECK(got == want, "[%s] got %s want %s", check.c_str(), describe(got).c_str(),
          describe(want).c_str());
    ++g_checks;
  }
}


// First join within(trip, zone), SORT over its pairs (optionally only zones
// 1, 2, 5), then intersects(trip again, that region side), grouped by (the
// region's zone_id, the second trip's id).
void repeated_region(Executor& ex, Tables& t) {
  auto const zones = host_zones();
  auto const trips = host_trips();
  std::vector<std::int64_t> const keep{1, 2, 5};
  for (auto const sparse : {false, true}) {
    std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> want;
    for (std::size_t z = 0; z < zones.size(); ++z) {
      auto const zid = oracle::kZoneId[z];
      if (sparse && std::find(keep.begin(), keep.end(), zid) == keep.end()) continue;
      std::int64_t mult = 0;
      for (auto const& tr : trips) {
        if (tr.pickup && matches(kWithin, zones[z], tr.pickup->first, tr.pickup->second)) {
          ++mult;
        }
      }
      if (mult == 0) continue;
      for (auto const& t2 : trips) {
        if (t2.pickup && matches(kIntersects, zones[z], t2.pickup->first, t2.pickup->second)) {
          want[{zid, t2.id}] += mult;
        }
      }
    }
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                                std::uint64_t{3}, std::uint64_t{7}, std::uint64_t{100000}}) {
      auto const o = run_built(ex, t, false, capacity, [&](StageProgramBuilder& b) {
        auto const first = within_join(b, trip_points(b), zone_regions(b));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto derived = b.sort(first, {{b.field_in(first, trip::kId), true, false}});
        if (sparse) derived = id_filter(b, derived, zone::kZoneId, keep);
        auto const again = trip_points(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const g = pickup_of(b, again);
        auto const other = b.project(again, {b.field_in(again, trip::kId), g},
                                     {{44, "id2", sb::int64(false)},
                                      {42, "pickup2", b.occurrence_type(g)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const second = b.join(other, derived,
                                   sb::spatial_predicate(b, "spatial:intersects",
                                                         b.field_in(other, 42),
                                                         boundary_of(b, derived)),
                                   CUGEO_GEOMETRY_CUDF_JOIN_INNER);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
        b.result(b.aggregate(second, {b.field_in(second, zone::kZoneId), b.field_in(second, 44)},
                             {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                             {{kOutZoneId, "z", sb::int64(false)},
                              {kOutTripId, "t2", sb::int64(false)},
                              {kOutCount, "n", sb::int64(false)}}));
      });
      auto const check =
          label(sparse ? "P2 repeated sparse region" : "P2 repeated region", false, capacity);
      CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(), o.run.status,
            o.run.message.c_str());
      std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> got;
      auto const& r = *o.run.result;
      for (std::size_t row = 0; row < r.rows; ++row) {
        got[{r.columns[0].integer(row), r.columns[1].integer(row)}] = r.columns[2].integer(row);
      }
      CHECK(got == want, "[%s] %zu groups, want %zu", check.c_str(), got.size(), want.size());
      auto const& h = o.hooks;
      // Each cursor pair of the second join expands to its region's rows.
      CHECK(h.spatial_join_pairs > h.spatial_join_index_pairs,
            "[%s] expanded pairs %llu, cursor pairs %llu", check.c_str(),
            static_cast<unsigned long long>(h.spatial_join_pairs),
            static_cast<unsigned long long>(h.spatial_join_index_pairs));
      // Every page within the capacity, also where one cursor pair expands
      // to more rows than a page holds (the largest repetition is 17).
      if (capacity != 0) {
        CHECK(h.spatial_join_max_page_pairs <= capacity,
              "[%s] a page of %llu pairs above the capacity", check.c_str(),
              static_cast<unsigned long long>(h.spatial_join_max_page_pairs));
      }
      ++g_checks;
    }
  }
}


void not_residual(Executor& ex, Tables& t) {
  for (auto const not_first : {false, true}) {
    expect_oracle(ex, t, "sj2_not_intra_zone",
                  std::string{"P3 NOT residual in ON"} + (not_first ? " (NOT written first)" : ""),
                  [&](StageProgramBuilder& b) {
                    auto const trips = all_trips(b, true);
                    auto const zones = all_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const p = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                                         boundary_of(b, zones));
                    auto const d = sb::not_(b, sb::spatial_predicate(b, "spatial:within",
                                                                     dropoff_of(b, trips),
                                                                     boundary_of(b, zones)));
                    auto const on = not_first ? sb::and_(b, d, p) : sb::and_(b, p, d);
                    b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                  });
  }
  expect_oracle(ex, t, "sj2_not_intra_zone", "P3 NOT FILTER over PAIRS",
                [](StageProgramBuilder& b) {
                  auto const j = within_join(b, all_trips(b, true), all_zones(b));
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const kept = b.filter(
                      j, sb::not_(b, sb::spatial_predicate(b, "spatial:within", dropoff_of(b, j),
                                                           boundary_of(b, j))));
                  b.result(grouped_count(b, kept));
                });
}


cugeo_geometry_cudf_table* import_null_zone(Context const& context) {
  TableImport table(context, oracle::kZoneNullRows);
  std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneNullId),
                                               std::end(oracle::kZoneNullId));
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  table.text(zone::kName, "name", sb::text(false),
             slice(oracle::kZoneNullName, 0, oracle::kZoneNullRows));
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", true,
                 decode_wkb(context, slice(oracle::kZoneNullBoundaryWkb, 0,
                                           oracle::kZoneNullRows),
                            CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(sb::kZone, sb::kZoneRows);
}

std::uint64_t null_zones(StageProgramBuilder& b) {
  return b.read(sb::kZone, sb::kZoneRows,
                {{zone::kZoneId, "zone_id", sb::int64(false)},
                 {zone::kName, "name", sb::text(false)},
                 {zone::kBoundaryWkb, "boundary_wkb", sb::binary(true)}});
}

void null_region_row(Executor& ex, Tables& t, Context const& context) {
  Tables nt = t;
  nt.zone = import_null_zone(context);
  auto const join_count = [](StageProgramBuilder& b, std::uint64_t zones) {
    b.result(grouped_count(b, within_join(b, all_trips(b), zones)));
  };
  expect_oracle(ex, nt, "sj2_null_region_join", "NULL region row: join",
                [&](StageProgramBuilder& b) { join_count(b, null_zones(b)); });
  for (auto const literal_first : {false, true}) {
    for (auto const negated : {false, true}) {
      expect_oracle(ex, nt, negated ? "sj2_null_literal_not" : "sj2_null_literal_prefilter",
                    std::string{"NULL region row: literal Intersects prefilter"} +
                        (negated ? " NOT" : "") + (literal_first ? " literal first" : ""),
                    [&](StageProgramBuilder& b) {
                      auto const zones = null_zones(b);
                      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                      auto const literal = b.literal_geometry(kSj2Literal);
                      auto const g = boundary_of(b, zones);
                      auto test = literal_first
                                      ? sb::spatial_predicate(b, "spatial:intersects", literal, g)
                                      : sb::spatial_predicate(b, "spatial:intersects", g, literal);
                      if (negated) test = sb::not_(b, test);
                      join_count(b, b.filter(zones, test));
                    });
    }
  }
  expect_oracle(ex, nt, "sj2_null_literal_q3", "NULL region row: Q3 literal prefilter",
                [](StageProgramBuilder& b) {
                  auto const zones = null_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const kept = b.filter(
                      zones, sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, zones),
                                                   b.literal_geometry(kQ3Literal)));
                  b.result(grouped_count(b, within_join(b, all_trips(b), kept)));
                });
  expect_oracle(ex, nt, "sj2_null_literal_prefilter",
                "NULL region row: literal Intersects residual in ON",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b);
                  auto const zones = null_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b,
                      sb::spatial_predicate(b, "spatial:intersects",
                                            b.literal_geometry(kSj2Literal),
                                            boundary_of(b, zones)),
                      sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones)));
                  b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                });
  // The predicate's values: NULL for the NULL row.
  auto const values = run_program(ex, {{sb::kZone, nt.zone}}, nullptr, [](StageProgramBuilder& b) {
    auto const zones = null_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const hit = sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, zones),
                                           b.literal_geometry(kSj2Literal));
    b.result(b.project(zones, {b.field_in(zones, zone::kZoneId), hit},
                       {{kOutZoneId, "zone_id", sb::int64(false)},
                        {kOutCount, "hit", sb::boolean(true)}}));
  });
  compare_or_status("NULL region row: literal Intersects values", values.run,
                    find_case("sj2_null_literal_values"));
  cugeo_geometry_cudf_table_release(nt.zone);
}

// Per-row region x constant region topology predicates (the constants of
// the rc_* oracle cases): each predicate with the region first and its
// converse with the constant first, NULL for the NULL row.
void region_constant_values(Executor& ex, Tables& t, Context const& context) {
  Tables nt = t;
  nt.zone = import_null_zone(context);
  struct Constant {
    char const* name;
    char const* wkt;
  };
  struct Predicate {
    char const* name;
    char const* call;
    char const* converse;
  };
  Constant const constants[] = {{"hole", "POLYGON ((4 4, 6 4, 6 6, 4 6, 4 4))"},
                                {"big", "POLYGON ((-1 -1, 11 -1, 11 11, -1 11, -1 -1))"}};
  Predicate const predicates[] = {{"intersects", "spatial:intersects", "spatial:intersects"},
                                  {"contains", "spatial:contains", "spatial:within"},
                                  {"within", "spatial:within", "spatial:contains"},
                                  {"covers", "spatial:covers", "spatial:covered_by"},
                                  {"coveredby", "spatial:covered_by", "spatial:covers"},
                                  {"touches", "spatial:touches", "spatial:touches"}};
  for (auto const& constant : constants) {
    for (auto const& predicate : predicates) {
      for (auto const constant_first : {false, true}) {
        auto const values =
            run_program(ex, {{sb::kZone, nt.zone}}, nullptr, [&](StageProgramBuilder& b) {
              auto const zones = null_zones(b);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              auto const literal = b.literal_geometry(constant.wkt);
              auto const g = boundary_of(b, zones);
              auto const hit =
                  constant_first ? sb::spatial_predicate(b, predicate.converse, literal, g)
                                 : sb::spatial_predicate(b, predicate.call, g, literal);
              b.result(b.project(zones, {b.field_in(zones, zone::kZoneId), hit},
                                 {{kOutZoneId, "zone_id", sb::int64(false)},
                                  {kOutCount, "hit", sb::boolean(true)}}));
            });
        auto const name = std::string{"rc_"} + predicate.name + "_" + constant.name;
        compare_or_status(name + (constant_first ? " constant first" : ""), values.run,
                          find_case(name.c_str()));
      }
    }
  }
  cugeo_geometry_cudf_table_release(nt.zone);
}


// LIMIT 2 over a chained join beside a COUNT over the root join.
void chain_limit_beside_root_count(Executor& ex, Tables& t) {
  JoinCase const within{"within", kWithin, false};
  auto const total = static_cast<std::int64_t>(expected_pairs(within).size());
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}}) {
      auto const o = run_built(ex, t, streamed, capacity, [](StageProgramBuilder& b) {
        auto const first = within_join(b, trip_points(b), zone_regions(b));
        auto const again = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kBoundaryWkb}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const g = boundary_of(b, again);
        auto const other = b.project(again, {g}, {{42, "region2", b.occurrence_type(g)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const second = b.join(first, other,
                                   sb::spatial_predicate(b, "spatial:intersects",
                                                         pickup_of(b, first),
                                                         b.field_in(other, 42)),
                                   CUGEO_GEOMETRY_CUDF_JOIN_INNER);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const n_few = keyless_count(b, b.limit(second, 2), kOutCount);
        auto const n_all = keyless_count(b, first, kOutTotal);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.constant_join(n_few, n_all));
      });
      auto const check = label("P4 chained LIMIT beside a root COUNT", streamed, capacity);
      CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && o.run.result->rows == 1, "[%s] status %d %s",
            check.c_str(), o.run.status, o.run.message.c_str());
      auto const& r = *o.run.result;
      CHECK(r.columns[0].integer(0) == 2 && r.columns[1].integer(0) == total,
            "[%s] few %lld all %lld (want 2, %lld)", check.c_str(),
            static_cast<long long>(r.columns[0].integer(0)),
            static_cast<long long>(r.columns[1].integer(0)), static_cast<long long>(total));
      ++g_checks;
    }
  }
}

// TOP_K over PAIRS (a Point id repeats across pages) with ST_X through it,
// and a chained join after it.
void top_k_over_pairs(Executor& ex, Tables& t) {
  JoinCase const within{"within", kWithin, false};
  auto bag = expected_pairs(within);  // (trip, zone)
  std::sort(bag.begin(), bag.end(), [](auto const& a, auto const& b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });
  std::size_t const k = 9;
  PairBag const top(bag.begin(), bag.begin() + static_cast<std::ptrdiff_t>(std::min(k, bag.size())));
  std::map<std::int64_t, std::pair<double, double>> pickups;
  for (auto const& tr : host_trips()) {
    if (tr.pickup) pickups[tr.id] = *tr.pickup;
  }
  auto const zones = host_zones();
  std::int64_t chain_want = 0;
  for (auto const& [id, zone_id] : top) {
    for (auto const& z : zones) {
      if (matches(kIntersects, z, pickups[id].first, pickups[id].second)) ++chain_want;
    }
  }
  auto const kept_pairs = [k](StageProgramBuilder& b) {
    auto const j = within_join(b, trip_points(b), zone_regions(b));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    return b.top_k(j, {{b.field_in(j, zone::kZoneId), true, false},
                       {b.field_in(j, trip::kId), false, false}}, k);
  };
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}}) {
      auto const o = run_built(ex, t, streamed, capacity, [&](StageProgramBuilder& b) {
        auto const kept = kept_pairs(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(kept, {b.field_in(kept, trip::kId), b.field_in(kept, zone::kZoneId),
                                  sb::st_x(b, pickup_of(b, kept))},
                           {{kOutTripId, "id", sb::int64(false)},
                            {kOutZoneId, "z", sb::int64(false)},
                            {kOutX, "x", sb::float64(true)}}));
      });
      auto const check = label("P6 TOP_K over PAIRS with ST_X", streamed, capacity);
      CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && o.run.result->rows == top.size(),
            "[%s] status %d %s", check.c_str(), o.run.status, o.run.message.c_str());
      auto const& r = *o.run.result;
      for (std::size_t row = 0; row < r.rows; ++row) {
        auto const id = r.columns[0].integer(row);
        std::pair<std::int64_t, std::int64_t> const pair{id, r.columns[1].integer(row)};
        CHECK(std::find(top.begin(), top.end(), pair) != top.end() && r.columns[2].valid(row) &&
                  r.columns[2].fixed<double>(row) == pickups[id].first,
              "[%s] row %zu: trip %lld", check.c_str(), row, static_cast<long long>(id));
      }
      ++g_checks;
      auto const c = run_built(ex, t, streamed, capacity, [&](StageProgramBuilder& b) {
        auto const kept = kept_pairs(b);
        auto const again = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kBoundaryWkb}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const g = boundary_of(b, again);
        auto const other = b.project(again, {g}, {{42, "region2", b.occurrence_type(g)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        b.result(keyless_count(
            b, b.join(kept, other,
                      sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, kept),
                                            b.field_in(other, 42)),
                      CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
      });
      auto const chain = label("P6 chained join after TOP_K over PAIRS", streamed, capacity);
      CHECK(c.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && c.run.result->columns[0].integer(0) == chain_want,
            "[%s] status %d %s", chain.c_str(), c.run.status, c.run.message.c_str());
      ++g_checks;
    }
  }
}

// A cyclic constant side that is a LIMIT over the root's own pages (pass 0
// stops early; pass 1 still reads every page).
void cycle_through_limit(Executor& ex, Tables& t) {
  JoinCase const within{"within", kWithin, false};
  std::map<std::int64_t, std::int64_t> want;
  for (auto const& [z, n] : grouped_counts(expected_pairs(within))) {
    if (z < 3) want[z] = n;
  }
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}}) {
    auto const o = run_built(ex, t, false, capacity, [](StageProgramBuilder& b) {
      auto const j = within_join(b, trip_points(b), zone_regions(b));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const total = keyless_count(b, b.limit(j, 3), kOutTotal);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const cj = b.constant_join(j, total);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const kept = b.filter(cj, sb::compare(b, "core:less_than", "int64",
                                                 {b.field_in(cj, zone::kZoneId),
                                                  b.field_in(cj, kOutTotal)}));
      b.result(grouped_count(b, kept));
    });
    auto const check = label("P8 cyclic constant side through LIMIT", false, capacity);
    CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(), o.run.status,
          o.run.message.c_str());
    auto const got = native_counts(o.run);
    CHECK(got == want && o.hooks.spatial_join_early_stops == 1 && o.hooks.spatial_join_runs == 2,
          "[%s] got %s want %s, stops %llu runs %llu", check.c_str(), describe(got).c_str(),
          describe(want).c_str(), static_cast<unsigned long long>(o.hooks.spatial_join_early_stops),
          static_cast<unsigned long long>(o.hooks.spatial_join_runs));
    ++g_checks;
  }
}

// A Point x Point driver: Intersects pairs the pickups that are equal (each
// side indexed as single-vertex region rows), DWithin those at most 1 apart
// (the Point x Point join). Both counts are the host model's over non-NULL,
// non-EMPTY pickups.
void point_point_driver(Executor& ex, Tables& t) {
  g_trip_only = true;
  for (auto const dwithin : {false, true}) {
    auto const o = run_built(ex, t, false, 0, [&](StageProgramBuilder& b) {
      auto const trips = trip_points(b);
      auto const again = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kPickupWkb}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const g = pickup_of(b, again);
      auto const other = b.project(again, {g}, {{42, "pickup2", b.occurrence_type(g)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on =
          dwithin ? sb::dwithin(b, pickup_of(b, trips), b.field_in(other, 42), radius(b, 1.0))
                  : sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, trips),
                                          b.field_in(other, 42));
      b.result(keyless_count(b, b.join(trips, other, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
    });
    std::int64_t want = 0;
    auto const trips = host_trips();
    for (auto const& a : trips) {
      for (auto const& b : trips) {
        if (!a.pickup || !b.pickup) continue;
        auto const dx = b.pickup->first - a.pickup->first;
        auto const dy = b.pickup->second - a.pickup->second;
        if (dwithin ? std::sqrt(dx * dx + dy * dy) <= 1.0 : *a.pickup == *b.pickup) ++want;
      }
    }
    CHECK(o.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && o.run.result.has_value() &&
              o.run.result->rows == 1 && o.run.result->columns[0].integer(0) == want,
          "[P9 Point x Point %s driver] status %d %s, want %lld pairs",
          dwithin ? "DWithin" : "Intersects", o.run.status, o.run.message.c_str(),
          static_cast<long long>(want));
    ++g_checks;
  }
  g_trip_only = false;
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  tables.zone = import_zone(context);
  // Contiguous chunks [0,17) [17,17) [17,30) [30,48), as in the join test.
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("pass_through_constant_side", [&] { pass_through_constant_side(executor, tables); });
    sections("pass_through_chained_region_side", [&] {
      pass_through_chained_region_side(executor, tables);
    });
    sections("repeated_region", [&] { repeated_region(executor, tables); });
    sections("not_residual", [&] { not_residual(executor, tables); });
    sections("null_region_row", [&] { null_region_row(executor, tables, context); });
    sections("region_constant_values",
             [&] { region_constant_values(executor, tables, context); });
    sections("chain_limit_beside_root_count", [&] {
      chain_limit_beside_root_count(executor, tables);
    });
    sections("top_k_over_pairs", [&] { top_k_over_pairs(executor, tables); });
    sections("cycle_through_limit", [&] { cycle_through_limit(executor, tables); });
    sections("point_point_driver", [&] { point_point_driver(executor, tables); });
  }
  sections.finish();
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("S3 L3a-2 SPATIAL_JOIN review regressions (host + PostgreSQL oracle): %d checks "
              "PASS\n",
              g_checks);
  return 0;
}
