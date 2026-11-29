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

namespace {

using Hooks = stage::StageRuntimeTestHooks;

// The residual was served by the index (every run with Points classified
// its Point operand) and rejected pairs there; `per_pair`: some residual is
// still evaluated per pair (residual_pairs may then fall below pairs).
void expect_indexed(Observed const& o, char const* what, bool rejects, bool per_pair = false) {
  auto const& h = o.hooks;
  CHECK(h.spatial_join_indexed_residual_batches > 0, "[%s] residual not served by the index",
        what);
  if (rejects) {
    CHECK(h.spatial_join_indexed_residual_rejects > 0, "[%s] the index rejected no pair", what);
  }
  if (!per_pair) {
    CHECK(h.spatial_join_residual_pairs == h.spatial_join_pairs,
          "[%s] a residual was evaluated per pair (%llu of %llu pairs kept)", what,
          static_cast<unsigned long long>(h.spatial_join_residual_pairs),
          static_cast<unsigned long long>(h.spatial_join_pairs));
  }
}

std::uint64_t within(StageProgramBuilder& b, std::uint64_t point, std::uint64_t region) {
  return sb::spatial_predicate(b, "spatial:within", point, region);
}

void intra_zone(Executor& ex, Tables& t) {
  for (auto const zones_left : {false, true}) {
    for (auto const dropoff_first : {false, true}) {
      expect_oracle(
          ex, t, "sj2_intra_zone",
          std::string{"intra-zone ON"} + (zones_left ? " zones left" : "") +
              (dropoff_first ? " dropoff drives" : ""),
          [&](StageProgramBuilder& b) {
            auto const trips = all_trips(b, true);
            auto const zones = all_zones(b);
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
            auto const p = within(b, pickup_of(b, trips), boundary_of(b, zones));
            auto const d = within(b, dropoff_of(b, trips), boundary_of(b, zones));
            auto const on = dropoff_first ? sb::and_(b, d, p) : sb::and_(b, p, d);
            auto const j = zones_left ? b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                      : b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
            b.result(grouped_count(b, j));
          },
          false, [](Observed const& o, bool) { expect_indexed(o, "intra-zone", true); });
    }
  }
  expect_oracle(ex, t, "sj2_intra_zone_pairs", "intra-zone region-first pairs",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b,
                      sb::spatial_predicate(b, "spatial:contains", boundary_of(b, zones),
                                            pickup_of(b, trips)),
                      sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, zones),
                                            dropoff_of(b, trips)));
                  b.result(project_pairs(b, b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                },
                false, [](Observed const& o, bool) {
                  expect_indexed(o, "region-first", true);
                });
}

void siblings(Executor& ex, Tables& t) {
  expect_oracle(ex, t, "sj3_intra_dwithin", "Within AND DWithin(dropoff, region)",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                      sb::dwithin(b, dropoff_of(b, trips), boundary_of(b, zones),
                                  radius(b, 0.75)));
                  b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                },
                false, [](Observed const& o, bool) { expect_indexed(o, "DWithin", true); });
  expect_oracle(
      ex, t, "sj3_intra_covers", "Intersects AND Covers AND CoveredBy",
      [](StageProgramBuilder& b) {
        auto const trips = all_trips(b, true);
        auto const zones = all_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const on = sb::and_(
            b,
            sb::and_(b,
                     sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, trips),
                                           boundary_of(b, zones)),
                     sb::spatial_predicate(b, "spatial:covers", boundary_of(b, zones),
                                           dropoff_of(b, trips))),
            sb::spatial_predicate(b, "spatial:covered_by", pickup_of(b, trips),
                                  boundary_of(b, zones)));
        b.result(grouped_count(b, b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
      },
      false, [](Observed const& o, bool) { expect_indexed(o, "Covers", true); });
  expect_oracle(ex, t, "sj3_intra_left", "intra-zone LEFT",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on =
                      sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                               within(b, dropoff_of(b, trips), boundary_of(b, zones)));
                  auto const joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
                  // Unmatched trips group under a NULL zone key.
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
                  b.result(b.aggregate(joined, {b.field_in(joined, zone::kZoneId)},
                                       {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                       {{kOutZoneId, "zone_id", sb::int64(true)},
                                        {kOutCount, "n", sb::int64(false)}}));
                },
                false, [](Observed const& o, bool) {
                  expect_indexed(o, "LEFT", true);
                  CHECK(o.hooks.spatial_join_unmatched_rows > 0, "LEFT: no trip unmatched");
                });
  expect_oracle(
      ex, t, "sj3_intra_chain", "chained intra-zone",
      [](StageProgramBuilder& b) {
        auto const trips = all_trips(b, true);
        auto const zones = all_zones(b);
        auto const first = within_join(b, trips, zones);
        auto const zd = destination_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const on = sb::and_(
            b,
            sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, first),
                                  b.field_in(zd, kRegionD)),
            within(b, dropoff_of(b, first), b.field_in(zd, kRegionD)));
        auto const second = b.join(first, zd, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
        b.result(b.aggregate(second, {b.field_in(second, kZoneD)},
                             {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                             {{kOutZoneD, "zd", sb::int64(false)},
                              {kOutCount, "n", sb::int64(false)}}));
      },
      false, [](Observed const& o, bool) {
        expect_indexed(o, "chain", true);
        CHECK(o.hooks.spatial_join_compacted_point_runs > 0, "chain: no compacted domain");
      });
  expect_oracle(
      ex, t, "sj3_intra_value", "Within AND value AND Within",
      [](StageProgramBuilder& b) {
        auto const trips = all_trips(b, true);
        auto const zones = all_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const one = b.literal(sb::int64(false), true, sb::signed_bits(1));
        auto const other = sb::not_(
            b, sb::compare(b, "core:equal", "int64", {b.field_in(zones, zone::kZoneId), one}));
        auto const on = sb::and_(
            b, sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)), other),
            within(b, dropoff_of(b, trips), boundary_of(b, zones)));
        b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
      },
      false, [](Observed const& o, bool) {
        expect_indexed(o, "value", true, true);
        CHECK(o.hooks.spatial_join_residual_pairs < o.hooks.spatial_join_pairs,
              "value: the per-pair value residual rejected no pair");
      });
  expect_oracle(ex, t, "sj2_residual_dwithin", "Point/Point DWithin residual",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                      sb::dwithin(b, pickup_of(b, trips), dropoff_of(b, trips), radius(b, 2.0)));
                  b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                },
                false, [](Observed const& o, bool) {
                  CHECK(o.hooks.spatial_join_indexed_residual_batches == 0,
                        "Point/Point DWithin: served by the region index");
                  CHECK(o.hooks.spatial_join_residual_pairs < o.hooks.spatial_join_pairs,
                        "Point/Point DWithin: the per-pair residual rejected no pair");
                  expect_device_maps(o, "Point/Point DWithin");
                });
}

// At the budget-derived page capacity the DWithin residual's pair cursor asks
// for no more pairs than its Points and regions can form: a request sized
// from the page's bytes alone reserves a page far beyond the device and is
// only admitted after repeated capacity halvings.
void cursor_capacity(Executor& ex, Tables& t) {
  for (auto const streamed : {false, true}) {
    auto const observed = run_built(ex, t, streamed, 0, [](StageProgramBuilder& b) {
      auto const trips = all_trips(b, true);
      auto const zones = all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on =
          sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                   sb::dwithin(b, dropoff_of(b, trips), boundary_of(b, zones), radius(b, 0.75)));
      b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
    });
    auto const label = std::string{"DWithin residual cursor capacity"} +
                       (streamed ? " streamed" : " resident");
    compare_case(label, observed.run, find_case("sj3_intra_dwithin"));
    expect_indexed(observed, label.c_str(), true);
    CHECK(observed.hooks.spatial_join_capacity_retries == 0,
          "[%s] %llu capacity retries at the budget-derived page capacity", label.c_str(),
          static_cast<unsigned long long>(observed.hooks.spatial_join_capacity_retries));
    ++g_checks;
  }
}

// Tiny pages: every driving batch classifies only its own second Points, in
// slices no larger than the page's pair bound (13 classified pairs per page
// pair: a page pair's 104 bytes over a classified pair's 8), and the result
// stays exact.
void paging(Executor& ex, Tables& t) {
  auto const dwithin = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b, true);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on =
        sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                 sb::dwithin(b, dropoff_of(b, trips), boundary_of(b, zones), radius(b, 0.75)));
    b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
  };
  auto const intra = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b, true);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                             within(b, dropoff_of(b, trips), boundary_of(b, zones)));
    b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
  };
  struct Shape final {
    char const* name;
    char const* oracle;
    Program build;
  };
  for (auto const& shape : {Shape{"DWithin", "sj3_intra_dwithin", dwithin},
                            Shape{"Within", "sj2_intra_zone", intra}}) {
    for (auto const streamed : {false, true}) {
      for (auto const capacity : {std::uint64_t{1}, std::uint64_t{3}}) {
        auto const observed = run_built(ex, t, streamed, capacity, shape.build);
        auto const label = std::string{"paged "} + shape.name + (streamed ? " streamed" : "") +
                           " capacity " + std::to_string(capacity);
        compare_case(label, observed.run, find_case(shape.oracle));
        auto const& h = observed.hooks;
        expect_indexed(observed, label.c_str(), true);
        CHECK(h.spatial_join_indexed_residual_batches > 1,
              "[%s] %llu residual batches: the run was not paged", label.c_str(),
              static_cast<unsigned long long>(h.spatial_join_indexed_residual_batches));
        CHECK(h.spatial_join_indexed_residual_max_pairs <= 13 * capacity,
              "[%s] a classification slice held %llu pairs (page bound %llu)", label.c_str(),
              static_cast<unsigned long long>(h.spatial_join_indexed_residual_max_pairs),
              static_cast<unsigned long long>(13 * capacity));
        ++g_checks;
      }
    }
  }
}

// A LIMIT that stops the join stops the residual's classification with it:
// the stopped run classifies fewer second Points than the complete one.
void limit_stop(Executor& ex, Tables& t) {
  auto const build = [](std::optional<std::uint64_t> limit) {
    return [limit](StageProgramBuilder& b) {
      auto const trips = all_trips(b, true);
      auto const zones = all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                               within(b, dropoff_of(b, trips), boundary_of(b, zones)));
      auto joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      if (limit.has_value()) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        joined = b.limit(joined, *limit);
      }
      b.result(project_pairs(b, joined));
    };
  };
  for (auto const streamed : {false, true}) {
    auto const all = run_built(ex, t, streamed, 1, build(std::nullopt));
    auto const one = run_built(ex, t, streamed, 1, build(1));
    auto const label = std::string{"LIMIT 1 over the indexed residual"} +
                       (streamed ? " streamed" : "");
    CHECK(all.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && one.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "[%s] status %d / %d %s", label.c_str(), all.run.status, one.run.status,
          one.run.message.c_str());
    auto const bag = native_pairs(all.run);
    auto const pairs = native_pairs(one.run);
    CHECK(pairs.size() == 1 && std::find(bag.begin(), bag.end(), pairs.front()) != bag.end(),
          "[%s] %zu pairs, not one of the complete bag's %zu", label.c_str(), pairs.size(),
          bag.size());
    CHECK(one.hooks.spatial_join_early_stops == 1 &&
              one.hooks.spatial_join_indexed_residual_points <
                  all.hooks.spatial_join_indexed_residual_points,
          "[%s] stops %llu, second Points classified %llu of %llu", label.c_str(),
          static_cast<unsigned long long>(one.hooks.spatial_join_early_stops),
          static_cast<unsigned long long>(one.hooks.spatial_join_indexed_residual_points),
          static_cast<unsigned long long>(all.hooks.spatial_join_indexed_residual_points));
    ++g_checks;
  }
}

constexpr std::uint32_t kNameD = 51;  // second zone Read: name

std::optional<std::pair<double, double>> point_of(char const* wkb) {
  auto const x = wkb_point_ordinate(wkb, 0);
  auto const y = wkb_point_ordinate(wkb, 1);
  if (!x.has_value() || !y.has_value()) return std::nullopt;
  return std::pair{*x, *y};
}

void expect_per_pair(Observed const& o, char const* what) {
  CHECK(o.hooks.spatial_join_runs > 0 && o.hooks.spatial_join_indexed_residual_batches == 0,
        "[%s] runs %llu, residual batches %llu: served by the region index", what,
        static_cast<unsigned long long>(o.hooks.spatial_join_runs),
        static_cast<unsigned long long>(o.hooks.spatial_join_indexed_residual_batches));
}

// Residuals the region index must not serve stay per pair:
// - the residual's region operand is another geometry of the region side
//   (zones paired with the zones of the same name through a SORTed
//   EQUI_JOIN, the two 'dup' zones crosswise): exact against the host model;
// - the residual's Point-side operand is not a Point (a zone boundary
//   carried by an upstream join's SORTed pairs): region against region per
//   pair, exact against the host model.
void not_served(Executor& ex, Tables& t) {
  auto const other_region = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b, true);
    auto const zones = all_zones(b);
    auto const read = b.read(sb::kZone, sb::kZoneRows,
                             sb::zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = boundary_of(b, read);
    auto const zd = b.project(read,
                              {b.field_in(read, zone::kZoneId), b.field_in(read, zone::kName), g},
                              {{kZoneD, "zone_id2", sb::int64(false)},
                               {kNameD, "name2", sb::text(false)},
                               {kRegionD, "region2", b.occurrence_type(g)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const named = b.join(zones, zd,
                              sb::compare(b, "core:equal", "text_binary",
                                          {b.field_in(zones, zone::kName), b.field_in(zd, kNameD)}),
                              CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    // SORTed: the region side must be resident.
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(named, {{b.field_in(named, zone::kZoneId), true, false}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, sorted)),
                             within(b, dropoff_of(b, trips), b.field_in(sorted, kRegionD)));
    b.result(grouped_count(b, b.join(trips, sorted, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
  };
  std::map<std::int64_t, std::int64_t> want;
  {
    std::vector<HostZone> zones;
    for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
      zones.push_back(parse_zone(oracle::kZoneBoundaryWkb[z]));
    }
    for (std::size_t i = 0; i < oracle::kTripRows; ++i) {
      auto const pickup = point_of(oracle::kTripPickupWkb[i]);
      auto const dropoff = point_of(oracle::kTripDropoffWkb[i]);
      if (!pickup.has_value() || !dropoff.has_value()) continue;
      for (std::size_t z = 0; z < zones.size(); ++z) {
        for (std::size_t d = 0; d < zones.size(); ++d) {
          if (std::string{oracle::kZoneName[z]} != oracle::kZoneName[d]) continue;
          if (locate(zones[z], pickup->first, pickup->second) == Where::kInterior &&
              locate(zones[d], dropoff->first, dropoff->second) == Where::kInterior) {
            ++want[oracle::kZoneId[z]];
          }
        }
      }
    }
  }
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      auto const observed = run_built(ex, t, streamed, capacity, other_region);
      auto const label = std::string{"other region operand"} + (streamed ? " streamed" : "") +
                         " capacity " + std::to_string(capacity);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label.c_str(),
            observed.run.status, observed.run.message.c_str());
      auto const got = native_counts(observed.run);
      CHECK(got == want, "[%s] got %s want %s", label.c_str(), describe(got).c_str(),
            describe(want).c_str());
      expect_per_pair(observed, label.c_str());
      expect_device_maps(observed, label.c_str());
      CHECK(observed.hooks.spatial_join_residual_pairs < observed.hooks.spatial_join_pairs,
            "[%s] the per-pair residual rejected no pair", label.c_str());
      ++g_checks;
    }
  }

  // Resident only: a streamed trip geometry does not survive the SORT. Each
  // pair's pickup lies inside its first zone and on or in its second, so the
  // two zones share that point and the region conjunct holds: the count is
  // of (trip, first zone, second zone) with the pickup inside the first zone
  // and on or in the second.
  std::map<std::int64_t, std::int64_t> region_want;
  {
    std::vector<HostZone> zones;
    for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
      zones.push_back(parse_zone(oracle::kZoneBoundaryWkb[z]));
    }
    for (std::size_t i = 0; i < oracle::kTripRows; ++i) {
      auto const pickup = point_of(oracle::kTripPickupWkb[i]);
      if (!pickup.has_value()) continue;
      for (auto const& first : zones) {
        if (locate(first, pickup->first, pickup->second) != Where::kInterior) continue;
        for (std::size_t d = 0; d < zones.size(); ++d) {
          if (locate(zones[d], pickup->first, pickup->second) != Where::kExterior) {
            ++region_want[oracle::kZoneId[d]];
          }
        }
      }
    }
  }
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
    auto const observed = run_built(ex, t, false, capacity, [](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      auto const joined = within_join(b, trips, all_zones(b));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const first = b.sort(joined, {{b.field_in(joined, trip::kId), true, false}});
      auto const zd = destination_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const region = b.field_in(zd, kRegionD);
      auto const on = sb::and_(
          b, sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, first), region),
          sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, first), region));
      auto const second = b.join(first, zd, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      b.result(b.aggregate(second, {b.field_in(second, kZoneD)},
                           {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                           {{kOutZoneD, "zd", sb::int64(false)},
                            {kOutCount, "n", sb::int64(false)}}));
    });
    auto const label =
        std::string{"region operand on the Point side capacity "} + std::to_string(capacity);
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label.c_str(),
          observed.run.status, observed.run.message.c_str());
    auto const got = native_counts(observed.run);
    CHECK(got == region_want, "[%s] got %s want %s", label.c_str(), describe(got).c_str(),
          describe(region_want).c_str());
    expect_per_pair(observed, label.c_str());
    expect_device_maps(observed, label.c_str());
    ++g_checks;
  }
}

void faults(Executor& ex, Tables& t, Context const& context) {
  auto const build = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b, true);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on =
        sb::and_(b, within(b, pickup_of(b, trips), boundary_of(b, zones)),
                 sb::dwithin(b, dropoff_of(b, trips), boundary_of(b, zones), radius(b, 0.75)));
    b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
  };
  auto const baseline = context.spatial_owned_bytes();
  for (auto const streamed : {false, true}) {
    auto const name = std::string{"faults indexed DWithin residual"} +
                      (streamed ? " streamed" : "");
    auto const& expected = find_case("sj3_intra_dwithin");
    inject_every_spatial_call(
        name, 6,
        [&](std::uint64_t n) {
          auto observed = run_built(ex, t, streamed, 3, build, n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) { compare_case(check, run, expected); },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  CHECK(context.spatial_owned_bytes() == baseline, "indexed residual faults: final baseline");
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
    sections("intra_zone", [&] { intra_zone(executor, tables); });
    sections("siblings", [&] { siblings(executor, tables); });
    sections("cursor_capacity", [&] { cursor_capacity(executor, tables); });
    sections("paging", [&] { paging(executor, tables); });
    sections("limit_stop", [&] { limit_stop(executor, tables); });
    sections("not_served", [&] { not_served(executor, tables); });
    sections("faults", [&] { faults(executor, tables, context); });
  }
  sections.finish();
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("SPATIAL_JOIN residuals served by the region index (PostgreSQL oracle): %d checks "
              "PASS\n",
              g_checks);
  return 0;
}
