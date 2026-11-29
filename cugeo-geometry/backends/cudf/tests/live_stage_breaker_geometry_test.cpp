// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Streamed geometry across stage breakers on the GPU, through the public C
// ABI, over the stage oracle's `trip` (48 Points: NULL, EMPTY, many on zone
// boundaries) and `zone` tables, the trips streamed in contiguous chunks
// [0,17) [17,17) [17,30) [30,48) and one row per chunk.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

// Point geometry through TOP_K / LIMIT / SORT over the streamed trips (Q4,
// q4-x-bottom-tip): the breaker carries the decoded Points of its rows; the
// join (and ST_X) read them after the stream. A SORT then LIMIT is the same
// relation as the TOP_K, so it meets the TOP_K's oracle. A geometry no
// consumer reads after the breaker is not carried.
void geometry_through_breakers(Executor& ex, Tables& t) {
  auto const carried = [](char const* label) {
    return [label](Observed const& o, bool streamed) {
      CHECK(!streamed || o.hooks.carried_geometry_rows > 0, "[%s] carried Point rows", label);
      CHECK(streamed || o.hooks.carried_geometry_rows == 0, "[%s] nothing carried resident",
            label);
    };
  };
  struct Form final {
    char const* oracle;
    bool descending;
    std::uint64_t limit;
    bool plain_limit;
  };
  for (auto const& form : {Form{"sj2_topk_join", true, 12, false},
                           Form{"sj2_bottom_join", false, 9, false},
                           Form{"sj2_limit_join", false, 20, true}}) {
    expect_oracle(ex, t, form.oracle, form.oracle, [&](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      std::uint64_t kept{};
      if (form.plain_limit) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        kept = b.limit(trips, form.limit);
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        kept = b.top_k(trips, {{b.field_in(trips, trip::kTip), form.descending, false}},
                       form.limit);
      }
      b.result(grouped_count(b, within_join(b, kept, all_zones(b))));
    }, false, carried(form.oracle));
  }
  // SORT (tip DESC NULLS LAST, id) -> LIMIT 12 -> join: sj2_topk_join.
  auto const sorted_trips = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    return b.sort(trips, {{b.field_in(trips, trip::kTip), true, false},
                          {b.field_in(trips, trip::kId), false, false}});
  };
  expect_oracle(ex, t, "sj2_topk_join", "join through SORT then LIMIT", [&](StageProgramBuilder& b) {
    auto const sorted = sorted_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.limit(sorted, 12);
    b.result(grouped_count(b, within_join(b, kept, all_zones(b))));
  }, false, carried("sj2_topk_join via SORT"));
  g_trip_only = true;
  expect_oracle(ex, t, "sj2_topk_x", "ST_X through SORT then LIMIT", [&](StageProgramBuilder& b) {
    auto const sorted = sorted_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.limit(sorted, 5);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(kept, {b.field_in(kept, trip::kId), sb::st_x(b, pickup_of(b, kept))},
                       {{kOutTripId, "id", sb::int64(false)}, {kOutX, "x", sb::float64(true)}}));
  }, false, carried("sj2_topk_x via SORT"));
  // The pickup is decoded for the FILTER (ST_X(pickup) IS NOT NULL) but read
  // by nothing after the SORT: nothing is carried, and the streamed ids
  // equal the resident ones.
  {
    auto const build = [](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const kept =
          b.filter(trips, sb::not_(b, sb::is_null(b, sb::st_x(b, pickup_of(b, trips)))));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const sorted = b.sort(kept, {{b.field_in(kept, trip::kTip), true, false},
                                        {b.field_in(kept, trip::kId), false, false}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(sorted, {b.field_in(sorted, trip::kId)},
                         {{kOutTripId, "id", sb::int64(false)}}));
    };
    auto const resident = run_built(ex, t, false, 0, build);
    auto const streamed = run_built(ex, t, true, 0, build);
    ++g_checks;
    CHECK(resident.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && resident.run.result->rows > 0,
          "dead geometry after SORT resident: status %d %s", resident.run.status,
          resident.run.message.c_str());
    same_result("dead geometry after SORT streamed", streamed.run, resident.run);
    CHECK(streamed.hooks.carried_geometry_rows == 0,
          "dead geometry after SORT: %llu carried Point rows",
          static_cast<unsigned long long>(streamed.hooks.carried_geometry_rows));
  }
  expect_oracle(ex, t, "sj2_topk_x", "ST_X through TOP_K", [](StageProgramBuilder& b) {
    auto const trips = all_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    auto const kept = b.top_k(trips, {{b.field_in(trips, trip::kTip), true, false}}, 5);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(kept, {b.field_in(kept, trip::kId), sb::st_x(b, pickup_of(b, kept))},
                       {{kOutTripId, "id", sb::int64(false)}, {kOutX, "x", sb::float64(true)}}));
  }, false, carried("sj2_topk_x"));
  g_trip_only = false;
}

// READ trip -> FILTER -> PROJECT -> TOP_K: DWithin(pickup, POINT (5 5), 100),
// Project (id, distance, pickup), the 4 nearest by (distance, id) -> PROJECT
// (id, ST_X, ST_Y) of the kept pickup. With `handover`, a VALUE term hands
// the DWithin's distance to the projected ST_Distance.
void build_metric_top_k(StageProgramBuilder& b, bool handover) {
  constexpr std::uint32_t kOutDistance = 1501;
  constexpr std::uint32_t kOutPickup = 1502;
  constexpr std::uint32_t kOutY = 1503;
  auto const trips = all_trips(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const radius = b.literal(sb::float64(false), true, sb::float_bits(100.0));
  auto const within =
      sb::dwithin(b, pickup_of(b, trips), b.literal_geometry("POINT (5 5)"), radius);
  auto const filter = b.filter(trips, within);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = sb::distance(b, pickup_of(b, filter), b.literal_geometry("POINT (5 5)"));
  if (handover) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, within, d);
  auto const project =
      b.project(filter, {b.field_in(filter, trip::kId), d, b.field_in(filter, trip::kPickupWkb)},
                {{kOutTripId, "id", sb::int64(false)},
                 {kOutDistance, "d", b.occurrence_type(d)},
                 {kOutPickup, "pickup", sb::binary(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  auto const top = b.top_k(project,
                           {{b.field_in(project, kOutDistance), false, false},
                            {b.field_in(project, kOutTripId), false, false}},
                           4);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g = sb::geom_from_wkb(b, b.field_in(top, kOutPickup), sb::kPointFamily);
  b.result(b.project(top, {b.field_in(top, kOutTripId), sb::st_x(b, g), sb::st_y(b, g)},
                     {{kOutTripId, "id", sb::int64(false)},
                      {kOutX, "x", sb::float64(true)},
                      {kOutY, "y", sb::float64(true)}}));
}

// The TopK carries its winners' Points and shrinks them back to the winners
// after every merge: per chunk at most its own winners, the merge of two
// winner sets and the shrunk winners (3 * 4 rows + 4 = 16). With and without
// the distance handover, resident, streamed and one row per chunk, all
// bit-identical to the resident run without it, which holds the 4 nearest
// non-NULL Points. `results` runs those comparisons; `faults` injects a
// failure into the streamed handover run's spatial calls.
void metric_top_k_geometry(Executor& ex, Tables& t, Chunks& single, Context const& context,
                           bool results, bool faults) {
  g_trip_only = true;
  auto const program = [](bool handover) {
    return [handover](StageProgramBuilder& b) { build_metric_top_k(b, handover); };
  };
  auto const reference = run_built(ex, t, false, 0, program(false));
  ++g_checks;
  CHECK(reference.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && reference.run.result->rows == 4,
        "metric TopK geometry reference: status %d %s", reference.run.status,
        reference.run.message.c_str());
  if (results) {
    for (auto const handover : {false, true}) {
      for (auto const mode : {0, 1, 2}) {  // resident, streamed, one row per chunk
        if (mode == 2) std::swap(t.chunks, single);
        auto const observed = run_built(ex, t, mode != 0, 0, program(handover));
        if (mode == 2) std::swap(t.chunks, single);
        auto const label = std::string{"metric TopK geometry "} +
                           (handover ? "handover" : "generic") +
                           (mode == 0 ? " resident" : mode == 1 ? " streamed" : " one row per chunk");
        same_result(label, observed.run, reference.run);
        auto const& hooks = observed.hooks;
        auto const chunks = mode == 2 ? single.tables.size() : t.chunks.tables.size();
        ++g_checks;
        CHECK((mode == 0) == (hooks.carried_geometry_rows == 0) &&
                  hooks.carried_geometry_rows <= 16 * chunks,
              "[%s] %llu carried Point rows over %zu chunks", label.c_str(),
              static_cast<unsigned long long>(hooks.carried_geometry_rows), chunks);
        CHECK(handover == (hooks.point_metric.reused != 0),
              "[%s] %llu distances read from the DWithin", label.c_str(),
              static_cast<unsigned long long>(hooks.point_metric.reused));
      }
    }
  }
  if (faults) {
    auto const baseline = context.spatial_owned_bytes();
    inject_every_spatial_call(
        "faults metric TopK geometry handover streamed", 3,
        [&](std::uint64_t n) {
          auto observed = run_built(ex, t, true, 0, program(true), n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) { same_result(check, run, reference.run); },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  g_trip_only = false;
}

// A breaker whose own sort key reads the geometry (ORDER BY ST_X(pickup),
// id) while nothing after it does: the kept rows keep their Points, which the
// SORT's final order and each TOP_K merge evaluate again. Streamed and one
// row per chunk equal the resident run.
void sort_keys_read_geometry(Executor& ex, Tables& t, Chunks& single) {
  g_trip_only = true;
  for (auto const top_k : {false, true}) {
    auto const build = [top_k](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      b.begin_stage(top_k ? CUGEO_GEOMETRY_CUDF_IMPL_TOP_K : CUGEO_GEOMETRY_CUDF_IMPL_SORT,
                    top_k ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<sb::KeySpec> keys{{sb::st_x(b, pickup_of(b, trips)), true, false},
                                    {b.field_in(trips, trip::kId), false, false}};
      auto const kept = top_k ? b.top_k(trips, keys, 7) : b.sort(trips, keys);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(kept, {b.field_in(kept, trip::kId)},
                         {{kOutTripId, "id", sb::int64(false)}}));
    };
    auto const name = std::string{top_k ? "TOP_K" : "SORT"} + " by ST_X(pickup)";
    auto const resident = run_built(ex, t, false, 0, build);
    ++g_checks;
    CHECK(resident.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
              resident.run.result->rows == (top_k ? 7 : oracle::kTripRows),
          "[%s resident] status %d %s", name.c_str(), resident.run.status,
          resident.run.message.c_str());
    for (auto const one_row : {false, true}) {
      if (one_row) std::swap(t.chunks, single);
      auto const observed = run_built(ex, t, true, 0, build);
      if (one_row) std::swap(t.chunks, single);
      auto const label = name + (one_row ? " one row per chunk" : " streamed");
      same_result(label, observed.run, resident.run);
      ++g_checks;
      CHECK(observed.hooks.carried_geometry_rows > 0, "[%s] nothing carried", label.c_str());
    }
  }
  g_trip_only = false;
}

// Adversarial review cases: geometry read only after the breaker, through a
// lineage slot, a fan-out of repeated ids, a LEFT join's null-extended
// pages and fused/generic consumers, each against the PostgreSQL oracle (or
// the resident run where no oracle row set exists) at page capacities 0, 1
// and 3, streamed in chunks and one row per chunk.
void review_adversarial(Executor& ex, Tables& t, Chunks& single) {
  auto const both_chunkings = [&](char const* oracle, std::string const& label,
                                  Program const& build) {
    expect_oracle(ex, t, oracle, label, build);
    std::swap(t.chunks, single);
    expect_oracle(ex, t, oracle, label + " one row per chunk", build);
    std::swap(t.chunks, single);
  };
  // zone JOIN trip ON Contains(boundary, pickup) -> SORT / TOP_K by
  // (zone_id[, ST_Y(dropoff)]) -> FILTER Intersects(boundary, dropoff): the
  // dropoff is read only after the breaker, on the trip lineage slot, with a
  // trip repeated across zones.
  for (auto const form : {0, 1, 2}) {
    both_chunkings("sj2_intra_zone_pairs",
                   std::string{"intra-zone dropoff after "} +
                       (form == 0 ? "SORT" : form == 1 ? "TOP_K" : "SORT by ST_Y(dropoff)"),
                   [form](StageProgramBuilder& b) {
                     auto const trips = all_trips(b, true);
                     auto const zones = all_zones(b);
                     b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                     auto const joined = b.join(
                         zones, trips,
                         sb::spatial_predicate(b, "spatial:contains", boundary_of(b, zones),
                                               pickup_of(b, trips)),
                         CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                     b.begin_stage(form == 1 ? CUGEO_GEOMETRY_CUDF_IMPL_TOP_K : CUGEO_GEOMETRY_CUDF_IMPL_SORT,
                                   form == 1 ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                     std::vector<sb::KeySpec> keys{{b.field_in(joined, zone::kZoneId), false, false}};
                     if (form == 2) keys.push_back({sb::st_y(b, dropoff_of(b, joined)), true, false});
                     auto const kept =
                         form == 1 ? b.top_k(joined, keys, 1000) : b.sort(joined, keys);
                     b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                     auto const filtered = b.filter(
                         kept, sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, kept),
                                                     dropoff_of(b, kept)));
                     b.result(project_pairs(b, filtered));
                   });
  }
  // Q11 core with a SORT between the joins: the second join reads the
  // SORT's carried dropoff of the first join's pairs.
  both_chunkings("sj2_q11_core", "Q11-core through SORT", [](StageProgramBuilder& b) {
    auto const trips = all_trips(b, true);
    auto const zones = all_zones(b);
    auto const first = within_join(b, trips, zones);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(first, {{b.field_in(first, zone::kZoneId), true, false}});
    auto const zd = destination_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const second = b.join(
        sorted, zd,
        sb::spatial_predicate(b, "spatial:within", dropoff_of(b, sorted), b.field_in(zd, kRegionD)),
        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const counted = b.filter(
        second, sb::not_(b, sb::compare(b, "core:equal", "int64",
                                        {b.field_in(second, zone::kZoneId),
                                         b.field_in(second, kZoneD)})));
    b.result(keyless_count(b, counted));
  });
  // SORT -> SPATIAL_JOIN's region reduction reading the carried Points.
  both_chunkings("sj_q4_within", "region reduction after SORT",
                 [](StageProgramBuilder& b) {
                   auto const trips = all_trips(b);
                   auto const zones = all_zones(b);
                   b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                   auto const sorted = b.sort(trips, {{b.field_in(trips, trip::kTip), true, true},
                                                      {b.field_in(trips, trip::kId), true, false}});
                   b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                   auto const joined = b.join(
                       sorted, zones,
                       sb::spatial_predicate(b, "spatial:within", pickup_of(b, sorted),
                                             boundary_of(b, zones)),
                       CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                   b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
                   auto const aggregated =
                       b.aggregate(joined, {b.field_in(joined, zone::kZoneId)},
                                   {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                   {{kOutZoneId, "zone_id", sb::int64(false)},
                                    {kOutCount, "n", sb::int64(false)}});
                   b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, joined, aggregated);
                   b.result(aggregated);
                 });
  // trip LEFT JOIN zone ON Within AND zone_id <> 5 -> breaker -> (id,
  // zone_id): geometry dead after the breaker (the null-extended boundary,
  // the streamed pickup), or the preserved pickup read by a FILTER that
  // keeps every row (ST_X(pickup) IS NULL OR NOT ST_X(pickup) IS NULL).
  for (auto const form : {0, 1, 2, 3}) {
    for (auto const read_pickup : {false, true}) {
      auto const label = std::string{"LEFT point pairs through "} +
                         (form == 0 ? "SORT" : form == 1 ? "TOP_K 48" : form == 2 ? "TOP_K 100" : "LIMIT 100") +
                         (read_pickup ? " reading pickup" : " dead geometry");
      both_chunkings("lj_point_pairs", label, [form, read_pickup](StageProgramBuilder& b) {
        auto const trips = all_trips(b);
        auto const zones = all_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const on = sb::and_(
            b, sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones)),
            sb::not_(b, sb::compare(b, "core:equal", "int64",
                                    {b.field_in(zones, zone::kZoneId),
                                     b.literal(sb::int64(false), true, sb::signed_bits(5))})));
        auto const joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
        auto const keys = [&] {
          return std::vector<sb::KeySpec>{{b.field_in(joined, trip::kId), true, false},
                                          {b.field_in(joined, zone::kZoneId), false, true}};
        };
        std::uint64_t kept{};
        if (form == 0) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          kept = b.sort(joined, keys());
        } else if (form == 3) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          kept = b.limit(joined, 100);
        } else {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
          kept = b.top_k(joined, keys(), form == 1 ? 48 : 100);
        }
        if (read_pickup) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const null_x = [&] { return sb::is_null(b, sb::st_x(b, pickup_of(b, kept))); };
          kept = b.filter(kept, sb::or_(b, null_x(), sb::not_(b, null_x())));
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(kept, {b.field_in(kept, trip::kId), b.field_in(kept, zone::kZoneId)},
                           {{kOutTripId, "id", sb::int64(false)},
                            {kOutZoneId, "zone_id", sb::int64(true)}}));
      });
    }
  }
  // The same LEFT pairs publishing (id, zone_id, ST_X(pickup)) after a SORT:
  // streamed (carried, merged with the null-extended pages' preserved side)
  // equals resident.
  {
    auto const build = [](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      auto const zones = all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const joined = b.join(
          trips, zones,
          sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones)),
          CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const kept = b.sort(joined, {{b.field_in(joined, trip::kId), true, false},
                                        {b.field_in(joined, zone::kZoneId), false, true}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(kept,
                         {b.field_in(kept, trip::kId), b.field_in(kept, zone::kZoneId),
                          sb::st_x(b, pickup_of(b, kept))},
                         {{kOutTripId, "id", sb::int64(false)},
                          {kOutZoneId, "zone_id", sb::int64(true)},
                          {kOutX, "x", sb::float64(true)}}));
    };
    auto const resident = run_built(ex, t, false, 0, build);
    ++g_checks;
    CHECK(resident.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "LEFT x resident: %d %s", resident.run.status,
          resident.run.message.c_str());
    for (auto const one_row : {false, true}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        if (one_row) std::swap(t.chunks, single);
        auto const observed = run_built(ex, t, true, capacity, build);
        if (one_row) std::swap(t.chunks, single);
        same_result(std::string{"LEFT x streamed"} + (one_row ? " one row" : "") + " capacity " +
                        std::to_string(capacity),
                    observed.run, resident.run);
      }
    }
  }
  // A geometry read only by a later breaker's key (SORT by id -> TOP_K by
  // ST_X(pickup) through a renaming PROJECT): the first SORT must keep it.
  g_trip_only = true;
  {
    constexpr std::uint32_t kRenamed = 1601;
    auto const build = [](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const sorted = b.sort(trips, {{b.field_in(trips, trip::kId), true, false}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const renamed = b.project(
          sorted, {b.field_in(sorted, trip::kId), b.field_in(sorted, trip::kPickupWkb)},
          {{kOutTripId, "id", sb::int64(false)}, {kRenamed, "p2", sb::binary(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      auto const g = sb::geom_from_wkb(b, b.field_in(renamed, kRenamed), sb::kPointFamily);
      auto const top = b.top_k(renamed, {{sb::st_x(b, g), true, false},
                                         {b.field_in(renamed, kOutTripId), false, false}},
                               7);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(top, {b.field_in(top, kOutTripId)}, {{kOutTripId, "id", sb::int64(false)}}));
    };
    auto const resident = run_built(ex, t, false, 0, build);
    ++g_checks;
    CHECK(resident.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && resident.run.result->rows == 7,
          "key-only geometry resident: %d %s", resident.run.status, resident.run.message.c_str());
    for (auto const one_row : {false, true}) {
      if (one_row) std::swap(t.chunks, single);
      auto const observed = run_built(ex, t, true, 0, build);
      if (one_row) std::swap(t.chunks, single);
      same_result(std::string{"key-only geometry streamed"} + (one_row ? " one row" : ""),
                  observed.run, resident.run);
    }
  }
  g_trip_only = false;
}

// `run` with its native GeoArrow Point column (the second) as Float64 X and
// Y columns: NULL for a NULL row and for an EMPTY one (NaN ordinates), whose
// ST_X and ST_Y are NULL.
Run point_xy(Run run) {
  if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return run;
  auto& host = *run.result;
  CHECK(host.columns.size() == 2, "%zu columns", host.columns.size());
  auto const points = host.columns[1];
  CHECK(points.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW && points.geometry_type == 1 &&
            points.values.size() == host.rows * 2 * sizeof(double),
        "geometry column layout %u type %u", points.layout, points.geometry_type);
  host.columns.pop_back();
  for (std::size_t axis = 0; axis < 2; ++axis) {
    HostColumn column;
    column.logical = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    column.nullable = true;
    for (std::size_t row = 0; row < host.rows; ++row) {
      auto const value = points.fixed<double>(axis * host.rows + row);
      auto const present = points.valid(row) && !std::isnan(value);
      column.validity.push_back(present ? 1 : 0);
      auto const bytes = reinterpret_cast<std::uint8_t const*>(&value);
      column.values.insert(column.values.end(), bytes, bytes + sizeof(value));
    }
    host.columns.push_back(std::move(column));
  }
  return run;
}

// Parts of one layout merge in it, with no conversion ("Merged layouts" in
// contracts/carried-geometry.md): every trip chunk decodes its pickups in the
// Point layout, so the SORT merges them with no region-layout gather
// (StageRuntimeTestHooks::region_layout_merges). trip -> SORT (tip DESC
// NULLS LAST, id) -> RESULT (id, pickup as GeoArrow Point), resident and
// streamed in chunks and one row per chunk, against bm_point_sort_xy's X
// and Y.
void point_merge_layout(Executor& ex, Tables& t, Chunks& single) {
  constexpr std::uint32_t kOutPickup = 1601;
  auto const build = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(trips, {{b.field_in(trips, trip::kTip), true, false},
                                       {b.field_in(trips, trip::kId), false, false}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const pickup = pickup_of(b, sorted);
    auto const project =
        b.project(sorted, {b.field_in(sorted, trip::kId), pickup},
                  {{kOutTripId, "id", sb::int64(false)},
                   {kOutPickup, "pickup", b.occurrence_type(pickup)}});
    b.result(project, std::vector<sb::FieldSpec>{
                          {kOutTripId, "id", sb::int64(false)},
                          {kOutPickup, "pickup", b.field_type(project, kOutPickup), 0,
                           CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, 1}});
  };
  g_trip_only = true;
  compare_case("Point SORT GeoArrow resident", point_xy(run_built(ex, t, false, 0, build).run),
               find_case("bm_point_sort_xy"));
  for (auto const one_row : {false, true}) {
    if (one_row) std::swap(t.chunks, single);
    auto const observed = run_built(ex, t, true, 0, build);
    if (one_row) std::swap(t.chunks, single);
    auto const check =
        std::string{"Point SORT GeoArrow streamed"} + (one_row ? " one row per chunk" : "");
    compare_case(check, point_xy(observed.run), find_case("bm_point_sort_xy"));
    ++g_checks;
    CHECK(observed.hooks.carried_geometry_rows > 0 && observed.hooks.region_layout_merges == 0,
          "[%s] %llu rows carried, %llu region-layout merges", check.c_str(),
          static_cast<unsigned long long>(observed.hooks.carried_geometry_rows),
          static_cast<unsigned long long>(observed.hooks.region_layout_merges));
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
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  Chunks single;
  single.input_id = sb::kTrip;
  single.total_rows = oracle::kTripRows;
  std::vector<std::size_t> row_bounds(oracle::kTripRows + 1);
  std::iota(row_bounds.begin(), row_bounds.end(), std::size_t{0});
  append_chunks(single, row_bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("geometry_through_breakers", [&] { geometry_through_breakers(executor, tables); });
    sections("metric_top_k_geometry",
             [&] { metric_top_k_geometry(executor, tables, single, context, true, true); });
    // The two halves of metric_top_k_geometry, for separate sanitizer entries.
    sections.named_only("metric_top_k_geometry_results",
             [&] { metric_top_k_geometry(executor, tables, single, context, true, false); });
    sections.named_only("metric_top_k_geometry_faults",
             [&] { metric_top_k_geometry(executor, tables, single, context, false, true); });
    sections("sort_keys_read_geometry",
             [&] { sort_keys_read_geometry(executor, tables, single); });
    sections("review_adversarial", [&] { review_adversarial(executor, tables, single); });
    sections("point_merge_layout", [&] { point_merge_layout(executor, tables, single); });
  }
  sections.finish();
  for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("streamed geometry across breakers (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
