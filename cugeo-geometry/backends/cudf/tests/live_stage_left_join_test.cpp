// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda_runtime_api.h>

#include <cstdlib>
#include <limits>
#include <optional>
#include <string_view>

namespace {

// Output field ids of the programs below.
constexpr std::uint32_t kOutZone = 950;
constexpr std::uint32_t kLjName = 951;
constexpr std::uint32_t kOutRide = 952;
constexpr std::uint32_t kOutValid = 953;
constexpr std::uint32_t kOutRows = 954;
constexpr std::uint32_t kOutAvgFare = 955;
constexpr std::uint32_t kLjSum = 956;
constexpr std::uint32_t kOutMaxFare = 957;
constexpr std::uint32_t kOutMin = 958;
constexpr std::uint32_t kLjMax = 959;
constexpr std::uint32_t kOutVendor = 960;
constexpr std::uint32_t kOutMonth = 961;
constexpr std::uint32_t kOutZoneValid = 962;
constexpr std::uint32_t kOutTrip = 963;
constexpr std::uint32_t kOutZone2 = 964;
constexpr std::uint32_t kPickup2 = 42;  // second trip Read: pickup geometry
constexpr std::uint32_t kId2 = 43;      // second trip Read: id

std::uint64_t q10_trips(StageProgramBuilder& b, bool dropoff = false) {
  std::vector<std::uint32_t> fields{trip::kId,     trip::kPickupWkb,  trip::kFare,
                                    trip::kVendor, trip::kPassengers, trip::kPickupTsUs,
                                    trip::kDropoffTs};
  if (dropoff) fields.push_back(trip::kDropoffWkb);
  std::vector<sb::FieldSpec> specs;
  for (auto const id : fields) specs.push_back(sb::trip_field(id));
  return b.read(sb::kTrip, sb::kTripRows, specs);
}

std::uint64_t int64_literal(StageProgramBuilder& b, std::int64_t value) {
  return b.literal(sb::int64(false), true, sb::signed_bits(value));
}

// t.id < bound, over `relation`'s trip id.
std::uint64_t id_below(StageProgramBuilder& b, std::uint64_t relation, std::int64_t bound,
                       std::uint32_t field = trip::kId) {
  return sb::compare(b, "core:less_than", "int64",
                     {b.field_in(relation, field), int64_literal(b, bound)});
}

// The join's residual conjunct (built in the join stage), if any.
using Residual = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t zones,
                                             std::uint64_t trips)>;

// zone LEFT JOIN trip ON ST_Within(pickup, boundary) [AND residual].
std::uint64_t zone_left_trip(StageProgramBuilder& b, std::uint64_t zones, std::uint64_t trips,
                             Residual const& residual = {}) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones));
  if (residual) on = sb::and_(b, on, residual(b, zones, trips));
  return b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
}

std::uint64_t trips_below(StageProgramBuilder& b, std::uint64_t trips, std::int64_t bound) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  return b.filter(trips, id_below(b, trips, bound));
}

std::uint64_t sort_by(StageProgramBuilder& b, std::uint64_t input,
                      std::vector<std::uint32_t> const& fields) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<sb::KeySpec> keys;
  for (auto const field : fields) keys.push_back({b.field_in(input, field), false, false});
  return b.sort(input, keys);
}

// The Q10 aggregate over a zone LEFT JOIN trip: zone_id, name, AVG(dropoff -
// pickup), COUNT(t.id), COUNT(*), AVG(fare), SUM(passengers), MAX(fare),
// ORDER BY zone_id.
void q10_tail(StageProgramBuilder& b, std::uint64_t joined) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const ride = sb::subtract_timestamp(b, b.field_in(joined, trip::kDropoffTs),
                                           b.field_in(joined, trip::kPickupTsUs));
  auto const aggregated = b.aggregate(
      joined, {b.field_in(joined, zone::kZoneId), b.field_in(joined, zone::kName)},
      {{sb::AggKind::AVG, ride, sb::duration_us(true)},
       {sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kId), sb::int64(false)},
       {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
       {sb::AggKind::AVG, b.field_in(joined, trip::kFare), sb::numeric(true)},
       {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)},
       {sb::AggKind::MAX, b.field_in(joined, trip::kFare), sb::decimal(15, 2, true)}},
      {{kOutZone, "zone_id", sb::int64(false)},
       {kLjName, "name", sb::text(false)},
       {kOutRide, "avg_ride", sb::duration_us(true)},
       {kOutValid, "trips", sb::int64(false)},
       {kOutRows, "rows", sb::int64(false)},
       {kOutAvgFare, "avg_fare", sb::numeric(true)},
       {kLjSum, "passengers", sb::int64(true)},
       {kOutMaxFare, "max_fare", sb::decimal(15, 2, true)}});
  b.result(sort_by(b, aggregated, {kOutZone}));
}

// keys zone_id -> COUNT(*), COUNT(<valid>) ORDER BY zone_id.
void count_by_zone(StageProgramBuilder& b, std::uint64_t joined, std::uint32_t zone_field,
                   std::uint32_t valid_field) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const aggregated = b.aggregate(
      joined, {b.field_in(joined, zone_field)},
      {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
       {sb::AggKind::COUNT_VALID, b.field_in(joined, valid_field), sb::int64(false)}},
      {{kOutZone, "zone_id", sb::int64(false)},
       {kOutRows, "rows", sb::int64(false)},
       {kOutValid, "trips", sb::int64(false)}});
  b.result(sort_by(b, aggregated, {kOutZone}));
}

std::uint64_t in_names(StageProgramBuilder& b, std::uint64_t zones) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  return b.filter(zones, sb::compare(b, "core:in_list", "text_binary",
                                     {b.field_in(zones, zone::kName), b.literal_text("dup"),
                                      b.literal_text("hole")}));
}

// The unmatched-row telemetry of a program whose oracle rows show `unmatched`
// null-extended preserved rows (at most; residual-free forms exactly).
std::function<void(Observed const&, bool)> unmatched_rows(std::uint64_t expected) {
  return [expected](Observed const& observed, bool) {
    CHECK(observed.hooks.spatial_join_unmatched_rows == expected,
          "unmatched rows %llu, want %llu",
          static_cast<unsigned long long>(observed.hooks.spatial_join_unmatched_rows),
          static_cast<unsigned long long>(expected));
    CHECK(observed.hooks.spatial_join_index_preparations <= 1, "one index per execution");
  };
}


void region_preserving(Executor& ex, Tables& t) {
  expect_oracle(ex, t, "lj_q10", "Q10 LEFT residual id", [](StageProgramBuilder& b) {
    q10_tail(b, zone_left_trip(b, all_zones(b), q10_trips(b),
                               [](StageProgramBuilder& b2, std::uint64_t, std::uint64_t trips) {
                                 return id_below(b2, trips, 1012);
                               }));
  }, false, unmatched_rows(2));
  expect_oracle(ex, t, "lj_q10", "Q10 LEFT prefiltered", [](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    q10_tail(b, zone_left_trip(b, zones, trips_below(b, q10_trips(b), 1012)));
  }, false, unmatched_rows(2));
  // A residual over the preserved side that fails for every pair of zone 1:
  // zone 1 is still emitted (COUNT(*) 1, COUNT(t.id) 0, NULL aggregates).
  expect_oracle(ex, t, "lj_residual_region", "residual fails for zone 1",
                [](StageProgramBuilder& b) {
                  q10_tail(b, zone_left_trip(b, all_zones(b), q10_trips(b),
                                             [](StageProgramBuilder& b2, std::uint64_t zones,
                                                std::uint64_t) {
                                               return sb::not_(
                                                   b2, sb::compare(b2, "core:equal", "int64",
                                                                   {b2.field_in(zones, zone::kZoneId),
                                                                    int64_literal(b2, 1)}));
                                             }));
                }, false, unmatched_rows(3));
  // A residual that fails for every pair: every zone unmatched.
  expect_oracle(ex, t, "lj_residual_none", "residual fails everywhere",
                [](StageProgramBuilder& b) {
                  q10_tail(b, zone_left_trip(b, all_zones(b), q10_trips(b),
                                             [](StageProgramBuilder& b2, std::uint64_t,
                                                std::uint64_t trips) {
                                               return sb::compare(
                                                   b2, "core:less_than", "int32",
                                                   {b2.literal(sb::int32(false), true,
                                                               sb::signed_bits(100)),
                                                    b2.field_in(trips, trip::kPassengers)});
                                             }));
                }, false, unmatched_rows(5));
  // Every Point row filtered away (each streamed chunk empty).
  expect_oracle(ex, t, "lj_empty_points", "empty Point side", [](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    q10_tail(b, zone_left_trip(b, zones, trips_below(b, q10_trips(b), 0)));
  }, false, unmatched_rows(5));
  // Region-first DWithin (REGION_POINT) with a residual.
  expect_oracle(ex, t, "lj_dwithin", "DWithin LEFT", [](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    auto const trips = all_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::and_(b, sb::dwithin(b, boundary_of(b, zones), pickup_of(b, trips),
                                            radius(b, 0.25)),
                             id_below(b, trips, 1010));
    count_by_zone(b, b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT), zone::kZoneId, trip::kId);
  });
  // MIN/MAX over null-extended rows (Timestamp, Text, Decimal).
  auto const minmax = [](StageProgramBuilder& b, std::uint64_t joined) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const ts = [&] { return b.field_in(joined, trip::kPickupTsUs); };
    auto const aggregated = b.aggregate(
        joined, {b.field_in(joined, zone::kZoneId), b.field_in(joined, zone::kName)},
        {{sb::AggKind::MIN, ts(), sb::timestamp_us(true)},
         {sb::AggKind::MAX, ts(), sb::timestamp_us(true)},
         {sb::AggKind::MIN, b.field_in(joined, trip::kVendor), sb::text(true)},
         {sb::AggKind::MAX, b.field_in(joined, trip::kFare), sb::decimal(15, 2, true)}},
        {{kOutZone, "zone_id", sb::int64(false)},
         {kLjName, "name", sb::text(false)},
         {kOutMin, "first_pickup", sb::timestamp_us(true)},
         {kLjMax, "last_pickup", sb::timestamp_us(true)},
         {kOutVendor, "vendor", sb::text(true)},
         {kOutMaxFare, "max_fare", sb::decimal(15, 2, true)}});
    b.result(sort_by(b, aggregated, {kOutZone}));
  };
  expect_oracle(ex, t, "lj_minmax", "MIN/MAX over INNER PAIRS", [&](StageProgramBuilder& b) {
    auto const trips = q10_trips(b);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    minmax(b, b.join(trips, zones,
                     sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                           boundary_of(b, zones)),
                     CUGEO_GEOMETRY_CUDF_JOIN_INNER));
  });
  expect_oracle(ex, t, "lj_minmax_left", "MIN/MAX over LEFT PAIRS", [&](StageProgramBuilder& b) {
    minmax(b, zone_left_trip(b, all_zones(b), q10_trips(b),
                             [](StageProgramBuilder& b2, std::uint64_t, std::uint64_t trips) {
                               return id_below(b2, trips, 1012);
                             }));
  });
}

// A NULL region row (zone_n zone 6) is preserved and never matched.
void null_region(Executor& ex, Tables& t, Context const& context) {
  Tables nt = t;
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
  nt.zone = table.import(sb::kZone, sb::kZoneRows);
  expect_oracle(ex, nt, "lj_null_region", "NULL region row preserved",
                [](StageProgramBuilder& b) {
                  auto const zones =
                      b.read(sb::kZone, sb::kZoneRows,
                             {{zone::kZoneId, "zone_id", sb::int64(false)},
                              {zone::kName, "name", sb::text(false)},
                              {zone::kBoundaryWkb, "boundary_wkb", sb::binary(true)}});
                  count_by_zone(b, zone_left_trip(b, zones, all_trips(b)), zone::kZoneId,
                                trip::kId);
                }, false, unmatched_rows(3));
  cugeo_geometry_cudf_table_release(nt.zone);
}

// An empty Point input: a zero-row trip table, resident, and streamed as
// one empty chunk. Every zone is unmatched.
void empty_point_input(Executor& ex, Tables& t, Context const& context) {
  Tables nt = t;
  nt.trip = import_trip(context, 0, 0);
  nt.chunks = Chunks{};
  nt.chunks.input_id = sb::kTrip;
  nt.chunks.total_rows = 0;
  nt.chunks.tables.push_back(import_trip(context, 0, 0));
  nt.chunks.firsts.push_back(0);
  expect_oracle(ex, nt, "lj_empty_points", "empty trip table", [](StageProgramBuilder& b) {
    q10_tail(b, zone_left_trip(b, all_zones(b), q10_trips(b)));
  }, false, unmatched_rows(5));
  cugeo_geometry_cudf_table_release(nt.chunks.tables.front());
  cugeo_geometry_cudf_table_release(nt.trip);
}


void anti_and_null_keys(Executor& ex, Tables& t) {
  auto const with_id_residual = [](std::int64_t bound) {
    return Residual{[bound](StageProgramBuilder& b, std::uint64_t, std::uint64_t trips) {
      return id_below(b, trips, bound);
    }};
  };
  auto const anti = [](StageProgramBuilder& b, std::uint64_t joined) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    return b.filter(joined, sb::is_null(b, b.field_in(joined, trip::kId)));
  };
  expect_oracle(ex, t, "lj_anti", "anti-join zones", [&](StageProgramBuilder& b) {
    auto const kept = anti(b, zone_left_trip(b, all_zones(b), all_trips(b),
                                             with_id_residual(1012)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(kept, {b.field_in(kept, zone::kZoneId)},
                       {{kOutZone, "zone_id", sb::int64(false)}}));
  });
  expect_oracle(ex, t, "lj_anti_count", "anti-join count", [&](StageProgramBuilder& b) {
    auto const kept = anti(b, zone_left_trip(b, all_zones(b), all_trips(b),
                                             with_id_residual(1006)));
    b.result(keyless_count(b, kept));
  });
  // A point-side key: unmatched zones and NULL-passenger trips form one
  // NULL group.
  expect_oracle(ex, t, "lj_null_key", "NULL point-side key", [&](StageProgramBuilder& b) {
    auto const joined = zone_left_trip(b, all_zones(b), all_trips(b), with_id_residual(1012));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(
        joined, {b.field_in(joined, trip::kPassengers)},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
         {sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kId), sb::int64(false)}},
        {{kLjSum, "passengers", sb::int32(true)},
         {kOutRows, "rows", sb::int64(false)},
         {kOutValid, "trips", sb::int64(false)}}));
  });
  // Point-preserving: trip LEFT JOIN zone. Unmatched trips (NULL / EMPTY /
  // exterior pickups) are emitted per run (per chunk when streamed) and
  // group under NULL region keys.
  auto const trip_left_zone = [](StageProgramBuilder& b, Residual const& residual) {
    auto const trips = all_trips(b);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto on =
        sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones));
    if (residual) on = sb::and_(b, on, residual(b, zones, trips));
    return b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
  };
  expect_oracle(ex, t, "lj_point_groups", "point-preserving NULL region keys",
                [&](StageProgramBuilder& b) {
                  auto const joined = trip_left_zone(b, {});
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
                  b.result(b.aggregate(
                      joined,
                      {b.field_in(joined, zone::kZoneId), b.field_in(joined, zone::kName)},
                      {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                       {sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kId),
                        sb::int64(false)},
                       {sb::AggKind::COUNT_VALID, b.field_in(joined, zone::kZoneId),
                        sb::int64(false)},
                       {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers),
                        sb::int64(true)}},
                      {{kOutZone, "zone_id", sb::int64(true)},
                       {kLjName, "name", sb::text(true)},
                       {kOutRows, "rows", sb::int64(false)},
                       {kOutValid, "trips", sb::int64(false)},
                       {kOutZoneValid, "zones", sb::int64(false)},
                       {kLjSum, "passengers", sb::int64(true)}}));
                }, false, [](Observed const& observed, bool) {
                  CHECK(observed.hooks.spatial_join_unmatched_rows == 31,
                        "point-preserving unmatched rows %llu",
                        static_cast<unsigned long long>(
                            observed.hooks.spatial_join_unmatched_rows));
                });
  expect_oracle(ex, t, "lj_point_pairs", "point-preserving pairs", [&](StageProgramBuilder& b) {
    auto const joined =
        trip_left_zone(b, [](StageProgramBuilder& b2, std::uint64_t zones, std::uint64_t) {
          return sb::not_(b2, sb::compare(b2, "core:equal", "int64",
                                          {b2.field_in(zones, zone::kZoneId),
                                           int64_literal(b2, 5)}));
        });
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, zone::kZoneId)},
                       {{kOutTrip, "id", sb::int64(false)}, {kOutZone, "zone_id", sb::int64(true)}}));
  });
}


void month_keys(Executor& ex, Tables& t) {
  auto const by_month = [](StageProgramBuilder& b, std::uint64_t joined, bool valid) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const month = sb::date_trunc(b, "month", b.field_in(joined, trip::kPickupTsUs));
    std::vector<sb::AggSpec> aggregates{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
    std::vector<sb::FieldSpec> outputs{{kLjName, "name", sb::text(false)},
                                       {kOutMonth, "month", sb::timestamp_us(true)},
                                       {kOutRows, "rows", sb::int64(false)}};
    if (valid) {
      aggregates.push_back({sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kId),
                            sb::int64(false)});
      outputs.push_back({kOutValid, "trips", sb::int64(false)});
    }
    auto const aggregated =
        b.aggregate(joined, {b.field_in(joined, zone::kName), month}, aggregates, outputs);
    b.result(sort_by(b, aggregated, {kLjName, kOutMonth}));
  };
  expect_oracle(ex, t, "lj_month", "DATE_TRUNC key over INNER PAIRS", [&](StageProgramBuilder& b) {
    auto const trips = q10_trips(b);
    auto const zones = in_names(b, all_zones(b));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    by_month(b,
             b.join(trips, zones,
                    sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                          boundary_of(b, zones)),
                    CUGEO_GEOMETRY_CUDF_JOIN_INNER),
             false);
  });
  expect_oracle(ex, t, "lj_month_left", "DATE_TRUNC key over LEFT PAIRS",
                [&](StageProgramBuilder& b) {
                  by_month(b,
                           zone_left_trip(b, all_zones(b), q10_trips(b),
                                          [](StageProgramBuilder& b2, std::uint64_t,
                                             std::uint64_t trips) {
                                            return id_below(b2, trips, 1010);
                                          }),
                           true);
                });
}


void chains(Executor& ex, Tables& t) {
  auto const zone_pair_counts = [](StageProgramBuilder& b, std::uint64_t joined,
                                   std::uint32_t first, bool valid) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    std::vector<sb::AggSpec> aggregates{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
    std::vector<sb::FieldSpec> outputs{{kOutZone, "zone_id", sb::int64(false)},
                                       {kOutZone2, "zone_id2", sb::int64(true)},
                                       {kOutRows, "rows", sb::int64(false)}};
    if (valid) {
      aggregates.push_back({sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kId),
                            sb::int64(false)});
      outputs.push_back({kOutValid, "trips", sb::int64(false)});
    }
    b.result(b.aggregate(joined, {b.field_in(joined, first), b.field_in(joined, kZoneD)},
                         aggregates, outputs));
  };
  // trip JOIN zp LEFT JOIN zd: the LEFT join's preserved input is the page
  // of the inner join (a moving input): unmatched rows per run.
  expect_oracle(ex, t, "lj_chain_point_left", "chained point-preserving LEFT",
                [&](StageProgramBuilder& b) {
                  auto const first = within_join(b, q10_trips(b, true), all_zones(b));
                  auto const zd = destination_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const second = b.join(
                      first, zd,
                      sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                            b.field_in(zd, kRegionD)),
                      CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
                  zone_pair_counts(b, second, zone::kZoneId, false);
                });
  // zone LEFT JOIN trip LEFT JOIN zd: the root's unmatched zones (a page
  // with a NULL dropoff) run through the chained LEFT join, whose own
  // unmatched rows follow.
  expect_oracle(ex, t, "lj_chain_both", "LEFT under LEFT", [&](StageProgramBuilder& b) {
    auto const first = zone_left_trip(b, all_zones(b), q10_trips(b, true),
                                      [](StageProgramBuilder& b2, std::uint64_t,
                                         std::uint64_t trips) {
                                        return id_below(b2, trips, 1012);
                                      });
    auto const zd = destination_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const second =
        b.join(first, zd,
               sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                     b.field_in(zd, kRegionD)),
               CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    zone_pair_counts(b, second, zone::kZoneId, true);
  });
  // zd LEFT JOIN (trip JOIN zp): a chained region-preserving LEFT, whose
  // resident zd rows meet every page of the root; unmatched zd rows follow
  // the root's last page (after the stream when streamed).
  expect_oracle(ex, t, "lj_chain_region_left", "chained region-preserving LEFT",
                [&](StageProgramBuilder& b) {
                  auto const trips = q10_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const zp = b.filter(
                      zones, sb::compare(b, "core:equal", "int64",
                                         {b.field_in(zones, zone::kZoneId), int64_literal(b, 5)}));
                  auto const first = within_join(b, trips, zp);
                  auto const zd = destination_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const second = b.join(
                      zd, first,
                      sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                            b.field_in(zd, kRegionD)),
                      CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
                  count_by_zone(b, second, kZoneD, trip::kId);
                });
  // A preserved region side whose rows repeat (a SORT over PAIRS): each
  // frame row is preserved on its own (resident only: the trip Reads share
  // the streamed input).
  expect_oracle(ex, t, "lj_repeated_region", "repeated preserved region rows",
                [](StageProgramBuilder& b) {
                  auto const zones = all_zones(b);
                  auto const trips =
                      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const first = b.join(
                      zones, trips,
                      sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones)),
                      CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const sorted = b.sort(first, {{b.field_in(first, trip::kId), true, false}});
                  auto const again = b.read(sb::kTrip, sb::kTripRows,
                                            sb::trip_fields({trip::kId, trip::kPickupWkb}));
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const g = pickup_of(b, again);
                  auto const other = b.project(again, {g, b.field_in(again, trip::kId)},
                                               {{kPickup2, "pickup2", b.occurrence_type(g)},
                                                {kId2, "id2", sb::int64(false)}});
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b,
                      sb::spatial_predicate(b, "spatial:intersects", b.field_in(other, kPickup2),
                                            boundary_of(b, sorted)),
                      id_below(b, other, 1003, kId2));
                  auto const second = b.join(sorted, other, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
                  b.result(b.aggregate(
                      second, {},
                      {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                       {sb::AggKind::COUNT_VALID, b.field_in(second, kId2), sb::int64(false)}},
                      {{kOutRows, "rows", sb::int64(false)},
                       {kOutValid, "trips", sb::int64(false)}}));
                }, true);
}


void geometry_through_breakers(Executor& ex, Tables& t) {
  // zone LEFT JOIN trip -> SORT / TOP_K by zone_id -> PROJECT (zone_id, t.id
  // [, ST_X(t.pickup)]).
  auto const ordered = [](bool top_k, bool x) {
    return [top_k, x](StageProgramBuilder& b) {
      auto const joined = zone_left_trip(b, all_zones(b), all_trips(b));
      b.begin_stage(top_k ? CUGEO_GEOMETRY_CUDF_IMPL_TOP_K : CUGEO_GEOMETRY_CUDF_IMPL_SORT,
                    top_k ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<sb::KeySpec> keys{{b.field_in(joined, zone::kZoneId), false, false}};
      auto const kept = top_k ? b.top_k(joined, keys, 40) : b.sort(joined, keys);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<std::uint64_t> items{b.field_in(kept, zone::kZoneId),
                                       b.field_in(kept, trip::kId)};
      std::vector<sb::FieldSpec> outputs{{kOutZone, "zone_id", sb::int64(false)},
                                         {kOutTrip, "id", sb::int64(true)}};
      if (x) {
        items.push_back(sb::st_x(b, pickup_of(b, kept)));
        outputs.push_back({kOutZone2, "x", sb::float64(true)});
      }
      b.result(b.project(kept, items, outputs));
    };
  };
  // The pickup is read by nothing after the breaker: it is dropped in every
  // page, resident or streamed, so merging it with the unmatched page's NULL
  // constant is no conflict. Every form executes with the same 33 rows.
  auto const reference = run_built(ex, t, true, 3, ordered(false, false));
  ++g_checks;
  CHECK(reference.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && reference.run.result->rows == 33,
        "streamed SORT over LEFT PAIRS: status %d (%s)", reference.run.status,
        reference.run.message.c_str());
  for (auto const& [streamed, top_k] : {std::pair{false, false}, std::pair{false, true},
                                        std::pair{true, true}}) {
    auto const observed = run_built(ex, t, streamed, 3, ordered(top_k, false));
    expect_same(std::string{"LEFT PAIRS dead geometry through "} + (top_k ? "TOP_K" : "SORT") +
                    (streamed ? " streamed" : " resident"),
                observed.run, reference.run, false);
  }
  // A live pickup: the matched pages' Points (resident or carried) merge with
  // one NULL row for the unmatched pages, so every form reads the same rows.
  auto const live = run_built(ex, t, false, 3, ordered(false, true));
  ++g_checks;
  CHECK(live.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && live.run.result->rows == 33,
        "resident SORT over LEFT PAIRS reading the pickup: status %d (%s)", live.run.status,
        live.run.message.c_str());
  if (live.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    auto const& columns = live.run.result->columns;
    std::size_t unmatched = 0;
    bool aligned = true;
    for (std::size_t row = 0; row < live.run.result->rows; ++row) {
      unmatched += columns.at(1).valid(row) ? 0 : 1;
      aligned = aligned && columns.at(1).valid(row) == columns.at(2).valid(row);
    }
    ++g_checks;
    CHECK(aligned && unmatched > 0,
          "LEFT PAIRS pickup is NULL exactly on the %zu null-extended rows", unmatched);
  }
  for (auto const& [streamed, top_k] : {std::pair{false, true}, std::pair{true, false},
                                        std::pair{true, true}}) {
    auto const observed = run_built(ex, t, streamed, 3, ordered(top_k, true));
    expect_same(std::string{"LEFT PAIRS geometry through "} + (top_k ? "TOP_K" : "SORT") +
                    (streamed ? " streamed" : " resident"),
                observed.run, live.run, false);
  }
}


// The Q10 aggregate over zone LEFT JOIN trip ON ST_Within(pickup, boundary)
// AND t.id < 1012 (the lj_q10 case).
void q10_residual(StageProgramBuilder& b) {
  q10_tail(b, zone_left_trip(b, all_zones(b), q10_trips(b),
                             [](StageProgramBuilder& b2, std::uint64_t, std::uint64_t trips) {
                               return id_below(b2, trips, 1012);
                             }));
}

// `chain`: only the chained Point-left shape's injections, else the Q10
// shapes' and the small envelopes.
void faults(Executor& ex, Tables& t, Context const& context, bool chain) {
  struct Shape final {
    char const* oracle;
    bool streamed;
    Program build;
  };
  auto const point = [](StageProgramBuilder& b) {
    auto const first = within_join(b, q10_trips(b, true), all_zones(b));
    auto const zd = destination_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const second = b.join(first, zd,
                               sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                                     b.field_in(zd, kRegionD)),
                               CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(second, {b.field_in(second, zone::kZoneId), b.field_in(second, kZoneD)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kOutZone, "zone_id", sb::int64(false)},
                          {kOutZone2, "zone_id2", sb::int64(true)},
                          {kOutRows, "rows", sb::int64(false)}}));
  };
  std::vector<Shape> const shapes{{"lj_q10", false, q10_residual},
                                  {"lj_q10", true, q10_residual},
                                  {"lj_chain_point_left", true, point}};
  auto const baseline = context.spatial_owned_bytes();
  for (auto const& shape : shapes) {
    if ((std::string_view{shape.oracle} == "lj_chain_point_left") != chain) continue;
    auto const name = std::string{"faults "} + shape.oracle + (shape.streamed ? " streamed" : "");
    auto const& expected = find_case(shape.oracle);
    inject_every_spatial_call(
        name, 4,
        [&](std::uint64_t n) {
          auto observed = run_built(ex, t, shape.streamed, 3, shape.build, n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) { compare_case(check, run, expected); },
        [&] {
          return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline);
        });
  }
  // A small relational envelope (an in-process limit, nothing real is
  // exhausted): either the oracle's answer in more pages, or a resource
  // error that leaks nothing; the next execution is exact.
  for (auto const bytes : {std::uint64_t{4} << 10, std::uint64_t{16} << 10,
                           std::uint64_t{64} << 10}) {
    if (chain) break;
    for (auto const streamed : {false, true}) {
      ex.relational_bytes = bytes;
      auto const observed = run_built(ex, t, streamed, 0, q10_residual);
      ex.relational_bytes.reset();
      auto const check = "small envelope " + std::to_string(bytes) +
                         (streamed ? " streamed" : " resident");
      if (observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        compare_case(check, observed.run, find_case("lj_q10"));
      } else {
        // The envelope's RMM limit refuses the allocation (std::bad_alloc at
        // the API boundary: ALLOCATION_FAILED); a page capacity the envelope
        // cannot seat is LIMIT_EXCEEDED. Either is a clean resource error.
        CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED ||
                  observed.run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
              "[%s] status %d (%s), want a resource error", check.c_str(),
              static_cast<int>(observed.run.status), observed.run.message.c_str());
        ++g_checks;
      }
      CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked", check.c_str());
      compare_case(check + " then exact", run_built(ex, t, streamed, 0, q10_residual).run,
                   find_case("lj_q10"));
    }
  }
}

// Kernel launch faults in the Q10 program, through the preloaded seam
// tests/cuda_launch_faults.cpp. Exhaustion may end as LIMIT_EXCEEDED as well
// as ALLOCATION_FAILED: passing the limit is running out of memory (stage
// contracts).
void launch_faults(Executor& ex, Tables& t, Context const& context) {
  using cugeo::geometry::cuda::test_support::seam_symbol;
  constexpr char const* kHint = "preload cugeo_geometry_cudf_cuda_launch_faults";
  auto const arm = seam_symbol<void (*)(std::uint64_t, int)>("launch_fault_arm", kHint);
  auto const disarm = seam_symbol<void (*)()>("launch_fault_disarm", kHint);
  auto const fired = seam_symbol<int (*)()>("launch_fault_fired", kHint);
  auto const launches = seam_symbol<std::uint64_t (*)()>("launch_fault_launches", kHint);
  auto const* mode = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS");
  auto const sampled = mode != nullptr && std::string_view{mode} == "sampled";
  CHECK(mode == nullptr || sampled, "CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS=%s (want sampled)", mode);
  auto const& expected = find_case("lj_q10");
  auto const baseline = context.spatial_owned_bytes();
  // Launches while the harness reads the result back are not the runtime's.
  ex.after_execute = [disarm] { disarm(); };
  for (auto const envelope : {std::optional<std::uint64_t>{},
                              std::optional<std::uint64_t>{std::uint64_t{16} << 10}}) {
    for (auto const streamed : {false, true}) {
      auto const tag = std::string{envelope ? "envelope 16384" : "full envelope"} +
                       (streamed ? " streamed" : " resident");
      auto const run = [&](std::uint64_t nth, cudaError_t code = cudaErrorMemoryAllocation) {
        ex.relational_bytes = envelope;
        arm(nth, code);
        auto observed = run_built(ex, t, streamed, 0, q10_residual);
        ex.relational_bytes.reset();
        return observed.run;
      };
      // Exact, or (under the small envelope) refused for its capacity alone.
      auto const clean = [&](std::string const& label, Run const& got) {
        if (got.status == CUGEO_GEOMETRY_CUDF_SUCCESS || !envelope) {
          compare_case(label, got, expected);
          return;
        }
        ++g_checks;
        CHECK(got.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || got.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
              "[%s] status %d (%s), want a resource error", label.c_str(),
              static_cast<int>(got.status), got.message.c_str());
      };
      clean(tag + " counted", run(0));
      auto const reached = launches();
      ++g_checks;
      CHECK(reached != 0, "[%s] no kernel launch counted", tag.c_str());
      std::vector<std::uint64_t> picks;
      if (sampled) {
        auto seed = std::uint64_t{14695981039346656037ull};  // FNV-1a of the tag
        for (auto const c : tag) seed = (seed ^ static_cast<unsigned char>(c)) * 1099511628211ull;
        picks = sampled_fault_calls(reached, seed);
      } else {
        for (std::uint64_t n = 1; n <= reached; ++n) picks.push_back(n);
      }
      std::uint64_t recovered = 0;
      std::uint64_t refused = 0;
      std::uint64_t unreached = 0;
      for (auto const n : picks) {
        auto const label = tag + " launch " + std::to_string(n) + " out of memory";
        auto const got = run(n);
        if (fired() == 0) {
          clean(label + " (not reached)", got);
          ++unreached;
        } else if (got.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          compare_case(label, got, expected);
          ++recovered;
        } else {
          ++g_checks;
          CHECK(got.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || got.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                "[%s] status %d (%s), want a resource error", label.c_str(),
                static_cast<int>(got.status), got.message.c_str());
          ++refused;
        }
        ++g_checks;
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked", label.c_str());
        clean(label + " then clean", run(0));
      }
      ++g_checks;
      CHECK(refused != 0, "[%s] no injected launch failure reached the caller", tag.c_str());
      std::uint64_t internal = 0;
      for (auto const n : picks) {
        auto const label = tag + " launch " + std::to_string(n) + " invalid configuration";
        auto const got = run(n, cudaErrorInvalidConfiguration);
        if (fired() == 0) {
          clean(label + " (not reached)", got);
        } else {
          ++g_checks;
          CHECK(got.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "[%s] status %d (%s), want %d",
                label.c_str(), static_cast<int>(got.status), got.message.c_str(),
                static_cast<int>(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE));
          ++internal;
        }
        ++g_checks;
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked", label.c_str());
        clean(label + " then clean", run(0));
      }
      ++g_checks;
      CHECK(internal != 0, "[%s] no injected invalid configuration reached the caller",
            tag.c_str());
      std::printf("launch faults %s: %llu launches, %zu injected (%s), %llu recovered, "
                  "%llu refused, %llu unreached, %llu internal\n",
                  tag.c_str(), static_cast<unsigned long long>(reached), picks.size(),
                  sampled ? "sampled" : "every launch",
                  static_cast<unsigned long long>(recovered),
                  static_cast<unsigned long long>(refused),
                  static_cast<unsigned long long>(unreached),
                  static_cast<unsigned long long>(internal));
      std::fflush(stdout);
    }
  }
  ex.after_execute = nullptr;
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
    sections("region_preserving", [&] { region_preserving(executor, tables); });
    sections("null_region", [&] { null_region(executor, tables, context); });
    sections("empty_point_input", [&] { empty_point_input(executor, tables, context); });
    sections("anti_and_null_keys", [&] { anti_and_null_keys(executor, tables); });
    sections("month_keys", [&] { month_keys(executor, tables); });
    sections("chains", [&] { chains(executor, tables); });
    sections("geometry_through_breakers", [&] { geometry_through_breakers(executor, tables); });
    sections("faults", [&] { faults(executor, tables, context, false); });
    sections("faults_chain", [&] { faults(executor, tables, context, true); });
    sections("launch_faults", [&] { launch_faults(executor, tables, context); });
  }
  sections.finish();
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("S3 L3b LEFT SPATIAL_JOIN / AGGREGATE over PAIRS (PostgreSQL oracle): %d checks "
              "PASS\n",
              g_checks);
  return 0;
}
