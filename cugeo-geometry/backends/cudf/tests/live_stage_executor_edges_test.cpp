// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Edge cases of the generic and fused stage executor on the GPU, through
// the public C ABI, over the stage oracle's `trip` and `zone` tables.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"
#include "live_stage_fused_programs.hpp"
#include "api_boundary.hpp"
#include "stage_plan/stage_numeric_keys.hpp"
#include "stage_plan/stage_runtime.hpp"

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cub/version.cuh>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace {

// SUM over a millisecond Duration (generic AGGREGATE): exact in
// milliseconds, DATETIME_VALUE_OUT_OF_RANGE past the microsecond interval range,
// which is exactly +-9223372036854775 ms (both bounds pass, one ms past raises).
enum class RideRows : std::uint8_t { kBelow1044, kFrom1044, kIds };

void duration_ms_sum(Executor& ex, Tables& t) {
  auto const build = [](RideRows rows, std::vector<std::int64_t> ids = {}) {
    return [rows, ids](StageProgramBuilder& b) {
      auto relation = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({trip::kId, trip::kVendor, trip::kRideMs}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const id = b.field_in(relation, trip::kId);
      auto const literal = [&](std::int64_t value) {
        return b.literal(sb::int64(false), true, sb::signed_bits(value));
      };
      switch (rows) {
        case RideRows::kBelow1044:
          relation = b.filter(relation, sb::compare(b, "core:less_than", "int64",
                                                    {id, literal(1044)}));
          break;
        case RideRows::kFrom1044:
          relation = b.filter(relation, sb::compare(b, "core:less_equal", "int64",
                                                    {literal(1044), id}));
          break;
        case RideRows::kIds: {
          std::vector<std::uint64_t> list{id};
          for (auto const value : ids) list.push_back(literal(value));
          relation = b.filter(relation, sb::compare(b, "core:in_list", "int64", list));
          break;
        }
      }
      auto const grouped = rows == RideRows::kBelow1044;
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
                    grouped ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const ride = b.field_in(relation, trip::kRideMs);
      if (!grouped) {
        b.result(b.aggregate(relation, {}, {{AggKind::SUM, ride, sb::duration_ms(true)}},
                             {{291, "sum_ride", sb::duration_ms(true)}}));
        return;
      }
      b.result(b.aggregate(relation, {b.field_in(relation, trip::kVendor)},
                           {{AggKind::COUNT_VALID, ride, sb::int64(false)},
                            {AggKind::SUM, b.field_in(relation, trip::kRideMs),
                             sb::duration_ms(true)}},
                           {{290, "vendor", sb::text(true)},
                            {292, "rides", sb::int64(false)},
                            {291, "sum_ride", sb::duration_ms(true)}}));
    };
  };
  struct Sum final {
    char const* oracle_case;
    RideRows rows;
    std::vector<std::int64_t> ids;
  };
  std::vector<Sum> const sums{
      {"sum_ride_ms", RideRows::kBelow1044, {}},
      {"sum_ride_ms_overflow", RideRows::kFrom1044, {}},
      {"sum_ride_ms_max", RideRows::kIds, {1044, 1046}},            // +9223372036854775 ms
      {"sum_ride_ms_max_over", RideRows::kIds, {1044, 1046, 1047}},  // +...776: raises
      {"sum_ride_ms_min", RideRows::kIds, {1039, 1042}},             // -9223372036854775 ms
      {"sum_ride_ms_min_over", RideRows::kIds, {1036, 1039, 1042}},  // -...776: raises
  };
  for (auto const& sum : sums) {
    auto const& expected = find_case(sum.oracle_case);
    compare_or_status(sum.oracle_case, execute(ex, build(sum.rows, sum.ids), trip_only(t)),
                      expected);
    compare_or_status(std::string(sum.oracle_case) + "_streamed",
                      execute(ex, build(sum.rows, sum.ids), trip_only(t), &t.chunks),
                      expected);
  }
}

// LIMIT 0 over a Project item that raises on one filtered row. PostgreSQL's
// Limit never pulls its input (0 rows, no error: metric_raise_limit0), and
// neither does the native TOP_K, with or without the VALUE term handing the
// DWithin distance to ST_Distance: both return the oracle's zero rows,
// resident and streamed.
void metric_limit0_raise(Executor& ex, Tables& t) {
  auto const& oracle_case = find_case("metric_raise_limit0");
  ++g_checks;
  CHECK(std::string_view{oracle_case.status} == "CUGEO_GEOMETRY_CUDF_SUCCESS" && oracle_case.rows == 0,
        "[metric_raise_limit0] oracle %s rows %zu", oracle_case.status, oracle_case.rows);
  MetricParams p{3.0, 0};
  p.far = true;
  for (bool const streamed : {false, true}) {
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const suffix = std::string(streamed ? "_streamed" : "");
    auto const generic =
        execute(ex, [&](auto& b) { build_metric(b, p, false); }, trip_only(t), chunks);
    auto const handover =
        execute(ex, [&](auto& b) { build_metric(b, p, true); }, trip_only(t), chunks);
    compare_or_status("metric_raise_limit0_generic" + suffix, generic, oracle_case);
    compare_or_status("metric_raise_limit0_handover" + suffix, handover, oracle_case);
    expect_same("metric_raise_limit0_handover_vs_generic" + suffix, handover, generic, true);
  }
}

// LIMIT n (no ORDER BY) over the same raising Project item, far_ts -
// '4713-11-24 BC' (raises "interval out of range" on trip 1022 only). LIMIT 0
// never pulls its input, so it returns zero rows (PostgreSQL:
// metric_raise_limit0); a LIMIT that needs every row raises (the positive
// control: the item really raises here).
void limit0_raise(Executor& ex, Tables& t) {
  auto const build = [](StageProgramBuilder& b, std::uint64_t limit) {
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kFarTsUs}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const earliest =
        b.literal(sb::timestamp_us(false), true, sb::signed_bits(oracle::kEarliestUs));
    auto const span = sb::subtract_timestamp(b, b.field_in(read, trip::kFarTsUs), earliest);
    auto const project = b.project(read, {b.field_in(read, trip::kId), span},
                                   {{260, "id", sb::int64(false)},
                                    {261, "far_span", b.occurrence_type(span)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(project, limit));
  };
  for (bool const streamed : {false, true}) {
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const suffix = std::string(streamed ? "_streamed" : "");
    auto const zero = execute(ex, [&](auto& b) { build(b, 0); }, trip_only(t), chunks);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, zero, "limit0_raise" + suffix);
    ++g_checks;
    CHECK(zero.result.has_value() && zero.result->rows == 0 && zero.result->columns.size() == 2,
          "[limit0_raise%s] want 0 rows x 2 columns", suffix.c_str());
    auto const all = execute(ex, [&](auto& b) { build(b, 1u << 30); }, trip_only(t), chunks);
    expect_status(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, all, "limit_all_raise" + suffix);
    expect_names("limit_all_raise" + suffix, all, "interval out of range");
  }
}

// A LIMIT 0 above a breaker never pulls it. far_ts - '4713-11-24 BC' raises
// on trip 1022 only (inside the 3.0 radius), below an AGGREGATE (in a PROJECT
// stage, or as the SUM argument over a spatial FILTER), keyless
// under LIMIT or by vendor under TOP_K. PostgreSQL returns 0 rows under
// LIMIT 0 (breaker_*_limit0) and raises under LIMIT 1 (breaker_*_limit1: the
// positive control). Resident and streamed must both match: streamed, the
// breaker below the LIMIT 0 reads no chunk and is never finalized, so no
// stage below the LIMIT is evaluated at all.
void breaker_limit0_raise(Executor& ex, Tables& t) {
  enum class Shape { kAggregate, kFiltered };
  auto const build = [](StageProgramBuilder& b, Shape shape, bool grouped, std::uint64_t limit,
                        std::size_t* top_stage) {
    auto relation = b.read(
        sb::kTrip, sb::kTripRows,
        shape == Shape::kAggregate
            ? sb::trip_fields({trip::kVendor, trip::kFarTsUs})
            : sb::trip_fields({trip::kPickupWkb, trip::kVendor, trip::kFarTsUs}));
    auto const earliest = [&] {
      return b.literal(sb::timestamp_us(false), true, sb::signed_bits(oracle::kEarliestUs));
    };
    auto const aggregate_kind = grouped ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR;
    std::uint64_t vendor{};
    std::uint64_t span{};
    if (shape == Shape::kAggregate) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const value =
          sb::subtract_timestamp(b, b.field_in(relation, trip::kFarTsUs), earliest());
      relation = b.project(relation, {b.field_in(relation, trip::kVendor), value},
                           {{300, "vendor", sb::text(true)},
                            {301, "far_span", b.occurrence_type(value)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, aggregate_kind);
      if (grouped) vendor = b.field_in(relation, 300);
      span = b.field_in(relation, 301);
    } else {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const points =
          sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
      relation = b.filter(relation,
                          sb::dwithin(b, points, b.literal_geometry(kPointWkt), f64(b, 3.0)));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, aggregate_kind);
      if (grouped) vendor = b.field_in(relation, trip::kVendor);
      span = sb::subtract_timestamp(b, b.field_in(relation, trip::kFarTsUs), earliest());
    }
    auto const span_type = b.occurrence_type(span);
    auto const count = sb::AggSpec{AggKind::COUNT_ROWS, 0, sb::int64(false)};
    auto const aggregate =
        grouped ? b.aggregate(relation, {vendor}, {count, {AggKind::SUM, span, span_type}},
                              {{310, "vendor", sb::text(true)},
                               {311, "trips", sb::int64(false)},
                               {312, "sum_span", span_type}})
                : b.aggregate(relation, {}, {count, {AggKind::SUM, span, span_type}},
                              {{311, "trips", sb::int64(false)}, {312, "sum_span", span_type}});
    std::uint64_t top{};
    if (grouped) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      top = b.top_k(aggregate, {{b.field_in(aggregate, 310), false, false}}, limit);
    } else {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      top = b.limit(aggregate, limit);
    }
    *top_stage = b.stage_of(top);
    b.result(top);
  };
  struct Variant final {
    char const* name;
    Shape shape;
    bool grouped;
  };
  std::vector<Variant> const variants{
      {"breaker_agg", Shape::kAggregate, false},
      {"breaker_agg_vendor", Shape::kAggregate, true},
      {"breaker_sel", Shape::kFiltered, false},
      {"breaker_sel_vendor", Shape::kFiltered, true},
  };
  cugeo::geometry::cudf::detail::stage::StageRuntimeTestHooks hooks;
  cugeo::geometry::cudf::detail::stage::set_stage_runtime_test_hooks(&hooks);
  for (auto const& variant : variants) {
    auto const label = std::string(variant.name);
    for (std::uint64_t const limit : {0u, 1u}) {
      auto const& oracle_case =
          find_case(std::string(variant.name) + (limit == 0 ? "_limit0" : "_limit1"));
      ++g_checks;
      CHECK(std::string_view{oracle_case.status} ==
                (limit == 0 ? "CUGEO_GEOMETRY_CUDF_SUCCESS" : "CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE"),
            "[%s] oracle status %s", oracle_case.name, oracle_case.status);
      std::optional<Run> resident;
      for (bool const streamed : {false, true}) {
        auto const check = label + (limit == 0 ? "_limit0" : "_limit1") +
                           (streamed ? "_streamed" : "");
        std::size_t top_stage{};
        hooks.evaluations.clear();
        auto const run = execute(
            ex, [&](auto& b) { build(b, variant.shape, variant.grouped, limit, &top_stage); },
            trip_only(t), streamed ? &t.chunks : nullptr);
        compare_or_status(check, run, oracle_case);
        if (limit == 0) {
          // Nothing below the LIMIT 0 ran: no READ, PROJECT, FILTER or
          // aggregate evaluation, resident or streamed.
          ++g_checks;
          CHECK(top_stage < hooks.evaluations.size(), "[%s] stages", check.c_str());
          for (std::size_t s = 0; s < top_stage && s < hooks.evaluations.size(); ++s) {
            CHECK(hooks.evaluations[s] == 0, "[%s] stage %zu below the LIMIT 0 evaluated %llu times",
                  check.c_str(), s, static_cast<unsigned long long>(hooks.evaluations[s]));
          }
        }
        if (!streamed) {
          resident = run;
        } else if (limit == 0) {
          expect_same(check + "_vs_resident", run, *resident, true);
        } else {
          ++g_checks;
          CHECK(run.status == resident->status, "[%s] status %d, resident %d", check.c_str(),
                run.status, resident->status);
        }
      }
    }
  }
  cugeo::geometry::cudf::detail::stage::set_stage_runtime_test_hooks(nullptr);
}

// FILTER -> PROJECT -> TOP_K, with and without the distance handover, over a
// FILTER stage that raises on trip 1022 (far_ts - '4713-11-24 BC' IS NOT
// NULL). LIMIT 0 pulls none of its input stages, like PostgreSQL
// (metric_raise_input_limit0: 0 rows); LIMIT 5 raises (limit5: 22008).
void metric_raise_input(Executor& ex, Tables& t) {
  for (std::uint64_t const k : {0u, 5u}) {
    auto const name = std::string("metric_raise_input_limit") + std::to_string(k);
    auto const& oracle_case = find_case(name);
    MetricParams p{3.0, k};
    p.prefilter = 3;
    for (bool const streamed : {false, true}) {
      auto* chunks = streamed ? &t.chunks : nullptr;
      auto const suffix = std::string(streamed ? "_streamed" : "");
      auto const generic =
          execute(ex, [&](auto& b) { build_metric(b, p, false); }, trip_only(t), chunks);
      auto const handover =
          execute(ex, [&](auto& b) { build_metric(b, p, true); }, trip_only(t), chunks);
      compare_or_status(name + "_generic" + suffix, generic, oracle_case);
      compare_or_status(name + "_handover" + suffix, handover, oracle_case);
      if (k == 0) expect_same(name + "_handover_vs_generic" + suffix, handover, generic, true);
    }
  }
}

// Two Project items no TopK key reads raise on different rows, both winners
// under LIMIT 11 and tied on its key (distance 2.915). In a copy of trip
// whose trip 1001 far_ts is near the int64 minimum: far_span (item 2) raises
// on trip 1022 only, date_trunc('month', far_ts) (item 3) on trip 1001 only.
// Either demanded value can supply DATETIME_VALUE_OUT_OF_RANGE, resident and
// streamed, with and without the distance handover. The input model supplies
// the two causes; PostgreSQL cannot hold the modified timestamp.
void metric_error_order(Executor& ex, Context const& context) {
  std::vector<std::optional<std::int64_t>> far(std::begin(oracle::kTripFarUs),
                                               std::end(oracle::kTripFarUs));
  far[1] = std::numeric_limits<std::int64_t>::min() + 1;
  Tables t;
  t.trip = import_trip(context, 0, oracle::kTripRows, true, &far);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  t.chunks.input_id = sb::kTrip;
  t.chunks.total_rows = oracle::kTripRows;
  append_chunks(t.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last, true, &far);
  });
  MetricParams p{3.0, 11};
  p.far = true;
  p.far_month = true;
  for (bool const streamed : {false, true}) {
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const name = std::string("metric_error_order") + (streamed ? "_streamed" : "");
    auto const generic =
        execute(ex, [&](auto& b) { build_metric(b, p, false); }, trip_only(t), chunks);
    auto const handover =
        execute(ex, [&](auto& b) { build_metric(b, p, true); }, trip_only(t), chunks);
    for (auto const* result : {&generic, &handover}) {
      expect_status(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, *result, name);
      expect_names(name, *result, result->message.find("timestamp out of range") != std::string::npos
                                      ? "timestamp out of range" : "interval out of range");
    }
  }
  for (auto* chunk : t.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.trip);
}

// The region point count admits COUNT(x) of a FIELD of the FILTER's input
// only; a computed argument, even one declared non-null (to_float64(id)),
// runs DEFAULT.
// Why the region point count's COUNT(field) may count kept rows: its FIELD
// is declared NOT NULL, and no validated program can declare a NULL-holding
// value NOT NULL. The nearest attempt: over trips 1004-1013 (no NULL pickup,
// so the pickup column is imported NOT NULL; 1005's pickup is EMPTY),
// declare x = ST_X(pickup) Float64 NOT NULL and count it where the dropoff
// is in Z1. PostgreSQL counts 3 of 4 rows (count_x_empty_pickup: ST_X(EMPTY)
// is NULL); PV rejects the declaration (PROGRAM_MISMATCH "scalar call type
// contract": ST_X's result must be nullable), with and without the REDUCE
// term. If PV ever admits it, this check fails and the region point count
// must then check the counted column's NULLs.
void count_valid_declared_non_null(Executor& ex, Tables& t, Context const& context) {
  auto* slice = import_trip(context, 4, 14, false);
  auto const build = [](bool reduce) {
    return [reduce](StageProgramBuilder& b) {
      constexpr std::uint32_t kScalar = 261;
      constexpr std::uint32_t kDropoff = 264;
      constexpr std::uint32_t kPickupX = 265;
      auto const constant = zone_scalar(b, "Z1", kScalar);
      auto relation =
          b.read(sb::kTrip, sb::kTripRows,
                 {{trip::kPickupWkb, "pickup_wkb", sb::binary(false)},
                  sb::trip_field(trip::kDropoffWkb)});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const pickup =
          sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
      auto const dropoff =
          sb::geom_from_wkb(b, b.field_in(relation, trip::kDropoffWkb), sb::kPointFamily);
      auto const pickup_x =
          b.call("spatial:x", "point_geometry", {pickup}, sb::float64(false));
      relation = b.project(relation, {dropoff, pickup_x},
                           {{kDropoff, "dropoff", b.occurrence_type(dropoff)},
                            {kPickupX, "pickup_x", sb::float64(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.constant_join(relation, constant);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const filter = b.filter(
          relation, sb::spatial_predicate(b, "spatial:intersects",
                                          b.field_in(relation, kDropoff),
                                          b.field_in(relation, kScalar)));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const aggregate = b.aggregate(
          filter, {}, {{AggKind::COUNT_VALID, b.field_in(filter, kPickupX), sb::int64(false)}},
          {{263, "count", sb::int64(false)}});
      if (reduce) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregate);
      b.result(aggregate);
    };
  };
  auto const& expected = find_case("count_x_empty_pickup");
  ++g_checks;
  CHECK(expected.rows == 1 && std::string_view{expected.cells[0]} == "3",
        "[count_x_empty_pickup] oracle");
  std::vector<Input> const inputs{{sb::kZone, t.zone}, {sb::kTrip, slice}};
  for (bool const reduce : {false, true}) {
    auto const* check = reduce ? "count_x_empty_pickup_reduce" : "count_x_empty_pickup_generic";
    auto const run = execute(ex, build(reduce), inputs);
    expect_status(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, run, check);
    expect_names(check, run, "scalar call type contract");
  }
  cugeo_geometry_cudf_table_release(slice);
}

void count_valid_argument(Executor& ex, Tables& t) {
  auto const build = [](bool reduce) {
    return [reduce](StageProgramBuilder& b) {
      constexpr std::uint32_t kScalar = 261;
      auto const constant = zone_scalar(b, "Z1", kScalar);
      auto relation =
          b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.constant_join(relation, constant);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const points =
          sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
      auto const filter = b.filter(
          relation, sb::spatial_predicate(b, "spatial:intersects", points,
                                          b.field_in(relation, kScalar)));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const argument = sb::to_float64(b, b.field_in(filter, trip::kId));
      auto const aggregate = b.aggregate(
          filter, {}, {{AggKind::COUNT_VALID, argument, sb::int64(false)}},
          {{263, "count", sb::int64(false)}});
      if (reduce) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregate);
      b.result(aggregate);
    };
  };
  compare_case("count_valid_computed_generic", execute(ex, build(false), both(t)),
               find_case("count_Z1_intersects"));
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  compare_case("count_valid_computed_reduce", execute(ex, build(true), both(t)),
               find_case("count_Z1_intersects"));
  stage::set_stage_runtime_test_hooks(nullptr);
  ++g_checks;
  CHECK(hooks.region_point_count_frames == 0 && hooks.region_point_count_declines == 0,
        "[count_valid_computed_reduce] a computed COUNT argument ran the region point count");

  // COUNT(x) reads only x's validity, so a raw WKB (Binary) argument and a
  // decoded geometry count too. Every row ST_Intersects keeps has a
  // non-NULL pickup, so both equal the COUNT(*) oracle.
  for (bool const decoded : {false, true}) {
    auto const program = [decoded](StageProgramBuilder& b) {
      constexpr std::uint32_t kScalar = 261;
      auto const constant = zone_scalar(b, "Z1", kScalar);
      auto relation =
          b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.constant_join(relation, constant);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const points =
          sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
      auto const filter = b.filter(
          relation, sb::spatial_predicate(b, "spatial:intersects", points,
                                          b.field_in(relation, kScalar)));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const argument =
          decoded ? sb::geom_from_wkb(b, b.field_in(filter, trip::kPickupWkb), sb::kPointFamily)
                  : b.field_in(filter, trip::kPickupWkb);
      b.result(b.aggregate(filter, {}, {{AggKind::COUNT_VALID, argument, sb::int64(false)}},
                           {{263, "count", sb::int64(false)}}));
    };
    compare_case(decoded ? "count_valid_geometry" : "count_valid_binary",
                 execute(ex, program, both(t)), find_case("count_Z1_intersects"));
  }
}

// A CUDA-resident Binary column whose Int64 offsets start past non-UTF-8
// bytes no row owns, as a sliced view's do: READ, a LIMIT keeping every row
// and RESULT return every row's own bytes, the NULL first row's empty range
// sitting at the slice start.
void sliced_binary(Executor& ex, Context const& context) {
  TableImport table(context, 3);
  table.sliced_binary(1, "bin", sb::binary(true), {0xff, 0xfe, 0x80, 0x00, 0xff, 0x00},
                      {3, 3, 4, 6}, {0, 1, 1});
  table.device_columns();
  auto* input = table.import("sliced", "sliced_rows");
  auto const run = execute(
      ex,
      [](StageProgramBuilder& b) {
        auto const read = b.read("sliced", "sliced_rows", {{1, "bin", sb::binary(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.limit(read, 3));
      },
      {{"sliced", input}});
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "[sliced_binary] %d %s",
        run.status, run.message.c_str());
  auto const& column = run.result->columns.at(0);
  CHECK(run.result->rows == 3 && !column.valid(0) && column.text(0).empty() &&
            column.valid(1) && column.text(1) == std::string("\x00", 1) &&
            column.valid(2) && column.text(2) == std::string("\xff\x00", 2),
        "[sliced_binary] rows");
  cugeo_geometry_cudf_table_release(input);
}

// Rule 31 for the fused stages: every spatial call of each fused program
// fails once in-process; each failure is clean, the context runs the program
// again, and the provider's owned bytes return to the baseline.
void fused_fault_recovery(Executor& ex, Tables& t, Context const& context) {
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  struct Program final {
    char const* name;
    char const* oracle_case;
    Build build;
    bool zone;
    bool streamed;
    CompareOptions options{};
  };
  CompareOptions signless_max_tip;  // see selected_zone_vendor
  signless_max_tip.signless_zero = {4};
  std::vector<Program> const programs{
      {"fault_metric", "metric_coords",
       [](auto& b) { build_metric(b, {4.0, 7, true, false, false, true}, true); }, false, false},
      {"fault_metric_streamed", "metric_coords",
       [](auto& b) { build_metric(b, {4.0, 7, true, false, false, true}, true); }, false, true},
      {"fault_metric_prefiltered", "metric_prefiltered",
       [](auto& b) { build_metric(b, {3.0, 5, false, false, false, false, 1}, true); }, false,
       true},
      {"fault_count", "count_Z2_covered_by",
       [](auto& b) { build_region_count(b, {"Z2", "covered_by"}, true); }, true, true},
      {"fault_filtered_aggregate", "sel_zone_vendor",
       [](auto& b) { build_filtered_aggregate(b, FilteredAggregate::kZoneVendor); }, true, true,
       signless_max_tip},
  };
  auto const baseline = context.spatial_owned_bytes();
  for (auto const& program : programs) {
    auto const inputs = program.zone ? both(t) : trip_only(t);
    auto* chunks = program.streamed ? &t.chunks : nullptr;
    auto const& expected = find_case(program.oracle_case);
    inject_every_spatial_call(
        std::string{"fused_fault_recovery "} + program.name, 2,
        [&](std::uint64_t n) {
          hooks.faults.fail_spatial_call = n;
          hooks.faults.spatial_calls = 0;
          auto run = execute(ex, program.build, inputs, chunks);
          return FaultRun{std::move(run), hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) {
          compare_case(check, run, expected, program.options);
        },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  CHECK(context.spatial_owned_bytes() == baseline, "[fused_fault_recovery] final baseline");
  stage::set_stage_runtime_test_hooks(nullptr);
}

// The last trip chunk's first pull is refused for device memory, and the
// input reclaim frees device state so the same chunk is pulled again
// (cugeo_geometry_cudf_table_chunk_next_fn, include/cugeo/geometry/cudf/api.h): under the
// Q3-by-month FILTER -> AGGREGATE it spills the AGGREGATE's state; under a
// streamed TOP_K, here under a FILTER that hands its distance on, it frees
// its idle selection workspace. Each result is the oracle's.
void input_reclaim(Executor& ex, Tables& t) {
  CompareOptions q3_options;
  q3_options.approximate = {4};  // SUM(tip) Float64 (D7)
  auto const observe = [&](std::size_t exhaust_pulls, Build const& build) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    t.chunks.exhausted = 0;
    t.chunks.exhaust_chunk = exhaust_pulls == 0 ? 0 : t.chunks.tables.size() - 1;
    t.chunks.exhaust_pulls = exhaust_pulls;
    auto run = execute(ex, build, trip_only(t), &t.chunks);
    auto const exhausted = t.chunks.exhausted;
    auto const position = t.chunks.next;
    t.chunks.exhaust_chunk = 0;
    t.chunks.exhaust_pulls = 0;
    stage::set_stage_runtime_test_hooks(nullptr);
    return std::tuple{std::move(run), hooks, exhausted, position};
  };
  Build const filtered = [](auto& b) {
    build_filtered_aggregate(b, FilteredAggregate::kQ3Month);
  };
  auto const [baseline, plain, plain_exhausted, plain_position] = observe(0, filtered);
  auto const [refused, hooks, exhausted, position] = observe(1, filtered);
  compare_case("aggregate_reclaim", refused, find_case("q3_generic"), q3_options);
  expect_same("aggregate_reclaim baseline", baseline, refused, true);
  ++g_checks;
  CHECK(exhausted == 1 && position == t.chunks.tables.size() &&
            plain_position == t.chunks.tables.size() && hooks.input_reclaims == 1 &&
            hooks.hull.spilled_rows != 0 && plain_exhausted == 0 && plain.hull.spilled_rows == 0,
        "[aggregate_reclaim] refused %zu, producer at chunk %zu (baseline %zu) of %zu, reclaims "
        "%llu, spilled %llu rows (baseline %llu)",
        exhausted, position, plain_position, t.chunks.tables.size(),
        static_cast<unsigned long long>(hooks.input_reclaims),
        static_cast<unsigned long long>(hooks.hull.spilled_rows),
        static_cast<unsigned long long>(plain.hull.spilled_rows));
  // A TopK keeps its selection workspace between chunks while memory
  // permits. The refused read of the last chunk succeeds only because
  // reclamation frees that idle workspace, the only device state the TOP_K
  // breaker holds, here under a FILTER that hands its distance on.
  if (CUB_VERSION < 300400) return;  // no selector, no workspace
  Build const metric = [](auto& b) { build_metric(b, {4.0, 7, true, false, false, true}, true); };
  auto const [metric_baseline, metric_plain, metric_plain_exhausted, metric_plain_position] =
      observe(0, metric);
  auto const [metric_run, metric_hooks, metric_exhausted, metric_position] = observe(1, metric);
  expect_same("metric_reclaim", metric_baseline, metric_run, true);
  ++g_checks;
  CHECK(metric_exhausted == 1 && metric_position == t.chunks.tables.size() &&
            metric_hooks.input_reclaims == 1 && metric_hooks.point_metric.reused != 0,
        "[metric_reclaim] refused %zu pulls, producer at chunk %zu of %zu, reclaims %llu",
        metric_exhausted, metric_position, t.chunks.tables.size(),
        static_cast<unsigned long long>(metric_hooks.input_reclaims));
  // ORDER BY tip DESC NULLS FIRST, fare ASC NULLS LAST, id LIMIT 7.
  Build const top_k = [](auto& b) {
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({trip::kId, trip::kTip, trip::kFare, trip::kVendor}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(read, {{b.field_in(read, trip::kTip), true, true},
                            {b.field_in(read, trip::kFare), false, false},
                            {b.field_in(read, trip::kId), false, false}}, 7));
  };
  auto const [top_k_run, top_k_hooks, top_k_exhausted, top_k_position] = observe(1, top_k);
  compare_case("top_k_reclaim", top_k_run, find_case("top_k_rank_1_1_7"));
  ++g_checks;
  CHECK(top_k_exhausted == 1 && top_k_position == t.chunks.tables.size() &&
            top_k_hooks.input_reclaims == 1 && top_k_hooks.top_k_selections != 0,
        "[top_k_reclaim] refused %zu pulls, producer at chunk %zu of %zu, reclaims %llu, "
        "selections %llu",
        top_k_exhausted, top_k_position, t.chunks.tables.size(),
        static_cast<unsigned long long>(top_k_hooks.input_reclaims),
        static_cast<unsigned long long>(top_k_hooks.top_k_selections));
}

constexpr int kReplayShares = 4;
// The guard 0, body 0 cell's streamed chunks, and the relational budget its
// rewindable run holds: below the guard's materialized rows, so the deferred
// body reaches replay.
constexpr unsigned kReplayChunks = 256;
constexpr std::uint64_t kReplayLowBytes = 131072;

// Share 0 runs the guard 0, body 0 cell, whose streamed modes pull
// kReplayChunks chunks; share s > 0 runs every other cell (g, b) with
// (10 g + b) % (kReplayShares - 1) == s - 1.
void replay_subqueries(Executor& ex, Context const& context, int share) {
  std::vector<std::optional<std::int64_t>> ids;
  for (std::int64_t i = 0; i < 48; ++i) ids.push_back(i);
  auto const import = [&](bool empty, bool lookup) {
    TableImport input{context, empty ? 0u : ids.size()};
    input.fixed(lookup ? 900 : trip::kId, lookup ? "key" : "id", sb::int64(false),
                empty ? std::vector<std::optional<std::int64_t>>{} : ids);
    return input.import(lookup ? "lookup" : sb::kTrip, lookup ? "lookup_rows" : sb::kTripRows);
  };
  auto* whole = import(false, false);
  auto* empty = import(true, false);
  auto* lookup = import(false, true);
  for (auto const mode : {0, 1, 2}) {
    for (int guard_kind = 0; guard_kind < 6; ++guard_kind) {
      for (int body_kind = 0; body_kind < 10; ++body_kind) {
        auto const cell_share = guard_kind == 0 && body_kind == 0
            ? 0 : 1 + (10 * guard_kind + body_kind) % (kReplayShares - 1);
        if (cell_share != share) continue;
        for (bool const demanded : {false, true}) {
          Chunks chunks;
          chunks.input_id = sb::kTrip;
          chunks.rewindable = mode == 2;
          auto const parts = mode == 0 ? 1u : (body_kind == 0 && guard_kind == 0 ? kReplayChunks : 4u);
          auto const rows = mode == 0 ? 48u : (parts - 2) * 48u;
          chunks.total_rows = rows;
          for (unsigned i = 0; i < parts; ++i) {
            chunks.tables.push_back(mode != 0 && i < 2 ? empty : whole);
            chunks.firsts.push_back(mode == 0 || i < 2 ? 0 : (i - 2) * 48);
          }
          // Chunk bindings retire before the next pull; these tables have no
          // caller reference after the callback hands them to the real feed.
          chunks.loader = [&](std::size_t i, std::uint64_t* first) {
            *first = i < 2 ? 0 : (i - 2) * 48;
            return import(i < 2, false);
          };
          StageProgramBuilder b;
          auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
          auto const needs_lookup = guard_kind >= 4 || body_kind >= 5;
          auto const lookup_read = needs_lookup
              ? b.read("lookup", "lookup_rows", {{900, "key", sb::int64(false)}}) : 0;
          std::vector<Input> inputs{{sb::kTrip, whole}};
          if (needs_lookup) inputs.push_back({"lookup", lookup});
          std::uint64_t independent = 0;
          if (guard_kind == 3) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            independent = b.aggregate(read, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                      {{813, "all_rows", sb::int64(false)}});
          }
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto guard = b.filter(read, sb::compare(b, "core:less_than", "int64",
              {b.literal(sb::int64(false), true, demanded || guard_kind < 2 || guard_kind == 3 ? 23 : 50),
               b.field_in(read, trip::kId)}));
          auto const grouped = guard_kind == 1;
          auto const moving = guard_kind == 2 || guard_kind >= 4;
          auto const count = rows / 2;
          if (!moving) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, grouped ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            auto const keys = grouped ? std::vector{b.field_in(guard, trip::kId)} : std::vector<std::uint64_t>{};
            std::vector<sb::FieldSpec> fields;
            if (grouped) fields.push_back({trip::kId, "id", sb::int64(false)});
            fields.push_back({810, "n", sb::int64(false)});
            guard = b.aggregate(guard, keys, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}}, fields);
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            guard = b.filter(guard, sb::compare(b, "core:equal", "int64",
                {b.field_in(guard, 810), b.literal(sb::int64(false), true,
                    (grouped ? rows / 48 : count) + (demanded ? 0 : 1))}));
          }
          if (guard_kind >= 4) {
            auto const right = lookup_read;
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
            guard = guard_kind == 4
                ? b.join(guard, right, sb::compare(b, "core:equal", "int64",
                    {b.field_in(guard, trip::kId), b.field_in(right, 900)}), CUGEO_GEOMETRY_CUDF_JOIN_SEMI)
                : b.join(right, guard, sb::compare(b, "core:equal", "int64",
                    {b.field_in(right, 900), b.field_in(guard, trip::kId)}), CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            auto const limited = b.limit(guard, 2);
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            independent = b.aggregate(limited, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                      {{813, "limited_rows", sb::int64(false)}});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            guard = b.filter(guard, guard_kind == 4
                ? sb::compare(b, "core:less_than", "int64",
                    {b.literal(sb::int64(false), true, 39), b.field_in(guard, trip::kId)})
                : sb::and_(b, sb::is_null(b, b.field_in(guard, trip::kId)),
                    sb::compare(b, "core:less_than", "int64",
                        {b.field_in(guard, 900), b.literal(sb::int64(false), true, demanded ? 8 : 0)})));
            if (guard_kind == 5) {
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              guard = b.project(guard, {b.field_in(guard, 900)}, {{820, "id", sb::int64(false)}});
            }
          }
          if (guard_kind == 3) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
            auto inner = b.top_k(read, {{b.field_in(read, trip::kId), false, false}}, 1);
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            inner = b.scalarize(inner, {812, "inner_value", sb::int64(true)});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            guard = b.constant_join(guard, inner);
          }
          auto body = read;
          if (body_kind >= 5) {
            auto const right = lookup_read;
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            body = b.filter(body, sb::compare(b, "core:less_than", "int64",
                {b.literal(sb::int64(false), true, 23), b.field_in(body, trip::kId)}));
            auto const left = body_kind == 5 ? body : right;
            auto const other = body_kind == 5 ? right : body;
            auto const kind = body_kind == 5 ? CUGEO_GEOMETRY_CUDF_JOIN_INNER : body_kind == 7 ? CUGEO_GEOMETRY_CUDF_JOIN_SEMI
                              : body_kind == 8 ? CUGEO_GEOMETRY_CUDF_JOIN_ANTI : CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
            body = b.join(left, other, sb::compare(b, "core:equal", "int64",
                {b.field_in(left, body_kind == 5 ? trip::kId : 900),
                 b.field_in(other, body_kind == 5 ? 900 : trip::kId)}), kind);
            if (body_kind == 9) {
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              auto const build = b.project(right, {b.field_in(right, 900)}, {{901, "next_key", sb::int64(false)}});
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
              body = b.join(body, build, sb::compare(b, "core:equal", "int64",
                  {b.field_in(body, 900), b.field_in(build, 901)}), CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
            }
          }
          if (body_kind == 1 || body_kind >= 5) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            body = b.aggregate(body, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                               {{814, "body_rows", sb::int64(false)}});
          } else {
            if (body_kind == 2) {
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              body = b.project(body, {b.call("core:divide", "float64_checked",
                  {sb::to_float64(b, b.field_in(body, trip::kId)), f64(b, 0)}, sb::float64(false))},
                  {{815, "bad", sb::float64(false)}});
            }
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
            body = b.top_k(body, {{b.field_in(body, body_kind == 2 ? 815 : trip::kId), false, false}},
                           body_kind == 3 ? 2 : body_kind == 4 ? 0 : 1);
          }
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
          body = b.scalarize(body, {811, "r", body_kind == 2 ? sb::float64(true) : sb::int64(true)});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto output = b.constant_join(guard, body);
          if (guard_kind == 3 || guard_kind >= 4) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            output = b.constant_join(output, independent);
          }
          b.result(output);
          auto const low = mode == 2 && guard_kind == 0 && body_kind == 0;
          ex.relational_bytes = low ? kReplayLowBytes : 8388608;
          auto const run = ex.run(b, inputs, mode == 0 ? nullptr : &chunks);
          ex.relational_bytes.reset();
          auto const delivery = [&] {
            std::cerr << "replay-subquery mode=" << mode << " guard=" << guard_kind << " body=" << body_kind
                      << " demanded=" << demanded << " status=" << run.status << " producer_position=" << chunks.next
                      << " rewinds=" << chunks.rewinds << '\n';
          };
          // Forward-only moving guards with an EOF constant retain their
          // existing stream-contract refusal (equi-join.md).
          auto const refused = mode == 1 && moving;
          auto const status = refused ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : !demanded ? CUGEO_GEOMETRY_CUDF_SUCCESS
                              : body_kind == 2 ? CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO
                              : body_kind == 3 ? CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION : CUGEO_GEOMETRY_CUDF_SUCCESS;
          expect_status(status, run, "replay_subqueries");
          if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) { delivery(); continue; }
          auto const verify = [&](Run const& checked) {
          expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, checked, "replay restored outcome");
          auto const& result = *checked.result;
          std::vector<std::string> names = grouped ? std::vector<std::string>{"id", "n", "r"}
              : guard_kind == 3 ? std::vector<std::string>{"n", "inner_value", "r", "all_rows"}
              : guard_kind >= 4 ? std::vector<std::string>{"id", "r", "limited_rows"}
              : std::vector<std::string>{moving ? "id" : "n", "r"};
          CHECK(result.names == names, "replay full schema names");
          auto const rcol = grouped ? 2u : guard_kind == 3 ? 2u : 1u;
          CHECK(result.columns.size() == (guard_kind == 3 ? 4u : rcol + (guard_kind >= 4 ? 2 : 1)),
                "replay full schema arity");
          for (std::size_t c = 0; c < result.columns.size(); ++c) {
            CHECK(result.columns[c].logical == (c == rcol && body_kind == 2 ? CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 : CUGEO_GEOMETRY_CUDF_TYPE_INT64)
                      && result.columns[c].nullable == (c == rcol || (guard_kind == 3 && c == 1)),
                  "replay full schema type/nullability");
          }
          std::vector<std::vector<std::int64_t>> actual, expected;
          for (std::size_t r = 0; r < result.rows; ++r) {
            std::vector<std::int64_t> row;
            for (std::size_t c = 0; c < result.columns.size(); ++c) {
              CHECK(result.columns[c].valid(r) == !(c == rcol && body_kind == 4), "replay cell validity");
              row.push_back(result.columns[c].valid(r) ? result.columns[c].integer(r) : -1);
            }
            actual.push_back(std::move(row));
          }
          auto const value = body_kind == 4 ? std::int64_t{-1} : body_kind == 1 ? rows : body_kind == 5 ? rows / 2
                             : body_kind == 6 || body_kind == 9 ? rows / 2 + 24
                             : body_kind == 7 || body_kind == 8 ? 24 : 0;
          if (demanded) {
            if (moving || grouped) {
              for (unsigned copy = 0; copy < (moving && guard_kind != 5 ? rows / 48 : 1); ++copy) {
                for (std::int64_t id = guard_kind == 5 ? 0 : guard_kind == 4 ? 40 : 24;
                     id < (guard_kind == 5 ? 8 : 48); ++id) {
                  if (grouped) expected.push_back({id, rows / 48, value});
                  else if (guard_kind >= 4) expected.push_back({id, value, 2});
                  else expected.push_back({id, value});
                }
              }
            } else if (guard_kind == 3) expected.push_back({count, 0, value, rows});
            else expected.push_back({count, value});
          }
          std::sort(actual.begin(), actual.end());
          std::sort(expected.begin(), expected.end());
          if (actual != expected) {
            for (auto const* rows : {&actual, &expected}) {
              std::cerr << (rows == &actual ? "actual rows:" : "expected rows:");
              for (auto const& row : *rows) {
                std::cerr << " [";
                for (auto const cell : row) std::cerr << cell << ',';
                std::cerr << ']';
              }
              std::cerr << '\n';
            }
          }
          CHECK(actual == expected, "replay complete independent rows");
          ++g_checks;
          };
          verify(run);
          delivery();
          if (mode == 2 && guard_kind == 0 && body_kind == 5 && !demanded) {
            expect_status(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, ex.run(b, {{sb::kTrip, whole}}, &chunks),
                          "replay unpulled binding");
            auto& operation = b.operations()[b.stages()[b.stage_of(body)].operation_offset];
            auto const valid = operation.value_valid;
            operation.value_valid = 2;
            expect_status(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, ex.run(b, inputs, &chunks),
                          "replay unpulled metadata");
            operation.value_valid = valid;
            verify(ex.run(b, inputs, &chunks));
          }
          if (low && demanded) {
            CHECK(chunks.rewinds != 0, "materialization.md: deferred body reached replay");
            ex.relational_bytes = kReplayLowBytes;
            chunks.rewind_status = CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
            expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, ex.run(b, inputs, &chunks), "replay failed source");
            chunks.rewind_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
            auto loader = chunks.loader;
            chunks.loader = {};
            chunks.replay_tables = chunks.tables;
            chunks.replay_tables[0] = whole;
            chunks.replay_firsts = chunks.firsts;
            expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, ex.run(b, inputs, &chunks),
                          "replay changed boundaries");
            chunks.tables.swap(chunks.replay_tables);
            chunks.firsts.swap(chunks.replay_firsts);
            chunks.replay_tables.clear();
            chunks.replay_firsts.clear();
            chunks.loader = std::move(loader);
            verify(ex.run(b, inputs, &chunks));
            ex.relational_bytes.reset();
          }
        }
      }
    }
  }
  cugeo_geometry_cudf_table_release(lookup);
  cugeo_geometry_cudf_table_release(empty);
  cugeo_geometry_cudf_table_release(whole);
}

void bounded_subquery_count(Executor& ex, Context const& context) {
  TableImport input{context, 48};
  std::vector<std::optional<std::int64_t>> ids;
  for (std::int64_t i = 0; i < 48; ++i) ids.push_back(i);
  input.fixed(trip::kId, "id", sb::int64(false), ids);
  auto* table = input.import(sb::kTrip, sb::kTripRows);
  for (auto const mode : {0, 1, 2}) {
    Chunks chunks;
    chunks.input_id = sb::kTrip;
    auto const count = mode == 2 ? 1u : 1024u;
    chunks.total_rows = count * ids.size();
    chunks.tables.assign(count, table);
    for (std::size_t i = 0; i < count; ++i) chunks.firsts.push_back(i * ids.size());
    StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto guard = b.aggregate(read, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                             {{810, "n", sb::int64(false)}});
    if (mode != 0) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      guard = b.project(guard, {b.field_in(guard, 810)}, {{810, "n", sb::int64(false)}});
    }
    if (mode == 2) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      guard = b.filter(guard, sb::compare(b, "core:less_than", "int64",
          {b.field_in(guard, 810), b.literal(sb::int64(false), true, 0)}));
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    auto body = b.top_k(read, {{b.field_in(read, trip::kId), false, false}}, 1);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    body = b.scalarize(body, {811, "r", sb::int64(true)});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.constant_join(guard, body));
    // materialization.md: an unconditionally demanded body keeps streamed folds.
    ex.relational_bytes = 524288;
    auto const run = ex.run(b, {{sb::kTrip, table}}, &chunks);
    ex.relational_bytes.reset();
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, "bounded_subquery_count");
    ++g_checks;
    auto const& result = *run.result;
    CHECK(result.columns.size() == 2 && result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
              !result.columns[0].nullable && result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
              result.columns[1].nullable, "[bounded_subquery_count] schema");
    CHECK(result.rows == (mode == 2 ? 0 : 1), "[bounded_subquery_count] rows");
    if (mode != 2) {
      CHECK(result.columns[0].valid(0) && result.columns[0].integer(0) == 49152 &&
                result.columns[1].valid(0) && result.columns[1].integer(0) == 0,
            "[bounded_subquery_count] count/min arithmetic");
    }
    cugeo::geometry::cudf::detail::stage::StagePlan plan{b.finish()};
    cugeo::geometry::cudf::detail::ProgramBindingSchema schema{std::pmr::get_default_resource(), b.finish()};
    auto const roles = cugeo::geometry::cudf::detail::stage::classify_stages(plan, schema, std::array<std::size_t, 1>{0}, false, {});
    CHECK(roles.collected[0] == (mode == 2), "[bounded_subquery_count] READ collection");
    std::cerr << "bounded-count mode=" << mode << " rows=" << result.rows
              << " chunks=" << chunks.next << " collected=" << roles.collected[0] << '\n';
  }
  cugeo_geometry_cudf_table_release(table);
}

void conditional_subqueries(Executor& ex, Context const& context) {
  constexpr std::array<std::int64_t, 3> ids{1, 1, 2};
  constexpr std::array<double, 3> numerators{1, 1, 3};
  constexpr std::array<double, 3> divisors{0, 2, 1};
  constexpr std::array<char const*, 3> names{"b", "a", "c"};
  constexpr std::array<char const*, 3> payloads{nullptr, "A", "C"};
  auto const fields = std::vector<sb::FieldSpec>{
      {910, "i8", sb::int64(false)}, {911, "f8", sb::float64(false)},
      {912, "g8", sb::float64(false)}, {913, "name", sb::text(false)},
      {914, "payload", sb::text(true)}};
  auto const import = [&](std::size_t first, std::size_t last) {
    TableImport input{context, last - first};
    std::vector<std::optional<std::int64_t>> i;
    std::vector<std::optional<double>> f, g;
    std::vector<char const*> n, p;
    for (auto row = first; row < last; ++row) {
      i.push_back(ids[row]); f.push_back(numerators[row]); g.push_back(divisors[row]);
      n.push_back(names[row]); p.push_back(payloads[row]);
    }
    input.fixed(910, "i8", sb::int64(false), i);
    input.fixed(911, "f8", sb::float64(false), f);
    input.fixed(912, "g8", sb::float64(false), g);
    input.text(913, "name", sb::text(false), n);
    input.text(914, "payload", sb::text(true), p);
    return input.import("numbers", "number_rows");
  };
  auto* whole = import(0, 3);
  auto* first = import(0, 1);
  TableImport lookup_input{context, 2};
  lookup_input.fixed<std::int64_t>(920, "key", sb::int64(false), {1, 2});
  auto* lookup = lookup_input.import("lookup", "lookup_rows");
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  for (int route = 0; route < 5; ++route) {
    auto const grouped = route == 2 || route == 3;
    auto const streamed = route >= 2;
    for (int body_kind = 0; body_kind < 5; ++body_kind) {
      for (bool const demanded : {false, true}) {
        StageProgramBuilder b;
        auto rows = b.read("numbers", "number_rows", fields);
        if (route == 1) {
          auto const keys = b.read("lookup", "lookup_rows", {{920, "key", sb::int64(false)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
          rows = b.join(rows, keys, sb::compare(b, "core:equal", "int64",
              {b.field_in(rows, 910), b.field_in(keys, 920)}));
        }
        auto body = rows;
        if (body_kind != 2 && body_kind != 3) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          body = b.filter(body, sb::compare(b, "core:equal", "float64",
              {b.field_in(body, 912), f64(b, body_kind == 0 ? 2 : body_kind == 4 ? -1 : 0)}));
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const value = body_kind == 3 ? b.field_in(body, 911)
            : b.call("core:divide", "float64_checked",
                {b.field_in(body, 911), b.field_in(body, 912)}, sb::float64(false));
        body = body_kind == 3
            ? b.project(body, {value}, {{930, "value", sb::float64(false)}})
            : b.project(body, {value, b.field_in(body, 913)},
                        {{930, "value", sb::float64(false)}, {913, "name", sb::text(false)}});
        if (body_kind != 3) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
          body = b.top_k(body, {{b.field_in(body, 913), false, false}}, 1);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          body = b.project(body, {b.field_in(body, 930)}, {{930, "value", sb::float64(false)}});
        } else {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          body = b.sort(body, {{b.field_in(body, 930), false, false}});
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        body = b.scalarize(body, {931, "scalar", sb::float64(true)});
        if (grouped) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
          rows = b.aggregate(rows, {b.field_in(rows, 910)},
              {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
              {{910, "i8", sb::int64(false)}, {932, "n", sb::int64(false)}});
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.constant_join(rows, body);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const condition = demanded
            ? sb::compare(b, "core:equal", "int64", {b.field_in(rows, grouped ? 932 : 910),
                b.literal(sb::int64(false), true, 2)})
            : sb::compare(b, "core:less_than", "int64", {b.field_in(rows, 910),
                b.literal(sb::int64(false), true, 0)});
        auto const selected = b.call("core:case_when", "searched_float64",
            {condition, b.field_in(rows, 931), b.literal(sb::float64(true), false, 0)},
            sb::float64(true));
        std::vector<std::uint64_t> expressions;
        std::vector<sb::FieldSpec> outputs;
        for (auto const& field : grouped
            ? std::vector<sb::FieldSpec>{{910, "i8", sb::int64(false)}, {932, "n", sb::int64(false)}}
            : fields) {
          expressions.push_back(b.field_in(rows, field.id));
          outputs.push_back(field);
        }
        expressions.push_back(selected);
        outputs.push_back({933, "r", sb::float64(true)});
        if (!grouped) {
          expressions.push_back(b.call("core:add", "float64",
              {b.field_in(rows, 911), selected}, sb::float64(true)));
          outputs.push_back({934, "sum", sb::float64(true)});
        }
        rows = b.project(rows, expressions, outputs);
        b.result(rows);
        Chunks chunks;
        chunks.input_id = "numbers";
        chunks.total_rows = 3;
        chunks.tables = {first, nullptr, nullptr};
        chunks.firsts = {0, 1, 2};
        chunks.rewindable = route >= 3;
        chunks.loader = [&](std::size_t row, std::uint64_t* first_row) {
          *first_row = row;
          return import(row, row + 1);
        };
        hooks = {};
        hooks.spatial_join_page_capacity = 1;
        std::vector<Input> inputs{{"numbers", whole}};
        if (route == 1) inputs.push_back({"lookup", lookup});
        auto const run = ex.run(b, inputs, streamed ? &chunks : nullptr);
        // Body 2 divides by zero only on "b", which its ORDER BY name LIMIT 1
        // drops; a Project item no sort key reads raises only on a row the
        // LIMIT keeps (contracts/limit.md).
        auto const error = demanded && (body_kind == 1 || body_kind == 3);
        expect_status(error ? body_kind == 3 ? CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION
                                            : CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO : CUGEO_GEOMETRY_CUDF_SUCCESS,
                      run, "conditional_subqueries");
        if (error) continue;
        auto const& result = *run.result;
        CHECK(result.rows == (grouped ? 2 : 3) && result.columns.size() == outputs.size(),
              "[conditional_subqueries] complete shape");
        for (std::size_t c = 0; c < outputs.size(); ++c) {
          CHECK(result.columns[c].logical == outputs[c].type.logical &&
                    result.columns[c].nullable == outputs[c].type.nullable &&
                    result.names[c] == outputs[c].name,
                "[conditional_subqueries] complete schema");
        }
        std::vector<std::int64_t> observed;
        for (std::size_t row = 0; row < result.rows; ++row) {
          auto const key = result.columns[0].integer(row);
          auto const r = grouped ? 2u : 5u;
          if (grouped) {
            observed.push_back(key);
            CHECK(result.columns[1].integer(row) == (key == 1 ? 2 : 1),
                  "[conditional_subqueries] mandatory count not refolded");
          } else {
            auto const source = result.columns[3].text(row) == "b" ? 0u
                              : result.columns[3].text(row) == "a" ? 1u : 2u;
            observed.push_back(source);
            CHECK(key == ids[source] && result.columns[1].fixed<double>(row) == numerators[source] &&
                      result.columns[2].fixed<double>(row) == divisors[source] &&
                      result.columns[3].text(row) == names[source] &&
                      result.columns[4].valid(row) == (payloads[source] != nullptr),
                  "[conditional_subqueries] source rows and nullable payload");
            if (payloads[source] != nullptr) CHECK(result.columns[4].text(row) == payloads[source],
                                                    "[conditional_subqueries] payload value");
          }
          auto const selected_row = demanded && (grouped ? key == 1 : key == 2) && body_kind != 4;
          CHECK(result.columns[r].valid(row) == selected_row,
                "[conditional_subqueries] selected NULL domain");
          if (selected_row) {
            CHECK(result.columns[r].fixed<double>(row) == 1.0 / 2.0,
                  "[conditional_subqueries] exact independent scalar arithmetic");
            if (!grouped) CHECK(result.columns[r + 1].fixed<double>(row) == 3.0 + 1.0 / 2.0,
                                  "[conditional_subqueries] left operand survives nested demand");
          } else if (!grouped) {
            CHECK(!result.columns[r + 1].valid(row), "[conditional_subqueries] strict NULL addition");
          }
        }
        std::sort(observed.begin(), observed.end());
        CHECK(observed == (grouped ? std::vector<std::int64_t>{1, 2}
                                   : std::vector<std::int64_t>{0, 1, 2}),
              "[conditional_subqueries] full row multiplicity");
        if (streamed) CHECK(hooks.chunks > 1, "[conditional_subqueries] actual split input");
        if (route == 1) {
          CHECK(hooks.equi_join_pages != 0, "[conditional_subqueries] actual paged join");
          // equi-join.md: one resident hash preparation per execution.
          CHECK(hooks.equi_join_builds == 1, "[conditional_subqueries] shared resident preparation");
        }
        if (route >= 3 && demanded) CHECK(chunks.rewinds != 0,
                                           "[conditional_subqueries] actual nested feed visit");
        std::cerr << "conditional-demand route=" << route << " body=" << body_kind
                  << " demanded=" << demanded << " chunks=" << hooks.chunks
                  << " rewinds=" << chunks.rewinds << " pages=" << hooks.equi_join_pages << '\n';
      }
    }
  }
  for (bool const demanded : {false, true}) {
    StageProgramBuilder b;
    auto const read = b.read("numbers", "number_rows", fields);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const counted = b.aggregate(read, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{940, "n", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const half = b.call("core:divide", "float64_checked",
        {sb::to_float64(b, b.field_in(counted, 940)), f64(b, 2)}, sb::float64(false));
    auto provider = b.project(counted, {half}, {{941, "half", sb::float64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    provider = b.scalarize(provider, {942, "scalar", sb::float64(true)});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto rows = b.constant_join(read, provider);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const id = b.field_in(rows, 910);
    auto const zero = b.literal(sb::int64(false), true, 0);
    auto const when = sb::compare(b, "core:less_than", "int64",
                                  demanded ? std::vector{zero, id} : std::vector{id, zero});
    auto const selected = b.call("core:case_when", "searched_float64",
        {when, b.field_in(rows, 942), b.literal(sb::float64(true), false, 0)}, sb::float64(true));
    rows = b.project(rows, {selected}, {{943, "selected", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    rows = b.aggregate(rows, {}, {{AggKind::SUM, b.field_in(rows, 943), sb::float64(true)}},
                       {{944, "total", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.constant_join(rows, counted));
    Chunks chunks;
    chunks.input_id = "numbers";
    chunks.total_rows = 3;
    chunks.tables = {first, nullptr, nullptr};
    chunks.firsts = {0, 1, 2};
    chunks.rewindable = true;
    chunks.loader = [&](std::size_t row, std::uint64_t* first_row) {
      *first_row = row;
      return import(row, row + 1);
    };
    hooks = {};
    auto const run = ex.run(b, {{"numbers", whole}}, &chunks);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, "conditional mandatory prefix");
    auto const& result = *run.result;
    CHECK(result.rows == 1 && result.names == std::vector<std::string>({"total", "n"}) &&
              result.columns.size() == 2 && result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
              result.columns[0].nullable && result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
              !result.columns[1].nullable, "[conditional prefix] full schema");
    CHECK(result.columns[1].integer(0) == 3 && result.columns[0].valid(0) == demanded,
          "[conditional prefix] committed mandatory input counted once");
    if (demanded) CHECK(result.columns[0].fixed<double>(0) == 3.0 * (3.0 / 2.0),
                         "[conditional prefix] whole provider and resumed SUM");
    CHECK(hooks.chunks > 1, "[conditional prefix] actual split input");
    if (demanded) CHECK(chunks.rewinds != 0, "[conditional prefix] nested completion");
    std::cerr << "conditional-prefix demanded=" << demanded << " chunks=" << hooks.chunks
              << " rewinds=" << chunks.rewinds << '\n';
  }
  TableImport preserved_input{context, 3};
  preserved_input.fixed<std::int64_t>(945, "key", sb::int64(false), {0, 1, 2});
  auto* preserved = preserved_input.import("preserved", "preserved_rows");
  for (bool const sorted : {false, true}) {
    for (bool const matched : {false, true}) {
      for (bool const bad : {false, true}) {
        StageProgramBuilder b;
        auto rows = b.read("numbers", "number_rows", fields);
        auto const keys = b.read("preserved", "preserved_rows", {{945, "key", sb::int64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto body = b.filter(rows, sb::compare(b, "core:equal", "float64",
            {b.field_in(rows, 912), f64(b, bad ? 0 : 2)}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        body = b.project(body, {b.call("core:divide", "float64_checked",
            {b.field_in(body, 911), b.field_in(body, 912)}, sb::float64(false))},
            {{946, "value", sb::float64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
        body = b.top_k(body, {{b.field_in(body, 946), false, false}}, 1);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        body = b.scalarize(body, {947, "scalar", sb::float64(true)});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.constant_join(rows, body);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        rows = b.join(keys, rows, sb::compare(b, "core:equal", "int64",
            {b.field_in(keys, 945), b.field_in(rows, 910)}), CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
        if (sorted) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          rows = b.sort(rows, {{b.field_in(rows, 945), false, false}});
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const key = b.field_in(rows, 945);
        auto const zero = b.literal(sb::int64(false), true, 0);
        auto const when = sb::compare(b, matched ? "core:less_than" : "core:equal", "int64",
            matched ? std::vector{zero, key} : std::vector{key, zero});
        auto const selected = b.call("core:case_when", "searched_float64",
            {when, b.field_in(rows, 947), b.literal(sb::float64(true), false, 0)}, sb::float64(true));
        rows = b.project(rows, {key, b.field_in(rows, 910), b.field_in(rows, 913),
                                b.field_in(rows, 914), selected},
            {{945, "key", sb::int64(false)}, {910, "i8", sb::int64(true)},
             {913, "name", sb::text(true)}, {914, "payload", sb::text(true)},
             {948, "r", sb::float64(true)}});
        b.result(rows);
        hooks = {};
        hooks.spatial_join_page_capacity = 1;
        auto const run = ex.run(b, {{"numbers", whole}, {"preserved", preserved}});
        expect_status(bad && matched ? CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO : CUGEO_GEOMETRY_CUDF_SUCCESS,
                      run, "conditional presence");
        if (bad && matched) continue;
        auto const& result = *run.result;
        CHECK(result.rows == 4 && result.columns.size() == 5 &&
                  result.names == std::vector<std::string>({"key", "i8", "name", "payload", "r"}) &&
                  result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !result.columns[0].nullable &&
                  result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && result.columns[1].nullable &&
                  result.columns[2].logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && result.columns[2].nullable &&
                  result.columns[3].logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && result.columns[3].nullable &&
                  result.columns[4].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && result.columns[4].nullable,
              "[conditional presence] full schema");
        std::vector<std::string> actual;
        for (std::size_t row = 0; row < result.rows; ++row) {
          auto const key = result.columns[0].integer(row);
          CHECK(result.columns[1].valid(row) == (key != 0) &&
                    result.columns[2].valid(row) == (key != 0) &&
                    result.columns[4].valid(row) == (matched && key != 0),
                "[conditional presence] unmatched row demands no provider");
          if (key == 0) {
            CHECK(!result.columns[3].valid(row), "[conditional presence] unmatched payload NULL");
            actual.emplace_back("0");
            continue;
          }
          auto const name = result.columns[2].text(row);
          CHECK(result.columns[1].integer(row) == key &&
                    result.columns[3].valid(row) == (name != "b"),
                "[conditional presence] source association");
          if (name != "b") CHECK(result.columns[3].text(row) == (name == "a" ? "A" : "C"),
                                   "[conditional presence] payload");
          if (matched) CHECK(result.columns[4].fixed<double>(row) == 1.0 / 2.0,
                               "[conditional presence] actual provider value");
          actual.push_back(std::to_string(key) + name);
        }
        std::sort(actual.begin(), actual.end());
        CHECK(actual == std::vector<std::string>({"0", "1a", "1b", "2c"}),
              "[conditional presence] exact bag with null extension and duplicates");
      }
    }
  }
  cugeo_geometry_cudf_table_release(preserved);
  stage::set_stage_runtime_test_hooks(nullptr);
  cugeo_geometry_cudf_table_release(lookup);
  cugeo_geometry_cudf_table_release(first);
  cugeo_geometry_cudf_table_release(whole);
}

void subquery_demand(Executor& ex, Tables& t, Context const& context) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  for (auto const streamed : {false, true}) {
    for (auto const mode : {0, 1, 2, 3}) {
      auto const late = mode == 1;
      for (auto const kind : {CUGEO_GEOMETRY_CUDF_JOIN_INNER, CUGEO_GEOMETRY_CUDF_JOIN_SEMI, CUGEO_GEOMETRY_CUDF_JOIN_ANTI}) {
        auto const semi = kind != CUGEO_GEOMETRY_CUDF_JOIN_INNER;
        for (auto const demanded : {false, true}) {
          for (auto const shared : {false, true}) {
            std::cerr << "subquery_demand streamed=" << streamed << " guard=" << mode
                      << " kind=" << kind << " demanded=" << demanded
                      << " shared=" << shared << '\n';
            Build const program = [&](StageProgramBuilder& b) {
              auto const trip_guard = late || mode == 3;
              auto const key = trip_guard ? trip::kId : zone::kZoneId;
              auto guard = trip_guard
                  ? b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}))
                  : b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId}));
              if (mode == 3) {
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
                guard = b.top_k(guard, {{b.field_in(guard, key), false, false}}, 1u << 30);
              }
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              auto const zero = b.literal(sb::int64(false), true, demanded && late ? 1030 : 0);
              auto const id = b.field_in(guard, key);
              guard = b.filter(guard, sb::compare(b, "core:less_than", "int64",
                                                 demanded ? std::vector{zero, id}
                                                          : std::vector{id, zero}));
              if (mode == 2) {
                auto other = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId}));
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                other = b.project(other, {b.field_in(other, key)}, {{800, "key", sb::int64(false)}});
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                guard = b.join(guard, other, sb::compare(b, "core:equal", "int64",
                    {b.field_in(guard, key), b.field_in(other, 800)}), CUGEO_GEOMETRY_CUDF_JOIN_SEMI);
              }
              auto body = late ? b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId}))
                               : b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kTip}));
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              auto const value_type = sb::float64(!late);
              auto const value = b.call("core:divide", "float64_checked",
                                        {late ? sb::to_float64(b, b.field_in(body, zone::kZoneId))
                                              : b.field_in(body, trip::kTip), f64(b, 0)}, value_type);
              body = b.project(body, {value}, {{801, "r", value_type}});
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
              body = b.top_k(body, {{b.field_in(body, 801), false, false}}, 1);
              if (!semi) {
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
                body = b.scalarize(body, {802, "r", sb::float64(true)});
              }
              b.begin_stage(semi ? CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN : CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN,
                            semi ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              auto joined = semi
                  ? b.join(guard, body,
                           sb::compare(b, "core:equal", "float64",
                                       {sb::to_float64(b, b.field_in(guard, key)),
                                        b.field_in(body, 801)}), kind)
                  : b.constant_join(guard, body);
              if (shared) {
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
                joined = b.aggregate(joined, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{803, "n", sb::int64(false)}});
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                joined = b.constant_join(joined, body);
              }
              b.result(joined);
            };
            auto const run = execute(ex, program, mode == 3 ? trip_only(t) : both(t),
                                     streamed ? &t.chunks : nullptr);
            expect_status(demanded || shared ? CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO : CUGEO_GEOMETRY_CUDF_SUCCESS,
                          run, "subquery_demand");
            if (!demanded && !shared) {
              ++g_checks;
              CHECK(run.result && run.result->rows == 0 &&
                        run.result->columns.size() == (semi ? 1 : 2),
                    "[subquery_demand] empty typed result");
              CHECK(run.result->columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                        !run.result->columns[0].nullable &&
                        (semi || (run.result->columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                                  run.result->columns[1].nullable)), "[subquery_demand] schema");
            }
            if (streamed && late && demanded && !shared) {
              CHECK(t.chunks.next > 1, "[subquery_demand] demanded only after early empty chunks");
            }
            if (mode == 3 && !demanded && !shared) {
              auto inputs = trip_only(t);
              inputs.front().id = sb::kZone;
              StageProgramBuilder invalid;
              program(invalid);
              invalid.set_backend_digest(context.backend);
              inputs.front().read = reads_of(invalid.finish(), sb::kTrip).front();
              expect_status(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                            ex.run(invalid, inputs, streamed ? &t.chunks : nullptr),
                            "subquery_invalid_binding");
            }
          }
        }
      }
    }
  }
  stage::set_stage_runtime_test_hooks(nullptr);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    sections("duration_ms_sum", [&] { duration_ms_sum(executor, tables); });
    sections("metric_limit0_raise", [&] { metric_limit0_raise(executor, tables); });
    sections("limit0_raise", [&] { limit0_raise(executor, tables); });
    sections("breaker_limit0_raise", [&] { breaker_limit0_raise(executor, tables); });
    for (int share = 0; share < kReplayShares; ++share) {
      auto const name = "replay_subqueries_" + std::to_string(share);
      sections(name.c_str(), [&] { replay_subqueries(executor, context, share); });
    }
    sections("bounded_subquery_count", [&] { bounded_subquery_count(executor, context); });
    sections("subquery_demand", [&] { subquery_demand(executor, tables, context); });
    sections("conditional_subqueries", [&] { conditional_subqueries(executor, context); });
    sections("metric_raise_input", [&] { metric_raise_input(executor, tables); });
    sections("metric_error_order", [&] { metric_error_order(executor, context); });
    sections("count_valid_argument", [&] { count_valid_argument(executor, tables); });
    sections("count_valid_declared_non_null", [&] {
      count_valid_declared_non_null(executor, tables, context);
    });
    sections("sliced_binary", [&] { sliced_binary(executor, context); });
    sections("fused_fault_recovery", [&] { fused_fault_recovery(executor, tables, context); });
    sections("input_reclaim", [&] { input_reclaim(executor, tables); });
  }
  sections.finish();
  release_tables(tables);
  std::cout << "Stage executor edge cases: " << g_checks << " checks: PASS\n";
  return 0;
}
