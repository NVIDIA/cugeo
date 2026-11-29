// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// -0 and +0 belong to one group; the representative sign is not contractual.
#include "stage_program_builder.hpp"
#include "stage_unit_queries.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"
#include "live_stage_executor_programs.hpp"
#include "api_boundary.hpp"
#include "context_core.hpp"
#include "native_context_state.hpp"
#include "native_result_state.hpp"
#include "partition_cache.hpp"
#include "stage_plan/stage_numeric_keys.hpp"
#include "stage_plan/stage_runtime.hpp"

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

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
#include <tuple>
#include <vector>
#include <unistd.h>

namespace {

void unit_cases(Executor& ex, Context const& context) {
  auto bytes_used = [&] {
    auto memory = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &memory, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "Unit memory accounting");
    return memory.used_bytes;
  };
  auto const baseline = bytes_used();
  for (auto const& expected : oracle::kCases) {
    auto const name = std::string_view{expected.name};
    if (!name.starts_with("unit_")) continue;
    // Planning errors use unit_relations_live's requested SQL/CLI route.
    if (std::string_view{expected.status} != "CUGEO_GEOMETRY_CUDF_SUCCESS") continue;
    auto const joined = name.starts_with("unit_join_") && name != "unit_join_unit_unit";
    auto const empty = name.starts_with("unit_join_empty_");
    auto import = [&](std::size_t first, std::size_t last) {
      TableImport table{context, last - first};
      table.fixed<std::int64_t>(1, "zone_id", sb::int64(true),
          {oracle::kZoneKeyedId + first, oracle::kZoneKeyedId + last});
      table.text(2, "name", sb::text(true),
          {oracle::kZoneKeyedName + first, oracle::kZoneKeyedName + last});
      return table.import("zone_k", "unit_rows");
    };
    for (bool streamed : {false, true}) {
      if (streamed && !joined) continue;
      Chunks chunks;
      chunks.input_id = "zone_k";
      chunks.total_rows = empty ? 0 : oracle::kZoneKeyedRows;
      if (joined) {
        if (streamed && !empty) {
          append_chunks(chunks, std::array<std::size_t, 5>{0, 2, 2, 4, oracle::kZoneKeyedRows}, import);
        } else {
          chunks.tables.push_back(import(0, chunks.total_rows));
          chunks.firsts.push_back(0);
        }
      }
      StageProgramBuilder builder;
      sb::build_unit_case(builder, name);
      auto const label = std::string{name} + (streamed ? " streamed" : " resident");
      auto const run = ex.run(builder, joined ? std::vector<Input>{{"zone_k", chunks.tables.front()}}
                                             : std::vector<Input>{},
                              streamed ? &chunks : nullptr);
      auto const& desc = builder.finish();
      auto const boundary = desc.boundaries[desc.boundary_count - 1];
      compare_or_status(label, run, expected);
      if (run.result) {
        CHECK(run.result->names.size() == boundary.field_count, "Unit schema width");
        for (std::size_t i = 0; i < boundary.field_count; ++i) {
          auto const& field = desc.fields[boundary.field_offset + i];
          CHECK(run.result->names[i] == (std::string_view{
              reinterpret_cast<char const*>(field.name.data), static_cast<std::size_t>(field.name.size)}),
              "Unit result field name");
          CHECK(run.result->columns[i].logical == field.logical_type, "Unit result logical type");
          auto const& column = run.result->columns[i];
          CHECK(column.nullable == (field.nullable != 0) && column.unit == field.time_unit &&
                    column.precision == field.decimal_precision && column.scale == field.decimal_scale,
                "Unit result full value type");
        }
      }
      if (streamed && !empty) CHECK(chunks.next > 1, "Unit join must actually pull chunks");
      for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
    }
  }
  StageProgramBuilder builder;
  sb::build_unit_case(builder, "unit_literals");
  auto prepared = ex.prepare(builder, {});
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "Unit lifetime compile");
  cugeo_geometry_cudf_result* result{};
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_execute(context.value, prepared->program, &prepared->desc, &result, &diag);
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && result != nullptr, "Unit lifetime execute: %s", diag.message);
  prepared.reset();
  Run run{status, diag.message, to_host(result)};
  cugeo_geometry_cudf_result_release(result);
  compare_case("Unit outlives program", run, find_case("unit_literals"));
  CHECK(bytes_used() == baseline, "Unit last release returns accounted memory to baseline");
}

void oracle_cases(Executor& ex, Tables& t) {
  using oracle::Case;
  // q1: P1 over POINT (5 5), radius 3 (Q1-shaped generic stages).
  compare_case("q1_generic",
               execute(ex, [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 5}); },
                       trip_only(t)),
               find_case("q1_generic"));
  compare_case("q1_generic_desc",
               execute(ex,
                       [](auto& b) {
                         sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 4, true, true});
                       },
                       trip_only(t)),
               find_case("q1_generic_desc"));
  compare_case("q1_generic_limit0",
               execute(ex, [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 0}); },
                       trip_only(t)),
               find_case("q1_generic_limit0"));
  // q2: P2 (Scalarize + constant join + topology predicate + keyless COUNT).
  compare_case("q2_generic",
               execute(ex, [](auto& b) { sb::build_q2_generic(b, {"Z1"}); }, both(t)),
               find_case("q2_generic"));
  compare_case("q2_generic_hole",
               execute(ex, [](auto& b) { sb::build_q2_generic(b, {"hole"}); }, both(t)),
               find_case("q2_generic_hole"));
  compare_case("q2_generic_constant_left",
               execute(ex, [](auto& b) { sb::build_q2_generic(b, {"Z1", "spatial:intersects", true}); },
                       both(t)),
               find_case("q2_generic"));
  // q3: the oracle truncates pickup_ts (us). month_source = pickup_ts_us is
  // that exact SQL; the ms variant (pickup_ts <- event_ms) agrees because no
  // event lies within 1 ms of a month boundary in this data.
  CompareOptions q3_options;
  q3_options.approximate = {4};  // SUM(tip) Float64 (D7)
  compare_case("q3_generic",
               execute(ex,
                       [](auto& b) {
                         sb::Q3Params p{oracle::kQ3PolygonWkt, 1.0, trip::kPickupTsUs};
                         sb::build_q3_generic(b, p);
                       },
                       trip_only(t)),
               find_case("q3_generic"), q3_options);
  compare_case("q3_generic_ms_month",
               execute(ex,
                       [](auto& b) {
                         sb::Q3Params p{oracle::kQ3PolygonWkt, 1.0, trip::kPickupTs};
                         sb::build_q3_generic(b, p);
                       },
                       trip_only(t)),
               find_case("q3_generic"), q3_options);
  // Computed AGGREGATE key and argument (date_trunc, timestamp subtraction
  // evaluated inside the AGGREGATE, as Rust emits them): their owned columns
  // must outlive the groupby that reads them.
  for (auto const source : {trip::kPickupTsUs, trip::kPickupTs}) {
    auto const build = [source](auto& b) {
      sb::Q3Params p{oracle::kQ3PolygonWkt, 1.0, source, true};
      sb::build_q3_generic(b, p);
    };
    compare_case("q3_inline_aggregate", execute(ex, build, trip_only(t)), find_case("q3_generic"),
                 q3_options);
    compare_case("q3_inline_aggregate_streamed", execute(ex, build, trip_only(t), &t.chunks),
                 find_case("q3_generic"), q3_options);
  }
  // Computed SORT and TOP_K keys: their evaluated (owned) columns must
  // outlive the ordering. The keys are not Float64, since ordering() replaces
  // a Float64 key with its own normalized copy, which would hide a dangling
  // evaluated column.
  auto const computed_sort = [](auto& b) {
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({trip::kId, trip::kPassengers}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(read, {{sb::to_int64(b, b.field_in(read, trip::kPassengers)), true, true},
                           {b.field_in(read, trip::kId), false, false}}));
  };
  auto const computed_top_k = [](auto& b) {
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({trip::kId, trip::kPassengers, trip::kPickupTs}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    auto const top =
        b.top_k(read,
                {{sb::date_trunc(b, "month", b.field_in(read, trip::kPickupTs)), true, true},
                 {b.field_in(read, trip::kId), false, false}},
                7);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(top, {b.field_in(top, trip::kId), b.field_in(top, trip::kPassengers)},
                       {{401, "id", sb::int64(false)}, {402, "passengers", sb::int32(true)}}));
  };
  compare_case("sort_computed_int_key", execute(ex, computed_sort, trip_only(t)),
               find_case("sort_computed_int_key"));
  compare_case("sort_computed_int_key_streamed",
               execute(ex, computed_sort, trip_only(t), &t.chunks),
               find_case("sort_computed_int_key"));
  compare_case("top_k_computed_key", execute(ex, computed_top_k, trip_only(t)),
               find_case("top_k_computed_key"));
  compare_case("top_k_computed_key_streamed",
               execute(ex, computed_top_k, trip_only(t), &t.chunks),
               find_case("top_k_computed_key"));
  // NULL order.
  compare_case("null_order_desc_first",
               execute(ex, [](auto& b) { sb::build_q6_sort_limit(b, {12}); }, trip_only(t)),
               find_case("null_order_desc_first"));
  compare_case("null_order_asc_last",
               execute(ex, [](auto& b) { build_sort_tip(b, false, false, std::nullopt); },
                       trip_only(t)),
               find_case("null_order_asc_last"));
  // Strict spatial NULL / EMPTY.
  compare_case("spatial_null_empty",
               execute(ex, [](auto& b) { build_spatial_null_empty(b, true); }, both(t)),
               find_case("spatial_null_empty"));
  // ST_DWithin radii the fused point metric cursor does not take, and its
  // largest one.
  auto const flt_max = static_cast<double>(std::numeric_limits<float>::max());
  compare_case("dwithin_unbounded_radius",
               execute(ex,
                       [=](auto& b) {
                         build_dwithin_radii(
                             b, {{std::numeric_limits<double>::infinity(), false},
                                 {std::numeric_limits<double>::quiet_NaN(), true},
                                 {1e39, false},
                                 {flt_max, false},
                                 {std::nextafter(flt_max, 0.0), false}});
                       },
                       trip_only(t)),
               find_case("dwithin_unbounded_radius"));
  compare_or_status(
      "dwithin_negative_infinite_radius",
      execute(ex,
              [](auto& b) {
                build_dwithin_radii(b, {{-std::numeric_limits<double>::infinity(), false}});
              },
              trip_only(t)),
      find_case("dwithin_negative_infinite_radius"));
  // Scalarize cardinality and emptiness.
  expect_status(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION,
                execute(ex, [](auto& b) { sb::build_q2_generic(b, {"dup"}); }, both(t)),
                "scalarize_many");
  CHECK(std::string_view{find_case("scalarize_many").status} == "CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION",
        "oracle scalarize_many");
  compare_case("scalarize_empty_count",
               execute(ex, [](auto& b) { sb::build_q2_generic(b, {"none"}); }, both(t)),
               find_case("scalarize_empty_count"));
  compare_case("scalarize_empty_value",
               execute(ex, [](auto& b) { build_scalar_value(b); }, {{sb::kZone, t.zone}}),
               find_case("scalarize_empty_value"));
  // Constant join with an empty zero-or-one side, and aggregates over it.
  compare_case("join_empty",
               execute(ex, [](auto& b) { build_join_empty(b, EmptyJoin::kRows); }, both(t)),
               find_case("join_empty"));
  compare_case("keyless_empty",
               execute(ex, [](auto& b) { build_join_empty(b, EmptyJoin::kKeyless); }, both(t)),
               find_case("keyless_empty"));
  compare_case("grouped_empty",
               execute(ex, [](auto& b) { build_join_empty(b, EmptyJoin::kGrouped); }, both(t)),
               find_case("grouped_empty"));
  // AVG scales and SUM result types.
  compare_case("avg_scale",
               execute(ex, [](auto& b) { build_vendor_aggregates(b, true); }, trip_only(t)),
               find_case("avg_scale"));
  compare_case("sum_types",
               execute(ex, [](auto& b) { build_vendor_aggregates(b, false); }, trip_only(t)),
               find_case("sum_types"));
  // SUM overflow is an error, never a wrap: PostgreSQL raises 22008
  // "interval out of range" for this sum.
  CHECK(std::string_view{find_case("sum_overflow").status} == "CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE",
        "oracle sum_overflow");
  compare_or_status("sum_overflow",
                    execute(ex, [](auto& b) { build_duration_sum_overflow(b); }, trip_only(t)),
                    find_case("sum_overflow"));
  // Float64 NaN / -0.
  auto const tip_filter = [&](char const* name, Condition condition) {
    compare_case(name,
                 execute(ex,
                         [&](auto& b) {
                           build_filter_ids(b, {trip::kId, trip::kTip}, condition);
                         },
                         trip_only(t)),
                 find_case(name));
  };
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  tip_filter("nan_less_than", [nan](StageProgramBuilder& b, std::uint64_t r) {
    return sb::compare(b, "core:less_than", "float64", {b.field_in(r, trip::kTip), f64(b, nan)});
  });
  tip_filter("nan_equal", [nan](StageProgramBuilder& b, std::uint64_t r) {
    return sb::compare(b, "core:equal", "float64", {b.field_in(r, trip::kTip), f64(b, nan)});
  });
  tip_filter("zero_signs_equal", [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::and_(
        b, sb::compare(b, "core:equal", "float64", {b.field_in(r, trip::kTip), f64(b, -0.0)}),
        sb::compare(b, "core:less_equal", "float64", {f64(b, 0.0), b.field_in(r, trip::kTip)}));
  });
  CompareOptions group_options;
  group_options.signless_zero = {0};
  compare_case("float_group",
               execute(ex,
                       [](auto& b) {
                         build_trip_aggregate(b, {trip::kTip}, std::nullopt, true,
                                              {{AggKind::COUNT_ROWS, 0}});
                       },
                       trip_only(t)),
               find_case("float_group"), group_options);
  compare_case("float_min_max",
               execute(ex,
                       [](auto& b) {
                         build_trip_aggregate(b, {trip::kTip}, std::nullopt, false,
                                              {{AggKind::MIN, trip::kTip},
                                               {AggKind::MAX, trip::kTip}});
                       },
                       trip_only(t)),
               find_case("float_min_max"));
  // Only the finite 1e308 and 1.5e308 tips (NaN sorts above +inf, so the
  // upper bound excludes NaN and +inf): their sum overflows (22003).
  CHECK(std::string_view{find_case("sum_float_overflow").status} == "CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE",
        "oracle sum_float_overflow");
  compare_or_status(
      "sum_float_overflow",
      execute(ex,
              [](auto& b) {
                build_trip_aggregate(
                    b, {trip::kTip},
                    Condition{[](StageProgramBuilder& c, std::uint64_t r) {
                      return sb::and_(
                          c,
                          sb::compare(c, "core:less_than", "float64",
                                      {f64(c, 1e307), c.field_in(r, trip::kTip)}),
                          sb::compare(c, "core:less_than", "float64",
                                      {c.field_in(r, trip::kTip),
                                       f64(c, std::numeric_limits<double>::infinity())}));
                    }},
                    false, {{AggKind::SUM, trip::kTip}});
              },
              trip_only(t)),
      find_case("sum_float_overflow"));
  // Mixed timestamp units: the oracle's event_ms is native pickup_ts (ms),
  // its pickup_ts is native pickup_ts_us (us).
  auto const ts_filter = [&](char const* name, char const* call) {
    compare_case(name,
                 execute(ex,
                         [&](auto& b) {
                           build_filter_ids(b, {trip::kId, trip::kPickupTs, trip::kPickupTsUs},
                                            [call](StageProgramBuilder& c, std::uint64_t r) {
                                              return sb::compare(
                                                  c, call, "timestamp",
                                                  {c.field_in(r, trip::kPickupTs),
                                                   c.field_in(r, trip::kPickupTsUs)});
                                            });
                         },
                         trip_only(t)),
                 find_case(name));
  };
  ts_filter("mixed_units_less", "core:less_than");
  ts_filter("mixed_units_equal", "core:equal");
  // IN lists with NULL.
  auto const vendor_filter = [&](char const* name, Condition condition) {
    compare_case(name,
                 execute(ex,
                         [&](auto& b) {
                           build_filter_ids(b, {trip::kId, trip::kVendor}, condition);
                         },
                         trip_only(t)),
                 find_case(name));
  };
  vendor_filter("in_list_null", [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::compare(b, "core:in_list", "text_binary",
                       {b.field_in(r, trip::kVendor), b.literal_text("a"),
                        b.literal_text("", false)});
  });
  vendor_filter("not_in_list", [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::not_(b, sb::compare(b, "core:in_list", "text_binary",
                                   {b.field_in(r, trip::kVendor), b.literal_text("a"),
                                    b.literal_text("b")}));
  });
  compare_case("in_list_values",
               execute(ex, [](auto& b) { build_in_list_values(b); }, trip_only(t)),
               find_case("in_list_values"));
  // Decimal and integer filters.
  compare_case(
      "decimal_int_filters",
      execute(ex,
              [](auto& b) {
                build_filter_ids(
                    b, {trip::kId, trip::kFare, trip::kTip, trip::kPassengers},
                    [](StageProgramBuilder& c, std::uint64_t r) {
                      auto const fare = sb::compare(
                          c, "core:less_equal", "decimal",
                          {c.field_in(r, trip::kFare),
                           c.literal(sb::decimal(4, 2, false), true, sb::signed_bits(2000))});
                      auto const passengers = sb::compare(
                          c, "core:in_list", "int32",
                          {c.field_in(r, trip::kPassengers),
                           c.literal(sb::int32(false), true, 1),
                           c.literal(sb::int32(false), true, 3)});
                      auto const tip = sb::not_(c, sb::is_null(c, c.field_in(r, trip::kTip)));
                      return sb::and_(c, sb::and_(c, fare, passengers), tip);
                    });
              },
              trip_only(t)),
      find_case("decimal_int_filters"));
  // Text MIN/MAX in C (bytewise) order.
  compare_case("text_min_max",
               execute(ex,
                       [](auto& b) {
                         build_trip_aggregate(b, {trip::kVendor}, std::nullopt, false,
                                              {{AggKind::MIN, trip::kVendor},
                                               {AggKind::MAX, trip::kVendor}});
                       },
                       trip_only(t)),
               find_case("text_min_max"));
}

// Zero-or-one relations (P7): first tip, COUNT/SUM over an empty join, and a
// join of two zero-or-one sides. Expected from the data: tip[0] = -1.
void zero_or_one(Executor& ex, Tables& t) {
  auto const run = execute(ex, [](auto& b) { sb::build_q7_zero_or_one(b); }, both(t));
  compare_case("p7_zero_or_one_oracle", run, find_case("p7_zero_or_one"));
  compare_case("stream_p7_zero_or_one_oracle",
               execute(ex, [](auto& b) { sb::build_q7_zero_or_one(b); }, both(t), &t.chunks),
               find_case("p7_zero_or_one"));
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[p7_zero_or_one] %d %s", run.status, run.message.c_str());
  auto const& host = *run.result;
  CHECK(host.rows == 1 && host.columns.size() == 3, "[p7_zero_or_one] shape");
  CHECK(host.columns[0].integer(0) == 0, "[p7_zero_or_one] count");
  CHECK(!host.columns[1].valid(0), "[p7_zero_or_one] sum over empty is NULL");
  CHECK(host.columns[2].valid(0) && host.columns[2].fixed<double>(0) == *oracle::kTripTip[0],
        "[p7_zero_or_one] scalar tip");
}

// P4 (grouped Decimal(38,s) SUMs, text MIN/MAX, SORT vendor ASC NULLS LAST) against the sum_types oracle columns it shares; its MIN/MAX(vendor)
// of each vendor group is the vendor itself.
void p4_sums(Executor& ex, Tables& t) {
  auto const run = execute(ex, [](auto& b) { sb::build_q4_sums(b); }, trip_only(t));
  CompareOptions options;
  options.columns = {0, 1, 2, 3, kSkip};
  compare_case("p4_sums", run, find_case("sum_types"), options);
  ++g_checks;
  auto const& host = *run.result;
  for (std::size_t r = 0; r < host.rows; ++r) {
    auto const vendor = native_cell(host.columns[0], r, 's');
    CHECK(native_cell(host.columns[4], r, 's') == vendor &&
              native_cell(host.columns[5], r, 's') == vendor,
          "[p4_sums] row %zu MIN/MAX(vendor)", r);
    if (r + 1 < host.rows) {  // ASC NULLS LAST, bytewise
      CHECK(host.columns[0].valid(r) &&
                (!host.columns[0].valid(r + 1) || vendor < host.columns[0].text(r + 1)),
            "[p4_sums] row %zu order", r);
    }
  }
}

// P5 typed comparisons (decimal literal of another scale, IN list with a NULL
// item, IS NULL, ms column < us literal). Expected: the fixture arrays
// evaluated on the host under the same SQL semantics.
void p5_comparisons(Executor& ex, Tables& t) {
  sb::Q5Params params;
  params.pickup_before_us = 1'712'620'825'925'907;  // trip 1021's pickup
  auto const run = execute(ex, [&](auto& b) { sb::build_q5_comparisons(b, params); },
                           trip_only(t));
  std::vector<std::int64_t> expected;
  for (std::size_t i = 0; i < oracle::kTripRows; ++i) {
    auto const fare = oracle::kTripFareCents[i];
    auto const* vendor = oracle::kTripVendor[i];
    auto const ms = oracle::kTripEventMs[i];
    if (!fare.has_value() || *fare > params.fare_coefficient) continue;
    if (vendor == nullptr ||
        (std::strcmp(vendor, "a") != 0 && std::strcmp(vendor, "b") != 0)) {
      continue;
    }
    if (!oracle::kTripTip[i].has_value() || !ms.has_value()) continue;
    if (!(*ms * 1000 < params.pickup_before_us)) continue;
    expected.push_back(*oracle::kTripId[i]);
  }
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[p5_comparisons] %d %s", run.status, run.message.c_str());
  auto const& host = *run.result;
  CHECK(host.rows == expected.size() && !expected.empty(), "[p5_comparisons] %llu rows, want %zu",
        static_cast<unsigned long long>(host.rows), expected.size());
  for (std::size_t r = 0; r < expected.size(); ++r) {
    CHECK(host.columns[0].integer(r) == expected[r], "[p5_comparisons] row %zu", r);
  }
}

// Streaming: every breaker merge equals the resident execution.
void streaming(Executor& ex, Tables& t) {
  struct Program final {
    char const* name;
    Build build;
    bool zone;
    bool ordered{true};
  };
  std::vector<Program> const programs{
      {"stream_top_k", [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 5}); }, false},
      {"stream_top_k_desc",
       [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 4, true, true}); }, false},
      {"stream_sort", [](auto& b) { build_sort_tip(b, false, false, std::nullopt); }, false},
      {"stream_sort_limit", [](auto& b) { sb::build_q6_sort_limit(b, {12}); }, false},
      {"stream_limit", [](auto& b) { build_limit(b, 7); }, false},
      {"stream_limit0", [](auto& b) { build_limit(b, 0); }, false},
      {"stream_limit_span", [](auto& b) { build_limit(b, 20); }, false},
      {"stream_limit_span3", [](auto& b) { build_limit(b, 30); }, false},
      {"stream_grouped_aggregate",
       [](auto& b) {
         sb::Q3Params p{oracle::kQ3PolygonWkt, 1.0, trip::kPickupTsUs};
         sb::build_q3_generic(b, p);
       },
       false},
      {"stream_grouped_avg", [](auto& b) { build_vendor_aggregates(b, true); }, false, false},
      {"stream_grouped_sum", [](auto& b) { build_vendor_aggregates(b, false); }, false, false},
      {"stream_float_group",
       [](auto& b) {
         build_trip_aggregate(b, {trip::kTip}, std::nullopt, true, {{AggKind::COUNT_ROWS, 0}});
       },
       false, false},
      {"stream_keyless_aggregate",
       [](auto& b) {
         build_trip_aggregate(b, {trip::kTip}, std::nullopt, false,
                              {{AggKind::MIN, trip::kTip}, {AggKind::MAX, trip::kTip},
                               {AggKind::SUM, trip::kTip}, {AggKind::COUNT_ROWS, 0}});
       },
       false},
      {"stream_result_concat", [](auto& b) { build_spatial_null_empty(b, false); }, true},
      {"stream_constant_join_count", [](auto& b) { sb::build_q2_generic(b, {"Z1"}); }, true},
      {"stream_constant_join_empty",
       [](auto& b) { build_join_empty(b, EmptyJoin::kKeyless); }, true},
      {"stream_p7_zero_or_one", [](auto& b) { sb::build_q7_zero_or_one(b); }, true},
  };
  for (auto const& program : programs) {
    auto inputs = program.zone ? both(t) : trip_only(t);
    auto const resident = execute(ex, program.build, inputs);
    auto const streamed = execute(ex, program.build, inputs, &t.chunks);
    expect_same(program.name, resident, streamed, program.ordered);
  }
  // Oracle anchors of the streamed runs (LIMIT keeps stream order = id order
  // here; carry-over spans chunks 1-3 for LIMIT 20 and 30).
  for (auto const& [name, limit] :
       std::initializer_list<std::pair<char const*, std::uint64_t>>{
           {"stream_limit", 7}, {"stream_limit0", 0}, {"stream_limit_span", 20},
           {"stream_limit_span3", 30}}) {
    auto const build = [limit](auto& b) { build_limit(b, limit); };
    compare_case(name, execute(ex, build, trip_only(t), &t.chunks), find_case(name));
    compare_case(std::string{name} + "_resident", execute(ex, build, trip_only(t)),
                 find_case(name));
  }
  compare_case("stream_keyless_aggregate_oracle",
               execute(ex,
                       [](auto& b) {
                         build_trip_aggregate(
                             b, {trip::kTip}, std::nullopt, false,
                             {{AggKind::MIN, trip::kTip}, {AggKind::MAX, trip::kTip},
                              {AggKind::SUM, trip::kTip}, {AggKind::COUNT_ROWS, 0}});
                       },
                       trip_only(t), &t.chunks),
               find_case("stream_keyless_aggregate"));
  // The streamed RESULT concatenation is also the oracle (id order).
  compare_case("stream_result_concat_oracle",
               execute(ex, [](auto& b) { build_spatial_null_empty(b, false); }, both(t),
                       &t.chunks),
               find_case("spatial_null_empty"));
  // A streamed Scalarize input is outside the stream contract.
  auto const streamed =
      execute(ex, [](auto& b) { build_scalarize_trip(b); }, trip_only(t), &t.chunks);
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, streamed, "stream_scalarize_input");
  expect_names("stream_scalarize_input", streamed, "stream contract");
  expect_status(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION,
                execute(ex, [](auto& b) { build_scalarize_trip(b); }, trip_only(t)),
                "scalarize_trip_resident");
}

// The last trip chunk's first pull is refused for device memory: the input
// reclaim reaches the generic AGGREGATE's state (no fused stage runs), which
// spills, and the same chunk is pulled again; the result is the oracle's.
void input_reclaim(Executor& ex, Tables& t) {
  namespace stage = cugeo::geometry::cudf::detail::stage;
  CompareOptions q3_options;
  q3_options.approximate = {4};  // SUM(tip) Float64 (D7)
  auto const build = [](auto& b) {
    sb::Q3Params p{oracle::kQ3PolygonWkt, 1.0, trip::kPickupTsUs};
    sb::build_q3_generic(b, p);
  };
  auto const observe = [&](std::size_t exhaust_pulls) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    t.chunks.exhausted = 0;
    t.chunks.exhaust_chunk = exhaust_pulls == 0 ? 0 : t.chunks.tables.size() - 1;
    t.chunks.exhaust_pulls = exhaust_pulls;
    auto run = execute(ex, build, trip_only(t), &t.chunks);
    auto const exhausted = t.chunks.exhausted;
    t.chunks.exhaust_chunk = 0;
    t.chunks.exhaust_pulls = 0;
    stage::set_stage_runtime_test_hooks(nullptr);
    return std::tuple{std::move(run), hooks, exhausted};
  };
  auto const [baseline, plain, plain_exhausted] = observe(0);
  auto const [refused, hooks, exhausted] = observe(1);
  compare_case("input_reclaim", refused, find_case("q3_generic"), q3_options);
  expect_same("input_reclaim baseline", baseline, refused, true);
  CHECK(exhausted == 1 && hooks.input_reclaims == 1 && hooks.hull.spilled_rows != 0 &&
            plain_exhausted == 0 && plain.hull.spilled_rows == 0 &&
            hooks.fused_fast_frames == 0 && hooks.fused_generic_frames == 0,
        "[input_reclaim] refused %zu, reclaims %llu, spilled %llu rows (baseline %llu), "
        "fused frames %llu + %llu",
        exhausted, static_cast<unsigned long long>(hooks.input_reclaims),
        static_cast<unsigned long long>(hooks.hull.spilled_rows),
        static_cast<unsigned long long>(plain.hull.spilled_rows),
        static_cast<unsigned long long>(hooks.fused_fast_frames),
        static_cast<unsigned long long>(hooks.fused_generic_frames));
}

// Every shared stage is evaluated once (streamed stages once per chunk).
void evaluate_once(Executor& ex, Tables& t) {
  cugeo::geometry::cudf::detail::stage::StageRuntimeTestHooks hooks;
  cugeo::geometry::cudf::detail::stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder resident_builder;
  auto const program = sb::build_q8_shared(resident_builder);
  auto const resident = ex.run(resident_builder, both(t));
  compare_case("shared_zone_counts", resident, find_case("shared_zone_counts"));
  ++g_checks;
  CHECK(hooks.chunks == 1, "[evaluate_once] resident chunks %llu",
        static_cast<unsigned long long>(hooks.chunks));
  CHECK(hooks.evaluations.size() == resident_builder.stage_count(), "[evaluate_once] stages");
  for (std::size_t s = 0; s < hooks.evaluations.size(); ++s) {
    CHECK(hooks.evaluations[s] == 1, "[evaluate_once] stage %zu evaluated %llu times", s,
          static_cast<unsigned long long>(hooks.evaluations[s]));
  }
  // Streamed: trip READ, both joins and both filters once per chunk; zone
  // stages, the two COUNT breakers, the final join and RESULT once.
  StageProgramBuilder streamed_builder;
  (void)sb::build_q8_shared(streamed_builder);
  auto const streamed = ex.run(streamed_builder, both(t), &t.chunks);
  compare_case("shared_zone_counts_streamed", streamed, find_case("shared_zone_counts"));
  ++g_checks;
  CHECK(hooks.chunks == t.chunks.tables.size(), "[evaluate_once] streamed chunks %llu",
        static_cast<unsigned long long>(hooks.chunks));
  std::vector<std::size_t> const per_chunk{
      streamed_builder.stage_of(program.trip_read),
      streamed_builder.stage_of(program.pickup_join),
      streamed_builder.stage_of(program.pickup_filter),
      streamed_builder.stage_of(program.dropoff_join),
      streamed_builder.stage_of(program.dropoff_filter)};
  for (std::size_t s = 0; s < hooks.evaluations.size(); ++s) {
    auto const want = std::find(per_chunk.begin(), per_chunk.end(), s) != per_chunk.end()
                          ? hooks.chunks
                          : std::uint64_t{1};
    CHECK(hooks.evaluations[s] == want, "[evaluate_once] streamed stage %zu: %llu, want %llu", s,
          static_cast<unsigned long long>(hooks.evaluations[s]),
          static_cast<unsigned long long>(want));
  }
  cugeo::geometry::cudf::detail::stage::set_stage_runtime_test_hooks(nullptr);
}

// Decode proof with renumbered ids (R5) and its negatives.
void decode_proof(Executor& ex, Tables& t, Context const& context) {
  auto const run = execute(ex, [](auto& b) { (void)sb::build_q9_renumbered(b); }, trip_only(t));
  CompareOptions options;
  options.columns = {0, 1};
  compare_case("renumbered_pickup_x", run, find_case("renumbered_pickup_x"), options);
  // The third column is Y of the dropoff lineage (not of pickup).
  ++g_checks;
  auto const& dropoff_y = run.result->columns.at(2);
  for (std::size_t r = 0; r < oracle::kTripRows; ++r) {
    auto const want = wkb_point_ordinate(oracle::kTripDropoffWkb[r], 1);
    CHECK(dropoff_y.valid(r) == want.has_value(), "[renumbered_dropoff_y] row %zu validity", r);
    if (want.has_value()) {
      CHECK(dropoff_y.fixed<double>(r) == *want, "[renumbered_dropoff_y] row %zu", r);
    }
  }
  compare_case("decode_second_unread_read",
               execute(ex, [](auto& b) { build_second_raw_read(b, false); }, trip_only(t)),
               find_case("renumbered_pickup_x"));
  auto const second_raw =
      execute(ex, [](auto& b) { build_second_raw_read(b, true); }, trip_only(t));
  expect_status(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, second_raw, "decode_second_raw_read_needs_wkb");
  expect_names("decode_second_raw_read_needs_wkb", second_raw,
               "is read as raw WKB, but the input carries only its decoded geometry");
  TableImport raw(context, oracle::kTripRows);
  raw.fixed<std::int64_t>(trip::kId, "id", sb::int64(false), slice(oracle::kTripId, 0, oracle::kTripRows));
  std::vector<std::uint8_t> chars, valid;
  std::vector<std::int64_t> offsets{0};
  for (auto const text : oracle::kTripPickupWkb) {
    auto const bytes = unhex(text);
    valid.push_back(bytes.has_value() ? 1 : 0);
    if (bytes.has_value()) chars.insert(chars.end(), bytes->begin(), bytes->end());
    offsets.push_back(static_cast<std::int64_t>(chars.size()));
  }
  raw.sliced_binary(trip::kPickupWkb, "pickup_wkb", sb::binary(true), chars, offsets, valid);
  raw.declare_wkb(trip::kPickupWkb, CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  raw.device_columns();
  auto* raw_table = raw.import(sb::kTrip, sb::kTripRows);
  auto const raw_result = execute(ex, [](auto& b) { build_raw_result(b); }, {{sb::kTrip, raw_table}});
  cudaStream_t cache_stream{};
  CHECK(cudaStreamCreateWithFlags(&cache_stream, cudaStreamNonBlocking) == cudaSuccess,
        "WKB partition stream");
  bool declaration_forwarded = false;
  {
    cugeo::geometry::cudf::detail::PartitionCache cache(
        context.value,
        cugeo::geometry::cudf::detail::RetainedLeases{
            static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state())
                ->retained_leases()
                .quarantine()});
    CHECK(cache.store(raw_table, 0, ::cuda::stream_ref{cache_stream}), "cache WKB input");
    auto* restored = cache.restore(0, ::cuda::stream_ref{cache_stream});
    auto const restored_run = execute(ex, [](auto& b) { build_raw_result(b); }, {{sb::kTrip, restored}});
    expect_same("WKB partition full rows", raw_result, restored_run, true);
    auto const& fields = restored->metadata().columns;
    auto const source = std::find_if(fields.begin(), fields.end(), [](auto const& field) {
      return field.field_id == trip::kPickupWkb;
    });
    declaration_forwarded = source != fields.end() &&
                            source->wkb_declared_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    cugeo_geometry_cudf_table_release(restored);
  }
  CHECK(cudaStreamDestroy(cache_stream) == cudaSuccess, "WKB partition stream release");
  cugeo_geometry_cudf_table_release(raw_table);
  TableImport wrong_declaration(context, oracle::kTripRows);
  wrong_declaration.fixed<std::int64_t>(trip::kId, "id", sb::int64(false),
                                      slice(oracle::kTripId, 0, oracle::kTripRows));
  wrong_declaration.sliced_binary(trip::kPickupWkb, "pickup_wkb", sb::binary(true),
                                 chars, offsets, valid);
  wrong_declaration.declare_wkb(trip::kPickupWkb, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
  wrong_declaration.device_columns();
  auto* wrong_table = wrong_declaration.import(sb::kTrip, sb::kTripRows);
  auto const decode_raw = [](auto& b) { build_raw_result(b); };
  expect_status(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, execute(ex, decode_raw, {{sb::kTrip, wrong_table}}),
                "WKB demanded Point violates Polygon declaration");
  CHECK(cudaStreamCreateWithFlags(&cache_stream, cudaStreamNonBlocking) == cudaSuccess,
        "WKB integrity partition stream");
  {
    cugeo::geometry::cudf::detail::PartitionCache cache(
        context.value,
        cugeo::geometry::cudf::detail::RetainedLeases{
            static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state())
                ->retained_leases()
                .quarantine()});
    CHECK(cache.store(wrong_table, 0, ::cuda::stream_ref{cache_stream}), "cache declared WKB");
    auto* restored = cache.restore(0, ::cuda::stream_ref{cache_stream});
    expect_status(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, execute(ex, decode_raw, {{sb::kTrip, restored}}),
                  "restored WKB preserves source integrity");
    cugeo_geometry_cudf_table_release(restored);
  }
  CHECK(cudaStreamDestroy(cache_stream) == cudaSuccess, "WKB integrity partition release");
  cugeo_geometry_cudf_table_release(wrong_table);
  CHECK(declaration_forwarded, "partition preserves the source declaration");
  compare_case("decode_raw_result", raw_result, find_case("renumbered_pickup_x"), options);
  auto const& payload = raw_result.result->columns.at(2);
  for (std::size_t r = 0; r < oracle::kTripRows; ++r) {
    auto const bytes = unhex(oracle::kTripPickupWkb[r]);
    CHECK(payload.valid(r) == bytes.has_value(), "raw WKB validity row %zu", r);
    if (bytes.has_value()) CHECK(payload.text(r) == std::string(bytes->begin(), bytes->end()), "raw WKB payload row %zu", r);
  }
  auto const swapped =
      execute(ex, [](auto& b) { build_swapped_source(b); }, trip_only(t));
  ++g_checks;
  CHECK(swapped.status != CUGEO_GEOMETRY_CUDF_SUCCESS, "[decode_swapped_source] returned %s",
        "rows (dropoff values under the pickup name)");
  CHECK(swapped.status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "[decode_swapped_source] status %d %s",
        swapped.status, swapped.message.c_str());
}

// Review fix round (B1, B2, decimal rescale, B4): oracle-anchored.
void review_fixes(Executor& ex, Tables& t) {
  // B1: MIN/MAX(int4) keep Int32 (and int8 Int64), keyless and grouped,
  // empty and not, resident and streamed.
  struct MinMax final {
    char const* name;
    bool grouped;
    bool empty;
  };
  for (auto const& value : {MinMax{"minmax_int", false, false},
                            MinMax{"minmax_int_empty", false, true},
                            MinMax{"minmax_int_grouped", true, false},
                            MinMax{"minmax_int_grouped_empty", true, true}}) {
    auto const build = [value](auto& b) { build_minmax_int(b, value.grouped, value.empty); };
    auto const resident = execute(ex, build, trip_only(t));
    compare_case(value.name, resident, find_case(value.name));
    ++g_checks;
    auto const first = value.grouped ? 1u : 0u;
    CHECK(resident.result->columns.at(first).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
              resident.result->columns.at(first + 2).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64,
          "[%s] MIN/MAX result types", value.name);
    compare_case(std::string{value.name} + "_streamed", execute(ex, build, trip_only(t), &t.chunks),
                 find_case(value.name));
  }
  // B2: an empty zero-or-one side carrying a geometry gives 0 rows (COUNT 0)
  // for every spatial call, resident and streamed.
  for (bool const streamed : {false, true}) {
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const suffix = std::string{streamed ? "_streamed" : ""};
    compare_case("empty_region_count" + suffix,
                 execute(ex, [](auto& b) { build_empty_region(b, true); }, both(t), chunks),
                 find_case("empty_region_count"));
    compare_case("empty_region_rows" + suffix,
                 execute(ex, [](auto& b) { build_empty_region(b, false); }, both(t), chunks),
                 find_case("empty_region_rows"));
  }
  // The zero-or-one Point side reads trip a second time, so it is resident
  // only (a streamed constant side is outside the stream contract).
  compare_case("empty_point_rows",
               execute(ex, [](auto& b) { build_point_row(b, std::nullopt, PointTail::kX); },
                       trip_only(t)),
               find_case("empty_point_rows"));
  // b6420743: a zero-or-one row whose geometry is NULL makes projected
  // Distance, DWithin and Intersects NULL; an EMPTY one is passed to the SDK
  // (DWithin false, Distance NULL).
  compare_case("null_constant_row",
               execute(ex, [](auto& b) { build_point_row(b, 1003, PointTail::kIntersects); },
                       trip_only(t)),
               find_case("null_constant_row"));
  compare_case("empty_constant_row",
               execute(ex, [](auto& b) { build_point_row(b, 1005, PointTail::kNone); },
                       trip_only(t)),
               find_case("empty_constant_row"));
  // IN with a NULL item under NOT (never TRUE) and OR over its NULL.
  auto const vendor_filter = [&](char const* name, Condition condition) {
    compare_case(name,
                 execute(ex,
                         [&](auto& b) {
                           build_filter_ids(b, {trip::kId, trip::kVendor, trip::kPassengers},
                                            condition);
                         },
                         trip_only(t)),
                 find_case(name));
  };
  auto const in_a_null = [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::compare(b, "core:in_list", "text_binary",
                       {b.field_in(r, trip::kVendor), b.literal_text("a"),
                        b.literal_text("", false)});
  };
  vendor_filter("not_in_list_null", [in_a_null](StageProgramBuilder& b, std::uint64_t r) {
    return sb::not_(b, in_a_null(b, r));
  });
  vendor_filter("in_list_null_or", [in_a_null](StageProgramBuilder& b, std::uint64_t r) {
    return sb::or_(b, sb::not_(b, in_a_null(b, r)),
                   sb::compare(b, "core:equal", "int32",
                               {b.field_in(r, trip::kPassengers),
                                b.literal(sb::int32(false), true, 1)}));
  });
  // Every topology predicate in both orientations, Polygon and MultiPolygon.
  for (auto const& [name, zone_name] :
       std::initializer_list<std::pair<char const*, char const*>>{
           {"topology_orientations", "Z1"}, {"topology_orientations_multi", "Z2"}}) {
    auto const build = [zone_name](auto& b) { build_topology_orientations(b, zone_name); };
    compare_case(name, execute(ex, build, both(t)), find_case(name));
    compare_case(std::string{name} + "_streamed", execute(ex, build, both(t), &t.chunks),
                 find_case(name));
  }
  // L3d: DWithin against a zone row, both orientations, per row.
  for (char const* zone_name : {"Z1", "Z2", "hole", "dup"}) {
    auto const name = std::string{"dwithin_rows_"} + zone_name;
    auto const build = [zone_name](auto& b) { build_dwithin_rows(b, zone_name); };
    compare_case(name, execute(ex, build, both(t)), find_case(name.c_str()));
    compare_case(name + "_streamed", execute(ex, build, both(t), &t.chunks),
                 find_case(name.c_str()));
  }
  // Zero-row exact columns (AVG NUMERIC text; a Decimal(38,0) SUM).
  auto const numeric = execute(ex, [](auto& b) { build_zero_row_numeric(b); }, trip_only(t));
  compare_case("zero_row_numeric", numeric, find_case("zero_row_numeric"));
  ++g_checks;
  CHECK(numeric.result->columns.at(1).logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC &&
            numeric.result->columns.at(2).logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
            numeric.result->columns.at(2).precision == 38,
        "[zero_row_numeric] column types");
  compare_case("zero_row_numeric_streamed",
               execute(ex, [](auto& b) { build_zero_row_numeric(b); }, trip_only(t), &t.chunks),
               find_case("zero_row_numeric"));
  // Decimal comparison at the common scale: exact in range, and exact per
  // row where the common scale needs more than 38 digits, never a wrap
  // (column and scalar paths).
  compare_case("decimal_rescale",
               execute(ex, [](auto& b) { build_decimal_rescale(b, 1'000'000'000'000'000'000, false); },
                       trip_only(t)),
               find_case("decimal_rescale"));
  compare_case("decimal_rescale_scalar",
               execute(ex, [](auto& b) { build_decimal_rescale(b, 1'000'000'000'000'000'000, true); },
                       both(t)),
               find_case("decimal_rescale_scalar"));
  compare_case("decimal_rescale_wide",
               execute(ex, [](auto& b) { build_decimal_rescale(b, 9'000'000'000'000'000'000, false); },
                       trip_only(t)),
               find_case("decimal_rescale_wide"));
  compare_case("decimal_rescale_wide_scalar",
               execute(ex, [](auto& b) { build_decimal_rescale(b, 9'000'000'000'000'000'000, true); },
                       both(t)),
               find_case("decimal_rescale_wide_scalar"));
}

void uniform_srid_filters(Executor& executor, Context const& context) {
  struct Shape {
    char const* name;
    std::int32_t left, right;
    double radius;
    bool null, guard;
    std::size_t first{}, last{oracle::kTripRows};
    bool covers{};
  };
  for (auto const shape : {
      Shape{"srid_filter_4326", 4326, 4326, 5, false, false},
      Shape{"srid_filter_3857", 3857, 3857, 5, false, false},
      Shape{"srid_filter_mixed", 4326, 3857, 5, false, false},
      Shape{"srid_filter_zero_mixed", 0, 4326, 5, false, false},
      Shape{"srid_filter_negative", 4326, 3857, -1, false, false},
      Shape{"srid_filter_null", 4326, 3857, 5, true, false},
      Shape{"srid_filter_guard", 4326, 3857, 5, false, true},
      Shape{"srid_filter_null_operand", 4326, 3857, -1, false, false, 3, 4},
      Shape{"srid_filter_empty_operand", 4326, 3857, 5, false, false, 5, 6},
      Shape{"srid_filter_empty_negative", 4326, 3857, -1, false, false, 5, 6},
      Shape{"srid_filter_empty_covers", 4326, 3857, 5, false, false, 5, 6, true}}) {
    auto const& expected = find_case(shape.name);
    auto const import = [&](std::size_t first, std::size_t last) {
      TableImport table(context, last - first);
      first += shape.first;
      last += shape.first;
      table.fixed<std::int64_t>(1, "id", sb::int64(false), slice(oracle::kTripId, first, last));
      table.fixed<std::int32_t>(2, "payload", sb::int32(true), slice(oracle::kTripPassengers, first, last));
      table.geometry(3, "left", true,
          decode_wkb(context, slice(oracle::kTripPickupWkb, first, last), CUGEO_GEOMETRY_CUDA_POINT, shape.left), shape.left);
      table.geometry(4, "right", true,
          decode_wkb(context, slice(oracle::kTripDropoffWkb, first, last), CUGEO_GEOMETRY_CUDA_POINT, shape.right), shape.right);
      return table.import("srid_filter", "srid_filter_rows");
    };
    auto const rows = shape.last - shape.first;
    auto const cut = std::min(std::size_t{17}, rows);
    auto* resident = import(0, rows);
    Chunks chunks;
    chunks.input_id = "srid_filter";
    chunks.total_rows = rows;
    chunks.tables = {import(0, cut), import(cut, rows)};
    chunks.firsts = {0, cut};
    for (bool streamed : {false, true}) {
      StageProgramBuilder builder;
      auto const read = builder.read("srid_filter", "srid_filter_rows", {
          {1, "id", sb::int64(false)}, {2, "payload", sb::int32(true)},
          {3, "left", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, shape.left)},
          {4, "right", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, shape.right)}});
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const left = builder.field_in(read, 3), right = builder.field_in(read, 4);
      std::uint64_t predicate;
      if (shape.covers) {
        predicate = builder.call("spatial:covers", "geometry_geometry", {left, right}, sb::boolean(true));
      } else {
        auto const radius = builder.literal(sb::float64(shape.null), !shape.null, sb::float_bits(shape.radius));
        predicate = sb::dwithin(builder, left, right, radius);
      }
      if (shape.guard) {
        auto const yes = builder.literal(sb::boolean(false), true, 1);
        predicate = builder.call("core:case_when", "searched_value", {yes, yes, predicate}, sb::boolean(true));
      }
      auto const rows = builder.filter(read, predicate);
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      builder.result(builder.project(rows, {builder.field_in(rows, 1), builder.field_in(rows, 2)},
          {{11, "id", sb::int64(false)}, {12, "payload", sb::int32(true)}}));
      std::vector<Input> const inputs{{"srid_filter", streamed ? chunks.tables[0] : resident}};
      auto const compiled = executor.prepare(builder, inputs, streamed ? &chunks : nullptr);
      CHECK(compiled->status == CUGEO_GEOMETRY_CUDF_SUCCESS && compiled->program != nullptr,
            "[%s] compile: %d %s", shape.name, compiled->status, compiled->message.c_str());
      auto const run = executor.run(builder, inputs, streamed ? &chunks : nullptr);
      compare_or_status(shape.name, run, expected);
    }
    cugeo_geometry_cudf_table_release(resident);
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
}

void per_value_srid_filters(Executor& executor, Context const& context) {
  auto geometry_type=sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT,true);
  geometry_type.unknown_crs=true;
  for (auto const* name : {"error_filter_mixed_evaluated","error_filter_mixed_empty",
                          "error_filter_mixed_nullonly","error_filter_mixed_negative_precedence",
                          "error_filter_mixed_null_radius","error_filter_mixed_guarded",
                          "error_filter_negative_evaluated","error_filter_negative_nullonly",
                          "error_filter_negative_emptyonly","error_filter_negative_guarded"}) {
    auto const ordinary_negative=std::string_view{name}.starts_with("error_filter_negative_");
    auto const empty=std::strcmp(name,"error_filter_mixed_empty")==0;
    auto const null_only=std::strcmp(name,"error_filter_mixed_nullonly")==0;
    auto const negative=std::strcmp(name,"error_filter_mixed_negative_precedence")==0;
    auto const null_radius=std::strcmp(name,"error_filter_mixed_null_radius")==0;
    auto const guard=std::strcmp(name,"error_filter_mixed_guarded")==0;
    auto const negative_null=std::strcmp(name,"error_filter_negative_nullonly")==0;
    auto const negative_empty=std::strcmp(name,"error_filter_negative_emptyonly")==0;
    auto const negative_guard=std::strcmp(name,"error_filter_negative_guarded")==0;
    auto const rows=ordinary_negative ? oracle::kPpTripRows : empty ? oracle::kPpTripSridEmptyRows : oracle::kPpTripSridRows;
    auto const import=[&](std::size_t first,std::size_t last) {
      TableImport table(context,last-first);
      table.fixed<std::int64_t>(1,"id",sb::int64(false),
          ordinary_negative ? slice(oracle::kPpTripId,first,last) : empty ? slice(oracle::kPpTripSridEmptyId,first,last) : slice(oracle::kPpTripSridId,first,last));
      auto const decoded=[&](bool pickup) {
        auto const values=ordinary_negative
            ? (pickup ? slice(oracle::kPpTripPickupWkb,first,last) : slice(oracle::kPpTripDropoffWkb,first,last))
            : empty
            ? (pickup ? slice(oracle::kPpTripSridEmptyPickupWkb,first,last) : slice(oracle::kPpTripSridEmptyDropoffWkb,first,last))
            : (pickup ? slice(oracle::kPpTripSridPickupWkb,first,last) : slice(oracle::kPpTripSridDropoffWkb,first,last));
        return decode_wkb(context,values,CUGEO_GEOMETRY_CUDA_POINT,0,nullptr,0,nullptr,CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
      };
      table.geometry(2,"pickup",true,decoded(true),0,std::nullopt,std::nullopt,nullptr,true);
      table.geometry(3,"dropoff",true,decoded(false),0,std::nullopt,std::nullopt,nullptr,true);
      return table.import("per_value_filter","per_value_rows");
    };
    auto* resident=import(0,rows);
    Chunks chunks;
    chunks.input_id="per_value_filter";
    chunks.total_rows=rows;
    chunks.tables={import(0,1),import(1,1),import(1,rows)};
    chunks.firsts={0,1,1};
    for (bool streamed : {false,true}) {
      StageProgramBuilder builder;
      auto const read=builder.read("per_value_filter","per_value_rows",{
          {1,"id",sb::int64(false)},{2,"pickup",geometry_type},{3,"dropoff",geometry_type}});
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const radius=builder.literal(sb::float64(null_radius),!null_radius,sb::float_bits(negative || ordinary_negative ? -1.0 : 1.0));
      auto predicate=sb::dwithin(builder,builder.field_in(read,2),builder.field_in(read,3),radius);
      if (negative_null || negative_empty) {
        auto const first=builder.literal(sb::int64(false),true,negative_null ? 31 : 27);
        auto const second=builder.literal(sb::int64(false),true,negative_null ? 3 : 1);
        auto const key=sb::compare(builder,"core:in_list","int64",{builder.field_in(read,1),first,second});
        predicate=sb::and_(builder,key,predicate);
      }
      if (negative_guard) {
        auto const zero=builder.literal(sb::int64(false),true,0);
        auto const key=sb::compare(builder,"core:less_than","int64",{builder.field_in(read,1),zero});
        predicate=builder.call("core:case_when","searched_value",
            {key,predicate,builder.literal(sb::boolean(false),true,0)},sb::boolean(true));
      }
      if (guard || null_only || negative || null_radius) {
        auto const id=builder.literal(sb::int64(false),true,null_only ? 2 : 4);
        auto key=sb::compare(builder,"core:equal","int64",{builder.field_in(read,1),id});
        if (guard) {
          key=sb::not_(builder,key);
          auto const no=builder.literal(sb::boolean(false),true,0);
          predicate=builder.call("core:case_when","searched_value",{key,predicate,no},sb::boolean(true));
        } else predicate=sb::and_(builder,key,predicate);
      }
      auto const filtered=builder.filter(read,predicate);
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      builder.result(builder.project(filtered,{builder.field_in(filtered,1)},{{11,"id",sb::int64(false)}}));
      std::vector<Input> const inputs{{"per_value_filter",streamed ? chunks.tables[0] : resident}};
      auto const compiled=executor.prepare(builder,inputs,streamed ? &chunks : nullptr);
      CHECK(compiled->status==CUGEO_GEOMETRY_CUDF_SUCCESS && compiled->program!=nullptr,
            "[%s] compile: %d %s",name,compiled->status,compiled->message.c_str());
      compare_or_status(name,executor.run(builder,inputs,streamed ? &chunks : nullptr),find_case(name));
    }
    cugeo_geometry_cudf_table_release(resident);
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
}

void per_value_srid_declarations(Context const& context) {
  for (bool invalid_descriptor : {false, true}) {
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
    report.row_statuses_final = 1;
    report.failed_rows = 1;
    report.first_failure_status = CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH;
    auto input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    input.kind = CUGEO_GEOMETRY_CUDA_POINT;
    input.report = &report;
    if (invalid_descriptor) input.struct_size = 0;
    else report.struct_size = 0;
    void* geometry{};
    auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_context_decode_wkb_device(
        context.value, &input, 0, nullptr, &geometry, &info, &diag);
    CHECK(status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && geometry == nullptr,
          "malformed WKB descriptor/report cannot supply row evidence: %d %s", status, diag.message);
    ++g_checks;
  }

  for (int mutation = 0; mutation != 7; ++mutation) {
    TableImport table(context, oracle::kPpTripSridRows);
    table.geometry(2, "pickup", true,
        decode_wkb(context, slice(oracle::kPpTripSridPickupWkb, 0, oracle::kPpTripSridRows),
                   CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
        0, std::nullopt, std::nullopt, nullptr, true);
    auto& declared = table.geometry_descriptor(0);
    cugeo_geometry_cudf_status expected = CUGEO_GEOMETRY_CUDF_SUCCESS;
    switch (mutation) {
      case 1:
        declared.type_digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 1u, true, true, 0, false);
        expected = CUGEO_GEOMETRY_CUDF_STALE_DATA;
        break;
      case 2:
        declared.srid = 4326;
        expected = CUGEO_GEOMETRY_CUDF_STALE_DATA;
        break;
      case 3:
        declared.type_digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 1u, true, true, 4326, false);
        expected = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
        break;
      case 4:
        declared.type_digest.bytes[0] ^= 1;
        expected = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
        break;
      case 5:
        declared.axes = CUGEO_GEOMETRY_CUDF_AXES_XYZ;
        expected = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
        break;
      case 6:
        declared.geometry_version.lo ^= 1;
        expected = CUGEO_GEOMETRY_CUDF_STALE_DATA;
        break;
    }
    auto const imported = table.try_import("per_value_declaration", "original_rows");
    ++g_checks;
    CHECK(imported.status == expected && (imported.table != nullptr) == (expected == CUGEO_GEOMETRY_CUDF_SUCCESS),
          "per-value declaration %d: %d %s", mutation, imported.status, imported.message.c_str());
    cugeo_geometry_cudf_table_release(imported.table);
  }
}

// A sidecar must agree with both its canonical type and the SDK object.
void geometry_crs_declarations(Context const& context) {
  struct Shape {
    char const* name;
    std::optional<std::int32_t> declared_srid;
    std::int32_t sidecar_srid;
    cugeo_geometry_cudf_status status;
  };
  for (auto const& shape :
       {Shape{"geometry_crs_sdk_mismatch", 0, 0, CUGEO_GEOMETRY_CUDF_STALE_DATA},
        Shape{"geometry_crs_absent_type", 0, 3857, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
        Shape{"geometry_crs_fixed_type", 3857, 0, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
        Shape{"geometry_crs_sdk_label_mismatch", 3858, 3858, CUGEO_GEOMETRY_CUDF_STALE_DATA},
        Shape{"geometry_crs_matching_fixed", std::nullopt, 3857, CUGEO_GEOMETRY_CUDF_SUCCESS}}) {
    TableImport table(context, oracle::kZoneRows);
    std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneId),
                                                 std::end(oracle::kZoneId));
    table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
    table.text(zone::kName, "name", sb::text(false),
               slice(oracle::kZoneName, 0, oracle::kZoneRows));
    table.geometry(zone::kBoundaryWkb, "boundary_wkb", false,
                   decode_wkb(context, slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                              CUGEO_GEOMETRY_CUDA_ANY, 3857),
                   shape.sidecar_srid, std::nullopt, shape.declared_srid);
    auto const imported = table.try_import(sb::kZone, sb::kZoneRows);
    ++g_checks;
    CHECK(imported.status == shape.status &&
              (imported.table != nullptr) == (shape.status == CUGEO_GEOMETRY_CUDF_SUCCESS),
          "[%s] import status %d (%s)", shape.name, imported.status, imported.message.c_str());
    cugeo_geometry_cudf_table_release(imported.table);
  }
}

// The observed family of a constant selects the kernel (contract §4): a
// LineString constant pairs with the Points through the region-pair cursor
// in either operand order; a MultiLineString constant has no index and is
// NotExecutable at run time, naming it.
void linestring_constant(Executor& ex, Tables& t, Context const& context) {
  auto* line = import_line_zone(context, "line", false);
  compare_case("linestring_constant",
               execute(ex, [](auto& b) { sb::build_q2_generic(b, {"line"}); },
                       {{sb::kZone, line}, {sb::kTrip, t.trip}}),
               find_case("q2_generic_line"));
  compare_case("linestring_constant_left",
               execute(ex,
                       [](auto& b) {
                         sb::build_q2_generic(b, {"line", "spatial:intersects", true});
                       },
                       {{sb::kZone, line}, {sb::kTrip, t.trip}}),
               find_case("q2_generic_line"));
  cugeo_geometry_cudf_table_release(line);
  auto* multi = import_line_zone(context, "multi", true);
  auto const multi_run = execute(ex, [](auto& b) { sb::build_q2_generic(b, {"multi"}); },
                                 {{sb::kZone, multi}, {sb::kTrip, t.trip}});
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, multi_run, "multilinestring_constant");
  expect_names("multilinestring_constant", multi_run, "MultiLineString");
  cugeo_geometry_cudf_table_release(multi);
}

// Rule 31: in-process fault injection at every spatial call of one program;
// each is a clean non-success, then the same context runs it successfully
// with the provider's owned bytes back at the baseline.
void fault_recovery(Executor& ex, Tables& t, Context const& context) {
  cugeo::geometry::cudf::detail::stage::StageRuntimeTestHooks hooks;
  cugeo::geometry::cudf::detail::stage::set_stage_runtime_test_hooks(&hooks);
  auto const build = [](auto& b) { build_spatial_null_empty(b, true); };
  auto const baseline = context.spatial_owned_bytes();
  auto const& expected = find_case("spatial_null_empty");
  inject_every_spatial_call(
      "fault_recovery", 5,
      [&](std::uint64_t n) {
        hooks.faults.fail_spatial_call = n;
        hooks.faults.spatial_calls = 0;
        auto run = execute(ex, build, both(t));
        return FaultRun{std::move(run), hooks.faults.spatial_calls};
      },
      [&](std::string const& check, Run const& run) { compare_case(check, run, expected); },
      [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  CHECK(context.spatial_owned_bytes() == baseline, "[fault_recovery] final baseline");
  cugeo::geometry::cudf::detail::stage::set_stage_runtime_test_hooks(nullptr);
}

// A rejection after the stage work is retired (column and binding adoption
// with the spatial charge of adopted geometry exports, the result
// transition, result publication and its host allocation) frees the
// execution's closure instead of quarantining the context or terminating:
// the next execution on the same context returns the same rows and nothing
// leaks. Run resident and streamed, for a result without geometry and for
// one whose geometry columns are adopted exports.
void post_retirement_rejection(Executor& ex, Tables& t, Context const& context) {
  namespace detail = cugeo::geometry::cudf::detail;
  detail::stage::StageRuntimeTestHooks hooks;
  detail::stage::set_stage_runtime_test_hooks(&hooks);
  detail::reset_native_result_retirement_telemetry();
  auto const baseline = context.spatial_owned_bytes();
  auto const same_rows = [](HostResult const& a, HostResult const& b) {
    if (a.rows != b.rows || a.columns.size() != b.columns.size()) return false;
    for (std::size_t i = 0; i < a.columns.size(); ++i) {
      auto const& x = a.columns[i];
      auto const& y = b.columns[i];
      if (x.logical != y.logical || x.values != y.values || x.offsets != y.offsets ||
          x.chars != y.chars || x.validity != y.validity) {
        return false;
      }
    }
    return true;
  };
  struct Program final {
    char const* name;
    Build build;
    std::vector<Input> inputs;
  };
  Program const programs[] = {
      {"spatial_null_empty", [](auto& b) { build_spatial_null_empty(b, true); }, both(t)},
      {"geometry_result", build_geometry_result, trip_only(t)}};
  for (auto const& program : programs) {
    for (bool const streamed : {false, true}) {
      auto run = [&] {
        return execute(ex, program.build, program.inputs, streamed ? &t.chunks : nullptr);
      };
      auto const clean = run();
      CHECK(clean.status == CUGEO_GEOMETRY_CUDF_SUCCESS && clean.result.has_value(), "[%s] clean %d %s",
            program.name, clean.status, clean.message.c_str());
      CHECK(clean.result->rows == oracle::kTripRows, "[%s] rows", program.name);
      CHECK(context.spatial_owned_bytes() == baseline, "[%s] clean run leaked", program.name);
      for (std::uint32_t step = 1; step <= 4; ++step) {
        auto const label = std::string{"post_retirement_rejection "} + program.name +
                           (streamed ? " streamed" : " resident") + " step " +
                           std::to_string(step);
        if (step <= 3) {
          hooks.fail_after_retirement_step = step;
        } else {
          detail::fail_result_publication_allocations_for_test(1);
        }
        auto const rejected = run();
        hooks.fail_after_retirement_step = 0;
        detail::fail_result_publication_allocations_for_test(0);
        auto const expected = step <= 3 ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
        CHECK(rejected.status == expected, "[%s] status %d %s", label.c_str(), rejected.status,
              rejected.message.c_str());
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked spatial bytes",
              label.c_str());
        auto const again = run();
        CHECK(again.status == CUGEO_GEOMETRY_CUDF_SUCCESS && again.result.has_value() &&
                  same_rows(*again.result, *clean.result),
              "[%s] then clean: %d %s", label.c_str(), again.status, again.message.c_str());
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] then clean leaked",
              label.c_str());
        if (std::string_view{program.name} == "spatial_null_empty") {
          compare_case(label + " then clean", again, find_case("spatial_null_empty"));
        }
      }
    }
  }
  auto const retirement = detail::native_result_retirement_telemetry();
  CHECK(retirement.spatial_retirement_errors == 0 && retirement.quarantined == 0,
        "[post_retirement_rejection] retirement errors %llu quarantined %llu",
        static_cast<unsigned long long>(retirement.spatial_retirement_errors),
        static_cast<unsigned long long>(retirement.quarantined));
  detail::stage::set_stage_runtime_test_hooks(nullptr);
}

// A published result retains none of its inputs: while a small aggregate
// result over a table (or over chunks, the last of which the stream left
// bound) is live, releasing the caller's table handles releases their input
// reservations. Resident and streamed.
void result_releases_inputs(Executor& ex, Context const& context) {
  auto const live_inputs = [&] {
    return static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(
               context.value->native_state())
        ->memory()
        .telemetry()
        .live_input_reservations;
  };
  auto const baseline = live_inputs();
  auto const minmax = [](auto& b) { build_minmax_int(b, false, false); };
  for (bool const streamed : {false, true}) {
    char const* const mode = streamed ? "streamed" : "resident";
    Tables fresh;
    fresh.trip = import_trip(context, 0, oracle::kTripRows);
    std::vector<std::size_t> const bounds{0, 17, 30, oracle::kTripRows};
    fresh.chunks.input_id = sb::kTrip;
    fresh.chunks.total_rows = oracle::kTripRows;
    append_chunks(fresh.chunks, bounds, [&](std::size_t first, std::size_t last) {
      return import_trip(context, first, last);
    });
    auto const imported = 1 + fresh.chunks.tables.size();
    CHECK(live_inputs() == baseline + imported, "[result_releases_inputs %s] imported", mode);
    std::uint64_t while_live{~std::uint64_t{0}};
    ex.after_execute = [&] {
      cugeo_geometry_cudf_table_release(fresh.trip);
      fresh.trip = nullptr;
      for (auto*& chunk : fresh.chunks.tables) {
        cugeo_geometry_cudf_table_release(chunk);
        chunk = nullptr;
      }
      while_live = live_inputs();
    };
    auto const run = execute(ex, minmax, trip_only(fresh), streamed ? &fresh.chunks : nullptr);
    ex.after_execute = nullptr;
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value() && run.result->rows == 1,
          "[result_releases_inputs %s] %d %s", mode, run.status, run.message.c_str());
    CHECK(while_live == baseline, "[result_releases_inputs %s] %llu inputs live under the result",
          mode, static_cast<unsigned long long>(while_live - baseline));
    CHECK(live_inputs() == baseline, "[result_releases_inputs %s] released", mode);
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    sections("unit_cases", [&] { unit_cases(executor, context); });
    sections("oracle_cases", [&] { oracle_cases(executor, tables); });
    sections("zero_or_one", [&] { zero_or_one(executor, tables); });
    sections("p4_sums", [&] { p4_sums(executor, tables); });
    sections("p5_comparisons", [&] { p5_comparisons(executor, tables); });
    sections("streaming", [&] { streaming(executor, tables); });
    sections("input_reclaim", [&] { input_reclaim(executor, tables); });
    sections("evaluate_once", [&] { evaluate_once(executor, tables); });
    sections("decode_proof", [&] { decode_proof(executor, tables, context); });
    sections("review_fixes", [&] { review_fixes(executor, tables); });
    sections("linestring_constant", [&] { linestring_constant(executor, tables, context); });
    sections("uniform_srid_filters", [&] { uniform_srid_filters(executor, context); });
    sections("per_value_srid_filters", [&] { per_value_srid_filters(executor, context); });
    sections("per_value_srid_declarations", [&] { per_value_srid_declarations(context); });
    sections("geometry_crs_declarations", [&] { geometry_crs_declarations(context); });
    sections("fault_recovery", [&] { fault_recovery(executor, tables, context); });
    sections("post_retirement_rejection", [&] {
      post_retirement_rejection(executor, tables, context);
    });
    sections("result_releases_inputs", [&] { result_releases_inputs(executor, context); });
  }
  sections.finish();
  release_tables(tables);
  std::cout << "S2 L3b live stage executor: " << g_checks << " checks: PASS\n";
  return 0;
}
