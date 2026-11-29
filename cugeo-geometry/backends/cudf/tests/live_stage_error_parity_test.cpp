// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Spatial FILTER and JOIN errors over whole oracle inputs, through
// the public native stage ABI, with SQL key guards and full result rows.
#include "live_stage_pair_support.hpp"
#include "live_stage_sections.hpp"
#include "point_dwithin_srid_cases.hpp"

namespace {
using namespace pair_tables;

struct Shape final {
  char const* name;
  double radius;
  std::vector<std::int64_t> ids{};
  bool null_radius{};
  TripRows const* trips{&kPpTrip};
  BldgRows const* buildings{&kPpBldg};
  bool unconstrained{};
  bool raw_pairs{};
  bool same_labels{};
  bool guarded{};
};

std::uint64_t key_filter(StageProgramBuilder& b, std::uint64_t rows, std::uint32_t field,
                         std::vector<std::int64_t> const& ids) {
  if (ids.empty()) return rows;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> args{b.field_in(rows, field)};
  for (auto id : ids) args.push_back(b.literal(sb::int64(false), true, sb::signed_bits(id)));
  return b.filter(rows, sb::compare(b, "core:in_list", "int64", args));
}

void join_program(StageProgramBuilder& b, Shape const& shape, bool region_first) {
  auto trips = key_filter(b, trip_read(b, *shape.trips, shape.unconstrained), kTripId, shape.ids);
  auto buildings = bldg_read(b, *shape.buildings, false, shape.unconstrained);
  if (shape.same_labels || shape.guarded) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const key = b.literal(sb::int64(false), true, 1);
    auto const field = b.field_in(buildings, kBldgId);
    buildings = b.filter(buildings, shape.guarded
        ? sb::compare(b, "core:equal", "int64", {field, key})
        : sb::compare(b, "core:less_than", "int64", {key, field}));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const p = shape.unconstrained ? b.field_in(trips, kTripPickup)
      : sb::geom_from_wkb(b, b.field_in(trips, kTripPickup), sb::kPointFamily);
  auto const g = shape.unconstrained ? b.field_in(buildings, kBldgGeom)
      : sb::geom_from_wkb(b, b.field_in(buildings, kBldgGeom), sb::kRegionFamilies);
  auto const radius = b.literal(sb::float64(shape.null_radius), !shape.null_radius,
                                 sb::float_bits(shape.radius));
  auto const pairs = b.join(buildings, trips, region_first ? sb::dwithin(b, g, p, radius)
                                                          : sb::dwithin(b, p, g, radius));
  if (shape.raw_pairs) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(pairs, {b.field_in(pairs, kBldgId), b.field_in(pairs, kTripId)},
        {{1500, "id", sb::int64(true)}, {1501, "id", sb::int64(false)}}));
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(pairs, {b.field_in(pairs, kBldgId)},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
        {{1500, "id", sb::int64(true)}, {1501, "count", sb::int64(false)}}));
  }
}

void joins(Executor& executor, Context const& context) {
  for (auto const& shape : {
      Shape{"pp_dwithin_negative", -1},
      Shape{"pp_dwithin_negative_empty", -1, {-1}},
      Shape{"pp_dwithin_negative_nullonly", -1, {31, 3}},
      Shape{"pp_dwithin_negative_emptyonly", -1, {27, 1}},
      Shape{"pp_dwithin_null", 0, {}, true},
      Shape{"pp_dwithin_fraction", .75},
      Shape{"pp_dwithin_srid", 1, {}, false, &kPpTrip, &kPpBldgSrid, true},
      Shape{"pp_dwithin_srid_empty", 1, {}, false, &kPpTrip, &kPpBldgSridEmpty, true},
      Shape{"pp_dwithin_srid_same", 2, {3}, false, &kPpTripSrid, &kPpBldgSrid, true, false, true},
      Shape{"error_join_mixed_negative_precedence", -1, {}, false, &kPpTripSrid, &kPpBldgSrid, true, true},
      Shape{"error_join_mixed_nullonly", 1, {2}, false, &kPpTripSrid, &kPpBldgSrid, true, true},
      Shape{"error_join_mixed_guarded", 1, {1}, false, &kPpTripSrid, &kPpBldgSrid, true, true, false, true},
      Shape{"error_join_mixed_null_radius", 0, {}, true, &kPpTripSrid, &kPpBldgSrid, true, true}}) {
    Chunked whole, single;
    auto const import = [&](Context const& c, std::size_t first, std::size_t last) {
      return import_trip_rows(c, *shape.trips, first, last, shape.unconstrained);
    };
    auto const cut = shape.trips->rows / 2;
    auto const bounds = shape.trips == &kPpTrip
        ? std::vector<std::size_t>{0, 9, 9, 20, shape.trips->rows}
        : std::vector<std::size_t>{0, cut, cut, shape.trips->rows};
    chunk(whole, context, shape.trips->input, shape.trips->rows,
          bounds, import);
    chunk(single, context, shape.trips->input, shape.trips->rows, {}, import);
    auto* buildings = import_bldg(context, *shape.buildings, shape.unconstrained);
    for (bool reversed : {false, true}) for (int mode : {0, 1, 2}) {
      StageProgramBuilder b;
      join_program(b, shape, reversed);
      auto* chunks = mode == 0 ? nullptr : mode == 1 ? &whole.chunks : &single.chunks;
      auto const label = std::string{shape.name} + (reversed ? " region-first " : " point-first ")
          + std::to_string(mode);
      CompareOptions options;
      options.unordered_operand_srid_labels = true;
      options.reverse_operand_srid_labels = reversed;
      compare_or_status(label, executor.run(b, {{shape.trips->input, whole.whole},
          {shape.buildings->input, buildings}}, chunks), find_case(shape.name), options);
      if (chunks) chunks->next = 1;
    }
    cugeo_geometry_cudf_table_release(buildings);
  }
}

void filters(Executor& executor, Context const& context) {
  struct Filter { char const* name; bool empty{}, null_only{}, negative{}, null_radius{}, guard{}; };
  for (auto const& shape : {
      Filter{"error_pr_filter_mixed_evaluated"},
      Filter{"error_pr_filter_mixed_empty", true},
      Filter{"error_pr_filter_mixed_nullonly", false, true},
      Filter{"error_pr_filter_mixed_negative_precedence", false, false, true},
      Filter{"error_pr_filter_mixed_null_radius", false, false, false, true},
      Filter{"error_pr_filter_mixed_guarded", false, false, false, false, true},
      Filter{"error_pr_filter_negative_empty", true, false, true},
      Filter{"error_pr_filter_negative_guarded", true, false, true, false, true}}) {
    auto const& trips = shape.empty ? kPpTripSridEmpty : kPpTripSrid;
    Chunked whole;
    chunk(whole, context, trips.input, trips.rows, {0, 1, 1, trips.rows},
        [&](Context const& c, std::size_t first, std::size_t last) {
          return import_trip_rows(c, trips, first, last, true);
        });
    auto* buildings = import_bldg(context, kPpBldgSrid, true);
    for (bool reversed : {false, true}) for (bool streamed : {false, true}) {
      StageProgramBuilder b;
      auto const selected = key_filter(b, bldg_read(b, kPpBldgSrid, false, true), kBldgId, {1});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const projected = b.project(selected, {b.field_in(selected, kBldgGeom)},
          {{1500, "geom", input_geometry(kPpBldgSrid.families, true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const scalar = b.scalarize(projected, {1501, "region", input_geometry(kPpBldgSrid.families, true)});
      auto const read = trip_read(b, trips, true);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const joined = b.constant_join(read, scalar);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const p = b.field_in(joined, kTripPickup), g = b.field_in(joined, 1501);
      auto const radius = b.literal(sb::float64(shape.null_radius), !shape.null_radius,
                                     sb::float_bits(shape.negative ? -1. : 1.));
      auto predicate = reversed ? sb::dwithin(b, g, p, radius) : sb::dwithin(b, p, g, radius);
      if (shape.guard || shape.empty || shape.null_only || shape.negative || shape.null_radius) {
        auto const value = shape.guard ? (shape.negative ? 0 : 1)
            : shape.empty || shape.null_only ? 2 : 3;
        auto const id = b.literal(sb::int64(false), true, sb::signed_bits(value));
        auto const key = sb::compare(b, shape.guard && shape.negative ? "core:less_than" : "core:equal",
            "int64", {b.field_in(joined, kTripId), id});
        if (shape.guard) predicate = b.call("core:case_when", "searched_value",
            {key, predicate, b.literal(sb::boolean(false), true, 0)}, sb::boolean(true));
        else predicate = sb::and_(b, key, predicate);
      }
      auto const selected_trips = b.filter(joined, predicate);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(selected_trips, {b.field_in(selected_trips, kTripId)}, {{1510, "id", sb::int64(false)}}));
      auto const label = std::string{shape.name} + (reversed ? " region-first " : " point-first ")
          + (streamed ? "streamed" : "resident");
      CompareOptions options;
      options.unordered_operand_srid_labels = true;
      options.reverse_operand_srid_labels = reversed;
      compare_or_status(label, executor.run(b, {{trips.input, whole.whole},
          {kPpBldgSrid.input, buildings}}, streamed ? &whole.chunks : nullptr), find_case(shape.name), options);
      whole.chunks.next = 1;
    }
    cugeo_geometry_cudf_table_release(buildings);
  }
}

cugeo_geometry_cudf_table* import_empty_label_rows(Context const& context, BldgRows const& source,
                                    bool right, bool per_value, std::size_t first,
                                    std::size_t last) {
  TableImport table(context, last - first);
  table.fixed<std::int64_t>(1, "id", sb::int64(true),
      {source.id + first, source.id + last});
  auto const srid = per_value || right ? 0 : 4326;
  table.geometry(2, "geom", true, decode_wkb(context,
      {source.geom + first, source.geom + last}, CUGEO_GEOMETRY_CUDA_REGION, srid, nullptr,
      CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, nullptr, per_value ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,
      per_value ? 0 : CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID), srid, std::nullopt, std::nullopt,
      nullptr, per_value);
  table.geometry(3, "zero", true, decode_wkb(context,
      {source.geom + first, source.geom + last}, CUGEO_GEOMETRY_CUDA_REGION, 0, nullptr,
      CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, nullptr, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM, CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID));
  return table.import(right ? "rr_right" : "rr_left", right ? "rr_right_rows" : "rr_left_rows");
}

void compare_empty_label_case(std::string const& label, Run const& run,
                              oracle::Case const& expected) {
  CompareOptions options;
  options.unordered_operand_srid_labels = true;
  compare_or_status(label, run, expected, options);
}

void region_empty_labels(Executor& executor, Context const& context) {
  for (bool per_value : {false, true}) for (bool covered_by : {false, true})
    for (bool join : {false, true}) {
      auto const left_type = per_value ? input_geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true)
          : sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true, true, 4326);
      auto const zero_type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true);
      auto const right_type = per_value ? left_type : zero_type;
      auto const import = [&](BldgRows const& source, bool right, std::size_t first,
                              std::size_t last) {
        return import_empty_label_rows(context, source, right, per_value, first, last);
      };
      Chunked left;
      chunk(left, context, "rr_left", kPpBldgSridEmpty.rows,
          {0, 1, 1, kPpBldgSridEmpty.rows}, [&](Context const&, auto first, auto last) {
            return import(kPpBldgSridEmpty, false, first, last);
          });
      Chunked right;
      chunk(right, context, "rr_right", kPpBldgSrid.rows,
          {0, 1, 1, kPpBldgSrid.rows}, [&](Context const&, auto first, auto last) {
            return import(kPpBldgSrid, true, first, last);
          });
      auto const name = std::string{"error_rr_"} + (per_value ? "per_value_" : "uniform_") +
          (covered_by ? "coveredby_" : "covers_") + (join ? "join" : "filter");
      auto const& expected = find_case(name);
      char const* message = nullptr;
      if (std::string_view{expected.status} == "CUGEO_GEOMETRY_CUDF_MIXED_SRID") {
        message = error_message(expected.name);
      }
      for (int orientation = 0; orientation != (join ? 2 : 1); ++orientation) {
        auto const reversed = orientation != 0;
        for (int delivery = 0; delivery != (join ? 3 : 2); ++delivery) {
          StageProgramBuilder b;
          auto const a = key_filter(b, b.read("rr_left", "rr_left_rows", {
              {1, "id", sb::int64(true)}, {2, "geom", left_type}, {3, "zero", zero_type}}), 1, {2});
          auto const operation = covered_by ? "spatial:covered_by" : "spatial:covers";
          std::uint64_t output;
          if (join) {
            auto const other = key_filter(b, b.read("rr_right", "rr_right_rows", {
                {4, "id", sb::int64(true), 1}, {5, "geom", right_type, 2}}), 4, {1});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
            auto const predicate = sb::spatial_predicate(b, operation,
                b.field_in(a, 2), b.field_in(other, 5));
            output = b.join(reversed ? other : a, reversed ? a : other, predicate);
          } else {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            output = b.filter(a, sb::spatial_predicate(b, operation,
                b.field_in(a, 2), b.field_in(a, 3)));
          }
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          if (join) b.result(b.project(output, {b.field_in(output, 1), b.field_in(output, 4)},
              {{1500, "id", sb::int64(true)}, {1501, "id", sb::int64(true)}}));
          else b.result(b.project(output, {b.field_in(output, 1)}, {{1500, "id", sb::int64(true)}}));
          auto const inputs = join
              ? std::vector<Input>{{"rr_left", left.whole}, {"rr_right", right.whole}}
              : std::vector<Input>{{"rr_left", left.whole}};
          auto* stream = delivery == 0 ? nullptr : delivery == 1 ? &left.chunks : &right.chunks;
          auto const run = executor.run(b, inputs, stream);
          auto const label = name + (reversed ? " reversed inputs " : " inputs ") +
              std::to_string(delivery);
          if (!reversed && delivery != 2) {
            compare_empty_label_case(label, run, expected);
          } else if (message == nullptr) {
            compare_or_status(label, run, expected);
          } else {
            expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, run, label);
            CHECK(matches_operand_srid_diagnostic(run.message, message),
                  "[%s] logical operand diagnostic", label.c_str());
            auto const* suffix = std::strstr(message, ": ");
            CHECK(suffix != nullptr && suffix[2] != '\0', "pinned operand diagnostic form");
            expect_names(label, run, suffix + 2);
          }
          left.chunks.next = 1;
          right.chunks.next = 1;
        }
      }
    }

  for (bool per_value : {false, true}) {
    auto const type = per_value ? input_geometry(sb::kRegionFamilies, true)
                                : sb::geometry(sb::kRegionFamilies, true);
    Chunked zones;
    chunk(zones, context, "mapped_zones", oracle::kZoneNullRows, {},
        [&](Context const&, std::size_t first, std::size_t last) {
          TableImport table(context, last - first);
          std::vector<std::optional<std::int64_t>> ids;
          for (auto row = first; row != last; ++row) ids.emplace_back(oracle::kZoneNullId[row]);
          table.fixed<std::int64_t>(1, "zone_id", sb::int64(false), ids);
          table.geometry(2, "boundary_wkb", true, decode_wkb(context,
              {oracle::kZoneNullBoundaryWkb + first, oracle::kZoneNullBoundaryWkb + last},
              CUGEO_GEOMETRY_CUDA_REGION, 0, nullptr, 0, nullptr,
              per_value ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM),
              0, std::nullopt, std::nullopt, nullptr, per_value);
          return table.import("mapped_zones", "mapped_zone_rows");
        });
    for (bool covered_by : {false, true}) for (bool constant_first : {false, true}) {
      auto const name = covered_by ? "rc_coveredby_hole" : "rc_covers_hole";
      for (bool streamed : {false, true}) {
        StageProgramBuilder b;
        auto rows = b.read("mapped_zones", "mapped_zone_rows", {
            {1, "zone_id", sb::int64(false)}, {2, "boundary_wkb", type}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.sort(rows, {{b.field_in(rows, 1), true, false}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const boundary = b.field_in(rows, 2);
        auto const literal = b.literal_geometry("POLYGON ((4 4, 6 4, 6 6, 4 6, 4 4))");
        auto const operation = (covered_by != constant_first)
            ? "spatial:covered_by" : "spatial:covers";
        auto const hit = constant_first
            ? sb::spatial_predicate(b, operation, literal, boundary)
            : sb::spatial_predicate(b, operation, boundary, literal);
        auto const values = b.project(rows, {b.field_in(rows, 1), hit}, {
            {1500, "zone_id", sb::int64(false)}, {1501, "hit", sb::boolean(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.sort(values, {{b.field_in(values, 1500), false, false}}));
        auto const run = executor.run(b, {{"mapped_zones", zones.whole}},
                                      streamed ? &zones.chunks : nullptr);
        compare_or_status(name, run, find_case(name));
        zones.chunks.next = 1;
      }
    }
  }

  for (bool per_value : {false, true}) {
    auto const type = per_value ? input_geometry(sb::kRegionFamilies, true)
                                : sb::geometry(sb::kRegionFamilies, true);
    auto const import = [&](bool right, std::size_t first, std::size_t last) {
      TableImport table(context, last - first);
      std::vector<std::optional<std::int64_t>> ids;
      for (auto row = first; row != last; ++row) {
        auto const id = oracle::kPpBldgId[row];
        ids.emplace_back(id.has_value()
            ? std::optional<std::int64_t>{right ? -*id : *id} : std::nullopt);
      }
      table.fixed<std::int64_t>(1, "id", sb::int64(true), ids);
      table.geometry(2, "geom", true, decode_wkb(context,
          {oracle::kPpBldgGeomWkb + first, oracle::kPpBldgGeomWkb + last},
          CUGEO_GEOMETRY_CUDA_REGION, 0, nullptr, 0, nullptr,
          per_value ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM),
          0, std::nullopt, std::nullopt, nullptr, per_value);
      return table.import(right ? "mapped_right" : "mapped_left",
                          right ? "mapped_right_rows" : "mapped_left_rows");
    };
    Chunked left, right;
    chunk(left, context, "mapped_left", oracle::kPpBldgRows, {},
        [&](Context const&, auto first, auto last) { return import(false, first, last); });
    chunk(right, context, "mapped_right", oracle::kPpBldgRows, {},
        [&](Context const&, auto first, auto last) { return import(true, first, last); });
    auto const outer_id = oracle::kPpBldgId[2];
    auto const inner_id = oracle::kPpBldgId[3];
    auto const null_id = oracle::kPpBldgId[14];
    CHECK(outer_id.has_value() && inner_id.has_value() && null_id.has_value(),
          "selected nullable region carrier keys");
    for (bool covered_by : {false, true}) for (bool sql_reversed : {false, true})
      for (bool relational_reversed : {false, true}) for (int delivery = 0; delivery != 3; ++delivery) {
        StageProgramBuilder b;
        auto a = key_filter(b, b.read("mapped_left", "mapped_left_rows", {
            {1, "id", sb::int64(true)}, {2, "geom", type}}),
            1, {*outer_id, *inner_id, *null_id});
        auto other = key_filter(b, b.read("mapped_right", "mapped_right_rows", {
            {4, "id", sb::int64(true), 1}, {5, "geom", type, 2}}),
            4, {-*outer_id, -*inner_id, -*null_id});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        a = b.sort(a, {{b.field_in(a, 1), true, false}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        other = b.sort(other, {{b.field_in(other, 4), false, false}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const a_geometry = b.field_in(a, 2);
        auto const b_geometry = b.field_in(other, 5);
        auto const operation = (covered_by != sql_reversed)
            ? "spatial:covered_by" : "spatial:covers";
        auto const predicate = sql_reversed
            ? sb::spatial_predicate(b, operation, b_geometry, a_geometry)
            : sb::spatial_predicate(b, operation, a_geometry, b_geometry);
        auto const pairs = b.join(relational_reversed ? other : a,
                                  relational_reversed ? a : other, predicate);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(pairs, {b.field_in(pairs, 1), b.field_in(pairs, 4)}, {
            {1500, "id", sb::int64(true)}, {1501, "id", sb::int64(true)}}));
        auto const name = covered_by ? "rr_mapped_coveredby_pairs" : "rr_mapped_covers_pairs";
        auto const run = executor.run(b,
            {{"mapped_left", left.whole}, {"mapped_right", right.whole}},
            delivery == 0 ? nullptr : delivery == 1 ? &left.chunks : &right.chunks);
        compare_or_status(name, run, find_case(name));
        left.chunks.next = 1;
        right.chunks.next = 1;
      }
  }
}

void constant_empty_labels(Executor& executor, Context const& context) {
  for (bool per_value : {false, true}) for (bool covered_by : {false, true})
    for (bool constant_first : {false, true}) {
      auto const type = per_value ? input_geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true)
          : sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true, true, 4326);
      auto const zero_type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true);
      Chunked left, right;
      auto const& source = kPpBldgSridEmpty;
      for (bool other : {false, true}) {
        chunk(other ? right : left, context, other ? "rr_right" : "rr_left", source.rows,
            {0, 1, 1, source.rows}, [&](Context const&, auto first, auto last) {
              return import_empty_label_rows(context, source, other, per_value, first, last);
            });
      }
      auto const name = std::string{"error_rr_"} + (per_value ? "per_value_" : "uniform_") +
          (covered_by ? "coveredby_filter" : "covers_filter");
      for (bool streamed : {false, true}) {
        StageProgramBuilder b;
        auto const a = key_filter(b, b.read("rr_left", "rr_left_rows", {
            {1, "id", sb::int64(true)}, {2, "geom", type}}), 1, {2});
        auto const other = key_filter(b, b.read("rr_right", "rr_right_rows", {
            {4, "id", sb::int64(true), 1}, {6, "zero", zero_type, 3}}), 4, {2});
        auto const constant_rows = constant_first ? a : other;
        auto const constant_type = constant_first ? type : zero_type;
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const projected = b.project(constant_rows,
            {b.field_in(constant_rows, constant_first ? 2 : 6)},
            {{7, "geometry", constant_type}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        auto const scalar = b.scalarize(projected, {8, "constant", constant_type});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const rows = b.constant_join(constant_first ? other : a, scalar);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const operation = covered_by ? "spatial:covered_by" : "spatial:covers";
        auto const row_geometry = b.field_in(rows, constant_first ? 6 : 2);
        auto const constant = b.field_in(rows, 8);
        auto const filtered = b.filter(rows, sb::spatial_predicate(b, operation,
            constant_first ? constant : row_geometry,
            constant_first ? row_geometry : constant));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(filtered, {b.field_in(filtered, constant_first ? 4 : 1)},
            {{1500, "id", sb::int64(true)}}));
        auto& chunks = constant_first ? right.chunks : left.chunks;
        auto const label = name + (constant_first ? " constant-first " : " constant-last ") +
            (streamed ? "streamed" : "resident");
        compare_empty_label_case(label, executor.run(b,
            {{"rr_left", left.whole}, {"rr_right", right.whole}}, streamed ? &chunks : nullptr),
            find_case(name));
        chunks.next = 1;
      }
    }
}

std::vector<std::string> labeled_points(std::vector<int32_t> const& labels) {
  std::vector<std::string> result;
  for (auto label : labels) {
    char encoded[9];
    std::snprintf(encoded, sizeof(encoded), "%02x%02x%02x%02x", label & 255,
                  (label >> 8) & 255, (label >> 16) & 255, (label >> 24) & 255);
    result.push_back(std::string{"0101000020"} + encoded + "000000000000f03f0000000000000040");
  }
  return result;
}

void nan_radius_labels(Executor& executor, Context const& context) {
  auto type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, false);
  type.unknown_crs = true;
  for (auto const& captured : nan_srid::cases) {
    auto const left_points = labeled_points(captured.left);
    auto const right_points = labeled_points(captured.right);
    auto const import = [&](bool right, std::size_t first, std::size_t last) {
      auto const& source = right ? right_points : left_points;
      std::vector<char const*> selected;
      for (auto i = first; i != last; ++i) selected.push_back(source[i].c_str());
      std::vector<char const*> other;
      if (last != first)
        for (auto const& value : right_points) other.push_back(value.c_str());
      TableImport table(context, last - first);
      std::vector<std::optional<int64_t>> ids;
      for (auto i = first; i != last; ++i) ids.push_back(i);
      table.fixed<int64_t>(right ? 11 : 1, "id", sb::int64(false), ids);
      table.geometry(right ? 12 : 2, "p", false,
          decode_wkb(context, selected, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
          0, std::nullopt, std::nullopt, nullptr, true);
      if (!captured.join)
        table.geometry(3, "q", false,
            decode_wkb(context, other, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
            0, std::nullopt, std::nullopt, nullptr, true);
      return table.import(right ? "nan_right" : "nan_left", right ? "nan_right_rows" : "nan_left_rows");
    };
    Chunked left;
    chunk(left, context, "nan_left", captured.left.size(), {0, 1, 1, captured.left.size()},
        [&](Context const&, std::size_t first, std::size_t last) { return import(false, first, last); });
    auto* right = captured.join ? import(true, 0, captured.right.size()) : nullptr;
    for (int orientation = 0; orientation != (captured.join ? 2 : 1); ++orientation)
      for (bool streamed : {false, true}) {
      bool const swapped = orientation != 0;
      StageProgramBuilder b;
      auto const a = b.read("nan_left", "nan_left_rows", captured.join
          ? std::vector<sb::FieldSpec>{{1, "id", sb::int64(false)}, {2, "p", type}}
          : std::vector<sb::FieldSpec>{{1, "id", sb::int64(false)}, {2, "p", type}, {3, "q", type}});
      auto const radius = [&] {
        return b.literal(sb::float64(false), true, sb::float_bits(captured.radius));
      };
      std::uint64_t selected;
      if (captured.join) {
        auto const other = b.read("nan_right", "nan_right_rows", {{11, "id", sb::int64(false)}, {12, "p", type}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const predicate = sb::dwithin(b, b.field_in(a, 2), b.field_in(other, 12), radius());
        selected = b.join(swapped ? other : a, swapped ? a : other, predicate);
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        selected = b.filter(a, sb::dwithin(b, b.field_in(a, 2), b.field_in(a, 3), radius()));
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(selected, {b.field_in(selected, 1)}, {{101, "id", sb::int64(false)}}));
      std::vector<Input> inputs{{"nan_left", left.whole}};
      if (right) inputs.push_back({"nan_right", right});
      auto const run = executor.run(b, inputs, streamed ? &left.chunks : nullptr);
      left.chunks.next = 1;
      auto const wanted = captured.sqlstate == nullptr ? CUGEO_GEOMETRY_CUDF_SUCCESS
          : captured.radius < 0 ? CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS : CUGEO_GEOMETRY_CUDF_MIXED_SRID;
      expect_status(wanted, run, captured.name);
      if (wanted == CUGEO_GEOMETRY_CUDF_SUCCESS)
        CHECK(run.result && run.result->rows == static_cast<uint64_t>(captured.rows),
              "[%s] complete captured empty rows", captured.name);
    }
    if (right) cugeo_geometry_cudf_table_release(right);
  }
}

void diagnostic_pair_controls() {
  std::string const expected = error_message("error_pr_filter_mixed_evaluated");
  CHECK(!expected.empty() && matches_operand_srid_diagnostic(expected, expected), "pinned SRID diagnostic");
  ++g_checks;
  auto wrong = expected;
  auto const point = wrong.find("Point");
  auto const polygon = wrong.find("Polygon");
  CHECK(point != std::string::npos && polygon != std::string::npos, "pinned operand families");
  ++g_checks;
  if (point != std::string::npos && polygon != std::string::npos) {
    wrong.replace(polygon, 7, "Point");
    wrong.replace(point, 5, "Polygon");
    CHECK(!matches_operand_srid_diagnostic(wrong, expected), "wrong family-label pairing is refused");
    ++g_checks;
  }
  wrong = expected;
  wrong.replace(0, wrong.find(':'), "ST_Distance");
  CHECK(!matches_operand_srid_diagnostic(wrong, expected), "wrong operation prefix is refused");
  ++g_checks;
  for (auto const* entry=oracle::kErrorParityMessages;entry->name;++entry) {
    const std::string reference=entry->message;
    const bool covers=reference.starts_with("covers: ");
    const bool covered_by=reference.starts_with("coveredby: ");
    if (!covers && !covered_by) continue;
    static std::regex const operands{R"(\(([A-Za-z]+), ([0-9]+)\))"};
    std::vector<std::string> labels;
    for (auto i=std::sregex_iterator(reference.begin(),reference.end(),operands);
         i!=std::sregex_iterator{};++i) labels.push_back((*i)[2].str());
    CHECK(labels.size()==2,"pinned Covers/CoveredBy operand labels");
    if (labels.size()!=2) continue;
    const auto prefix=covered_by ? "ST_CoveredBy: " : "ST_Covers: ";
    const auto actual=std::string{prefix}+"Operation on mixed SRID geometries ("+labels[0]+") != ("+labels[1]+")";
    const auto reversed=std::string{prefix}+"Operation on mixed SRID geometries ("+labels[1]+") != ("+labels[0]+")";
    CHECK(!matches_operand_srid_diagnostic(reversed,reference),"SQL operand label order is required");
    CHECK(matches_operand_srid_diagnostic(actual,reference),"region diagnostic retains reference labels and operation");
    CHECK(!matches_operand_srid_diagnostic(actual+" (123)",reference),"extra unrelated label cannot satisfy a diagnostic");
    const auto wrong_label=std::string{prefix}+"Operation on mixed SRID geometries ("+labels[0]+") != ("+labels[0]+")";
    CHECK(!matches_operand_srid_diagnostic(wrong_label,reference),"both distinct reference labels are required");
    CHECK(!matches_operand_srid_diagnostic("ST_Distance"+actual.substr(actual.find(':')),reference),
          "Covers representation does not admit another operation");
  }
}
}

int main(int argc, char** argv) {
  Sections sections(argc, argv);
  cuda_check(cuInit(0));
  Context context;
  Executor executor{context};
  sections("joins", [&] { joins(executor, context); });
  sections("filters", [&] { filters(executor, context); });
  sections("region_empty_labels", [&] { region_empty_labels(executor, context); });
  sections("constant_empty_labels", [&] { constant_empty_labels(executor, context); });
  sections("diagnostics", diagnostic_pair_controls);
  sections("nan_radius_labels", [&] { nan_radius_labels(executor, context); });
  sections.finish();
  std::printf("Spatial error parity: %d checks PASS\n", g_checks);
}
