// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "stage_program_builder.hpp"

namespace cugeo::geometry::cudf::test::stage_builder {

inline void build_unit_case(StageProgramBuilder& b, std::string_view name) {
  auto const unit = b.unit();
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  if (name == "unit_literals" || name == "unit_typed_nulls") {
    auto const valid = name == "unit_literals";
    std::vector<Type> types{boolean(!valid), int32(!valid), int64(!valid),
        float64(!valid), text(!valid), valid ? decimal(4, 2, false) : numeric(true),
        timestamp_us(!valid), duration_us(!valid)};
    std::array<std::uint64_t, 8> const bits{
        1, 7, 9000000000, float_bits(1.5), 0, 1234, 1704164645000006, 93600000003};
    std::array<char const*, 8> const names{"b", "i4", "i8", "f", "s", "n", "ts", "iv"};
    std::vector<std::uint64_t> items;
    std::vector<FieldSpec> fields;
    for (std::size_t i = 0; i < types.size(); ++i) {
      if (i == 5 && !valid) {
        items.push_back(b.call("core:to_numeric", "decimal_to_numeric",
            {b.literal(decimal(1, 0, true), false, 0)}, numeric(true)));
      } else {
        items.push_back(i == 4 ? b.literal_text("ä", valid) : b.literal(types[i], valid, bits[i]));
      }
      fields.push_back({static_cast<std::uint32_t>(100 + i), names[i], types[i]});
    }
    b.result(b.project(unit, std::move(items), std::move(fields)));
    return;
  }
  if (name == "unit_false_filter") {
    auto const project = b.project(unit, {b.literal(int64(false), true, 1)},
                                   {{100, "v", int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.filter(project, b.literal(boolean(false), true, 0)));
    return;
  }
  if (name == "unit_join_unit_unit") {
    auto const left = b.project(unit, {b.literal(int64(false), true, 1)},
                                {{100, "x", int64(false)}});
    auto const right_unit = b.unit();
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const right = b.project(right_unit, {b.literal_text("y")}, {{101, "y", text(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.constant_join(left, right));
    return;
  }
  auto const addition = name == "unit_join_add" || name == "unit_join_add_null";
  auto const division = name == "unit_join_div_zero" || name == "unit_join_empty_div_zero";
  auto const null = name == "unit_join_add_null";
  auto const parameter_type = addition ? int64(null) : float64(false);
  auto const value = addition ? 10 : float_bits(division ? 0.0 : 0.2);
  auto const parameter = b.project(unit, {b.literal(parameter_type, !null, value)},
      {{100, division ? "d" : addition ? "shift" : "inset_fraction", parameter_type}});
  if (name == "unit_parameters") {
    b.result(parameter);
    return;
  }
  if (name == "unit_parameters_aliases") {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(parameter,
        {b.field_in(parameter, 100), b.field_in(parameter, 100), b.literal_text("p")},
        {{101, "k", parameter_type}, {102, "k2", parameter_type}, {103, "tag", text(false)}}));
    return;
  }
  if (name == "unit_parameters_false_filter") {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.filter(parameter, compare(b, "core:less_than", "float64",
        {b.literal(float64(false), true, float_bits(1.0)), b.field_in(parameter, 100)})));
    return;
  }
  if (!name.starts_with("unit_join_")) throw std::logic_error("unknown Unit case");
  auto const rows = b.read("zone_k", "unit_rows",
      {{1, "zone_id", int64(true)}, {2, "name", text(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const parameter_left = name.ends_with("unit_left") || null;
  auto const join = parameter_left ? b.constant_join(parameter, rows) : b.constant_join(rows, parameter);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const key = b.field_in(join, 1);
  auto const column = b.field_in(join, 100);
  if (addition || division) {
    auto const arithmetic = b.call(division ? "core:divide" : "core:add",
        division ? "float64_checked" : "int64_int64",
        {division ? b.literal(float64(false), true, float_bits(1.0)) : key, column}, division ? float64(false) : int64(true));
    if (division) {
      b.result(b.project(join, {key, arithmetic},
          {{110, "zone_id", int64(true)}, {111, "?column?", float64(false)}}));
    } else {
      b.result(b.project(join, {key, b.field_in(join, 2), arithmetic},
          {{110, "zone_id", int64(true)}, {111, "name", text(true)},
           {112, "shifted", int64(true)}}));
    }
  } else {
    b.result(b.project(join, {key, b.field_in(join, 2), column},
        {{110, "zone_id", int64(true)}, {111, "name", text(true)},
         {112, "inset_fraction", parameter_type}}));
  }
}

}
