// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_validation_functions.hpp"

#include "program_validation_support.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace cugeo::geometry::cudf::detail::program_validation {
namespace {

struct Function final {
  char const* name;
  char const* detail;
  std::uint64_t arity;
};

constexpr std::array kFunctions{
    Function{"spatial:to_geography", "geometry", 1},
    Function{"spatial:unary_union", "planar_geometry", 1},
    Function{"spatial:make_point", "float64_float64", 2},
    Function{"spatial:make_envelope", "float64_float64_float64_float64", 4},
    Function{"spatial:centroid", "planar_geometry", 1},
    Function{"spatial:envelope", "planar_geometry", 1},
    Function{"spatial:boundary", "planar_geometry", 1},
    Function{"spatial:buffer", "geometry_float64", 2},
    Function{"spatial:set_srid", "geometry_srid_literal", 2},
    Function{"spatial:collection_extract", "geometry_polygon_literal", 2},
    Function{"spatial:transform", "geometry_target_literal", 2},
    Function{"spatial:npoints", "geometry", 1},
    Function{"spatial:srid", "geometry", 1},
    Function{"spatial:as_binary", "geometry", 1},
    Function{"spatial:as_ewkb", "geometry", 1},
    Function{"spatial:geometry_type", "geometry", 1},
    Function{"spatial:st_geometry_type", "geometry", 1},
    Function{"spatial:as_text", "geometry", 1},
    Function{"spatial:as_ewkt", "geometry", 1},
    Function{"spatial:xmin", "geometry", 1},
    Function{"spatial:ymin", "geometry", 1},
    Function{"spatial:xmax", "geometry", 1},
    Function{"spatial:ymax", "geometry", 1},
    Function{"spatial:touches", "geometry_geometry", 2},
    Function{"spatial:equals", "geometry_geometry", 2},
    Function{"spatial:distance_sphere", "geometry_geometry", 2},
    Function{"spatial:difference", "geometry_geometry", 2},
    Function{"spatial:union", "geometry_geometry", 2},
    Function{"spatial:sym_difference", "geometry_geometry", 2},
    Function{"spatial:make_valid", "geometry", 1},
    Function{"core:floor", "float64", 1},
    Function{"core:to_text", "integer_to_text", 1},
    Function{"core:text_concat", "text_text", 2},
    Function{"core:replace", "text_text_text", 3},
    Function{"core:extract", "text_timestamp", 2},
    Function{"core:date_part", "text_timestamp", 2},
};

bool min_max(cugeo_geometry_cudf_bytes name) noexcept {
  return bytes_equal(name, "core:greatest") || bytes_equal(name, "core:least");
}

// The value type a GREATEST / LEAST overload names; 0 for none.
std::uint32_t min_max_type(cugeo_geometry_cudf_bytes detail) noexcept {
  if (bytes_equal(detail, "int32")) return CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  if (bytes_equal(detail, "int64")) return CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  if (bytes_equal(detail, "float64")) return CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
  if (bytes_equal(detail, "decimal")) return CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
  if (bytes_equal(detail, "numeric")) return CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  if (bytes_equal(detail, "date")) return CUGEO_GEOMETRY_CUDF_TYPE_DATE;
  if (bytes_equal(detail, "timestamp")) return CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
  if (bytes_equal(detail, "duration")) return CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  return 0;
}

// Two or more operands of the result's value type (precision, scale, unit);
// NULL only when every operand is.
bool min_max_value_types_valid(cugeo_geometry_cudf_program_operation const& operation,
                               std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept {
  auto const same = [&](cugeo_geometry_cudf_semantic_record const& input) {
    return input.arguments[1] == operation.logical_type &&
           input.arguments[5] == static_cast<std::uint32_t>(operation.decimal_precision) &&
           input.arguments[6] == static_cast<std::uint32_t>(operation.decimal_scale) &&
           input.arguments[7] ==
               (static_cast<std::uint64_t>(operation.timestamp_adjusted_to_utc) << 32u |
                operation.time_unit);
  };
  auto const all_nullable = std::all_of(inputs.begin(), inputs.end(), [](auto const& input) {
    return input.arguments[2] == 1;
  });
  return inputs.size() >= 2 && min_max_type(operation.semantic_detail) != 0 &&
         operation.logical_type == min_max_type(operation.semantic_detail) &&
         std::all_of(inputs.begin(), inputs.end(), same) &&
         operation.nullable == static_cast<std::uint32_t>(all_nullable);
}

Function const* find(cugeo_geometry_cudf_bytes name) noexcept {
  for (auto const& function : kFunctions) {
    if (bytes_equal(name, function.name)) return &function;
  }
  return nullptr;
}

// ST_AsText and ST_AsEWKT: geometry, or geometry and Int32 maxdecimaldigits.
bool text_function(cugeo_geometry_cudf_bytes name) noexcept {
  return bytes_equal(name, "spatial:as_text") || bytes_equal(name, "spatial:as_ewkt");
}

// ST_AsBinary and ST_AsEWKB: a geometry and, in the "geometry_text"
// overload, a byte-order text.
bool wkb_output(cugeo_geometry_cudf_bytes name) noexcept {
  return bytes_equal(name, "spatial:as_binary") || bytes_equal(name, "spatial:as_ewkb");
}

}

std::optional<bool> function_overload_valid(cugeo_geometry_cudf_bytes name, cugeo_geometry_cudf_bytes detail) noexcept {
  if (text_function(name)) {
    return bytes_equal(detail, "geometry") || bytes_equal(detail, "geometry_int32");
  }
  if (wkb_output(name)) {
    return bytes_equal(detail, "geometry") || bytes_equal(detail, "geometry_text");
  }
  if (min_max(name)) return min_max_type(detail) != 0;
  if (bytes_equal(name, "spatial:buffer")) {
    return bytes_equal(detail, "geometry_float64") ||
           bytes_equal(detail, "geometry_float64_text") ||
           bytes_equal(detail, "geometry_float64_int32");
  }
  if (bytes_equal(name, "spatial:make_valid")) {
    return bytes_equal(detail, "geometry") || bytes_equal(detail, "geometry_text");
  }
  if (bytes_equal(name, "spatial:distance_sphere")) {
    return bytes_equal(detail, "geometry_geometry") ||
           bytes_equal(detail, "geometry_geometry_radius");
  }
  auto const* function = find(name);
  if (function == nullptr) return std::nullopt;
  return bytes_equal(detail, function->detail);
}

std::optional<bool> function_arity_valid(cugeo_geometry_cudf_bytes name, std::uint64_t arity) noexcept {
  if (min_max(name)) return arity >= 2;
  if (bytes_equal(name, "spatial:buffer")) return arity == 2 || arity == 3;
  if (text_function(name)) return arity == 1 || arity == 2;
  if (wkb_output(name)) return arity == 1 || arity == 2;
  if (bytes_equal(name, "spatial:make_valid")) return arity == 1 || arity == 2;
  if (bytes_equal(name, "spatial:distance_sphere")) return arity == 2 || arity == 3;
  auto const* function = find(name);
  if (function == nullptr) return std::nullopt;
  return arity == function->arity;
}

std::optional<bool> function_value_types_valid(
    cugeo_geometry_cudf_program_operation const& operation,
    std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept {
  if (min_max(operation.semantic_name)) return min_max_value_types_valid(operation, inputs);
  auto const* function = find(operation.semantic_name);
  if (function == nullptr) return std::nullopt;
  if (bytes_equal(operation.semantic_name, "spatial:to_geography")) {
    return inputs.size() == 1 && inputs[0].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY && operation.nullable == inputs[0].arguments[2];
  }
  if (wkb_output(operation.semantic_name)) {
    // The byte order is a non-null Text literal (a NULL one folds away).
    auto const text = bytes_equal(operation.semantic_detail, "geometry_text");
    if (inputs.size() != (text ? 2u : 1u)) return false;
    return inputs[0].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
           operation.nullable == inputs[0].arguments[2] &&
           (!text || (inputs[1].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && inputs[1].arguments[2] == 0));
  }
  if (bytes_equal(operation.semantic_name, "spatial:buffer")) {
    auto const detail = operation.semantic_detail;
    auto const plain = bytes_equal(detail, "geometry_float64");
    auto const q = bytes_equal(detail, "geometry_float64_int32");
    auto const invalid = bytes_equal(detail, "geometry_float64_text");
    if (!(plain ? inputs.size() == 2 : (q || invalid) && inputs.size() == 3)) return false;
    return inputs[0].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           inputs[1].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           operation.nullable == (inputs[0].arguments[2] || inputs[1].arguments[2]) &&
           (plain || (inputs[2].arguments[2] == 0 &&
                      inputs[2].arguments[1] == (q ? CUGEO_GEOMETRY_CUDF_TYPE_INT32 : CUGEO_GEOMETRY_CUDF_TYPE_TEXT)));
  }
  if (bytes_equal(operation.semantic_name, "spatial:distance_sphere")) {
    // Two operands: NULL for an EMPTY operand. Three: a Float64 radius;
    // NULL only for a NULL operand.
    auto const radius = bytes_equal(operation.semantic_detail, "geometry_geometry_radius");
    if (inputs.size() != (radius ? 3u : 2u)) return false;
    auto any_nullable = false;
    for (auto const& input : inputs) any_nullable = any_nullable || input.arguments[2] == 1;
    return inputs[0].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           inputs[1].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           (!radius || inputs[2].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
           operation.nullable == static_cast<std::uint32_t>(!radius || any_nullable);
  }
  if (text_function(operation.semantic_name)) {
    auto const digits = bytes_equal(operation.semantic_detail, "geometry_int32");
    if (inputs.size() != (digits ? 2u : 1u)) return false;
    return inputs[0].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           (!digits || inputs[1].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_INT32) &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
           operation.nullable ==
               (inputs[0].arguments[2] == 1 || (digits && inputs[1].arguments[2] == 1));
  }
  if (bytes_equal(operation.semantic_name, "spatial:make_valid")) {
    // The recorded reference exception-to-NULL case makes the result nullable;
    // an unsupported SDK repair returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED instead. See
    // cugeo-geometry/backends/cuda/contracts/makevalid.md.
    auto const text = bytes_equal(operation.semantic_detail, "geometry_text");
    if (inputs.size() != (text ? 2u : 1u)) return false;
    return inputs[0].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && operation.nullable == 1 &&
           (!text || (inputs[1].arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && inputs[1].arguments[2] == 0));
  }
  if (inputs.size() != function->arity) return false;
  auto type = [&](std::size_t index) { return inputs[index].arguments[1]; };
  auto nullable = [&](std::size_t index) { return inputs[index].arguments[2]; };
  std::uint64_t any_nullable = 0;
  for (auto const& input : inputs) any_nullable |= input.arguments[2] == 1 ? 1u : 0u;
  auto const name = std::string_view{function->name};
  auto const result = operation.logical_type;
  auto const result_nullable = static_cast<std::uint64_t>(operation.nullable);
  if (name == "spatial:make_point" || name == "spatial:make_envelope") {
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (type(i) != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) return false;
    }
    return result == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result_nullable == any_nullable;
  }
  if (name == "spatial:unary_union" || name == "spatial:centroid" || name == "spatial:envelope" ||
      name == "spatial:boundary") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           result_nullable == nullable(0);
  }
  if (name == "spatial:set_srid" || name == "spatial:transform" ||
      name == "spatial:collection_extract") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
           result == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result_nullable == any_nullable;
  }
  if (name == "spatial:npoints" || name == "spatial:srid") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
           result_nullable == nullable(0);
  }
  if (name == "spatial:geometry_type" || name == "spatial:st_geometry_type") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
           result_nullable == nullable(0);
  }
  if (name == "spatial:touches" || name == "spatial:equals") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           result == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  }
  if (name == "spatial:difference" || name == "spatial:union" ||
      name == "spatial:sym_difference") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           result == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result_nullable == any_nullable;
  }
  if (name == "core:floor") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && result == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
           result_nullable == nullable(0);
  }
  if (name == "core:to_text") {
    return (type(0) == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || type(0) == CUGEO_GEOMETRY_CUDF_TYPE_INT64) &&
           result == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && result_nullable == nullable(0);
  }
  if (name == "core:text_concat" || name == "core:replace") {
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (type(i) != CUGEO_GEOMETRY_CUDF_TYPE_TEXT) return false;
    }
    return result == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && result_nullable == any_nullable;
  }
  if (name == "core:extract" || name == "core:date_part") {
    return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && nullable(0) == 0 && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
           result == (name == "core:extract" ? CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC : CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) &&
           result_nullable == nullable(1);
  }
  // The box ordinates: NULL for an EMPTY operand, whatever its nullability.
  return type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && result == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && result_nullable == 1;
}

}
