// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_records.hpp"
#include "program_validation_functions.hpp"
#include "program_validation_support.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "date_trunc.hpp"
#include "exact_arithmetic_contract.hpp"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "read_binding_validation.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <memory_resource>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <vector>

namespace cugeo::geometry::cudf::detail::program_validation {

bool pair_policy_valid(cugeo_geometry_cudf_semantic_record const& domain,
                       cugeo_geometry_cudf_semantic_record const& policy) noexcept {
  bool left = domain.arguments[2] == 1;
  bool right = domain.arguments[3] == 1;
  switch (policy.tag) {
    case CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_SCALAR: return !left && !right;
    case CUGEO_GEOMETRY_CUDF_PAIR_POSITIONAL:
    case CUGEO_GEOMETRY_CUDF_PAIR_SINGLETON_BROADCAST:
    case CUGEO_GEOMETRY_CUDF_PAIR_EXTERNAL:
    case CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE: return left && right;
    case CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST:
      return (policy.arguments[0] == CUGEO_GEOMETRY_CUDF_SIDE_LEFT && !left && right) ||
             (policy.arguments[0] == CUGEO_GEOMETRY_CUDF_SIDE_RIGHT && left && !right);
    default: return false;
  }
}

bool capability_cross_valid(cugeo_geometry_cudf_program_operation const& operation,
                            cugeo_geometry_cudf_semantic_record const& capability) noexcept {
  auto domain = capability.arguments[0], ordering = capability.arguments[1];
  auto row = capability.arguments[2], nulls = capability.arguments[4];
  switch (operation.operation_kind) {
    case CUGEO_GEOMETRY_CUDF_OP_UNIT:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_UNIT && nulls == CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE;
    case CUGEO_GEOMETRY_CUDF_OP_READ:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE && nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    case CUGEO_GEOMETRY_CUDF_OP_PROJECT:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT && nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    case CUGEO_GEOMETRY_CUDF_OP_FILTER:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT && nulls == CUGEO_GEOMETRY_CUDF_NULL_FILTER_KEEPS_TRUE;
    case CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN && nulls == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED;
    case CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN &&
             capability.arguments[3] == CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE &&
             (nulls == CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY ||
              nulls == CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST);
    case CUGEO_GEOMETRY_CUDF_OP_AGGREGATE:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_GROUP && nulls == CUGEO_GEOMETRY_CUDF_NULL_GROUPS_TOGETHER;
    case CUGEO_GEOMETRY_CUDF_OP_SORT: case CUGEO_GEOMETRY_CUDF_OP_TOP_K:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT &&
             nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    case CUGEO_GEOMETRY_CUDF_OP_WINDOW:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT &&
             nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    case CUGEO_GEOMETRY_CUDF_OP_LIMIT:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT &&
             nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY;
    case CUGEO_GEOMETRY_CUDF_OP_SCALARIZE:
      return domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE &&
             nulls == CUGEO_GEOMETRY_CUDF_NULL_SCALARIZE_EMPTY_TO_NULL;
    case CUGEO_GEOMETRY_CUDF_OP_FIELD: case CUGEO_GEOMETRY_CUDF_OP_LITERAL: case CUGEO_GEOMETRY_CUDF_OP_PARAMETER:
    case CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL:
      return ((domain == CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
               row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE) ||
              (domain != CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR && ordering == CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT &&
               row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN)) &&
             (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL ||
              nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY);
    case CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION:
      return ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
             row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE && nulls == CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE;
    case CUGEO_GEOMETRY_CUDF_OP_RESULT:
      return (domain == CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && ordering == CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT &&
              row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT &&
              nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY) ||
             (domain == CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR && ordering == CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED &&
              row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE &&
              (nulls == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED ||
               nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY)) ||
             (domain >= CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS && domain <= CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR &&
              ordering == CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT &&
              row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN &&
              (nulls == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED ||
               nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY));
    default: return false;
  }
}

bool value_equal(cugeo_geometry_cudf_semantic_record const& left,
                 cugeo_geometry_cudf_semantic_record const& right) noexcept {
  return value_contract_equal(left, right);
}

namespace {

std::string_view text(cugeo_geometry_cudf_bytes bytes) noexcept {
  return {reinterpret_cast<char const*>(bytes.data), static_cast<std::size_t>(bytes.size)};
}

ExactType exact_type(std::uint64_t logical, std::uint64_t precision,
                     std::uint64_t scale) noexcept {
  if (logical != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) return {static_cast<std::uint32_t>(logical), 0, 0};
  return {CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, static_cast<std::int32_t>(std::min<std::uint64_t>(precision, 64)),
          static_cast<std::int32_t>(std::min<std::uint64_t>(scale, 64))};
}

// The value typing of an exact arithmetic call (exact_arithmetic_contract.hpp)
// as in the Rust validator (validate_exact.rs); nullopt for other overloads.
std::optional<bool> exact_call_types_valid(cugeo_geometry_cudf_program_operation const& operation,
                                           std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept {
  auto const detail = text(operation.semantic_detail);
  auto const nullable = static_cast<std::uint32_t>(
      std::any_of(inputs.begin(), inputs.end(),
                  [](auto const& input) { return input.arguments[2] == 1; }));
  auto const input = [&](std::size_t i) {
    return exact_type(inputs[i].arguments[1], inputs[i].arguments[5], inputs[i].arguments[6]);
  };
  auto const result =
      exact_type(operation.logical_type, static_cast<std::uint64_t>(operation.decimal_precision),
                 static_cast<std::uint64_t>(operation.decimal_scale));
  if (detail == "integer_to_decimal") {
    if (inputs.size() != 1 || text(operation.semantic_name) != "core:to_decimal") return false;
    auto const decimal = exact_integer_decimal(input(0).logical);
    return decimal.has_value() && *decimal == result && operation.nullable == nullable;
  }
  if (!exact_overload_detail(detail)) return std::nullopt;
  auto const op = exact_op(text(operation.semantic_name));
  if (!op.has_value() || inputs.size() != 2) return false;
  auto const overload = exact_overload(*op, input(0), input(1));
  return overload.has_value() && overload->detail == detail && overload->result == result &&
         operation.nullable == nullable;
}

}

bool call_value_types_valid(cugeo_geometry_cudf_program_operation const& operation,
                            std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept {
  if (auto const exact = exact_call_types_valid(operation, inputs)) return *exact;
  if (auto const function = function_value_types_valid(operation, inputs)) return *function;
  auto type = [&](std::size_t index) { return inputs[index].arguments[1]; };
  auto nullable = [&](std::size_t index) { return inputs[index].arguments[2]; };
  auto any_nullable = [&] {
    return std::any_of(inputs.begin(), inputs.end(), [](auto const& input) {
      return input.arguments[2] == 1;
    });
  };
  auto detail = operation.semantic_detail;
  bool valid = false;
  // COALESCE: every operand and the result share one value type (scale,
  // unit; the geometry facts are the capability contract's); the result is
  // NULL only where every operand is (as the Rust validator).
  if (bytes_equal(operation.semantic_name, "core:coalesce")) {
    auto const logical = operation.logical_type;
    bool family = false;
    if (bytes_equal(detail, "coalesce_float64")) family = logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    else if (bytes_equal(detail, "coalesce_geometry")) family = logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    else if (bytes_equal(detail, "coalesce_value"))
      family = logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN || logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
               logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 || logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
               logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
               logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE || logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP ||
               logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
    auto const geometry = logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    auto const same = [&](cugeo_geometry_cudf_semantic_record const& input) {
      return input.arguments[1] == logical &&
             (geometry ||
              (input.arguments[5] == static_cast<std::uint32_t>(operation.decimal_precision) &&
               input.arguments[6] == static_cast<std::uint32_t>(operation.decimal_scale) &&
               input.arguments[7] ==
                   (static_cast<std::uint64_t>(operation.timestamp_adjusted_to_utc) << 32u |
                    operation.time_unit)));
    };
    auto const all_nullable = std::all_of(inputs.begin(), inputs.end(), [](auto const& input) {
      return input.arguments[2] == 1;
    });
    return family && std::all_of(inputs.begin(), inputs.end(), same) &&
           operation.nullable == static_cast<std::uint32_t>(all_nullable);
  }
  // NULL-safe equality: the operands of one core:equal overload, never NULL
  // (as the Rust validator's equality_operand_types).
  if (bytes_equal(operation.semantic_name, "core:not_distinct")) {
    std::optional<std::uint64_t> family;
    if (bytes_equal(detail, "boolean")) family = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    else if (bytes_equal(detail, "int32")) family = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    else if (bytes_equal(detail, "int64")) family = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    else if (bytes_equal(detail, "float64")) family = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    else if (bytes_equal(detail, "text_binary")) family = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    else if (bytes_equal(detail, "decimal")) family = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
    else if (bytes_equal(detail, "numeric")) family = CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
    else if (bytes_equal(detail, "date")) family = CUGEO_GEOMETRY_CUDF_TYPE_DATE;
    else if (bytes_equal(detail, "timestamp")) family = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
    else if (bytes_equal(detail, "duration")) family = CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
    return family.has_value() && inputs.size() == 2 &&
           std::all_of(inputs.begin(), inputs.end(),
                       [&](auto const& input) {
                         return input.arguments[1] == *family ||
                                (*family == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC &&
                                 input.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
                       }) &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && operation.nullable == 0;
  }
  // Calendar arithmetic over days: a Date widened to a microsecond timestamp,
  // Date +/- Int32 days, and Date - Date as Int32 days.
  auto const calendar_name = bytes_equal(operation.semantic_name, "core:to_timestamp") ||
                             bytes_equal(operation.semantic_name, "core:add_days") ||
                             bytes_equal(operation.semantic_name, "core:subtract_days") ||
                             bytes_equal(operation.semantic_name, "core:subtract_date");
  if (calendar_name) {
    auto const strict = operation.nullable == static_cast<std::uint32_t>(any_nullable());
    if (bytes_equal(operation.semantic_name, "core:to_timestamp"))
      return bytes_equal(detail, "date") && inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
             operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
             operation.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND && strict;
    if (bytes_equal(operation.semantic_name, "core:subtract_date"))
      return bytes_equal(detail, "date_date") && inputs.size() == 2 &&
             type(0) == CUGEO_GEOMETRY_CUDF_TYPE_DATE && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_DATE &&
             operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && strict;
    return bytes_equal(detail, "date_int32") && inputs.size() == 2 &&
           type(0) == CUGEO_GEOMETRY_CUDF_TYPE_DATE && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DATE && strict;
  }
  // Typed comparisons (S2) come first, as in the Rust validator
  // (c_abi.rs validate_call_value_types): every operand is of the named
  // family; decimal scales and timestamp units may differ (exact comparison),
  // and a "numeric" operand is Decimal or Numeric. in_list compares its first operand with one or more list operands and
  // takes this branch for every overload except "boolean", so an in_list
  // whose overload names no value family (for example "interval", "" or
  // "geometry_geometry") is rejected rather than read as some other family.
  auto const list = bytes_equal(operation.semantic_name, "core:in_list");
  if (!bytes_equal(detail, "boolean") &&
      (list || bytes_equal(detail, "decimal") || bytes_equal(detail, "numeric") ||
       bytes_equal(detail, "date") || bytes_equal(detail, "timestamp") ||
       bytes_equal(detail, "duration") ||
       ((bytes_equal(detail, "int32") || bytes_equal(detail, "int64") ||
         bytes_equal(detail, "float64")) &&
        bytes_equal(operation.semantic_name, "core:less_equal")))) {
    std::optional<std::uint64_t> expected;
    if (bytes_equal(detail, "int32")) expected = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    else if (bytes_equal(detail, "int64")) expected = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    else if (bytes_equal(detail, "float64")) expected = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    else if (bytes_equal(detail, "text_binary")) expected = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    else if (bytes_equal(detail, "decimal")) expected = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
    else if (bytes_equal(detail, "numeric")) expected = CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
    else if (bytes_equal(detail, "date")) expected = CUGEO_GEOMETRY_CUDF_TYPE_DATE;
    else if (bytes_equal(detail, "timestamp")) expected = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
    else if (bytes_equal(detail, "duration")) expected = CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
    if (!expected.has_value()) return false;
    return (list ? inputs.size() >= 2 : inputs.size() == 2) &&
           std::all_of(inputs.begin(), inputs.end(),
                       [&](auto const& input) {
                         return input.arguments[1] == *expected ||
                                (*expected == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC &&
                                 input.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
                       }) &&
           (bytes_equal(operation.semantic_name, "core:equal") || list ||
            bytes_equal(operation.semantic_name, "core:less_than") ||
            bytes_equal(operation.semantic_name, "core:less_equal")) &&
           operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
           operation.nullable == static_cast<std::uint32_t>(any_nullable());
  }
  if (bytes_equal(detail, "geography_geography_float64") ||
      bytes_equal(detail, "geography_geography_float64_boolean")) {
    auto const mode = bytes_equal(detail, "geography_geography_float64_boolean");
    valid = bytes_equal(operation.semantic_name, "spatial:dwithin") &&
            inputs.size() == (mode ? 4 : 3) && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY && type(2) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            (!mode || type(3) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            operation.nullable == static_cast<std::uint32_t>(any_nullable());
  }
  else if (bytes_equal(detail, "geography_geography") || bytes_equal(detail, "geography_geography_boolean")) {
    auto const mode = bytes_equal(detail, "geography_geography_boolean");
    valid = bytes_equal(operation.semantic_name, "spatial:distance") && inputs.size() == (mode ? 3 : 2) &&
            type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
            (!mode || type(2) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && operation.nullable == 1;
  }
  else if (bytes_equal(detail, "geometry_geometry")) {
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            (bytes_equal(operation.semantic_name, "spatial:distance")
               ? operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && operation.nullable == 1
             : bytes_equal(operation.semantic_name, "spatial:intersection")
               ? operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                     operation.nullable == static_cast<std::uint32_t>(any_nullable())
               : operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
                     operation.nullable == static_cast<std::uint32_t>(any_nullable()));
  }
  else if (bytes_equal(detail, "geometry_geometry_float64"))
    valid = inputs.size() == 3 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && type(2) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            operation.nullable == static_cast<std::uint32_t>(any_nullable());
  else if (bytes_equal(detail, "boolean"))
    valid = (inputs.size() == 1 || inputs.size() == 2) && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            (inputs.size() == 1 || type(1) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            operation.nullable == static_cast<std::uint32_t>(any_nullable());
  else if (bytes_equal(detail, "typed_value"))
    valid = inputs.size() == 1 && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  else if (bytes_equal(detail, "int32") || bytes_equal(detail, "int64") ||
           bytes_equal(detail, "float64") || bytes_equal(detail, "text_binary")) {
    auto expected = bytes_equal(detail, "int32") ? CUGEO_GEOMETRY_CUDF_TYPE_INT32
                    : bytes_equal(detail, "int64") ? CUGEO_GEOMETRY_CUDF_TYPE_INT64
                    : bytes_equal(detail, "float64") ? CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                    : CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    auto const boolean_result = bytes_equal(operation.semantic_name, "core:equal") ||
                                bytes_equal(operation.semantic_name, "core:less_than");
    auto const float_result = bytes_equal(operation.semantic_name, "core:multiply") ||
                              bytes_equal(operation.semantic_name, "core:add") ||
                              bytes_equal(operation.semantic_name, "core:subtract");
    valid = inputs.size() == 2 && type(0) == expected && type(1) == expected &&
            ((boolean_result && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) ||
             (bytes_equal(detail, "float64") && float_result &&
              operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)) &&
            operation.nullable == static_cast<std::uint32_t>(any_nullable());
  } else if (bytes_equal(detail, "integer_to_numeric"))
    valid = inputs.size() == 1 &&
            (type(0) == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || type(0) == CUGEO_GEOMETRY_CUDF_TYPE_INT64) &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC && operation.nullable == nullable(0);
  else if (bytes_equal(detail, "decimal_to_numeric"))
    valid = inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC && operation.nullable == nullable(0);
  else if (bytes_equal(detail, "integer_to_int64"))
    valid = inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  else if (bytes_equal(detail, "numeric_to_float64"))
    valid = inputs.size() == 1 &&
            ((type(0) >= CUGEO_GEOMETRY_CUDF_TYPE_INT32 && type(0) <= CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) ||
             type(0) == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL || type(0) == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.nullable == nullable(0);
  else if (bytes_equal(detail, "point_point"))
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  else if (bytes_equal(detail, "geometry"))
    valid = inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.logical_type ==
                (bytes_equal(operation.semantic_name, "spatial:is_empty")
                     ? CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                     : CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) &&
            operation.nullable == nullable(0);
  else if (bytes_equal(detail, "planar_geometry"))
    valid = inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            bytes_equal(operation.semantic_name, "spatial:convex_hull") &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.nullable == nullable(0);
  else if (bytes_equal(detail, "float64_nonzero_literal") ||
           bytes_equal(detail, "float64_nullif_zero") || bytes_equal(detail, "float64_checked"))
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.nullable == static_cast<std::uint32_t>(any_nullable());
  else if (bytes_equal(detail, "float64_equality"))
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.nullable == 1;
  else if (bytes_equal(detail, "searched_float64"))
    valid = inputs.size() == 3 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && type(2) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.nullable == static_cast<std::uint32_t>(nullable(1) == 1 ||
                                                              nullable(2) == 1);
  else if (bytes_equal(detail, "searched_float64_guarded_nonnull"))
    valid = inputs.size() == 3 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && type(2) == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            operation.nullable == 0 && nullable(0) == 0 && nullable(1) == 0 &&
            nullable(2) == 1;
  else if (bytes_equal(detail, "searched_value")) {
    // Both arms and the result share one value type (scale, unit).
    auto const same = [&](std::size_t index) {
      return inputs[index].arguments[1] == operation.logical_type &&
             inputs[index].arguments[5] ==
                 static_cast<std::uint32_t>(operation.decimal_precision) &&
             inputs[index].arguments[6] == static_cast<std::uint32_t>(operation.decimal_scale) &&
             inputs[index].arguments[7] ==
                 (static_cast<std::uint64_t>(operation.timestamp_adjusted_to_utc) << 32u |
                  operation.time_unit);
    };
    auto const logical = operation.logical_type;
    valid = inputs.size() == 3 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            (logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN || logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ||
             logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 || logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
             logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
             logical == CUGEO_GEOMETRY_CUDF_TYPE_DATE || logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP ||
             logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) &&
            same(1) && same(2) &&
            operation.nullable == static_cast<std::uint32_t>(nullable(1) == 1 ||
                                                              nullable(2) == 1);
  } else if (bytes_equal(detail, "binary_wkb_srid_literal"))
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && nullable(1) == 0 &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.nullable == nullable(0);
  else if (bytes_equal(detail, "searched_geometry"))
    // Geometry arms; the arm facts and the result's geometry type are the
    // capability contract's (case_geometry_type).
    valid = inputs.size() == 3 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && type(2) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.nullable == static_cast<std::uint32_t>(nullable(1) == 1 ||
                                                              nullable(2) == 1);
  else if (bytes_equal(detail, "binary_wkb"))
    valid = inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.nullable == nullable(0);
  else if (bytes_equal(detail, "timestamp_timestamp"))
    // Units may differ: the difference is taken in microseconds.
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
            type(1) == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION &&
            operation.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  else if (bytes_equal(detail, "point_geometry"))
    valid = inputs.size() == 1 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && operation.nullable == 1;
  else if (bytes_equal(detail, "text_timestamp"))
    valid = inputs.size() == 2 && type(0) == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
            inputs[0].arguments[2] == 0 && type(1) == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
            operation.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND &&
            operation.nullable == inputs[1].arguments[2];
  if (!valid) return false;
  return true;  // null behavior is checked against capability by the caller.
}

bool call_arity_valid(cugeo_geometry_cudf_bytes name, std::uint64_t arity) noexcept {
  if (bytes_equal(name, "spatial:geom_from_wkb")) return arity == 1 || arity == 2;
  if (bytes_equal(name, "spatial:distance")) return arity == 2 || arity == 3;
  if (auto const function = function_arity_valid(name, arity)) return *function;
  if (bytes_equal(name, "spatial:dwithin")) return arity == 3 || arity == 4;
  if (bytes_equal(name, "spatial:intersects") || bytes_equal(name, "spatial:contains") ||
      bytes_equal(name, "spatial:within") || bytes_equal(name, "spatial:covers") ||
      bytes_equal(name, "spatial:covered_by") || bytes_equal(name, "spatial:distance") ||
      bytes_equal(name, "spatial:make_line") || bytes_equal(name, "spatial:intersection") ||
      bytes_equal(name, "core:divide") || bytes_equal(name, "core:modulo") ||
      bytes_equal(name, "core:multiply") ||
      bytes_equal(name, "core:null_if") ||
      bytes_equal(name, "core:date_trunc") || bytes_equal(name, "core:and") ||
      bytes_equal(name, "core:or") || bytes_equal(name, "core:equal") ||
      bytes_equal(name, "core:not_distinct") || bytes_equal(name, "core:less_than") || bytes_equal(name, "core:less_equal") ||
      bytes_equal(name, "core:add") ||
      bytes_equal(name, "core:subtract")) {
    return arity == 2;
  }
  if (bytes_equal(name, "core:not") || bytes_equal(name, "core:is_null") ||
      bytes_equal(name, "core:to_int64") || bytes_equal(name, "core:to_float64") ||
      bytes_equal(name, "core:to_numeric") || bytes_equal(name, "core:to_decimal") ||
      bytes_equal(name, "spatial:geom_from_wkb") || bytes_equal(name, "spatial:x") ||
      bytes_equal(name, "spatial:y") || bytes_equal(name, "spatial:length") || bytes_equal(name, "spatial:perimeter") ||
      bytes_equal(name, "spatial:area") || bytes_equal(name, "spatial:is_empty") ||
      bytes_equal(name, "spatial:convex_hull")) {
    return arity == 1;
  }
  if (bytes_equal(name, "core:case_when")) return arity == 3;
  if (bytes_equal(name, "core:in_list") || bytes_equal(name, "core:coalesce")) return arity >= 2;
  if (bytes_equal(name, "core:subtract_timestamp") || bytes_equal(name, "core:add_days") ||
      bytes_equal(name, "core:subtract_days") || bytes_equal(name, "core:subtract_date"))
    return arity == 2;
  if (bytes_equal(name, "core:to_timestamp")) return arity == 1;
  return false;
}

void validate_operation_semantic(cugeo_geometry_cudf_program_operation const& operation) {
  std::uint32_t expected = CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE;
  if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL) expected = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER) expected = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
  if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL) expected = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
  if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ) expected = CUGEO_GEOMETRY_CUDF_SEMANTIC_READ;
  if (operation.semantic_kind != expected) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "operation semantic kind");
  }
  validate_logical_type_metadata(
      operation.logical_type, operation.decimal_precision,
      operation.decimal_scale, operation.time_unit,
      operation.timestamp_adjusted_to_utc, operation.type_digest,
      operation.nullable,
      expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE || expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_READ,
      "operation logical type metadata");
  // S2 literals add exact Decimal coefficients of any precision, Timestamp
  // and Duration counts of their declared unit, and Date day counts (signed
  // 32-bit range), all as signed 64-bit value_bits, and a NULL Binary.
  if ((expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL || expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER) &&
      !enum_between(operation.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_TEXT) &&
      !(expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL &&
        (spatial_logical_type(operation.logical_type) ||
         operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
         operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP ||
         operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION ||
         operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DATE ||
         (operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY && operation.value_valid == 0)))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "scalar logical type");
  }
  if (expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL &&
      !enum_between(operation.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_DATE)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "scalar logical type");
  }
  if (expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE) {
    if (operation.logical_type != 0 || operation.nullable != 0 ||
        operation.value_valid != 0 || operation.value_bits != 0 ||
        !bytes_empty(operation.semantic_name) || !bytes_empty(operation.semantic_detail)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "empty operation semantic payload");
    }
  } else if (expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_READ) {
    if (operation.logical_type != 0 || operation.nullable != 0 ||
        operation.value_valid != 0 || operation.value_bits != 0 ||
        bytes_empty(operation.semantic_name) || !bytes_empty(operation.semantic_detail)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "read semantic payload");
    }
  } else if (expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER) {
    if (operation.value_valid != 0 || operation.value_bits != 0 ||
        bytes_empty(operation.semantic_name) || !bytes_empty(operation.semantic_detail)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "parameter semantic payload");
    }
  } else if (expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL) {
    bool name = bytes_equal(operation.semantic_name, "spatial:intersects") ||
                bytes_equal(operation.semantic_name, "spatial:contains") ||
                bytes_equal(operation.semantic_name, "spatial:within") ||
                bytes_equal(operation.semantic_name, "spatial:covers") ||
                bytes_equal(operation.semantic_name, "spatial:covered_by") ||
                bytes_equal(operation.semantic_name, "spatial:dwithin") ||
                bytes_equal(operation.semantic_name, "spatial:distance") ||
                bytes_equal(operation.semantic_name, "spatial:x") ||
                bytes_equal(operation.semantic_name, "spatial:y") ||
                bytes_equal(operation.semantic_name, "spatial:make_line") ||
                bytes_equal(operation.semantic_name, "spatial:length") ||
                bytes_equal(operation.semantic_name, "spatial:perimeter") ||
                bytes_equal(operation.semantic_name, "spatial:intersection") ||
                bytes_equal(operation.semantic_name, "spatial:convex_hull") ||
                bytes_equal(operation.semantic_name, "spatial:area") ||
                bytes_equal(operation.semantic_name, "spatial:is_empty") ||
                bytes_equal(operation.semantic_name, "core:and") ||
                bytes_equal(operation.semantic_name, "core:or") ||
                bytes_equal(operation.semantic_name, "core:not") ||
                bytes_equal(operation.semantic_name, "core:equal") ||
                bytes_equal(operation.semantic_name, "core:not_distinct") ||
                bytes_equal(operation.semantic_name, "core:is_null") ||
                bytes_equal(operation.semantic_name, "core:to_int64") ||
                bytes_equal(operation.semantic_name, "core:to_float64") ||
                bytes_equal(operation.semantic_name, "core:divide") ||
                bytes_equal(operation.semantic_name, "core:modulo") ||
                bytes_equal(operation.semantic_name, "core:multiply") ||
                bytes_equal(operation.semantic_name, "core:to_numeric") ||
                bytes_equal(operation.semantic_name, "core:to_decimal") ||
                bytes_equal(operation.semantic_name, "core:null_if") ||
                bytes_equal(operation.semantic_name, "core:less_than") ||
                bytes_equal(operation.semantic_name, "core:less_equal") ||
                bytes_equal(operation.semantic_name, "core:in_list") ||
                bytes_equal(operation.semantic_name, "core:add") ||
                bytes_equal(operation.semantic_name, "core:subtract") ||
                bytes_equal(operation.semantic_name, "core:case_when") ||
                bytes_equal(operation.semantic_name, "core:coalesce") ||
                bytes_equal(operation.semantic_name, "core:subtract_timestamp") ||
                bytes_equal(operation.semantic_name, "core:to_timestamp") ||
                bytes_equal(operation.semantic_name, "core:add_days") ||
                bytes_equal(operation.semantic_name, "core:subtract_days") ||
                bytes_equal(operation.semantic_name, "core:subtract_date") ||
                bytes_equal(operation.semantic_name, "core:date_trunc") ||
                bytes_equal(operation.semantic_name, "spatial:geom_from_wkb") ||
                function_overload_valid(operation.semantic_name, operation.semantic_detail)
                    .has_value();
    bool overload = false;
    if (bytes_equal(operation.semantic_name, "spatial:dwithin"))
      overload = bytes_equal(operation.semantic_detail, "geometry_geometry_float64") ||
                 bytes_equal(operation.semantic_detail, "geography_geography_float64") ||
                 bytes_equal(operation.semantic_detail, "geography_geography_float64_boolean");
    if (bytes_equal(operation.semantic_name, "core:subtract_timestamp"))
      overload = bytes_equal(operation.semantic_detail, "timestamp_timestamp");
    else if (bytes_equal(operation.semantic_name, "core:date_trunc"))
      overload = bytes_equal(operation.semantic_detail, "text_timestamp");
    else if (bytes_equal(operation.semantic_name, "core:to_timestamp"))
      overload = bytes_equal(operation.semantic_detail, "date");
    else if (bytes_equal(operation.semantic_name, "core:add_days") ||
             bytes_equal(operation.semantic_name, "core:subtract_days"))
      overload = bytes_equal(operation.semantic_detail, "date_int32");
    else if (bytes_equal(operation.semantic_name, "core:subtract_date"))
      overload = bytes_equal(operation.semantic_detail, "date_date");
    else if (bytes_equal(operation.semantic_name, "spatial:distance"))
      overload = bytes_equal(operation.semantic_detail, "geometry_geometry") ||
                 bytes_equal(operation.semantic_detail, "geography_geography") ||
                 bytes_equal(operation.semantic_detail, "geography_geography_boolean");
    else if (bytes_equal(operation.semantic_name, "spatial:make_line"))
      overload = bytes_equal(operation.semantic_detail, "point_point");
    else if (bytes_equal(operation.semantic_name, "spatial:length") ||
                bytes_equal(operation.semantic_name, "spatial:perimeter") ||
             bytes_equal(operation.semantic_name, "spatial:area") ||
             bytes_equal(operation.semantic_name, "spatial:is_empty"))
      overload = bytes_equal(operation.semantic_detail, "geometry");
    else if (bytes_equal(operation.semantic_name, "spatial:convex_hull"))
      overload = bytes_equal(operation.semantic_detail, "planar_geometry");
    else if (bytes_equal(operation.semantic_name, "spatial:x") ||
             bytes_equal(operation.semantic_name, "spatial:y"))
      overload = bytes_equal(operation.semantic_detail, "point_geometry");
    else if (bytes_equal(operation.semantic_name, "spatial:intersects") ||
             bytes_equal(operation.semantic_name, "spatial:contains") ||
             bytes_equal(operation.semantic_name, "spatial:within") ||
             bytes_equal(operation.semantic_name, "spatial:covers") ||
             bytes_equal(operation.semantic_name, "spatial:covered_by") ||
             bytes_equal(operation.semantic_name, "spatial:intersection"))
      overload = bytes_equal(operation.semantic_detail, "geometry_geometry");
    else if (bytes_equal(operation.semantic_name, "core:and") ||
             bytes_equal(operation.semantic_name, "core:or") ||
             bytes_equal(operation.semantic_name, "core:not"))
      overload = bytes_equal(operation.semantic_detail, "boolean");
    else if (bytes_equal(operation.semantic_name, "core:equal") ||
             bytes_equal(operation.semantic_name, "core:not_distinct") ||
             bytes_equal(operation.semantic_name, "core:in_list"))
      overload = bytes_equal(operation.semantic_detail, "boolean") ||
                 bytes_equal(operation.semantic_detail, "int32") ||
                 bytes_equal(operation.semantic_detail, "int64") ||
                 bytes_equal(operation.semantic_detail, "float64") ||
                 bytes_equal(operation.semantic_detail, "text_binary") ||
                 bytes_equal(operation.semantic_detail, "decimal") ||
                 bytes_equal(operation.semantic_detail, "numeric") ||
                 bytes_equal(operation.semantic_detail, "date") ||
                 bytes_equal(operation.semantic_detail, "timestamp") ||
                 bytes_equal(operation.semantic_detail, "duration");
    else if (bytes_equal(operation.semantic_name, "core:less_than") ||
             bytes_equal(operation.semantic_name, "core:less_equal"))
      // Total orders only: no Boolean or text ordering in this profile.
      overload = bytes_equal(operation.semantic_detail, "int32") ||
                 bytes_equal(operation.semantic_detail, "int64") ||
                 bytes_equal(operation.semantic_detail, "float64") ||
                 bytes_equal(operation.semantic_detail, "decimal") ||
                 bytes_equal(operation.semantic_detail, "numeric") ||
                 bytes_equal(operation.semantic_detail, "date") ||
                 bytes_equal(operation.semantic_detail, "timestamp") ||
                 bytes_equal(operation.semantic_detail, "duration");
    else if (bytes_equal(operation.semantic_name, "core:add") ||
             bytes_equal(operation.semantic_name, "core:subtract") ||
             bytes_equal(operation.semantic_name, "core:multiply"))
      overload = bytes_equal(operation.semantic_detail, "float64") ||
                 exact_overload_detail(text(operation.semantic_detail));
    else if (bytes_equal(operation.semantic_name, "core:modulo"))
      overload = exact_overload_detail(text(operation.semantic_detail));
    else if (bytes_equal(operation.semantic_name, "core:to_decimal"))
      overload = bytes_equal(operation.semantic_detail, "integer_to_decimal");
    else if (bytes_equal(operation.semantic_name, "core:is_null"))
      overload = bytes_equal(operation.semantic_detail, "typed_value");
    else if (bytes_equal(operation.semantic_name, "core:to_int64"))
      overload = bytes_equal(operation.semantic_detail, "integer_to_int64");
    else if (bytes_equal(operation.semantic_name, "core:to_float64"))
      overload = bytes_equal(operation.semantic_detail, "numeric_to_float64");
    else if (bytes_equal(operation.semantic_name, "core:divide"))
      overload = bytes_equal(operation.semantic_detail, "float64_nonzero_literal") ||
                 bytes_equal(operation.semantic_detail, "float64_nullif_zero") ||
                 bytes_equal(operation.semantic_detail, "float64_checked") ||
                 (exact_overload_detail(text(operation.semantic_detail)) &&
                  !bytes_equal(operation.semantic_detail, "decimal_decimal"));
    else if (bytes_equal(operation.semantic_name, "core:to_numeric"))
      overload = bytes_equal(operation.semantic_detail, "integer_to_numeric") ||
                 bytes_equal(operation.semantic_detail, "decimal_to_numeric");
    else if (bytes_equal(operation.semantic_name, "core:null_if"))
      overload = bytes_equal(operation.semantic_detail, "float64_equality");
    else if (bytes_equal(operation.semantic_name, "core:case_when"))
      overload = bytes_equal(operation.semantic_detail, "searched_float64") ||
                 bytes_equal(operation.semantic_detail,
                             "searched_float64_guarded_nonnull") ||
                 bytes_equal(operation.semantic_detail, "searched_value") ||
                 bytes_equal(operation.semantic_detail, "searched_geometry");
    else if (bytes_equal(operation.semantic_name, "core:coalesce"))
      overload = bytes_equal(operation.semantic_detail, "coalesce_float64") ||
                 bytes_equal(operation.semantic_detail, "coalesce_value") ||
                 bytes_equal(operation.semantic_detail, "coalesce_geometry");
    else if (bytes_equal(operation.semantic_name, "spatial:geom_from_wkb"))
      overload = bytes_equal(operation.semantic_detail, "binary_wkb") ||
                 bytes_equal(operation.semantic_detail, "binary_wkb_srid_literal");
    else if (auto const function =
                 function_overload_valid(operation.semantic_name, operation.semantic_detail))
      overload = *function;
    if (!name || !overload || !call_arity_valid(operation.semantic_name, operation.input0) ||
        bytes_empty(operation.semantic_detail) || operation.value_valid != 0 ||
        operation.value_bits != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "call semantic payload");
    }
  } else if (expected == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL) {
    if (operation.value_valid == 0) {
      if (operation.nullable == 0 || operation.value_bits != 0 ||
          !bytes_empty(operation.semantic_name) || !bytes_empty(operation.semantic_detail)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "null literal payload");
      }
      return;
    }
    if (operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "non-NULL Geography literal representation");
    }
    if (operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
      auto const contract = parse_geometry_wkt_literal(operation.semantic_name);
      auto const digest = contract.has_value()
                            ? geometry_wkt_literal_type_digest(contract->family_mask)
                            : std::nullopt;
      if (operation.nullable != 0 || operation.value_bits != 0 ||
          !contract.has_value() || contract->axes != CUGEO_GEOMETRY_CUDF_AXES_XY ||
          contract->srid != 0 ||
          !geometry_wkt_literal_detail_matches(
              operation.semantic_detail, contract->family_mask) ||
          !digest.has_value() || !digest_equal(*digest, operation.type_digest)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                          "GeometryWkt literal representation");
      }
      return;
    }
    bool representation_valid = bytes_empty(operation.semantic_detail) &&
                                ((operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                                  operation.value_bits == 0) ||
                                 (operation.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
                                  bytes_empty(operation.semantic_name))) &&
                                (operation.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
                                 operation.value_bits <= 1) &&
                                ((operation.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
                                  operation.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_DATE) ||
                                 operation.value_bits <= 0x7fffffffu ||
                                 operation.value_bits >= 0xffffffff80000000ull);
    if (!representation_valid) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "literal representation");
    }
  }
}

}
