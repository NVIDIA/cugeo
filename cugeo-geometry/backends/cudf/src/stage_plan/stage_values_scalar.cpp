// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_failure.hpp"
#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "date_trunc.hpp"
#include "date_trunc_kernels.hpp"
#include "geometry_literal_contract.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_arithmetic.hpp"
#include "stage_plan/stage_call_contracts.hpp"
#include "stage_plan/stage_exact_arithmetic.hpp"
#include "stage_plan/stage_kernels.hpp"
#include "stage_plan/stage_exact_numeric.hpp"
#include "stage_plan/stage_numeric_keys.hpp"
#include "timestamp_subtract_kernels.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

// --- comparisons -----------------------------------------------------------

// A comparison operand normalized so that libcudf's comparison is the SQL one.
struct Operand final {
  ::cudf::column_view view;
  std::shared_ptr<::cudf::column> keep;
  std::shared_ptr<::cudf::scalar> scalar;
  bool is_scalar{};
  // A microsecond literal or scalar with a sub-millisecond part, compared
  // for equality at milliseconds: it equals no millisecond value.
  bool unmatchable{};
  // A microsecond column compared for equality at milliseconds: BOOL8, no
  // NULLs, FALSE where the row's value has a sub-millisecond part (so it
  // equals no millisecond value) and TRUE elsewhere, NULL rows included.
  std::shared_ptr<::cudf::column> matchable;
};

// The unit a comparison of two Timestamp or Duration operands compares in:
// milliseconds when either is in milliseconds, else microseconds. Nothing is
// ever widened to microseconds, so no comparison raises: a microsecond
// operand of a millisecond comparison is folded (TimeFold).
std::uint32_t comparison_unit(ValueType const& a, ValueType const& b) {
  auto const temporal = [](ValueType const& type) {
    return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  };
  if (!temporal(a) || !temporal(b)) return CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  return a.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND || b.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
             ? CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
             : CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
}

// How a microsecond Timestamp or Duration operand of a millisecond
// comparison becomes milliseconds, per row, so that the outcome is the
// microsecond one: v < u is v < ceil(u), v <= u is v <= floor(u), u < v is
// floor(u) < v, u <= v is ceil(u) <= v, and equality is exact (a value with
// a sub-millisecond part equals no millisecond value). kMicros: the
// comparison is in microseconds and the operand is unchanged.
enum class TimeFold : std::int32_t { kMicros, kFloor, kCeil, kExact };

constexpr std::int64_t floor_millis(std::int64_t micros) noexcept {
  auto const quotient = micros / 1000;
  return micros % 1000 < 0 ? quotient - 1 : quotient;
}

// `coefficient` (at `from` scale) rescaled to `to` >= `from`, exactly. A
// coefficient that leaves Decimal128 is CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, never a
// wrap (e.g. a Decimal(38,0) SUM compared with a high-scale literal);
// PostgreSQL compares such values.
__int128_t rescale_decimal(__int128_t coefficient, std::int32_t from, std::int32_t to) {
  for (; from < to; ++from) {
    if (__builtin_mul_overflow(coefficient, __int128_t{10}, &coefficient)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
                        "numeric comparison operand needs more than 38 digits at the common scale");
    }
  }
  return coefficient;
}

// The column counterpart: libcudf's decimal cast wraps, so the extreme
// coefficients are range-checked first.
void require_decimal_rescalable(Env& env, ::cudf::column_view values, std::int32_t from,
                                std::int32_t to) {
  if (from >= to || values.size() == values.null_count()) return;
  auto const [low, high] = ::cudf::minmax(values, env.stream, env.mr);
  auto coefficient = [&](::cudf::scalar const& value) -> __int128_t {
    switch (values.type().id()) {
      case ::cudf::type_id::DECIMAL32:
        return static_cast<::cudf::fixed_point_scalar<numeric::decimal32> const&>(value)
            .value(env.stream);
      case ::cudf::type_id::DECIMAL64:
        return static_cast<::cudf::fixed_point_scalar<numeric::decimal64> const&>(value)
            .value(env.stream);
      case ::cudf::type_id::DECIMAL128:
        return static_cast<::cudf::fixed_point_scalar<numeric::decimal128> const&>(value)
            .value(env.stream);
      default:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "decimal comparison operand type");
    }
  };
  (void)rescale_decimal(coefficient(*low), from, to);
  (void)rescale_decimal(coefficient(*high), from, to);
}

// A literal operand normalized as comparison_operand does (a Timestamp or
// Duration literal as `fold` says), from the literal's host bits (no
// readback), built once per execution.
std::optional<Operand> literal_operand(Env& env, std::size_t index, std::int32_t decimal_scale,
                                       TimeFold fold) {
  auto const& expression = env.plan.expressions()[index];
  if (expression.kind != ExprKind::kLiteral) return std::nullopt;
  auto const& type = expression.type;
  auto const family = type.logical;
  if (family != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && family != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
      family != CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP && family != CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
    return std::nullopt;
  }
  auto const& op = env.plan.operation(expression.op_index);
  auto const valid = op.value_valid != 0;
  auto const bits = static_cast<std::int64_t>(op.value_bits);
  auto const temporal = family == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP || family == CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  if (temporal && fold == TimeFold::kMicros && type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "millisecond operand of a microsecond comparison");
  }
  auto const to_millis = temporal && fold != TimeFold::kMicros &&
                         type.unit != CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND && valid;
  Operand result;
  result.is_scalar = true;
  result.unmatchable = to_millis && fold == TimeFold::kExact && bits % 1000 != 0;
  auto& cached =
      env.literal_operands[{index, temporal ? static_cast<std::int32_t>(fold) : decimal_scale}];
  if (cached == nullptr) {
    switch (family) {
      case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
        cached = std::make_shared<::cudf::numeric_scalar<std::int64_t>>(
            float64_total_order_key(std::bit_cast<double>(op.value_bits)), valid, env.stream,
            env.mr);
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: {
        __int128_t coefficient = bits;
        if (valid) coefficient = rescale_decimal(coefficient, type.scale, decimal_scale);
        cached = std::make_shared<::cudf::fixed_point_scalar<numeric::decimal128>>(
            coefficient, numeric::scale_type{-decimal_scale}, valid, env.stream, env.mr);
        break;
      }
      default: {
        auto count = bits;
        if (to_millis) {
          count = floor_millis(bits);
          if (fold == TimeFold::kCeil && bits % 1000 != 0) ++count;
        }
        cached = std::make_shared<::cudf::numeric_scalar<std::int64_t>>(count, valid, env.stream,
                                                                      env.mr);
        break;
      }
    }
    env.scalar_validity[cached.get()] = valid;
  }
  result.scalar = cached;
  return result;
}

// A microsecond Timestamp or Duration column as millisecond counts (INT64,
// its NULL rows) and, with `remainder`, each value's sub-millisecond part
// (INT64, 0 to 999; 0 on a NULL row, which `remainder_nulls` marks NULL).
struct MillisSplit final {
  ColumnPtr millis;
  ColumnPtr remainder;
};

MillisSplit millis_split(Env& env, ::cudf::column_view micros, MillisFold fold, bool remainder,
                         bool remainder_nulls) {
  auto const rows = micros.size();
  auto make = [&](bool nulls) {
    auto column = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT64}, rows,
                                                ::cudf::mask_state::UNALLOCATED, env.stream,
                                                env.mr);
    if (nulls && micros.nullable()) {
      column->set_null_mask(::cudf::copy_bitmask(micros, env.stream, env.mr),
                            micros.null_count());
    }
    return ColumnPtr(column.release());
  };
  MillisSplit split;
  split.millis = make(true);
  if (remainder) split.remainder = make(remainder_nulls);
  require(launch_micros_to_millis(
              micros.data<std::int64_t>(), micros.null_mask(), micros.offset(),
              static_cast<std::uint64_t>(rows), fold,
              split.millis->mutable_view().head<std::int64_t>(),
              remainder ? split.remainder->mutable_view().head<std::int64_t>() : nullptr,
              reinterpret_cast<CUstream>(env.stream.get())),
          "millisecond fold");
  return split;
}

// Normalizes one operand of the named family to the common comparison type:
// Float64 -> total-order INT64 keys; Decimal -> DECIMAL128 at `decimal_scale`;
// Timestamp/Duration -> counts of the comparison's unit (a microsecond
// operand of a millisecond comparison folded as `fold` says); others
// unchanged.
Operand comparison_operand(Env& env, Column const& column, ValueType const& type,
                           std::int32_t decimal_scale, TimeFold fold, ::cudf::size_type rows) {
  auto const to_millis = fold != TimeFold::kMicros && type.unit != CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  Operand result;
  if (column.kind == Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry comparison operand");
  }
  auto const family = type.logical;
  if (column.kind == Column::Kind::kScalar) {
    result.is_scalar = true;
    auto const& scalar = *column.scalar;
    auto const known = env.known_validity(scalar);
    auto const valid = known.has_value() ? *known : scalar.is_valid(env.stream);
    switch (family) {
      case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: {
        auto const value =
            static_cast<::cudf::numeric_scalar<double> const&>(scalar).value(env.stream);
        result.scalar = std::make_shared<::cudf::numeric_scalar<std::int64_t>>(
            float64_total_order_key(value), valid, env.stream, env.mr);
        return result;
      }
      case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: {
        __int128_t coefficient{};
        std::int32_t scale = type.scale;
        if (type.precision <= 18) {
          coefficient = static_cast<::cudf::fixed_point_scalar<numeric::decimal64> const&>(
                            scalar)
                            .value(env.stream);
        } else {
          coefficient = static_cast<::cudf::fixed_point_scalar<numeric::decimal128> const&>(
                            scalar)
                            .value(env.stream);
        }
        if (valid) coefficient = rescale_decimal(coefficient, scale, decimal_scale);
        result.scalar = std::make_shared<::cudf::fixed_point_scalar<numeric::decimal128>>(
            coefficient, numeric::scale_type{-decimal_scale}, valid, env.stream,
            env.mr);
        return result;
      }
      case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      case CUGEO_GEOMETRY_CUDF_TYPE_DURATION: {
        std::int64_t count{};
        if (family == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP) {
          count = type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
                      ? static_cast<::cudf::timestamp_scalar<::cudf::timestamp_ms> const&>(
                            scalar)
                            .value(env.stream)
                            .time_since_epoch()
                            .count()
                      : static_cast<::cudf::timestamp_scalar<::cudf::timestamp_us> const&>(
                            scalar)
                            .value(env.stream)
                            .time_since_epoch()
                            .count();
        } else {
          count = type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
                      ? static_cast<::cudf::duration_scalar<::cudf::duration_ms> const&>(
                            scalar)
                            .value(env.stream)
                            .count()
                      : static_cast<::cudf::duration_scalar<::cudf::duration_us> const&>(
                            scalar)
                            .value(env.stream)
                            .count();
        }
        if (to_millis && valid) {
          result.unmatchable = fold == TimeFold::kExact && count % 1000 != 0;
          auto const rounded_up = fold == TimeFold::kCeil && count % 1000 != 0;
          count = floor_millis(count) + (rounded_up ? 1 : 0);
        }
        result.scalar = std::make_shared<::cudf::numeric_scalar<std::int64_t>>(
            count, valid, env.stream, env.mr);
        return result;
      }
      default:
        // Other value types compare directly.
        result.scalar = column.scalar;
        return result;
    }
  }
  auto view = column.view;
  switch (family) {
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: {
      std::shared_ptr<::cudf::column> base_keep;
      auto const base = zero_offset(env, view, base_keep);
      auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64},
                                            base.size(),
                                            ::cudf::mask_state::UNALLOCATED,
                                            env.stream, env.mr);
      require(launch_float64_total_order_keys(
                  base.head<double>(), keys->mutable_view().head<std::int64_t>(),
                  static_cast<std::uint64_t>(base.size()),
                  reinterpret_cast<CUstream>(env.stream.get())),
              "Float64 total-order keys");
      if (base.nullable()) {
        keys->set_null_mask(::cudf::copy_bitmask(base, env.stream, env.mr),
                            base.null_count());
      }
      result.keep = ColumnPtr(keys.release());
      result.view = result.keep->view();
      return result;
    }
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: {
      require_decimal_rescalable(env, view, type.scale, decimal_scale);
      auto cast = ::cudf::cast(view,
                             ::cudf::data_type{::cudf::type_id::DECIMAL128, -decimal_scale},
                             env.stream, env.mr);
      result.keep = ColumnPtr(cast.release());
      result.view = result.keep->view();
      return result;
    }
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION: {
      if (to_millis) {
        auto split = millis_split(env, view, fold == TimeFold::kCeil ? MillisFold::kCeil
                                                                     : MillisFold::kFloor,
                                  fold == TimeFold::kExact, false);
        result.keep = std::move(split.millis);
        if (split.remainder != nullptr) {
          result.matchable = ColumnPtr(
              ::cudf::binary_operation(split.remainder->view(),
                                     ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream),
                                     ::cudf::binary_operator::EQUAL,
                                     ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr)
                  .release());
        }
        result.view = result.keep->view();
        return result;
      }
      result.view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::INT64}, view.size(),
                                      view.head<void>(), view.null_mask(),
                                      view.null_count(), view.offset()};
      return result;
    }
    default:
      result.view = view;
      return result;
  }
  (void)rows;
}

// `other` = an unmatchable literal: FALSE, NULL where `other` is NULL
// unless the equality is NULL-safe (the literal itself is not NULL).
std::unique_ptr<::cudf::column> never_equal(Env& env, Operand const& other, bool null_safe,
                                          ::cudf::size_type rows) {
  auto valid = true;
  if (!null_safe && other.is_scalar) {
    auto const known = env.known_validity(*other.scalar);
    valid = known.has_value() ? *known : other.scalar->is_valid(env.stream);
  }
  auto result = ::cudf::make_column_from_scalar(
      ::cudf::numeric_scalar<bool>(false, valid, env.stream, env.mr), rows, env.stream, env.mr);
  if (!null_safe && !other.is_scalar && other.view.nullable()) {
    result->set_null_mask(::cudf::copy_bitmask(other.view, env.stream, env.mr),
                          other.view.null_count());
  }
  return result;
}

std::unique_ptr<::cudf::column> compare_values(Env& env, Operand const& left,
                                             Operand const& right, ::cudf::binary_operator op,
                                             ::cudf::size_type rows);

// `left` op `right` over normalized operands; an equality is FALSE where an
// operand's value has a sub-millisecond part it was folded from.
std::unique_ptr<::cudf::column> compare(Env& env, Operand const& left,
                                      Operand const& right, ::cudf::binary_operator op,
                                      ::cudf::size_type rows) {
  if (left.unmatchable || right.unmatchable) {
    return never_equal(env, left.unmatchable ? right : left,
                       op == ::cudf::binary_operator::NULL_EQUALS, rows);
  }
  auto result = compare_values(env, left, right, op, rows);
  for (auto const* operand : {&left, &right}) {
    if (operand->matchable == nullptr) continue;
    // LOGICAL_AND keeps the comparison's NULLs (`matchable` has none).
    result = ::cudf::binary_operation(result->view(), operand->matchable->view(),
                                    ::cudf::binary_operator::LOGICAL_AND,
                                    ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  }
  return result;
}

std::unique_ptr<::cudf::column> compare_values(Env& env, Operand const& left,
                                             Operand const& right, ::cudf::binary_operator op,
                                             ::cudf::size_type rows) {
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  if (left.is_scalar && right.is_scalar) {
    Column scalar;
    scalar.kind = Column::Kind::kScalar;
    scalar.scalar = left.scalar;
    std::shared_ptr<::cudf::column> keep;
    auto const broadcast = as_column(env, scalar, rows, keep);
    return binary_with_scalar(env, broadcast, *right.scalar, false, op, boolean);
  }
  if (left.is_scalar) return binary_with_scalar(env, right.view, *left.scalar, true, op, boolean);
  if (right.is_scalar) return binary_with_scalar(env, left.view, *right.scalar, false, op, boolean);
  return ::cudf::binary_operation(left.view, right.view, op, boolean, env.stream,
                                env.mr);
}

// A comparison with a NUMERIC operand (whose display scale is per row):
// every operand is an exact numeric, compared per row by value
// (stage_exact_numeric.hpp), so the outcome never depends on the batch.
Column numeric_comparison_call(Env& env, Expr const& expression,
                               std::vector<Column> const& values, ::cudf::size_type rows) {
  std::vector<std::shared_ptr<::cudf::column>> keep(values.size());
  std::vector<::cudf::column_view> views;
  for (std::size_t i = 0; i < values.size(); ++i) {
    views.push_back(as_column(env, values[i], rows, keep[i]));
  }
  auto const compare = [&](NumericCompare op, std::size_t right) {
    return numeric_comparison(op, views[0], views[right], env.stream, env.mr);
  };
  switch (expression.call) {
    case Call::kEqual: return value_column(compare(NumericCompare::kEqual, 1));
    case Call::kNotDistinct: {
      // (a = b) IS TRUE OR (a IS NULL AND b IS NULL).
      auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
      auto const equal = compare(NumericCompare::kEqual, 1);
      auto const present = ::cudf::replace_nulls(
          equal->view(), ::cudf::numeric_scalar<bool>(false, true, env.stream), env.stream, env.mr);
      auto const left_null = ::cudf::is_null(views[0], env.stream, env.mr);
      auto const right_null = ::cudf::is_null(views[1], env.stream, env.mr);
      auto const both = ::cudf::binary_operation(left_null->view(), right_null->view(),
                                               ::cudf::binary_operator::LOGICAL_AND, boolean,
                                               env.stream, env.mr);
      return value_column(::cudf::binary_operation(present->view(), both->view(),
                                                 ::cudf::binary_operator::LOGICAL_OR, boolean,
                                                 env.stream, env.mr));
    }
    case Call::kLessThan: return value_column(compare(NumericCompare::kLess, 1));
    case Call::kLessEqual: return value_column(compare(NumericCompare::kLessEqual, 1));
    case Call::kInList: {
      auto result = compare(NumericCompare::kEqual, 1);
      for (std::size_t i = 2; i < views.size(); ++i) {
        result = ::cudf::binary_operation(result->view(),
                                        compare(NumericCompare::kEqual, i)->view(),
                                        ::cudf::binary_operator::NULL_LOGICAL_OR,
                                        ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                        env.mr);
      }
      return value_column(std::move(result));
    }
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "comparison call");
  }
}

Column comparison(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  std::vector<Column> values;
  std::vector<ValueType> types;
  std::int32_t decimal_scale{};
  bool numeric = false;
  for (auto const argument : arguments) {
    values.push_back(evaluate(env, argument, relation));
    types.push_back(env.plan.expressions()[argument].type);
    numeric = numeric || types.back().logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
    decimal_scale = std::max(decimal_scale, types.back().scale);
  }
  // Decimals whose common scale could carry a coefficient past 38 digits
  // compare exactly per row instead (stage_exact_numeric.hpp).
  for (auto const& type : types) {
    if (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && type.precision - type.scale + decimal_scale > 38) {
      numeric = true;
    }
  }
  if (numeric) return numeric_comparison_call(env, expression, values, relation.rows);
  // Operand i of the comparison with operand `other` (each IN list item
  // pairs with the tested value), folded for the pair's unit.
  auto operand = [&](std::size_t i, std::size_t other) {
    auto fold = TimeFold::kMicros;
    if (comparison_unit(types[i], types[other]) == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
      // The operand's side of the canonical a < b / a <= b.
      switch (expression.call) {
        case Call::kLessThan: fold = i == 0 ? TimeFold::kFloor : TimeFold::kCeil; break;
        case Call::kLessEqual: fold = i == 0 ? TimeFold::kCeil : TimeFold::kFloor; break;
        default: fold = TimeFold::kExact; break;
      }
    }
    if (auto literal = literal_operand(env, arguments[i], decimal_scale, fold)) return *literal;
    return comparison_operand(env, values[i], types[i], decimal_scale, fold, relation.rows);
  };
  switch (expression.call) {
    case Call::kEqual:
      return value_column(
          compare(env, operand(0, 1), operand(1, 0), ::cudf::binary_operator::EQUAL, relation.rows));
    case Call::kNotDistinct:
      // The normalized operands compare as equality does; NULL_EQUALS
      // makes two NULLs equal and a NULL beside a value unequal.
      return value_column(compare(env, operand(0, 1), operand(1, 0),
                                  ::cudf::binary_operator::NULL_EQUALS, relation.rows));
    case Call::kLessThan:
      return value_column(
          compare(env, operand(0, 1), operand(1, 0), ::cudf::binary_operator::LESS, relation.rows));
    case Call::kLessEqual:
      return value_column(compare(env, operand(0, 1), operand(1, 0),
                                  ::cudf::binary_operator::LESS_EQUAL, relation.rows));
    case Call::kInList: {
      // x IN (a, b, ...) = x = a OR x = b OR ... (SQL three-valued); x is
      // normalized once per unit its pairs compare in.
      std::optional<Operand> left[2];
      std::unique_ptr<::cudf::column> result;
      for (std::size_t i = 1; i < values.size(); ++i) {
        auto& tested =
            left[comparison_unit(types[0], types[i]) == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ? 1 : 0];
        if (!tested.has_value()) tested = operand(0, i);
        auto equal = compare(env, *tested, operand(i, 0), ::cudf::binary_operator::EQUAL,
                             relation.rows);
        if (result == nullptr) {
          result = std::move(equal);
        } else {
          result = ::cudf::binary_operation(
              result->view(), equal->view(), ::cudf::binary_operator::NULL_LOGICAL_OR,
              ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
        }
      }
      return value_column(std::move(result));
    }
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "comparison call");
  }
}

Column min_max(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const& type = expression.type;
  auto const rows = relation.rows;
  auto const greatest = expression.call == Call::kGreatest;
  auto const numeric = type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  // An operand's values and the keys libcudf orders as the type's btree
  // order does (a NUMERIC is compared by value, per row, without keys).
  struct Value final {
    Column source;
    std::shared_ptr<::cudf::column> keep;
    ::cudf::column_view view;
    Operand key;
  };
  auto const keyed = [&](Value& value) {
    if (numeric) return;
    Column column;
    column.view = value.view;
    value.key = comparison_operand(env, column, type, type.scale, TimeFold::kMicros, rows);
  };
  auto const operand = [&](std::size_t argument) {
    Value value;
    value.source = evaluate(env, argument, relation);
    value.view = as_column(env, value.source, rows, value.keep);
    keyed(value);
    return value;
  };
  // A left fold, matching PostgreSQL's GREATEST and LEAST: a later operand
  // replaces the value so far only where that is NULL or the later one is
  // strictly greater (LEAST: lesser), so equal operands keep the earliest.
  auto result = operand(arguments[0]);
  for (auto const argument : arguments.subspan(1)) {
    auto const next = operand(argument);
    auto const& high = greatest ? next : result;
    auto const& low = greatest ? result : next;
    auto const ordered =
        numeric ? numeric_comparison(NumericCompare::kLess, low.view, high.view, env.stream,
                                     env.mr)
                : compare_values(env, low.key, high.key, ::cudf::binary_operator::LESS, rows);
    std::unique_ptr<::cudf::column> replace = ::cudf::replace_nulls(
        ordered->view(), ::cudf::numeric_scalar<bool>(false, true, env.stream), env.stream, env.mr);
    if (result.view.nullable()) {
      auto const absent = ::cudf::is_null(result.view, env.stream, env.mr);
      replace = ::cudf::binary_operation(replace->view(), absent->view(),
                                       ::cudf::binary_operator::LOGICAL_OR, boolean, env.stream,
                                       env.mr);
    }
    Value folded;
    folded.keep = ColumnPtr(
        ::cudf::copy_if_else(next.view, result.view, replace->view(), env.stream, env.mr)
            .release());
    folded.view = folded.keep->view();
    if (!numeric && result.key.keep == nullptr) {
      // A key that owns nothing views its value's buffers (the value itself,
      // or its counts reinterpreted): the folded value's key is the folded key.
      keyed(folded);
    } else if (!numeric) {
      folded.key.keep = ColumnPtr(::cudf::copy_if_else(next.key.view, result.key.view,
                                                     replace->view(), env.stream, env.mr)
                                      .release());
      folded.key.view = folded.key.keep->view();
    }
    result = std::move(folded);
  }
  if (result.keep->nullable() && result.keep->null_count() == 0) {
    result.keep->set_null_mask(rmm::device_buffer{0, env.stream, env.mr}, 0);
  }
  Column value;
  value.owned = result.keep;
  value.view = value.owned->view();
  return value;
}

// --- scalar functions ------------------------------------------------------

Column logical(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  if (expression.call == Call::kNot) {
    auto const value = evaluate(env, arguments[0], relation);
    std::shared_ptr<::cudf::column> keep;
    auto const view = as_column(env, value, relation.rows, keep);
    return value_column(
        ::cudf::unary_operation(view, ::cudf::unary_operator::NOT, env.stream, env.mr));
  }
  auto const left = evaluate(env, arguments[0], relation);
  auto const right = evaluate(env, arguments[1], relation);
  std::shared_ptr<::cudf::column> left_keep, right_keep;
  auto const left_view = as_column(env, left, relation.rows, left_keep);
  auto const op = expression.call == Call::kAnd ? ::cudf::binary_operator::NULL_LOGICAL_AND
                                                : ::cudf::binary_operator::NULL_LOGICAL_OR;
  if (right.kind == Column::Kind::kScalar) {
    return value_column(binary_with_scalar(env, left_view, *right.scalar, false, op, boolean));
  }
  auto const right_view = as_column(env, right, relation.rows, right_keep);
  return value_column(::cudf::binary_operation(left_view, right_view, op, boolean,
                                             env.stream, env.mr));
}

Column is_empty(Env& env, Expr const& expression, Frame const& relation) {
  auto const operand = env.plan.call_arguments(expression)[0];
  auto const& decode = env.plan.expressions()[operand];
  // Emptiness-only WKB reads must not force a full decode. An overlay with lines
  // or points is non-EMPTY even when its polygonal part is EMPTY.
  std::unique_ptr<::cudf::column> contacts;
  auto const value =
      decode.kind == ExprKind::kCall && decode.call == Call::kGeomFromWkb
          ? evaluate(env, env.plan.call_arguments(decode)[0], relation)
      : overlay_call(decode)
          ? geometry_pair(env, decode, relation, &contacts)
          : evaluate(env, operand, relation);
  // Per overlay row: no contact.
  auto const untouched = [&]() {
    ::cudf::numeric_scalar<std::uint8_t> zero{0, true, env.stream, env.mr};
    return ::cudf::binary_operation(contacts->view(), zero, ::cudf::binary_operator::EQUAL,
                                  ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  };
  if (value.kind != Column::Kind::kGeometry &&
      decode.kind == ExprKind::kCall && decode.call == Call::kGeomFromWkb) {
    return wkb_is_empty(env, value, relation, decode);
  }
  if (value.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_IsEmpty operand is not a geometry");
  }
  auto const& geometry = value.geometry;
  if (geometry.constant) {
    auto const state = geometry.null_constant
                           ? std::uint8_t{CUGEO_GEOMETRY_CUDA_NULL}
                           : geometry_row_state(env, geometry, geometry.constant_row);
    auto empty = state == CUGEO_GEOMETRY_CUDA_EMPTY;
    if (empty && contacts != nullptr && contacts->size() > 0) {
      auto const touched = ::cudf::get_element(contacts->view(), 0, env.stream, env.mr);
      empty = static_cast<::cudf::numeric_scalar<std::uint8_t> const&>(*touched).value(
                  env.stream) == 0;
    }
    return scalar_column(std::make_unique<::cudf::numeric_scalar<bool>>(
        empty, state != CUGEO_GEOMETRY_CUDA_NULL, env.stream, env.mr));
  }
  if (relation.rows == 0 || geometry.rows == 0) {
    return value_column(::cudf::make_empty_column(::cudf::type_id::BOOL8));
  }
  auto empty = empty_rows(env, geometry);
  if (contacts != nullptr) {
    // Positional rows: relation row i is overlay row i.
    empty = ::cudf::binary_operation(empty->view(), untouched()->view(),
                                   ::cudf::binary_operator::LOGICAL_AND,
                                   ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  }
  return align_to_relation(env, relation, geometry, std::move(empty));
}

Column is_null(Env& env, Expr const& expression, Frame const& relation) {
  auto const value = evaluate(env, env.plan.call_arguments(expression)[0], relation);
  if (value.kind == Column::Kind::kGeometry) {
    // SQL NULL rows only: an EMPTY geometry is a value.
    auto const& geometry = value.geometry;
    if (geometry.constant) {
      auto const null = geometry.null_constant ||
                        geometry_row_null(env, geometry, geometry.constant_row);
      return scalar_column(std::make_unique<::cudf::numeric_scalar<bool>>(
          null, true, env.stream, env.mr));
    }
    if (relation.rows == 0 || geometry.rows == 0) {
      return value_column(::cudf::make_empty_column(::cudf::type_id::BOOL8));
    }
    auto const present = present_rows(env, geometry);
    return align_to_relation(
        env, relation, geometry,
        ::cudf::unary_operation(present->view(), ::cudf::unary_operator::NOT, env.stream,
                              env.mr));
  }
  if (value.kind == Column::Kind::kScalar) {
    return scalar_column(std::make_unique<::cudf::numeric_scalar<bool>>(
        !value.scalar->is_valid(env.stream), true, env.stream, env.mr));
  }
  return value_column(::cudf::is_null(value.view, env.stream, env.mr));
}

}

namespace cugeo::geometry::cudf::detail::stage {

Column count_argument(Env& env, std::size_t expression, Frame const& relation) {
  using namespace values_internal;
  auto value = evaluate(env, expression, relation);
  if (value.kind != Column::Kind::kGeometry) return value;
  auto const& geometry = value.geometry;
  if (geometry.constant) {
    auto const null = geometry.null_constant ||
                      geometry_row_null(env, geometry, geometry.constant_row);
    return scalar_column(
        std::make_unique<::cudf::numeric_scalar<bool>>(true, !null, env.stream, env.mr));
  }
  if (relation.rows == 0 || geometry.rows == 0) {
    return value_column(::cudf::make_empty_column(::cudf::type_id::BOOL8));
  }
  auto const present =
      align_to_relation(env, relation, geometry, present_rows(env, geometry));
  ColumnPtr keep;
  auto const flags = as_column(env, present, relation.rows, keep);
  auto [mask, nulls] = ::cudf::bools_to_mask(flags, env.stream, env.mr);
  auto counted = std::make_unique<::cudf::column>(flags, env.stream, env.mr);
  counted->set_null_mask(std::move(*mask), nulls, env.stream);
  return value_column(std::move(counted));
}

std::vector<std::unique_ptr<::cudf::column>> equality_key_columns(Env& env, Column const& value,
                                                                ValueType const& type,
                                                                EqualityKey const& key,
                                                                ::cudf::size_type rows) {
  using namespace values_internal;
  using Form = EqualityKey::Form;
  std::vector<std::unique_ptr<::cudf::column>> out;
  if (key.form == Form::kDirect || key.form == Form::kExactNumeric) {
    std::shared_ptr<::cudf::column> hold;
    auto const column = as_column(env, value, rows, hold);
    if (key.form == Form::kExactNumeric) return numeric_equality_keys(column, env.stream, env.mr);
    out.push_back(std::make_unique<::cudf::column>(column, env.stream, env.mr));
    return out;
  }
  if (key.form == Form::kMillisSplit) {
    // Milliseconds and the sub-millisecond part, both NULL where the value
    // is: a millisecond value is (v, 0), a microsecond one (floor(v / 1000),
    // v mod 1000), equal exactly when the instants are; nothing is widened.
    std::shared_ptr<::cudf::column> hold;
    auto const column = as_column(env, value, rows, hold);
    if (type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
      auto const int64 = ::cudf::data_type{::cudf::type_id::INT64};
      ::cudf::column_view const counts{int64, column.size(), column.head<void>(),
                                     column.null_mask(), column.null_count(),
                                     column.offset()};
      out.push_back(std::make_unique<::cudf::column>(counts, env.stream, env.mr));
      auto zeros = ::cudf::make_column_from_scalar(
          ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream), rows, env.stream, env.mr);
      if (column.nullable()) {
        zeros->set_null_mask(::cudf::copy_bitmask(column, env.stream, env.mr), column.null_count());
      }
      out.push_back(std::move(zeros));
      return out;
    }
    auto split = values_internal::millis_split(env, column, MillisFold::kFloor, true, true);
    out.push_back(std::make_unique<::cudf::column>(split.millis->view(), env.stream, env.mr));
    out.push_back(std::make_unique<::cudf::column>(split.remainder->view(), env.stream, env.mr));
    return out;
  }
  // The comparison's own operand normalization (Float64 total-order keys,
  // Decimal at the common scale).
  auto const operand =
      comparison_operand(env, value, type, key.scale, TimeFold::kMicros, rows);
  if (operand.is_scalar) {
    out.push_back(::cudf::make_column_from_scalar(*operand.scalar, rows, env.stream, env.mr));
  } else {
    out.push_back(std::make_unique<::cudf::column>(operand.view, env.stream, env.mr));
  }
  return out;
}

}

namespace cugeo::geometry::cudf::detail::stage::values_internal {

Column date_trunc(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const& source_type = env.plan.expressions()[arguments[1]].type;
  // The plan validator admitted the unit literal's canonical name.
  auto const unit = date_trunc_unit_from_name(
      env.plan.operation(env.plan.expressions()[arguments[0]].op_index).semantic_name);
  if (!unit) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "validated date_trunc unit");
  auto const value = evaluate(env, arguments[1], relation);
  DateTruncOperation const operation{*unit, source_type.unit,
                                     source_type.nullable ? 1u : 0u};
  if (value.kind == Column::Kind::kScalar) {
    auto const timestamp = ::cudf::data_type{::cudf::type_id::TIMESTAMP_MICROSECONDS};
    return scalar_row_errors(env, relation.rows, timestamp, [&] {
      auto const valid = value.scalar->is_valid(env.stream);
      std::int64_t micros{};
      if (valid) {
        auto const ticks =
            source_type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
                ? static_cast<::cudf::timestamp_scalar<::cudf::timestamp_ms> const&>(
                      *value.scalar)
                      .value(env.stream)
                      .time_since_epoch()
                      .count()
                : static_cast<::cudf::timestamp_scalar<::cudf::timestamp_us> const&>(
                      *value.scalar)
                      .value(env.stream)
                      .time_since_epoch()
                      .count();
        auto const truncated = date_trunc_microseconds(operation, ticks);
        if (truncated.error == DateTruncError::kPastMicroseconds) {
          raise_timestamp_faults(date_trunc_calendar::kPastMicroseconds, "timestamp out of range");
        }
        if (!truncated.ok()) throw StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, "timestamp out of range");
        micros = truncated.microseconds;
      }
      return scalar_column(std::make_unique<::cudf::timestamp_scalar<::cudf::timestamp_us>>(
          ::cudf::duration_us{micros}, valid, env.stream, env.mr));
    });
  }
  std::shared_ptr<::cudf::column> keep;
  auto const source = zero_offset(env, value.view, keep);
  auto const rows = source.size();
  auto truncated = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::TIMESTAMP_MICROSECONDS}, rows,
      ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  if (source.nullable()) {
    truncated->set_null_mask(::cudf::copy_bitmask(source, env.stream, env.mr),
                         source.null_count());
  }
  rmm::device_buffer faults{sizeof(std::uint32_t), env.stream, env.mr};
  require_cuda(cudaMemsetAsync(faults.data(), 0, faults.size(), env.stream.get()),
               "initialize DateTrunc faults");
  require(launch_date_trunc(
              operation, source.head<std::int64_t>(),
              reinterpret_cast<std::uint8_t const*>(source.null_mask()),
              static_cast<std::uint64_t>(rows),
              truncated->mutable_view().head<std::int64_t>(),
              static_cast<std::uint32_t*>(faults.data()), env.row_errors,
              reinterpret_cast<CUstream>(env.stream.get())),
          "DateTrunc");
  std::uint32_t faulted{};
  require_cuda(cudaMemcpyAsync(&faulted, faults.data(), sizeof(faulted),
                               cudaMemcpyDeviceToHost, env.stream.get()),
               "read DateTrunc faults");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "complete DateTrunc");
  raise_timestamp_faults(faulted, "timestamp out of range");
  return value_column(std::move(truncated));
}

Column subtract_timestamp(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const per_unit = [&](std::size_t argument) {
    return env.plan.expressions()[arguments[argument]].type.unit ==
                   CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
               ? std::int64_t{1000}
               : std::int64_t{1};
  };
  auto const end = evaluate(env, arguments[0], relation);
  auto const start = evaluate(env, arguments[1], relation);
  std::shared_ptr<::cudf::column> end_keep, start_keep, end_zero, start_zero;
  auto const end_view = zero_offset(env, as_column(env, end, relation.rows, end_keep),
                                    end_zero);
  auto const start_view = zero_offset(
      env, as_column(env, start, relation.rows, start_keep), start_zero);
  auto const rows = relation.rows;
  auto output = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::DURATION_MICROSECONDS}, rows,
      ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  // Device words read back together: the overflow flag, then the valid
  // rows of a nullable result.
  rmm::device_buffer overflow{2 * sizeof(std::uint32_t), env.stream, env.mr};
  require_cuda(cudaMemsetAsync(overflow.data(), 0, overflow.size(), env.stream.get()),
               "initialize timestamp subtraction overflow");
  auto* words = static_cast<std::uint32_t*>(overflow.data());
  require(launch_timestamp_subtract_to_microseconds(
              end_view.head<std::int64_t>(), per_unit(0), start_view.head<std::int64_t>(),
              per_unit(1), reinterpret_cast<std::uint8_t const*>(end_view.null_mask()), 0,
              reinterpret_cast<std::uint8_t const*>(start_view.null_mask()), 0,
              static_cast<std::uint64_t>(rows),
              output->mutable_view().head<std::int64_t>(),
              static_cast<std::uint32_t*>(overflow.data()), env.row_errors,
              reinterpret_cast<CUstream>(env.stream.get())),
          "timestamp subtraction");
  auto const nullable = end_view.nullable() || start_view.nullable();
  rmm::device_buffer mask;
  if (nullable) {
    mask = and_null_masks(end_view.null_mask(), start_view.null_mask(), rows, words + 1,
                          env.stream, env.mr);
  }
  std::uint32_t host[2]{};
  require_cuda(cudaMemcpyAsync(host, words, sizeof(host), cudaMemcpyDeviceToHost,
                               env.stream.get()),
               "read timestamp subtraction overflow");
  require_cuda(cudaStreamSynchronize(env.stream.get()),
               "complete timestamp subtraction");
  if (host[0] != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, "interval out of range");
  }
  if (nullable) {
    output->set_null_mask(std::move(mask), rows - static_cast<::cudf::size_type>(host[1]));
  }
  return value_column(std::move(output));
}

Column to_float64(Env& env, Expr const& expression, Frame const& relation) {
  auto const argument = env.plan.call_arguments(expression)[0];
  auto const& type = env.plan.expressions()[argument].type;
  auto const value = evaluate(env, argument, relation);
  if (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
    return exact_to_float64(env, value);
  }
  std::shared_ptr<::cudf::column> keep;
  return value_column(::cudf::cast(as_column(env, value, relation.rows, keep),
                                 ::cudf::data_type{::cudf::type_id::FLOAT64}, env.stream, env.mr));
}

std::optional<double> literal_radius(Env& env, std::size_t expression) {
  auto const& value = env.plan.expressions()[expression];
  if (value.kind != ExprKind::kLiteral || value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "ST_DWithin radius must be a Float64 literal");
  }
  auto const& op = env.plan.operation(value.op_index);
  if (op.value_valid == 0) return std::nullopt;
  return std::bit_cast<double>(op.value_bits);
}

}
