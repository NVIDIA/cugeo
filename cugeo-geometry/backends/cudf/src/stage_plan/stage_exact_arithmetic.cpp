// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host side of stage_exact_arithmetic.hpp: operand evaluation and alignment,
// result validity (strict: NULL if either operand is NULL), launching the
// kernels and raising their first error.

#include "stage_plan/stage_exact_arithmetic.hpp"

#include "spatial_status.hpp"
#include "stage_plan/stage_exact_numeric.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

using namespace values_internal;

namespace {

// Applies `convert` to `value`'s rows; a scalar converts as one row and stays
// a scalar.
template <typename Convert>
Column per_value(Env& env, Column const& value, Convert convert) {
  if (value.kind == Column::Kind::kScalar) {
    auto const one = ::cudf::make_column_from_scalar(*value.scalar, 1, env.stream, env.mr);
    auto const converted = convert(one->view());
    return scalar_column(::cudf::get_element(converted->view(), 0, env.stream, env.mr));
  }
  if (value.kind != Column::Kind::kValue) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact arithmetic operand");
  }
  return value_column(convert(value.view));
}

NumericOp numeric_op(IntegerOp op) noexcept {
  switch (op) {
    case IntegerOp::kAdd: return NumericOp::kAdd;
    case IntegerOp::kSubtract: return NumericOp::kSubtract;
    case IntegerOp::kMultiply: return NumericOp::kMultiply;
    case IntegerOp::kDivide: return NumericOp::kDivide;
    case IntegerOp::kModulo: break;
  }
  return NumericOp::kModulo;
}

}

Column exact_arithmetic(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const left = evaluate(env, arguments[0], relation);
  auto const right = evaluate(env, arguments[1], relation);
  std::shared_ptr<::cudf::column> keep_left;
  std::shared_ptr<::cudf::column> keep_right;
  auto const a = as_column(env, left, relation.rows, keep_left);
  auto const b = as_column(env, right, relation.rows, keep_right);
  auto const op = [&] {
    switch (expression.call) {
      case Call::kExactAdd: return IntegerOp::kAdd;
      case Call::kExactSubtract: return IntegerOp::kSubtract;
      case Call::kMultiply: return IntegerOp::kMultiply;
      case Call::kExactDivide: return IntegerOp::kDivide;
      case Call::kModulo: return IntegerOp::kModulo;
      default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact arithmetic call");
    }
  }();
  auto const& type = expression.type;
  if (type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
    return value_column(numeric_arithmetic(numeric_op(op), a, b,
                                           physical_type(type), type.precision, env.row_errors,
                                           env.stream, env.mr));
  }
  auto [mask, null_count] =
      ::cudf::bitmask_and(::cudf::table_view{{a, b}}, env.stream, env.mr);
  auto output = ::cudf::make_fixed_width_column(physical_type(type), relation.rows,
                                              ::cudf::mask_state::UNALLOCATED, env.stream,
                                              env.mr);
  auto const* valid =
      mask.is_empty() ? nullptr : static_cast<::cudf::bitmask_type const*>(mask.data());
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      integer_arithmetic(a.data<std::int32_t>(), b.data<std::int32_t>(), valid, relation.rows,
                         op, output->mutable_view().data<std::int32_t>(), env.row_errors,
                         env.stream, env.mr);
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
      integer_arithmetic(a.data<std::int64_t>(), b.data<std::int64_t>(), valid, relation.rows,
                         op, output->mutable_view().data<std::int64_t>(), env.row_errors,
                         env.stream, env.mr);
      break;
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact arithmetic type");
  }
  if (valid != nullptr) output->set_null_mask(std::move(mask), null_count);
  return value_column(std::move(output));
}

Column to_numeric(Env& env, Expr const& expression, Frame const& relation) {
  auto const argument = env.plan.call_arguments(expression)[0];
  // NUMERIC text: an integer at display scale zero, a Decimal at its scale.
  return per_value(env, evaluate(env, argument, relation), [&](::cudf::column_view exact) {
    return ::cudf::is_fixed_point(exact.type())
               ? ::cudf::strings::from_fixed_point(exact, env.stream, env.mr)
               : ::cudf::strings::from_integers(exact, env.stream, env.mr);
  });
}

Column to_text(Env& env, Expr const& expression, Frame const& relation) {
  auto const argument = env.plan.call_arguments(expression)[0];
  return per_value(env, evaluate(env, argument, relation), [&](::cudf::column_view integers) {
    return ::cudf::strings::from_integers(integers, env.stream, env.mr);
  });
}

Column to_decimal(Env& env, Expr const& expression, Frame const& relation) {
  auto const argument = env.plan.call_arguments(expression)[0];
  auto const target = physical_type(expression.type);
  return per_value(env, evaluate(env, argument, relation), [&](::cudf::column_view integers) {
    return ::cudf::cast(integers, target, env.stream, env.mr);
  });
}

Column exact_to_float64(Env& env, Column const& value) {
  return per_value(env, value, [&](::cudf::column_view exact) {
    return exact_float64(exact, env.stream, env.mr);
  });
}

}
