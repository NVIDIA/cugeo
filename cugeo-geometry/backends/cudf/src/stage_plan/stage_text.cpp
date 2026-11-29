// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host side of stage_text.hpp: operand evaluation and broadcasting, and the
// libcudf calls that compute the values.

#include "stage_plan/stage_text.hpp"

#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/replace.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

using namespace values_internal;

namespace {

// Operand values of one call and their row-aligned views; a call whose
// operands are all scalars is computed over one row.
struct Operands final {
  std::vector<Column> values;
  std::vector<std::shared_ptr<::cudf::column>> keep;
  std::vector<::cudf::column_view> views;
  bool scalar{true};
};

// `values` as row-aligned views over `relation`, or over one row when every
// value is a scalar.
Operands broadcast(Env& env, std::vector<Column> values, Frame const& relation) {
  Operands operands;
  operands.values = std::move(values);
  for (auto const& value : operands.values) {
    if (value.kind != Column::Kind::kScalar) operands.scalar = false;
  }
  auto const rows = operands.scalar ? ::cudf::size_type{1} : relation.rows;
  operands.keep.resize(operands.values.size());
  operands.views.reserve(operands.values.size());
  for (std::size_t i = 0; i < operands.values.size(); ++i) {
    operands.views.push_back(as_column(env, operands.values[i], rows, operands.keep[i]));
  }
  return operands;
}

Column result(Env& env, Operands const& operands, std::unique_ptr<::cudf::column> values) {
  if (operands.scalar) {
    return scalar_column(::cudf::get_element(values->view(), 0, env.stream, env.mr));
  }
  return value_column(std::move(values));
}

// The number of leaf operands of the kTextConcat chain rooted at `expression`.
std::size_t concat_leaf_count(StagePlan const& plan, Expr const& expression) {
  std::size_t count = 0;
  for (auto const argument : plan.call_arguments(expression)) {
    auto const& operand = plan.expressions()[argument];
    count += operand.kind == ExprKind::kCall && operand.call == Call::kTextConcat
                 ? concat_leaf_count(plan, operand)
                 : 1;
  }
  return count;
}

// The leaf operands of the kTextConcat chain rooted at `expression`, left to
// right. Concatenation is associative and strict, so the chain's value is the
// concatenation of its leaves.
void concat_leaves(StagePlan const& plan, Expr const& expression,
                   std::vector<std::size_t>& leaves) {
  for (auto const argument : plan.call_arguments(expression)) {
    auto const& operand = plan.expressions()[argument];
    if (operand.kind == ExprKind::kCall && operand.call == Call::kTextConcat) {
      concat_leaves(plan, operand, leaves);
    } else {
      leaves.push_back(argument);
    }
  }
}

// The host-known validity of a scalar operand; nullopt for a column or a
// computed scalar.
std::optional<bool> known(Env const& env, Column const& value) {
  if (value.kind != Column::Kind::kScalar) return std::nullopt;
  return env.known_validity(*value.scalar);
}

}  // namespace

Column text_concat(Env& env, Expr const& expression, Frame const& relation) {
  std::vector<std::size_t> leaves;
  leaves.reserve(concat_leaf_count(env.plan, expression));
  concat_leaves(env.plan, expression, leaves);
  std::vector<Column> values;
  values.reserve(leaves.size());
  for (auto const leaf : leaves) values.push_back(evaluate(env, leaf, relation));
  auto const operands = broadcast(env, std::move(values), relation);
  // An invalid narep makes a row with any NULL operand NULL.
  auto concatenated = ::cudf::strings::concatenate(
      ::cudf::table_view{operands.views}, ::cudf::string_scalar("", true, env.stream),
      ::cudf::string_scalar("", false, env.stream), ::cudf::strings::separator_on_nulls::YES,
      env.stream, env.mr);
  return result(env, operands, std::move(concatenated));
}

Column replace_text(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto input = evaluate(env, arguments[0], relation);
  auto target = evaluate(env, arguments[1], relation);
  auto repl = evaluate(env, arguments[2], relation);
  auto const scalars = input.kind == Column::Kind::kScalar &&
                       target.kind == Column::Kind::kScalar && repl.kind == Column::Kind::kScalar;
  // A scalar known to be NULL makes every row NULL.
  for (auto const* operand : {&input, &target, &repl}) {
    if (known(env, *operand) == false) {
      if (scalars) return *operand;
      return value_column(broadcast_scalar(*operand->scalar, false, relation.rows, env.stream,
                                           env.mr));
    }
  }
  // A constant search and replacement over a column: libcudf's scalar form,
  // which works character-parallel on long strings.
  if (input.kind != Column::Kind::kScalar && known(env, target) == true &&
      known(env, repl) == true) {
    auto const& search = static_cast<::cudf::string_scalar const&>(*target.scalar);
    Column strings;
    strings.view = as_column(env, input, relation.rows, strings.owned);
    // An empty search string returns the input: its storage, not a copy.
    if (search.size() == 0) return strings;
    return value_column(::cudf::strings::replace(
        ::cudf::strings_column_view{strings.view}, search,
        static_cast<::cudf::string_scalar const&>(*repl.scalar), -1, env.stream, env.mr));
  }
  auto const operands =
      broadcast(env, {std::move(input), std::move(target), std::move(repl)}, relation);
  auto values = ::cudf::strings::replace(
      ::cudf::strings_column_view{operands.views[0]}, ::cudf::strings_column_view{operands.views[1]},
      ::cudf::strings_column_view{operands.views[2]}, env.stream, env.mr);
  return result(env, operands, std::move(values));
}

}  // namespace cugeo::geometry::cudf::detail::stage
