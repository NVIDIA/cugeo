// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "cudf_compat.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/copying.hpp>

#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

Column defer_column_errors(Env& env, Frame const& input, RowEvaluation evaluate) {
  RowErrorPause const pause{env};
  auto frame = defer_row_errors(env, input.rows, [&] {
    Frame result;
    result.rows = input.rows;
    result.columns.push_back(deferred_value(env, input, evaluate));
    return result;
  });
  auto value = std::move(frame.columns.front());
  if (frame.row_errors != nullptr) {
    value.errors = std::move(frame.row_errors);
    value.error_list = std::move(frame.row_error_list);
  }
  return value;
}

Column consume_column_errors(Env& env, Column value) {
  if (value.errors == nullptr) return value;
  auto names = std::exchange(value.errors, nullptr);
  auto list = std::exchange(value.error_list, nullptr);
  if (env.row_errors != nullptr) {
    auto const marks = ::cudf::binary_operation(
        names->view(), ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream),
        ::cudf::binary_operator::NOT_EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8},
        env.stream, env.mr);
    (void)mark_rows(env, marks->view());
  } else {
    Frame demanded;
    demanded.rows = names->size();
    demanded.row_errors = std::move(names);
    demanded.row_error_list = std::move(list);
    (void)keep_winners(env, std::move(demanded), false);
  }
  return value;
}

void gather_column_errors(Env& env, Column& value, ::cudf::column_view map) {
  if (value.errors == nullptr) return;
  auto gathered = cudf_compat::gather(::cudf::table_view{{value.errors->view()}}, map,
                                     ::cudf::out_of_bounds_policy::DONT_CHECK,
                                     ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                     env.mr, env.mr)->release();
  value.errors = std::shared_ptr<::cudf::column>(gathered.front().release());
}

void concatenate_column_errors(Env& env, std::vector<Frame> const& parts, Frame& result) {
  for (std::size_t i = 0; i < result.columns.size(); ++i) {
    std::vector<Frame> errors;
    for (auto const& part : parts) {
      Frame frame;
      frame.rows = part.rows;
      frame.row_errors = part.columns[i].errors;
      frame.row_error_list = part.columns[i].error_list;
      errors.push_back(std::move(frame));
    }
    Frame merged;
    concatenate_row_errors(env, errors, merged);
    result.columns[i].errors = std::move(merged.row_errors);
    result.columns[i].error_list = std::move(merged.row_error_list);
  }
}

void add_membership_errors(Env& env, Frame& pending, Column const& condition) {
  if (condition.errors == nullptr) return;
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  ::cudf::numeric_scalar<std::int64_t> const zero{0, true, env.stream};
  auto const marked = ::cudf::binary_operation(condition.errors->view(), zero,
      ::cudf::binary_operator::NOT_EQUAL, boolean, env.stream, env.mr);
  if (pending.row_errors == nullptr) {
    pending.row_errors = condition.errors;
    pending.row_error_list = condition.error_list;
  } else {
    auto list = std::make_shared<std::vector<RowErrorName>>(*pending.row_error_list);
    auto const offset = static_cast<std::int64_t>(list->size()) << kRowErrorNameShift;
    list->insert(list->end(), condition.error_list->begin(), condition.error_list->end());
    auto const shifted = ::cudf::binary_operation(condition.errors->view(),
        ::cudf::numeric_scalar<std::int64_t>(offset, true, env.stream),
        ::cudf::binary_operator::ADD, condition.errors->type(), env.stream, env.mr);
    auto const prior = ::cudf::binary_operation(pending.row_errors->view(), zero,
        ::cudf::binary_operator::NOT_EQUAL, boolean, env.stream, env.mr);
    auto const names = ::cudf::copy_if_else(shifted->view(), condition.errors->view(),
                                         marked->view(), env.stream, env.mr);
    pending.row_errors = ::cudf::copy_if_else(pending.row_errors->view(), names->view(),
                                            prior->view(), env.stream, env.mr);
    pending.row_error_list = std::move(list);
  }
}

Frame filter_with_errors(Env& env, Frame const& input, Column condition) {
  std::shared_ptr<::cudf::column> hold;
  auto mask = as_column(env, condition, input.rows, hold);
  if (condition.errors == nullptr) return filter_relation(env, input, mask);
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  ::cudf::numeric_scalar<std::int64_t> const zero{0, true, env.stream};
  auto const marked = ::cudf::binary_operation(condition.errors->view(), zero,
      ::cudf::binary_operator::NOT_EQUAL, boolean, env.stream, env.mr);
  auto const keep = ::cudf::binary_operation(mask, marked->view(),
      ::cudf::binary_operator::NULL_LOGICAL_OR, boolean, env.stream, env.mr);
  auto pending = input;
  add_membership_errors(env, pending, condition);
  return filter_relation(env, pending, keep->view());
}

}
