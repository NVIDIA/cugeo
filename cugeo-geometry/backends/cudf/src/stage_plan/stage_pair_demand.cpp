// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_match_state.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "cudf_compat.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

namespace cugeo::geometry::cudf::detail::stage {

Frame demand_pairs(Env& env, Frame frame, Column condition,
                     Frame const& left, Frame const& right,
                     std::shared_ptr<::cudf::column> left_positions,
                     std::shared_ptr<::cudf::column> right_positions, MatchState* matches) {
  if (matches != nullptr) {
    frame.row_errors.reset();
    frame.row_error_list.reset();
    if (right.row_errors != nullptr) {
      Column errors;
      errors.errors = right.row_errors;
      errors.error_list = right.row_error_list;
      gather_column_errors(env, errors, right_positions->view());
      add_membership_errors(env, frame, errors);
    }
  }
  Column positions;
  positions.owned = std::move(left_positions);
  positions.view = positions.owned->view();
  frame.columns.push_back(std::move(positions));
  frame = filter_with_errors(env, frame, std::move(condition));
  auto kept_positions = std::move(frame.columns.back());
  frame.columns.pop_back();
  auto const kept = kept_positions.view;
  if (matches == nullptr) return frame;
  if (frame.row_errors == nullptr) {
    matches->mark(kept, env.stream);
  } else {
    auto const unresolved = ::cudf::binary_operation(
        frame.row_errors->view(), ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream),
        ::cudf::binary_operator::NOT_EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
        env.mr);
    auto unknown = cudf_compat::apply_retention_mask(
        ::cudf::table_view{{kept, frame.row_errors->view()}}, unresolved->view(), env.stream,
        env.mr)->release();
    Column errors;
    errors.errors = std::shared_ptr<::cudf::column>(unknown[1].release());
    errors.error_list = frame.row_error_list;
    matches->mark_errored(env, unknown[0]->view(), errors);
    auto const known = ::cudf::binary_operation(
        frame.row_errors->view(), ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream),
        ::cudf::binary_operator::EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
        env.mr);
    auto selected = cudf_compat::apply_retention_mask(::cudf::table_view{{kept}}, known->view(),
                                                     env.stream, env.mr);
    matches->mark(selected->view().column(0), env.stream);
  }
  if (left.row_errors != nullptr) {
    Column errors;
    errors.errors = left.row_errors;
    errors.error_list = left.row_error_list;
    gather_column_errors(env, errors, kept);
    add_membership_errors(env, frame, errors);
  }
  return frame;
}

}
