// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_match_state.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_device_columns.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include <algorithm>

namespace cugeo::geometry::cudf::detail::stage {

void MatchState::mark_errored(Env& env, ::cudf::column_view positions, Column const& errors) {
  if (positions.size() == 0 || errors.errors == nullptr) return;
  set(positions, 2, env.stream);
  std::unordered_set<Frame const*> witnesses;
  auto append = static_cast<std::uint64_t>(errors.error_list->size());
  std::uint64_t added_rows{};
  for (auto const& name : *errors.error_list) {
    auto const* rows = name.rows.get();
    if (rows == nullptr || !witnesses.insert(rows).second) continue;
    append += static_cast<std::uint64_t>(rows->rows);
    if (!error_witnesses_.contains(rows)) added_rows += static_cast<std::uint64_t>(rows->rows);
  }
  maximum_error_append_ = std::max(maximum_error_append_, append);
  auto const entries = error_list_ == nullptr ? 0 : error_list_->size();
  if (entries + error_witness_rows_ + errors.error_list->size() + added_rows >
      3 * static_cast<std::uint64_t>(rows_) + maximum_error_append_) {
    compact_errors(env);
  }
  if (error_list_ == nullptr) {
    error_list_ = std::make_shared<std::vector<RowErrorName>>();
  } else if (error_list_.use_count() != 1) {
    error_list_ = std::make_shared<std::vector<RowErrorName>>(*error_list_);
  }
  auto const offset = static_cast<std::int64_t>(error_list_->size()) << kRowErrorNameShift;
  error_list_->insert(error_list_->end(), errors.error_list->begin(), errors.error_list->end());
  for (auto const* rows : witnesses) {
    if (error_witnesses_.insert(rows).second)
      error_witness_rows_ += static_cast<std::uint64_t>(rows->rows);
  }
  auto const names = ::cudf::binary_operation(
      errors.errors->view(), ::cudf::numeric_scalar<std::int64_t>(offset, true, env.stream),
      ::cudf::binary_operator::ADD, errors.errors->type(), env.stream, env.mr);
  ::cudf::groupby::aggregation_request request;
  request.values = names->view();
  request.aggregations.push_back(::cudf::make_min_aggregation<::cudf::groupby_aggregation>());
  std::vector<::cudf::groupby::aggregation_request> requests;
  requests.push_back(std::move(request));
  ::cudf::groupby::groupby groups{::cudf::table_view{{positions}}};
  auto [keys, values] = groups.aggregate(requests, env.stream, env.mr);
  if (error_names_ == nullptr) {
    error_names_ = constant_column(::cudf::data_type{::cudf::type_id::INT64}, 0,
                                    rows_, env.stream, env.mr);
  }
  auto scattered = ::cudf::scatter(::cudf::table_view{{values[0].results[0]->view()}},
                                 keys->view().column(0),
                                 ::cudf::table_view{{error_names_->view()}}, env.stream, env.mr);
  error_names_ = std::shared_ptr<::cudf::column>(scattered->release().front().release());
}

Column MatchState::unresolved_errors(Env& env) const {
  Column out;
  if (error_names_ == nullptr) return out;
  ::cudf::column_view const states{::cudf::data_type{::cudf::type_id::UINT8}, rows_,
                                 states_.data(), nullptr, 0};
  auto const matched = ::cudf::binary_operation(
      states, ::cudf::numeric_scalar<std::uint8_t>(1, true, env.stream),
      ::cudf::binary_operator::BITWISE_AND, states.type(), env.stream, env.mr);
  auto const known = ::cudf::binary_operation(
      matched->view(), ::cudf::numeric_scalar<std::uint8_t>(0, true, env.stream),
      ::cudf::binary_operator::NOT_EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
      env.mr);
  out.errors = ::cudf::copy_if_else(::cudf::numeric_scalar<std::int64_t>(0, true, env.stream),
                                  error_names_->view(), known->view(), env.stream, env.mr);
  out.error_list = error_list_;
  return out;
}

void MatchState::compact_errors(Env& env) {
  auto errors = unresolved_errors(env);
  Frame pending;
  pending.rows = rows_;
  pending.row_errors = std::move(errors.errors);
  pending.row_error_list = std::move(errors.error_list);
  compact_row_errors(env, pending);
  error_names_ = std::move(pending.row_errors);
  error_list_ = pending.row_error_list == nullptr ? nullptr
      : std::make_shared<std::vector<RowErrorName>>(*pending.row_error_list);
  error_witnesses_.clear();
  error_witness_rows_ = 0;
  if (error_list_ != nullptr) for (auto const& name : *error_list_) {
    if (name.rows != nullptr && error_witnesses_.insert(name.rows.get()).second)
      error_witness_rows_ += static_cast<std::uint64_t>(name.rows->rows);
  }
}

}
