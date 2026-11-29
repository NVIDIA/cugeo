// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_window.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_window_range.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

// First row of each run of equal keys among the sorted `keys`, then the row
// count (NULL keys are equal to each other, as PostgreSQL's partitions and
// peers treat them).
std::vector<::cudf::size_type> group_offsets(Env& env, ::cudf::table_view keys,
                                           ::cudf::size_type rows) {
  if (keys.num_columns() == 0) return {0, rows};
  ::cudf::groupby::groupby groups(keys, ::cudf::null_policy::INCLUDE, ::cudf::sorted::YES);
  auto offsets = groups.get_groups({}, env.stream, env.mr).offsets;
  if (offsets.empty() || offsets.back() != rows) offsets.push_back(rows);
  return offsets;
}

Column value_column(std::unique_ptr<::cudf::column> column) {
  Column value;
  value.kind = Column::Kind::kValue;
  value.owned = ColumnPtr(column.release());
  value.view = value.owned->view();
  return value;
}

// Ordinal ranks (Strategy::kOrdinalRanks) of `rows`, which are in the
// WINDOW's output order: each ROW_NUMBER is 1 + the row's position. A
// function field nothing evaluated reads is an absent placeholder.
Frame ordinal_ranks(Env& env, Relation const& relation, Frame rows) {
  auto const index = static_cast<std::size_t>(&relation - env.plan.relations().data());
  auto const inputs = rows.columns.size();
  for (std::size_t f = 0; f < relation.window_count; ++f) {
    if (!env.plan.field_live(index, inputs + f)) {
      Column absent;
      absent.view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::EMPTY}, rows.rows, nullptr,
                                      nullptr, rows.rows};
      rows.columns.push_back(std::move(absent));
      continue;
    }
    ++env.rank_columns;
    rows.columns.push_back(value_column(::cudf::sequence(
        rows.rows, ::cudf::numeric_scalar<std::int64_t>(1, true, env.stream), env.stream, env.mr)));
  }
  return rows;
}

std::unique_ptr<::cudf::column> gather_one(Env& env, ::cudf::column_view values,
                                         ::cudf::column_view map) {
  auto table = ::cudf::gather(::cudf::table_view{{values}}, map, ::cudf::out_of_bounds_policy::NULLIFY,
                            env.stream, env.mr);
  return std::move(table->release().front());
}

}

Frame apply_window(Env& env, Relation const& relation, Frame const& input) {
  (void)keep_winners(env, input, false);
  auto const& plan = env.plan;
  auto const functions = plan.windows().subspan(relation.first_window, relation.window_count);
  if (input.rows == 0) {
    Frame result = input;
    for (auto const& function : functions) {
      result.columns.push_back(value_column(::cudf::make_empty_column(physical_type(function.result))));
    }
    return result;
  }
  auto const ordinal = plan.strategy(relation.stage).strategy == Strategy::kOrdinalRanks;
  // Dense row ids without PAIRS lineage are already the row-identity order
  // the sort below gives a WINDOW without keys.
  if (ordinal && relation.sort_count == 0 && input.dense_first.has_value() &&
      input.lineage.empty()) {
    return ordinal_ranks(env, relation, input);
  }
  // Sort by the partition keys (any fixed order groups them), the ordering
  // keys, then row identity: the order is total, and peers keep their rows'
  // identity order.
  std::vector<SortKey> partition;
  for (std::size_t k = 0; k < relation.item_count; ++k) {
    partition.push_back({plan.items()[relation.first_item + k], false, false});
  }
  OrderKeyColumns columns;
  append_order_keys(env, partition, input, columns);
  auto const partition_width = columns.keys.size();
  append_order_keys(env, plan.sort_keys().subspan(relation.first_sort, relation.sort_count),
                    input, columns);
  auto const key_width = columns.keys.size();
  std::vector<::cudf::column_view> sort_keys = columns.keys;
  auto orders = columns.orders;
  auto nulls = columns.nulls;
  sort_keys.push_back(input.row_ids->view());
  orders.push_back(::cudf::order::ASCENDING);
  nulls.push_back(::cudf::null_order::AFTER);
  for (auto const& ids : input.lineage) {
    sort_keys.push_back(ids->view());
    orders.push_back(::cudf::order::ASCENDING);
    nulls.push_back(::cudf::null_order::AFTER);
  }
  ++env.row_sorts;
  auto const order =
      cudf_compat::sorted_order(::cudf::table_view{sort_keys}, orders, nulls, env.stream,
                                 env.mr, env.mr);
  auto sorted = gather_relation(env, input, order->view());
  if (ordinal) return ordinal_ranks(env, relation, std::move(sorted));
  std::unique_ptr<::cudf::table> sorted_keys;
  if (key_width != 0) {
    std::vector<::cudf::column_view> keys(columns.keys.begin(),
                                        columns.keys.begin() + static_cast<std::ptrdiff_t>(key_width));
    sorted_keys = ::cudf::gather(::cudf::table_view{keys}, order->view(),
                               ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
  }
  columns = {};
  std::vector<::cudf::column_view> key_views;
  if (sorted_keys != nullptr) {
    for (::cudf::size_type i = 0; i < sorted_keys->num_columns(); ++i) {
      key_views.push_back(sorted_keys->get_column(i).view());
    }
  }
  auto const partitions = group_offsets(
      env,
      ::cudf::table_view{std::vector<::cudf::column_view>(
          key_views.begin(), key_views.begin() + static_cast<std::ptrdiff_t>(partition_width))},
      sorted.rows);
  // Without ORDER BY every row of a partition is a peer of every other.
  auto const peers = key_width == partition_width
                         ? partitions
                         : group_offsets(env, ::cudf::table_view{key_views}, sorted.rows);
  sorted_keys.reset();
  auto const rows = window::window_rows(partitions, peers, sorted.rows, env.stream, env.mr);

  auto argument = [&](WindowSpec const& function, std::size_t ordinal, ColumnPtr& keep) {
    return as_column(env, evaluate(env, function.arguments[ordinal], sorted), sorted.rows, keep);
  };
  // A RANGE frame with offsets bounds rows by the single ordering key's
  // values (evaluated on the sorted rows; NULLs stay NULL).
  auto bounds = [&](WindowSpec const& function) {
    if (function.unit != FrameUnit::kRange || function.range == RangeOffset::kNone) {
      return window::frame_bounds(rows, function, env.stream, env.mr);
    }
    if (relation.sort_count != 1) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window RANGE key");
    auto const& key = plan.sort_keys()[relation.first_sort];
    ColumnPtr keep;
    auto const values = as_column(env, evaluate(env, key.expression, sorted), sorted.rows, keep);
    return window::range_frame_bounds(rows, function, values, key.descending, key.nulls_first,
                                      env.stream, env.mr);
  };
  Frame result = sorted;
  for (auto const& function : functions) {
    std::unique_ptr<::cudf::column> value;
    switch (function.kind) {
      case WindowKind::kRowNumber:
      case WindowKind::kRank:
      case WindowKind::kDenseRank:
      case WindowKind::kPercentRank:
      case WindowKind::kCumeDist:
        value = window::ranking(function.kind, rows, env.stream, env.mr);
        ++env.rank_columns;
        break;
      case WindowKind::kNtile: {
        // PostgreSQL reads the bucket count at the partition's first row.
        ColumnPtr keep;
        auto const buckets = argument(function, 0, keep);
        auto const first = gather_one(env, buckets, rows.partition_start->view());
        value = window::ntile(rows, first->view(), env.stream, env.mr);
        break;
      }
      case WindowKind::kLag:
      case WindowKind::kLead: {
        ColumnPtr keep;
        auto const values = argument(function, 0, keep);
        auto [target, inside] = window::offset_rows(
            rows, function.offset, function.kind == WindowKind::kLead, env.stream, env.mr);
        value = gather_one(env, values, target->view());
        if (function.arguments[1] != kNone) {
          // Outside the partition: the default, evaluated at the current row.
          ColumnPtr keep_default;
          auto const fallback = argument(function, 1, keep_default);
          value = ::cudf::copy_if_else(value->view(), fallback, inside->view(), env.stream, env.mr);
        }
        break;
      }
      case WindowKind::kFirstValue:
      case WindowKind::kLastValue: {
        ColumnPtr keep;
        auto const values = argument(function, 0, keep);
        auto [start, end] = bounds(function);
        auto const pick =
            window::frame_pick(start->view(), end->view(), function.kind == WindowKind::kLastValue,
                               sorted.rows, env.stream, env.mr);
        value = gather_one(env, values, pick->view());
        break;
      }
      default: {
        auto [start, end] = bounds(function);
        value = window::frame_aggregate(env, function, sorted, rows, start->view(), end->view());
        break;
      }
    }
    if (value->type() != physical_type(function.result) || value->size() != sorted.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window function result column");
    }
    result.columns.push_back(value_column(std::move(value)));
  }
  return result;
}

}
