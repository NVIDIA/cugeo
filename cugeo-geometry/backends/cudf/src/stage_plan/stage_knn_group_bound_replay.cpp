// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the group bound's key pieces (stage_knn_group_bound_replay.hpp): key
// ids, key sets and the rows of a set's groups, the repeated-key set and the
// frame split by it, and the TopK's limit-th aggregate. Does not own the
// frame protocol (stage_knn_group_bound.cpp).

#include "stage_plan/stage_knn_group_bound_replay.hpp"

#include "api_boundary.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>

#include <cmath>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr auto kNoFloor = -std::numeric_limits<double>::infinity();

KeyIds key_ids(Env& env, Frame const& frame, std::vector<std::size_t> const& columns) {
  std::vector<std::shared_ptr<::cudf::column>> keep;
  std::vector<::cudf::column_view> keys;
  for (auto const ordinal : columns) {
    auto const column = semantic_field(env, frame, ordinal);
    if (column.kind == Column::Kind::kGeometry) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound geometry group key");
    }
    keep.emplace_back();
    keys.push_back(as_column(env, column, frame.rows, keep.back()));
  }
  GroupKeyRowIds ids{::cudf::table_view{keys}, env.stream, env.mr};
  return KeyIds{std::move(keep), std::move(ids)};
}

bool any_true(Env& env, ::cudf::column_view flags) {
  if (flags.size() == 0) return false;
  auto const any = ::cudf::reduce(flags, *::cudf::make_any_aggregation<::cudf::reduce_aggregation>(),
                                ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  return any->is_valid(env.stream) &&
         static_cast<::cudf::numeric_scalar<bool> const&>(*any).value(env.stream);
}

// `ids` sorted ascending, each once, NULL dropped.
std::unique_ptr<::cudf::column> sorted_unique(Env& env, ::cudf::column_view ids) {
  auto const valid = ::cudf::drop_nulls(::cudf::table_view{{ids}}, {0}, env.stream, env.mr);
  auto const sorted = ::cudf::sort(valid->view(), {}, {}, env.stream, env.mr);
  auto unique = ::cudf::unique(sorted->view(), {0}, ::cudf::duplicate_keep_option::KEEP_FIRST,
                               ::cudf::null_equality::EQUAL, env.stream, env.mr);
  return std::move(unique->release().front());
}

}

KeyIds query_key_ids(Env& env, KnnGroupBoundFacts const& facts, Frame const& query) {
  return key_ids(env, query, facts.tie_query_fields);
}

KeyIds top_key_ids(Env& env, KnnGroupBoundFacts const& facts, Frame const& top) {
  std::vector<std::size_t> columns;
  for (std::size_t key = 0; key < facts.tie_query_fields.size(); ++key) {
    std::size_t position = 0;
    while (position < facts.output_columns.size() && facts.output_columns[position] != key) {
      ++position;
    }
    if (position == facts.output_columns.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound key outside its output");
    }
    columns.push_back(position);
  }
  return key_ids(env, top, columns);
}

KeySet KeySet::of(Env& env, ::cudf::column_view ids) {
  KeySet set;
  set.null_ = ids.null_count() != 0;
  set.sorted_ = sorted_unique(env, ids);
  return set;
}

KeySet KeySet::of_sorted(Env& env, std::vector<::cudf::column_view> const& parts, bool null) {
  KeySet set;
  set.null_ = null;
  if (parts.empty()) {
    set.sorted_ = ::cudf::make_empty_column(::cudf::type_id::INT64);
  } else {
    // Each part is sorted and unique; their union is sorted once.
    auto const all = ::cudf::concatenate(parts, env.stream, env.mr);
    set.sorted_ = sorted_unique(env, all->view());
  }
  return set;
}

std::unique_ptr<::cudf::column> KeySet::members(Env& env, ::cudf::column_view ids) const {
  if (ids.size() == 0 || empty()) return nullptr;
  auto flags = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, ids.size(),
                                         ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  auto const set = sorted_->view();
  mark_members(ids,
               ::cuda::std::span<std::int64_t const>{set.data<std::int64_t>(),
                                                   static_cast<std::size_t>(set.size())},
               null_,
               ::cuda::std::span<std::uint8_t>{
                   reinterpret_cast<std::uint8_t*>(flags->mutable_view().data<bool>()),
                   static_cast<std::size_t>(ids.size())},
               env.stream);
  if (!any_true(env, flags->view())) return nullptr;
  return flags;
}

std::optional<Frame> rows_of_groups(Env& env, KnnGroupBoundFacts const& facts, Frame const& query,
                                    Frame const& top) {
  if (query.rows == 0 || top.rows == 0) return std::nullopt;
  auto const top_ids = top_key_ids(env, facts, top);
  auto const set = KeySet::of(env, top_ids.view());
  auto const ids = query_key_ids(env, facts, query);
  auto const flags = set.members(env, ids.view());
  if (flags == nullptr) return std::nullopt;
  return filter_relation(env, query, flags->view());
}

void RepeatedKeys::add(ChunkDuplicates chunk) {
  if (set_.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "repeated keys after sealing");
  }
  null_ = null_ || chunk.null_repeated;
  if (!chunk.keys.is_empty()) parts_.push_back(std::move(chunk));
}

void RepeatedKeys::seal(Env& env) {
  if (set_.has_value()) return;
  std::vector<::cudf::column_view> views;
  for (auto const& part : parts_) {
    views.emplace_back(::cudf::data_type{::cudf::type_id::INT64},
                       static_cast<::cudf::size_type>(part.keys.size()), part.keys.data(), nullptr,
                       0);
  }
  set_ = KeySet::of_sorted(env, views, null_);
  parts_.clear();
}

KeySplit RepeatedKeys::split(Env& env, KnnGroupBoundFacts const& facts, Frame const& query) const {
  if (!set_.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "repeated keys before sealing");
  }
  KeySplit split;
  auto const ids = query_key_ids(env, facts, query);
  auto const flags = set_->members(env, ids.view());
  if (flags == nullptr) {
    if (query.rows != 0) split.rest = query;
    return split;
  }
  auto repeated = filter_relation(env, query, flags->view());
  if (repeated.rows == query.rows) {
    split.repeated = query;
    return split;
  }
  auto const others = ::cudf::unary_operation(flags->view(), ::cudf::unary_operator::NOT,
                                            env.stream, env.mr);
  split.rest = filter_relation(env, query, others->view());
  split.repeated = std::move(repeated);
  return split;
}

double limit_average(Env& env, KnnGroupBoundFacts const& facts, Frame const& top) {
  if (facts.limit == 0 || static_cast<std::uint64_t>(top.rows) != facts.limit) return kNoFloor;
  std::size_t average = 0;
  while (average < facts.output_columns.size() &&
         facts.output_columns[average] != facts.tie_group_keys.size()) {
    ++average;
  }
  if (average == facts.output_columns.size()) return kNoFloor;
  std::shared_ptr<::cudf::column> keep;
  auto const column = as_column(env, top.columns[average], top.rows, keep);
  auto const element = ::cudf::get_element(column, static_cast<::cudf::size_type>(facts.limit - 1),
                                         env.stream, env.mr);
  if (element == nullptr || element->type().id() != ::cudf::type_id::FLOAT64 ||
      !element->is_valid(env.stream)) {
    return kNoFloor;
  }
  auto const value = static_cast<::cudf::numeric_scalar<double> const&>(*element).value(env.stream);
  return std::isfinite(value) ? value : kNoFloor;
}

}
