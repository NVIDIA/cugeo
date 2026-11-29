// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The generic relational helpers (stage_frame_ops.cpp) that stage runtimes
// share.

#include "stage_plan/stage_values.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// In row-error mode (Env::row_errors over `input`), FILTER and PROJECT drop
// the input rows marked.
[[nodiscard]] Frame apply_filter(Env& env, Relation const& filter, Frame const& input);
// FILTER `filter`'s condition over `input`'s rows, its row errors deferred
// (defer_column_errors), and, where its POINT_METRIC_SCAN strategy published
// one, the distance its ST_DWithin conjunct measured for each row of `input`
// (FLOAT64, `input.rows` entries, NULL where the conjunct is not TRUE), which
// the rows it keeps carry as Frame::distance (contracts/carried-geometry.md).
struct FilterCondition final {
  Column value;
  std::shared_ptr<::cudf::column> distance;
};
[[nodiscard]] FilterCondition filter_condition(Env& env, Relation const& filter,
                                               Frame const& input);
[[nodiscard]] Frame apply_project(Env& env, Relation const& project, Frame const& input);
// The same, evaluating only the items `demanded` marks; every other item is
// an absent column (absent_column), which no later reader of the frame reads.
[[nodiscard]] Frame apply_project(Env& env, Relation const& project, Frame const& input,
                                  std::vector<bool> const& demanded);
// Item `i` of `project` over `input`, as apply_project computes it.
[[nodiscard]] Column project_item(Env& env, Relation const& project, std::size_t i,
                                  Frame const& input);
// The first min(limit, rows) rows of `input` in the relation's key order,
// then ascending row id.
[[nodiscard]] Frame ordered(Env& env, Relation const& relation, Frame const& input,
                            std::uint64_t limit);
// The same rows as ordered, in no particular order: `input` itself when it
// holds at most `limit` rows, else the rows select_ordered_limit selects by
// the same keys in `scratch`. A TopK's candidates from one chunk or page,
// which merge exactly with the candidates of others.
[[nodiscard]] Frame top_rows(Env& env, Relation const& relation, Frame const& input,
                             std::uint64_t limit, BoundaryOrderedLimitScratch& scratch);
// The positions (INT32) in `input` of the rows top_rows selects, for an
// input of more than `limit` rows: only its key fields need values.
[[nodiscard]] std::unique_ptr<::cudf::column> top_positions(Env& env, Relation const& relation,
                                                            Frame const& input,
                                                            std::uint64_t limit,
                                                            BoundaryOrderedLimitScratch& scratch);
// The rows of ordered, in its order, by order_ordered_limit in `scratch`: a
// TopK's merged candidates and its winners.
[[nodiscard]] Frame ordered_top_rows(Env& env, Relation const& relation, Frame const& input,
                                     std::uint64_t limit, BoundaryOrderedLimitScratch& scratch);
// libcudf ordering columns for SQL sort keys: each key's ASC/DESC and NULLS
// FIRST/LAST, Float64 by PostgreSQL's total order (float64_keys), NUMERIC
// by its printed value (numeric_order_keys: 1.5 and 1.50 are equal), TEXT
// by its UTF-8 bytes (C collation). Equal keys have equal columns, so the
// columns also decide SQL peers. `keep` owns what the views need.
struct OrderKeyColumns final {
  std::vector<std::shared_ptr<::cudf::column>> keep;
  std::vector<::cudf::column_view> keys;
  std::vector<::cudf::order> orders;
  std::vector<::cudf::null_order> nulls;
};
void append_order_keys(Env& env, std::span<SortKey const> keys, Frame const& input,
                       OrderKeyColumns& out);
// The most rows one stage frame holds: ::cudf::size_type's maximum, or
// StageRuntimeTestHooks::frame_row_bound when a test sets it.
[[nodiscard]] ::cudf::size_type frame_row_bound() noexcept;
// `parts` in order (owned or resident), copied once. Raises `too_many_rows`
// when they hold more than frame_row_bound() rows: CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED
// where the result is a stage's whole output relation, which no partitioning
// shrinks; CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED where smaller chunks or partitions hold
// fewer rows.
[[nodiscard]] Frame concatenate(Env& env, std::vector<Frame> const& parts,
                                cugeo_geometry_cudf_status too_many_rows);

}
