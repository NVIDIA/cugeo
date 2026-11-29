// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Group ids must remain stable across chunks and replay passes.

#include "stage_plan/stage_knn_group_bound_rule.hpp"
#include "stage_plan/stage_values.hpp"
#include "streamed_key_disjointness.hpp"
#include "streamed_key_duplicates.hpp"

#include <cudf/column/column.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// Key ids of a frame's rows, and the key columns they may view: a single
// Int64 key's ids are that column, materialized here when the key is a
// scalar, so `keep` lives as long as the ids.
struct KeyIds final {
  std::vector<std::shared_ptr<::cudf::column>> keep;
  GroupKeyRowIds ids;
  [[nodiscard]] ::cudf::column_view view() const noexcept { return ids.view(); }
};

// Key ids of `frame`'s rows over the group keys in TopK tie order: the query
// columns at tie_query_fields (a query frame), or the TOP_K input's key
// columns (a TopK frame). The same key tuple gets the same id in both.
[[nodiscard]] KeyIds query_key_ids(Env& env, KnnGroupBoundFacts const& facts, Frame const& query);
[[nodiscard]] KeyIds top_key_ids(Env& env, KnnGroupBoundFacts const& facts, Frame const& top);

// A set of key ids (sorted, each once) and whether the NULL id is a member.
class KeySet final {
 public:
  // The ids of `ids`' rows.
  [[nodiscard]] static KeySet of(Env& env, ::cudf::column_view ids);
  // The union of sorted, duplicate-free parts, `null` for the NULL id.
  [[nodiscard]] static KeySet of_sorted(Env& env, std::vector<::cudf::column_view> const& parts,
                                        bool null);
  [[nodiscard]] bool empty() const noexcept { return sorted_->size() == 0 && !null_; }
  // BOOL8 flags per id (true: a member), or nullptr when no id is.
  [[nodiscard]] std::unique_ptr<::cudf::column> members(Env& env, ::cudf::column_view ids) const;

 private:
  std::unique_ptr<::cudf::column> sorted_;
  bool null_{};
};

// The rows of `query` whose group key is one of `top`'s (a TopK frame);
// nullopt when none is.
[[nodiscard]] std::optional<Frame> rows_of_groups(Env& env, KnnGroupBoundFacts const& facts,
                                                  Frame const& query, Frame const& top);

// A frame split by key membership in the repeated-key set: `repeated` holds
// the rows whose key is in D, `rest` the others. A part without rows is
// nullopt; a part holding every row is the input frame itself (so a whole
// chunk keeps the geometry alignment the fast path uses).
struct KeySplit final {
  std::optional<Frame> repeated;
  std::optional<Frame> rest;
};

class RepeatedKeys final {
 public:
  // Records one chunk's report (pass 1).
  void add(ChunkDuplicates chunk);
  // Whether any key (or NULL) repeated so far.
  [[nodiscard]] bool any() const noexcept { return !parts_.empty() || null_; }
  // Merges the recorded reports into one key set; idempotent. Required
  // before split().
  void seal(Env& env);
  [[nodiscard]] KeySplit split(Env& env, KnnGroupBoundFacts const& facts,
                               Frame const& query) const;

 private:
  std::vector<ChunkDuplicates> parts_;
  std::optional<KeySet> set_;
  bool null_{};
};

// The limit-th aggregate of `top` (a TopK frame) once it holds `limit`
// rows; -infinity otherwise, and for a NULL or non-finite aggregate.
[[nodiscard]] double limit_average(Env& env, KnnGroupBoundFacts const& facts, Frame const& top);

}
