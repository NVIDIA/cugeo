// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Labels of distinct group key tuples.
//
// Owns: a dictionary of distinct key tuples (one column per key) and each
// tuple's label, its dictionary row as INT32. Tuples compare as the generic
// AGGREGATE groups keys that group as they are (grouping_column() nullptr):
// exact equality, NULLs equal. The dictionary only grows, so a tuple keeps
// its label for the dictionary's life and labels are dense in [0, size()).
// The tuples are key levels (KeyLevels, stage_key_levels.hpp): labelling
// probes them and appends a level of the new tuples, so a tuple is copied
// into at most 1 + log_{3/2} size() levels however many frames bring tuples.
// Keys are labelled by the first of these that applies:
// - lazy gathers (Column::lazy) through one map of the dictionary's own value
//   columns: the map is the labels;
// - lazy gathers through one map of source columns, when labelling every
//   source row at once fits the device memory a join page may plan on
//   (Env::page_bytes; a strings key's size is read once, a host
//   synchronization): every source row is labelled (its new tuples added)
//   the first time a map of that source comes, and each map's labels are
//   those rows' labels gathered, so a join's resident build input is
//   labelled once while it stays; a map of other source columns replaces
//   the kept source;
// - otherwise each row is looked up, the frame's new tuples added first:
//   the dictionary holds the tuples frames carried. A source whose
//   labelling does not fit, or fails, is looked up while it is kept.
// The dictionary stays resident while its tuples, with an index estimate per
// tuple, fit Env::page_bytes as each frame's new tuples come; a frame whose
// new tuples would pass it raises Unresident, the dictionary as it was, and
// the owner then holds the keys by value.
// Does not own: which keys are labelled. The dictionary and the kept
// source's labels (one INT32 per source row) stay resident (never spilled).

#include "stage_plan/stage_key_levels.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <exception>
#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class KeyDictionary final {
 public:
  // labels() would grow the dictionary past the device memory it may hold.
  struct Unresident final : std::exception {
    [[nodiscard]] char const* what() const noexcept override {
      return "group key dictionary cannot stay resident";
    }
  };

  // `types`: the physical type of each key column.
  explicit KeyDictionary(std::vector<::cudf::data_type> const& types);

  // The label of each row of `keys` (one Column per dictionary column, of
  // its type; a scalar is its value on every one of `rows` rows): INT32,
  // `rows` rows, no nulls. Fails with the dictionary as it was (labels given
  // before stay valid): Unresident when the rows' new tuples would not stay
  // resident; CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED when the dictionary would pass
  // INT32 labels.
  [[nodiscard]] std::shared_ptr<::cudf::column> labels(Env& env, std::vector<Column> const& keys,
                                                     ::cudf::size_type rows);
  // Closes the dictionary for values(): its tuples as one column per key,
  // the levels and their indexes dropped. A failure leaves the dictionary as
  // it was. After it, labels() takes only keys that are lazy gathers of the
  // dictionary's own columns (else CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE).
  void collapse(Env& env);
  // Dictionary column `key`: the value of each label. After collapse().
  [[nodiscard]] Column values(std::size_t key) const;
  [[nodiscard]] ::cudf::size_type size() const noexcept {
    return values_.empty() ? levels_.size() : values_.front()->size();
  }
  [[nodiscard]] std::size_t keys() const noexcept { return types_.size(); }

 private:
  // Labels of every row of `rows`, adding the new tuples.
  [[nodiscard]] std::shared_ptr<::cudf::column> insert(Env& env, ::cudf::table_view rows);
  // Whether every key is a lazy gather of the dictionary's own columns.
  [[nodiscard]] bool own_values(std::vector<Column> const& keys) const;

  std::vector<::cudf::data_type> types_;
  KeyLevels levels_;
  // After collapse(): the tuples, one column per key.
  std::vector<std::shared_ptr<::cudf::column>> values_;
  std::vector<Column> source_;
  // Null while source_ is looked up.
  std::shared_ptr<::cudf::column> source_labels_;
};

}  // namespace cugeo::geometry::cudf::detail::stage
