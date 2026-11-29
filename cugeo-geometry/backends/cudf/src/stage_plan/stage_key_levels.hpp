// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Distinct key tuples numbered densely from 0 in the order they are added,
// held as immutable levels: each level owns the tuples of one run of ids
// and a hash index over them (cudf_compat::distinct_index). Tuples compare
// by exact equality, NULLs equal. append() adds one level of new tuples, then
// merges adjacent levels while the newer holds at least half the older's
// rows, so G tuples take at most B(G) = floor(log2 G) + 1 levels with every
// due merge run. A merge grows the level a tuple is in by at least half, so
// a tuple first added in a level of s tuples is copied into at most
// 1 + log_{3/2}(G / s) levels over its life. Copies share levels: appending
// to a copy leaves the original as it was.

#include "cudf_compat.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// The test hooks' injected out-of-memory in a generic AGGREGATE state step
// (StageRuntimeTestHooks::aggregate_fail_*); nothing without hooks.
void injected_aggregate_step_failure();

class KeyLevels final {
 public:
  // What append() did: merges run, merges skipped, and the tuples it copied
  // into levels (the new level's included).
  struct Counts final {
    std::uint64_t merges{};
    std::uint64_t skipped{};
    std::uint64_t indexed{};
  };

  // The id of each row of `keys` (the levels' column types), -1 where no
  // level holds the row: INT32 from env.mr, enqueued on env.stream.
  [[nodiscard]] rmm::device_uvector<std::int32_t> probe(Env& env, ::cudf::table_view keys) const;
  // Adds `fresh` (distinct tuples no level holds, at least one row) as ids
  // [size(), size() + rows), then runs the merges due. A merge that runs out
  // of device memory (rmm::out_of_memory, or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) is
  // skipped while at most 2 B(G) levels remain, and rethrown otherwise;
  // `fail_merges` injects that failure into every merge that could be
  // skipped. A failure leaves every tuple held before with its id; append to
  // a copy to keep the levels as they were.
  void append(Env& env, std::unique_ptr<::cudf::table> fresh, Counts& counts,
              bool fail_merges = false);
  // Every tuple in id order, one column per key (empty, with no level),
  // building no index: a level's own columns when there is one, else their
  // concatenation from env.mr.
  [[nodiscard]] std::vector<std::shared_ptr<::cudf::column>> tuples(Env& env) const;

  [[nodiscard]] ::cudf::size_type size() const noexcept { return size_; }
  [[nodiscard]] std::size_t levels() const noexcept { return levels_.size(); }
  // Device bytes the levels' tuples hold (their columns' allocations; the
  // indexes left out).
  [[nodiscard]] std::uint64_t bytes() const noexcept;

 private:
  struct Level final {
    ::cudf::size_type first{};
    std::vector<std::shared_ptr<::cudf::column>> columns;
    // Over `columns`, which it views: declared after them.
    std::unique_ptr<cudf_compat::distinct_index> index;
    [[nodiscard]] ::cudf::table_view view() const;
    [[nodiscard]] std::uint64_t rows() const noexcept {
      return static_cast<std::uint64_t>(columns.front()->size());
    }
  };
  [[nodiscard]] static std::shared_ptr<Level const> level(Env& env, ::cudf::size_type first,
                                                          std::unique_ptr<::cudf::table> keys);
  // Levels [first, last) merged into one.
  [[nodiscard]] std::shared_ptr<Level const> merged(Env& env, std::size_t first,
                                                    std::size_t last) const;

  std::vector<std::shared_ptr<Level const>> levels_;
  ::cudf::size_type size_{};
};

}  // namespace cugeo::geometry::cudf::detail::stage
