// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_keyed_spool.hpp"
#include "stage_plan/stage_spool_set.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/table/table.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class MergingSpool final {
 public:
  // Resident rows, over all ranges, below which no merge runs.
  static constexpr std::uint64_t kMergeRows = std::uint64_t{1} << 22;
  // Resident pieces in a range at which it merges whatever its rows, so
  // many small frames do not each hold a piece.
  static constexpr std::size_t kMergePieces = 64;
  // Device bytes a merge needs per stored byte (the rows, the hash groupby),
  // and the merged rows held beside them.
  static constexpr std::uint64_t kMergeWorking = 5;

  using Merge = KeyedSpool::Reduce;

  // `distinct_adds`: every added table already holds one row per merge key
  // (so a range of one added table needs no merge to finish).
  // `reducing`: the merge removes rows a key does not need rather than
  // folding a key's rows into one (a hull's interior Points), so a merge
  // that keeps most of its rows backs off whether or not it was sliced.
  MergingSpool(std::size_t key_count, Merge merge, bool distinct_adds, bool reducing = false);

  [[nodiscard]] KeyedSpool& spool() noexcept { return spool_; }
  [[nodiscard]] KeyedSpool const& spool() const noexcept { return spool_; }

  // Adds `rows` (resident), then merges the ranges due. When adding runs out
  // of device memory the spool is as it was and `rows` stays the caller's.
  void add(Env& env, std::unique_ptr<::cudf::table>&& rows);
  // Merges the ranges due (after rows were held through spool()).
  void merge_due(Env& env);
  // Merges the resident rows of each of ranges [first, last) that grew
  // since its last merge (grown_since_merge), whatever its thresholds and
  // back-off, batched (before they spill).
  void merge_ranges(Env& env, std::size_t first, std::size_t last);

  // The rows of ranges [first, last), which the spool no longer holds until
  // restore() gives them back.
  struct Finished final {
    KeyedSpool::Taken taken;
    // The taken rows merged, or nullptr: view() is what was taken.
    std::unique_ptr<::cudf::table> merged;
    // The merged rows, or the taken rows. Builds the view's column vector on
    // the host: throws std::bad_alloc when host memory is exhausted.
    [[nodiscard]] ::cudf::table_view view() const {
      return merged != nullptr ? merged->view() : taken.view();
    }
    [[nodiscard]] bool empty() const noexcept { return merged == nullptr && taken.empty(); }
    // Makes release() succeed (copies one packed piece taken as it is).
    void own(Env& env);
    // The rows owned (after own()); nothing is left to restore. Throws
    // std::bad_alloc when host memory is exhausted, and the rows are then
    // still held, restorable.
    [[nodiscard]] std::unique_ptr<::cudf::table> release();
  };
  // The rows of ranges [first, last), merged to one row per merge key when
  // `distinct` (otherwise only as far as batching needs); rows are taken
  // `batch` at once. On a failure the spool is as it was.
  [[nodiscard]] Finished finish(Env& env, std::size_t first, std::size_t last,
                                KeyedSpool::Batch batch, bool distinct);
  // Gives back what finish() took.
  void restore(Finished&& finished) noexcept { spool_.restore(std::move(finished.taken)); }
  // finish() owned and kept: nullptr when there is none. Consumes the ranges.
  [[nodiscard]] std::unique_ptr<::cudf::table> finish_rows(Env& env, std::size_t first,
                                                         std::size_t last,
                                                         KeyedSpool::Batch batch, bool distinct);

 private:
  // Merges `due` (ascending ranges) in batches of the merge limit; a failed
  // batch is retried in halves, and a failed range backs off.
  void merge_batched(Env& env, std::vector<std::size_t> const& due);
  // Merges `batch` failure-atomically and sets its ranges' marks; whether it
  // merged. A merge in slices takes no table past `limit` by
  // KeyedSpool::bytes_of; a whole merge can pass it by the slack
  // KeyedSpool::reduce_resident states.
  bool merge_now(Env& env, std::vector<std::size_t> const& batch, std::uint64_t limit);
  // Whether range `r` holds new pieces, or one unreduced added piece;
  // first lowers its marks to
  // what it still holds resident, since spilled or taken rows leave them.
  bool grown_since_merge(std::size_t r);

  KeyedSpool spool_;
  Merge merge_;
  bool distinct_adds_{};
  bool reducing_{};
};

}
