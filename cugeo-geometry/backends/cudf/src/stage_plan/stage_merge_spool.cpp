// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the merging spool (see stage_merge_spool.hpp): when ranges merge, how
// many merge at once, their back-off, and the batched, restorable finish.
// Does not own the merge itself or the partition and spill policy.

#include "stage_plan/stage_merge_spool.hpp"

#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/concatenate.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using TablePtr = std::unique_ptr<::cudf::table>;

// The most rows one merge or finish batch takes (half a column).
constexpr auto kBatchRows =
    static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) / 2;
// The largest back-off of a range whose merges keep failing.
constexpr std::uint64_t kMostBackoff = std::uint64_t{1} << 20;
constexpr KeyedSpool::Counters kMergeCounters{&Env::Hulls::merge_batched_reductions,
                                              &Env::Hulls::merge_reduction_batches,
                                              &Env::Hulls::merge_skipped_reductions};

std::uint64_t merge_rows() {
  auto const* hooks = stage_runtime_test_hooks();
  return hooks != nullptr && hooks->merge_rows != 0 ? hooks->merge_rows
                                                    : MergingSpool::kMergeRows;
}

std::uint64_t saturating_multiply(std::uint64_t left, std::uint64_t right) noexcept {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

}

MergingSpool::MergingSpool(std::size_t key_count, Merge merge, bool distinct_adds,
                           bool reducing)
    : spool_(key_count), merge_(std::move(merge)), distinct_adds_(distinct_adds),
      reducing_(reducing) {}

void MergingSpool::add(Env& env, TablePtr&& rows) {
  spool_.add(env, std::move(rows));
  merge_due(env);
}

void MergingSpool::merge_due(Env& env) {
  auto const floor = std::max<std::uint64_t>(merge_rows() / spool_.ranges(), 1);
  std::optional<std::uint64_t> headroom;
  std::vector<std::size_t> due;
  for (std::size_t r = 0; r < spool_.ranges(); ++r) {
    if (!grown_since_merge(r)) continue;
    auto const& marks = spool_.marks(r);
    auto const resident = spool_.resident_rows(r);
    auto const pieces = static_cast<std::uint64_t>(spool_.resident_pieces(r));
    auto const backoff = std::max<std::uint64_t>(marks.backoff, 1);
    if (pieces - marks.held_pieces >=
            saturating_multiply(std::max<std::uint64_t>(kMergePieces, marks.held_pieces),
                                backoff) ||
        resident - marks.held >=
            saturating_multiply(std::max(floor, 2 * marks.held), backoff)) {
      due.push_back(r);
      continue;
    }
    // Pieces of a few rows each hold whole device allocations: a range
    // merges while its merge still fits well within the headroom, so under
    // a small device budget the pieces do not fill it first.
    if (!headroom) headroom = hull_device_headroom(env);
    auto const bytes = spool_.resident_bytes(r) - marks.merged_bytes;
    if (bytes > saturating_multiply(std::max(*headroom / (2 * kMergeWorking), marks.held_bytes),
                                    backoff)) {
      due.push_back(r);
    }
  }
  merge_batched(env, due);
}

void MergingSpool::merge_ranges(Env& env, std::size_t first, std::size_t last) {
  std::vector<std::size_t> due;
  for (auto r = first; r < last && r < spool_.ranges(); ++r) {
    if (grown_since_merge(r)) due.push_back(r);
  }
  merge_batched(env, due);
}

bool MergingSpool::grown_since_merge(std::size_t r) {
  auto& marks = spool_.marks(r);
  auto const pieces = static_cast<std::uint64_t>(spool_.resident_pieces(r));
  marks.held = std::min(marks.held, spool_.resident_rows(r));
  marks.held_pieces = std::min(marks.held_pieces, pieces);
  marks.held_bytes = std::min(marks.held_bytes, spool_.resident_bytes(r));
  marks.merged_bytes = std::min(marks.merged_bytes, spool_.resident_bytes(r));
  return pieces > marks.held_pieces &&
         (pieces > 1 || (!distinct_adds_ && spool_.resident_rows(r) > marks.held));
}

bool MergingSpool::merge_now(Env& env, std::vector<std::size_t> const& batch,
                             std::uint64_t limit) {
  auto const done = spool_.reduce_resident(env, batch, merge_, kMergeCounters,
                                           KeyedSpool::Batch{kBatchRows, limit});
  if (!done) return false;
  env.hull.merge_max_reduced_bytes =
      std::max(env.hull.merge_max_reduced_bytes, done->max_table_bytes);
  auto const poor = (done->sliced || reducing_) && 2 * done->after > done->before;
  for (auto const r : batch) {
    auto& marks = spool_.marks(r);
    marks.held = spool_.resident_rows(r);
    marks.backoff =
        poor ? std::min(saturating_multiply(std::max<std::uint64_t>(marks.backoff, 1), 2),
                        kMostBackoff)
             : 1;
    marks.held_pieces = done->sliced ? spool_.resident_pieces(r) : 0;
    marks.held_bytes = done->sliced ? spool_.resident_bytes(r) : 0;
    marks.merged_bytes = spool_.resident_bytes(r);
  }
  return true;
}

void MergingSpool::merge_batched(Env& env, std::vector<std::size_t> const& due) {
  HullSpan const span{env, &Env::Hulls::reduce_ns};
  auto const limit = hull_batch_bytes(env, kMergeWorking);
  // Short of device memory a batch stays as it was: its halves are tried
  // apart, and a range that still fails alone merges again only once it has
  // grown past its doubled thresholds.
  auto const retry = [&](auto const& self, std::vector<std::size_t> const& batch) -> void {
    if (merge_now(env, batch, limit)) return;
    if (batch.size() == 1) {
      auto& marks = spool_.marks(batch.front());
      marks.backoff = std::min(saturating_multiply(std::max<std::uint64_t>(marks.backoff, 1), 2),
                               kMostBackoff);
      return;
    }
    auto const middle = batch.begin() + static_cast<std::ptrdiff_t>(batch.size() / 2);
    self(self, std::vector<std::size_t>(batch.begin(), middle));
    self(self, std::vector<std::size_t>(middle, batch.end()));
  };
  for (std::size_t begin = 0; begin < due.size();) {
    // Consecutive due ranges while their resident bytes fit the limit,
    // merged as one table and routed back to their ranges; a range past the
    // limit merges alone, in row slices the limit bounds.
    auto end = begin;
    std::uint64_t bytes = 0;
    std::uint64_t rows = 0;
    while (end < due.size()) {
      auto const range_bytes = spool_.resident_bytes(due[end]);
      auto const range_rows = spool_.resident_rows(due[end]);
      if (end != begin && (bytes + range_bytes > limit || rows + range_rows > kBatchRows)) break;
      bytes += range_bytes;
      rows += range_rows;
      ++end;
    }
    retry(retry, std::vector<std::size_t>(due.begin() + static_cast<std::ptrdiff_t>(begin),
                                          due.begin() + static_cast<std::ptrdiff_t>(end)));
    begin = end;
  }
}

void MergingSpool::Finished::own(Env& env) {
  if (merged == nullptr && !taken.empty() && !taken.releasable()) {
    merged = std::make_unique<::cudf::table>(taken.view(), env.stream, env.mr);
  }
}

TablePtr MergingSpool::Finished::release() {
  return merged != nullptr ? std::move(merged) : taken.release();
}

MergingSpool::Finished MergingSpool::finish(Env& env, std::size_t first, std::size_t last,
                                            KeyedSpool::Batch batch, bool distinct) {
  Finished out;
  out.taken = spool_.take(env, first, last, batch);
  if (out.taken.empty()) return out;
  try {
    if (!out.taken.more()) {
      // A take of one logical part (an added table, or a part a merge kept)
      // holds one row per merge key when the added tables do; a spilled blob
      // of several parts may repeat a key.
      if (distinct && !(out.taken.parts() == 1 && distinct_adds_)) {
        out.merged = merge_(env, out.taken.view());
      }
      return out;
    }
    out.merged = merge_(env, out.taken.view());
    while (out.taken.more()) {
      // Each later batch at least as large as the merged rows so far, so a
      // range of many distinct keys is merged a logarithmic number of times.
      auto grown = batch;
      grown.rows =
          std::min(std::max(grown.rows, static_cast<std::uint64_t>(out.merged->num_rows())),
                   kBatchRows);
      grown.bytes = std::max<std::uint64_t>(grown.bytes, out.merged->alloc_size());
      out.taken.absorb(spool_.take(env, first, last, grown));
      auto const both = ::cudf::concatenate(
          std::vector<::cudf::table_view>{out.merged->view(), out.taken.view()}, env.stream,
          env.mr);
      out.merged = merge_(env, both->view());
    }
  } catch (...) {
    spool_.restore(std::move(out.taken));
    throw;
  }
  return out;
}

TablePtr MergingSpool::finish_rows(Env& env, std::size_t first, std::size_t last,
                                   KeyedSpool::Batch batch, bool distinct) {
  auto finished = finish(env, first, last, batch, distinct);
  if (finished.empty()) return nullptr;
  try {
    finished.own(env);
    return finished.release();
  } catch (...) {
    restore(std::move(finished));
    throw;
  }
}

}
