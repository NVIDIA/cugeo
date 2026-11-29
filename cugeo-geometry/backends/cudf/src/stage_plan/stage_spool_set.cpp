// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the spool set (see stage_spool_set.hpp): the device headroom, range
// limit and batch size, and the partition, split, spill and finish-step
// policy over the spools of one key. Does not own the spools' ranges,
// pieces and host blobs (stage_keyed_spool.cpp), or what the rows mean or
// how they reduce.

#include "stage_plan/stage_spool_set.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr auto kMaxRows = static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());
constexpr auto kAllHashes = std::numeric_limits<std::uint64_t>::max();
// Held rows per range below which a range is not split (partition, re-split).
constexpr std::uint64_t kRangeRows = 4096;
// The most hash bits one re-split adds, so a range that splitting cannot
// shrink (one heavy group) is found before it is cut into thousands.
constexpr std::uint32_t kSplitBits = 8;
// Device bytes a streamed chunk's read needs per byte it produces.
constexpr std::uint64_t kInputReadFactor = 2;
// Spill blobs: a quarter of the range limit, within these bounds.
constexpr std::uint64_t kMinimumBlob = std::uint64_t{1} << 20;
constexpr std::uint64_t kMaximumBlob = std::uint64_t{256} << 20;

std::uint64_t saturating_multiply(std::uint64_t left, std::uint64_t right) noexcept {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

// ceil(log2(value)), 0 for 0 and 1.
std::uint32_t ceil_log2(std::uint64_t value) noexcept {
  return value <= 1 ? 0 : static_cast<std::uint32_t>(std::bit_width(value - 1));
}

// Runs `step`; false when it ran out of device memory (rmm::out_of_memory,
// or the spatial SDK's refusal past its capacity, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED).
template <class Fn>
bool fits(Fn&& step) {
  try {
    step();
    return true;
  } catch (rmm::out_of_memory const&) {
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) throw;
  }
  return false;
}

}

std::uint64_t hull_device_headroom(Env& env) {
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->hull_device_headroom != 0) {
    return hooks->hull_device_headroom;
  }
  return env.available_device_bytes();
}

namespace {

std::uint64_t bytes_floor() {
  auto const* hooks = stage_runtime_test_hooks();
  return hooks != nullptr && hooks->hull_bytes_floor != 0 ? hooks->hull_bytes_floor
                                                          : kRangeBytesFloor;
}

}

std::uint64_t hull_range_limit(Env& env, std::uint64_t working) {
  auto const* hooks = stage_runtime_test_hooks();
  if (hooks != nullptr && hooks->hull_range_bytes != 0) {
    return std::max(hooks->hull_range_bytes, bytes_floor());
  }
  return hull_batch_bytes(env, working);
}

std::uint64_t hull_batch_bytes(Env& env, std::uint64_t working) {
  return std::max(hull_device_headroom(env) / std::max<std::uint64_t>(working, 1), bytes_floor());
}

bool SpoolSet::partitioned() const noexcept {
  return !spools_.empty() && spools_.front()->ranges() > 1;
}

std::size_t SpoolSet::ranges() const noexcept {
  return spools_.empty() ? 1 : spools_.front()->ranges();
}

void SpoolSet::partition(Env& env, std::uint64_t state_bytes) {
  if (spools_.empty() || partitioned() || spools_.front()->key_count() == 0) return;
  std::uint32_t bits = 0;
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->hull_partition_bits != 0) {
    bits = hooks->hull_partition_bits;
  } else {
    // At least 256 ranges; more when the state is already large beside the
    // headroom, so each range stays a small part of it as the state grows,
    // but no more than one per kRangeRows rows held.
    std::uint64_t rows = 0;
    for (auto const* spool : spools_) rows = std::max(rows, spool->rows());
    auto const headroom = std::max<std::uint64_t>(hull_device_headroom(env), 1);
    auto const wanted =
        std::min(std::max<std::uint64_t>(saturating_multiply(state_bytes, 512) / headroom, 256),
                 std::max<std::uint64_t>(rows / kRangeRows, 256));
    bits = ceil_log2(wanted);
  }
  bits = std::min(bits, KeyedSpool::kMaximumDepth);
  KeyedSpool::split(env, spools_, 0, bits);
  env.hull.partition_bits = bits;
  env.hull.max_depth = std::max<std::uint64_t>(env.hull.max_depth, bits);
}

void SpoolSet::split_oversized(Env& env, std::size_t range, std::uint64_t limit) {
  auto const* hooks = stage_runtime_test_hooks();
  // The test hook's limit splits ranges down to two rows.
  auto const least = hooks != nullptr && hooks->hull_range_bytes != 0 ? 1 : kRangeRows;
  auto& front = *spools_.front();
  if (front.key_count() == 0) return;
  auto const bytes_of = [&](std::size_t r) {
    std::uint64_t bytes = 0;
    for (auto const* spool : spools_) bytes += spool->bytes(r);
    return bytes;
  };
  while (true) {
    auto const bytes = bytes_of(range);
    std::uint64_t rows = 0;
    for (auto const* spool : spools_) rows = std::max(rows, spool->rows(range));
    auto const depth = front.depth(range);
    if (bytes <= limit || bytes < front.split_floor(range) ||
        depth >= KeyedSpool::kMaximumDepth || rows < 2 * least) {
      return;
    }
    // Twice the ranges the bytes need (hash imbalance), no more than one per
    // `least` rows, and no more than kSplitBits at once.
    auto const k = std::min({std::max<std::uint32_t>(ceil_log2(saturating_multiply(
                                                         (bytes + limit - 1) / limit, 2)),
                                                     1),
                             std::max<std::uint32_t>(ceil_log2(rows / least), 1), kSplitBits,
                             KeyedSpool::kMaximumDepth - depth});
    KeyedSpool::split(env, spools_, range, k);
    ++env.hull.splits;
    env.hull.max_depth = std::max<std::uint64_t>(env.hull.max_depth, depth + k);
    // A part that kept nearly every byte holds one group (or a few whose
    // hashes agree this deep): splitting it again would only cut more empty
    // ranges, so it waits until it has doubled.
    auto const parts = std::size_t{1} << k;
    for (auto r = range; r < range + parts; ++r) {
      auto const part = bytes_of(r);
      if (saturating_multiply(part, 8) > saturating_multiply(bytes, 7)) {
        front.set_split_floor(r, saturating_multiply(part, 2));
      }
    }
  }
}

void SpoolSet::relieve(Env& env, std::uint64_t frame_bytes) {
  HullSpan const span{env, &Env::Hulls::relieve_ns};
  // Partitions, splits and spills that run out of device memory leave the
  // state as it was, so relief that fails is only skipped: a step that then
  // lacks room spills in with_room().
  static_cast<void>(fits([&] { relieve_now(env, frame_bytes); }));
}

void SpoolSet::relieve_now(Env& env, std::uint64_t frame_bytes) {
  if (spools_.empty()) return;
  std::uint64_t state = 0;
  for (auto const* spool : spools_) state += spool->resident_bytes();
  auto const* hooks = stage_runtime_test_hooks();
  ++relieves_;
  auto const forced_bits = hooks != nullptr && hooks->hull_partition_bits != 0;
  if (forced_bits && relieves_ > hooks->hull_partition_after) {
    static_cast<void>(fits([&] { partition(env, state); }));
  }
  auto headroom = hull_device_headroom(env);
  // A working reserve for the frames still to come (their join pages,
  // members and splits): eight frames' state, and an eighth of what the
  // query can hold at all; plus the next streamed chunk's read (its decoded
  // columns, and as much again for the reader's pages or the WKB decode's
  // output beside them). It follows the current reading, growing at once
  // but shrinking only past a quarter below, so a noisy reading does not
  // toggle spilling.
  auto const frames = std::max(saturating_multiply(frame_bytes, 8), (headroom + state) / 8);
  auto const read = saturating_multiply(env.input_read_bytes, kInputReadFactor);
  auto const wanted = frames > std::numeric_limits<std::uint64_t>::max() - read
                          ? std::numeric_limits<std::uint64_t>::max()
                          : frames + read;
  if (wanted > reserve_ || saturating_multiply(wanted, 4) < saturating_multiply(reserve_, 3)) {
    reserve_ = wanted;
  }
  // Partition once the state is as large as half the headroom left, or
  // before it must spill, so its reductions, spills and finish work one
  // range at a time.
  auto const limit = hull_range_limit(env, working_);
  if (!forced_bits && !partitioned() &&
      (saturating_multiply(state, 2) > headroom || headroom < reserve_)) {
    auto const tried = [&] { return fits([&] { partition(env, state); }); };
    // Short of the device memory to partition while it must spill, the
    // state spills as one range and partitions again from the host, one
    // blob at a time; failing that, the finish splits it.
    if (!tried() && headroom < reserve_ && resident(0)) {
      spill_from(env, 0, ranges(), limit);
      static_cast<void>(tried());
    }
  }
  // A re-split that runs out of device memory leaves its range as it was
  // and ends the re-splits; the spill below still runs.
  if (partitioned()) {
    for (std::size_t r = 0; r < ranges(); ++r) {
      if (!fits([&] { split_oversized(env, r, limit); })) break;
    }
  }
  if (hooks != nullptr && hooks->hull_spill_ranges != 0) {
    auto const count = std::min<std::uint64_t>(hooks->hull_spill_ranges, ranges());
    auto first = ranges() - static_cast<std::size_t>(count);
    while (first < ranges() && !resident(first)) ++first;
    spill_from(env, first, ranges(), limit);
    return;
  }
  if (headroom >= reserve_) return;
  // From the last range back until the headroom would hold twice the
  // reserve (counting the resident bytes each spill frees, without
  // re-reading the device).
  auto first = ranges();
  while (first > 0 && headroom < saturating_multiply(reserve_, 2)) {
    headroom += resident_bytes(--first);
  }
  while (first < ranges() && !resident(first)) ++first;
  spill_from(env, first, ranges(), limit);
}

std::uint64_t SpoolSet::spill_at_least(Env& env, std::uint64_t bytes, std::size_t from) {
  std::uint64_t state = 0;
  for (auto const* spool : spools_) state += spool->resident_bytes();
  if (state == 0) return 0;
  if (!partitioned()) {
    if (from != 0) return 0;
    // Partitioning needs device memory; when it has none the state spills
    // as one range.
    static_cast<void>(fits([&] { partition(env, state); }));
  }
  auto const limit = hull_range_limit(env, working_);
  // The resident bytes, kept by the change over each spilled interval: the
  // reduction and spill of [begin, last) change no other range's.
  auto left = resident_bytes();
  auto const freed = [&] { return state > left ? state - left : 0; };
  // From the last range back, as many ranges as hold the bytes still
  // wanted, then as many more as a range that could not spill left wanted,
  // down to `from`.
  for (auto last = ranges(); last > from;) {
    auto const got = freed();
    if (got >= bytes) break;
    auto first = last;
    for (std::uint64_t held = 0; first > from && held < bytes - got;) {
      held += resident_bytes(--first);
    }
    auto begin = first;
    while (begin < last && !resident(begin)) ++begin;
    left -= resident_bytes(begin, last);
    spill_from(env, begin, last, limit);
    left += resident_bytes(begin, last);
    last = first;
  }
  return freed();
}

bool SpoolSet::resident(std::size_t range) const {
  for (auto const* spool : spools_) {
    if (spool->resident_rows(range) != 0) return true;
  }
  return false;
}

std::uint64_t SpoolSet::resident_bytes(std::size_t range) const {
  std::uint64_t bytes = 0;
  for (auto const* spool : spools_) bytes += spool->resident_bytes(range);
  return bytes;
}

std::uint64_t SpoolSet::resident_bytes(std::size_t first, std::size_t last) const {
  std::uint64_t bytes = 0;
  for (auto r = first; r < last; ++r) bytes += resident_bytes(r);
  return bytes;
}

std::uint64_t SpoolSet::resident_bytes() const {
  std::uint64_t bytes = 0;
  for (auto const* spool : spools_) bytes += spool->resident_bytes();
  return bytes;
}

bool SpoolSet::make_room(Env& env, std::uint64_t bytes, bool& reserve_retried, std::size_t from) {
  auto const before = resident_bytes();
  static_cast<void>(spill_at_least(env, bytes, from));
  auto const after = resident_bytes();
  auto const freed = before > after ? before - after : 0;
  // The spilled pieces' blocks, and the failed step's, went to the device
  // pool's reserve, which the spatial SDK cannot allocate from: return all
  // of it. With nothing left to spill, the reserve alone earns one more try
  // (the step refills it each time it fails).
  auto const returned = env.release_device_reserve != nullptr
                            ? env.release_device_reserve(env.device_headroom_state)
                            : 0;
  if (freed == 0) {
    if (returned == 0 || reserve_retried) return false;
    reserve_retried = true;
  }
  ++env.hull.room_retries;
  return true;
}

std::uint64_t SpoolSet::blob_bytes(std::uint64_t limit) {
  auto const* hooks = stage_runtime_test_hooks();
  return hooks != nullptr && hooks->hull_range_bytes != 0
             ? limit
             : std::clamp(limit / 4, kMinimumBlob, kMaximumBlob);
}

bool SpoolSet::spill_range(Env& env, std::size_t range, std::uint64_t blob) {
  auto spilled = true;
  for (auto* spool : spools_) {
    spilled = fits([&] { static_cast<void>(spool->spill(env, range, blob)); }) && spilled;
  }
  return spilled;
}

void SpoolSet::spill_from(Env& env, std::size_t first, std::size_t last, std::uint64_t limit) {
  if (first >= last) return;
  // The owners reduce the ranges about to spill first, all in one call
  // (they batch the ranges), so the host holds what the finish needs
  // without one reduction per range; short of device memory they spill
  // unreduced.
  if (reduce_) static_cast<void>(fits([&] { reduce_(env, first, last); }));
  auto const blob = blob_bytes(limit);
  for (auto r = first; r < last; ++r) static_cast<void>(spill_range(env, r, blob));
}

SpoolSet::Step SpoolSet::finish_step(Env& env, std::size_t first) {
  auto const* hooks = stage_runtime_test_hooks();
  auto const limit = std::min(hull_range_limit(env, working_), finish_cap_);
  // A split that runs out of device memory leaves the range whole: it
  // spills, so the split reads it back one blob at a time; and if that
  // split fails too, the finish takes the range a batch at a time.
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (fits([&] { split_oversized(env, first, limit); })) break;
    if (attempt != 0 || !resident(first)) break;
    if (reduce_) static_cast<void>(fits([&] { reduce_(env, first, first + 1); }));
    if (!spill_range(env, first, blob_bytes(limit))) break;
  }
  std::uint64_t most = std::numeric_limits<std::uint64_t>::max();
  if (hooks != nullptr && hooks->hull_finish_ranges != 0) most = hooks->hull_finish_ranges;
  std::uint64_t bytes = 0;
  std::uint64_t rows = 0;
  auto last = first;
  while (last < ranges() && last - first < most) {
    std::uint64_t range_bytes = 0;
    std::uint64_t range_rows = 0;
    for (auto const* spool : spools_) {
      range_bytes += spool->bytes(last);
      range_rows = std::max(range_rows, spool->rows(last));
    }
    if (last != first && (bytes + range_bytes > limit || rows + range_rows > kMaxRows / 2)) break;
    bytes += range_bytes;
    rows += range_rows;
    ++last;
  }
  auto const& front = *spools_.front();
  auto const parted = parted_.has_value() && front.depth(first) == KeyedSpool::kMaximumDepth &&
                      front.first_hash(first) == *parted_;
  Step step;
  step.last = parted ? first + 1 : last;
  step.part_bits = parted ? part_bits_ : 0;
  step.batch.bytes = limit;
  step.batch.rows = kMaxRows / 2;
  if (hooks != nullptr && hooks->hull_finish_batch_rows != 0) {
    step.batch.rows = std::min(step.batch.rows, hooks->hull_finish_batch_rows);
  }
  return step;
}

std::uint64_t SpoolSet::bytes(std::size_t first, std::size_t last) const {
  std::uint64_t bytes = 0;
  for (auto r = first; r < last; ++r) {
    for (auto const* spool : spools_) bytes += spool->bytes(r);
  }
  return bytes;
}

std::uint64_t SpoolSet::rows(std::size_t range) const {
  std::uint64_t rows = 0;
  for (auto const* spool : spools_) rows = std::max(rows, spool->rows(range));
  return rows;
}

bool SpoolSet::narrow_finish(Env& env, std::size_t first, std::size_t last,
                             std::optional<std::uint64_t> groups) {
  if (spools_.empty() || last <= first) return false;
  finish_cap_ = std::max<std::uint64_t>(bytes(first, last) / 2, 1);
  ++env.hull.finish_narrowings;
  if (last - first > 1) return true;
  auto& front = *spools_.front();
  if ((groups.has_value() && *groups < 2) || front.key_count() == 0) return false;
  // One hash bit at a time, so the groups divide as soon as their hashes
  // differ.
  auto range = first;
  while (front.depth(range) < KeyedSpool::kMaximumDepth) {
    auto const split = [&] { KeyedSpool::split(env, spools_, range, 1); };
    if (!fits(split) &&
        (!resident(range) || !spill_range(env, range, blob_bytes(finish_cap_)) || !fits(split))) {
      return false;
    }
    ++env.hull.splits;
    env.hull.max_depth = std::max<std::uint64_t>(env.hull.max_depth, front.depth(range));
    if (rows(range) != 0 && rows(range + 1) != 0) return true;
    if (rows(range) == 0) ++range;
  }
  // Groups that share every range bit: the finish cuts the range into
  // parts, only when they were counted, since the whole range stays taken
  // while each part is finalized and an uncounted range may hold one
  // group, which no part divides.
  if (!groups.has_value()) return false;
  auto const hash = front.first_hash(range);
  if (parted_ != hash) {
    parted_ = hash;
    part_bits_ = 0;
  }
  if (part_bits_ >= kMaximumPartBits) return false;
  ++part_bits_;
  return true;
}

std::pair<::cudf::size_type, ::cudf::size_type> SpoolSet::hash_span(Env& env,
                                                                ::cudf::column_view sorted,
                                                                std::size_t first,
                                                                std::size_t last) const {
  auto const& front = *spools_.front();
  auto const low = front.first_hash(first);
  auto const high = front.last_hash(last - 1);
  if (low == 0 && high == kAllHashes) return {0, sorted.size()};
  // The first position at or past `low`, and past `high`.
  std::array<std::uint64_t, 2> const bounds{low, high == kAllHashes ? high : high + 1};
  auto const needles = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, 2,
                                                 ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  require_cuda(cudaMemcpyAsync(needles->mutable_view().head(), bounds.data(), sizeof(bounds),
                               cudaMemcpyHostToDevice, env.stream.get()), "hash span bounds");
  auto const at = cudf_compat::ascending_lower_bound(::cudf::table_view{{sorted}},
                                                     ::cudf::table_view{{needles->view()}},
                                                     ::cudf::null_order::AFTER, env.stream, env.mr);
  std::array<::cudf::size_type, 2> host{};
  require_cuda(cudaMemcpyAsync(host.data(), at->view().head(), sizeof(host),
                               cudaMemcpyDeviceToHost, env.stream.get()),
               "hash span bounds");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "hash span bounds");
  return {host[0], high == kAllHashes ? sorted.size() : host[1]};
}

}
