// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Spools finished together must share key partitions and range boundaries.

#include "api_boundary.hpp"
#include "stage_plan/stage_keyed_spool.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column_view.hpp>
#include <rmm/error.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// The spools one stage finishes together (the same keys, so the same
// ranges): when device memory runs short they are partitioned together,
// their oversized ranges split together, and their ranges reduced by the
// owners and spilled; the finish walks the same ranges of each.
class SpoolSet final {
 public:
  // Reduces the resident rows of ranges [first, last) in every spool, as
  // their owners judge worthwhile (before those ranges spill).
  using Reducer = std::function<void(Env&, std::size_t, std::size_t)>;

  // `working`: device bytes a finish needs per stored byte.
  SpoolSet(std::vector<KeyedSpool*> spools, std::uint64_t working, Reducer reduce = {})
      : spools_(std::move(spools)), working_(working), reduce_(std::move(reduce)) {}

  // After a frame of `frame_bytes`: partitions once the state reaches half
  // the device headroom or must spill, splits a range grown past the range
  // limit, and spills whole ranges, from the last, while the headroom is
  // below a working reserve (and as the test hooks force), handing the
  // owners' reducer the ranges about to spill at once. A partition that runs
  // out of device memory while the state must spill is tried again from the
  // host after the state spills as one range. A partition or re-split that
  // runs out of device memory leaves the ranges and their rows as they were
  // (KeyedSpool::split) and does not keep the spill from running; other
  // relief that runs out is skipped.
  void relieve(Env& env, std::uint64_t frame_bytes);
  // Spills whole ranges, from the last, until about `bytes` of resident
  // state has left the device (partitioning first), or all of it. Returns
  // the resident bytes that left. With `from`, only ranges [from, ranges())
  // spill and an unpartitioned state stays as it is (a finish in progress).
  // Never fails for want of device memory: a partition, reduction or a
  // spool's spill of a range that runs out leaves that part of the state as
  // it was, and the bytes it did not free are sought in the ranges before
  // it, down to `from`.
  std::uint64_t spill_at_least(Env& env, std::uint64_t bytes, std::size_t from = 0);
  // Runs `step`, frame work beside the state (a gather of the frame's
  // members), and when it runs out of device memory or the spatial SDK
  // refuses it past its capacity, spills state (256 MiB, then twice as much
  // each time), returns the device pool's reserve and runs it again; rethrows
  // once nothing more can spill (after one try on the returned reserve alone).
  // Only what did leave the device counts as room. `step` must leave nothing
  // changed when it fails. `from` is as for spill_at_least().
  template <class Fn>
  auto with_room(Env& env, Fn&& step, std::size_t from = 0) -> decltype(step()) {
    bool reserve_retried = false;
    for (std::uint64_t bytes = kLeastRoom;;
         bytes = bytes > std::numeric_limits<std::uint64_t>::max() / 2 ? bytes : 2 * bytes) {
      try {
        return step();
      } catch (rmm::out_of_memory const&) {
        if (!make_room(env, bytes, reserve_retried, from)) throw;
      } catch (StatusError const& error) {
        if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED ||
            !make_room(env, bytes, reserve_retried, from)) {
          throw;
        }
      }
    }
  }
  // Partitions now (the test hooks may force it before any pressure).
  void partition(Env& env, std::uint64_t state_bytes);
  [[nodiscard]] bool partitioned() const noexcept;
  [[nodiscard]] std::size_t ranges() const noexcept;

  // The next finish step from range `first`: `first` is split first while it
  // is over the range limit (and can be; also when never partitioned); then as many ranges as fit the
  // device headroom over `working` and a column's rows (at least one), and
  // the batch each take() loads at once. A lone range at
  // KeyedSpool::kMaximumDepth that narrow_finish cut into parts is finished
  // in 2^part_bits parts, its groups apart by `part_bits` bits of a second
  // key hash (one the spools' ranges do not use).
  struct Step final {
    std::size_t last{};
    KeyedSpool::Batch batch;
    std::uint32_t part_bits{};
  };
  // The most part bits: the width of the second key hash.
  static constexpr std::uint32_t kMaximumPartBits = 32;
  [[nodiscard]] Step finish_step(Env& env, std::size_t first);
  // Runs `finish(first, step, groups)` over the next finish step from
  // `first` and returns its result and the step's end. `finish` sets
  // `groups` to the groups of what it was finalizing when that failed
  // (empty: not counted), and must leave the spools as they were. A step
  // that runs out of device memory once `finish` has spilled what it could
  // is narrowed (narrow_finish) and run again; the failure of one group
  // alone is rethrown.
  template <class Fn>
  auto finish_next(Env& env, std::size_t first, Fn&& finish)
      -> std::pair<decltype(finish(first, std::declval<Step const&>(),
                                   std::declval<std::optional<std::uint64_t>&>())),
                   std::size_t> {
    while (true) {
      auto const step = finish_step(env, first);
      std::optional<std::uint64_t> groups;
      try {
        return {finish(first, step, groups), step.last};
      } catch (rmm::out_of_memory const&) {
        if (!narrow_finish(env, first, step.last, groups)) throw;
      } catch (StatusError const& error) {
        if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED ||
            !narrow_finish(env, first, step.last, groups)) {
          throw;
        }
      }
    }
  }
  // The positions [begin, end) of ranges [first, last) among `sorted`, hashes
  // (KeyedSpool::hashes) in ascending order.
  [[nodiscard]] std::pair<::cudf::size_type, ::cudf::size_type> hash_span(
      Env& env, ::cudf::column_view sorted, std::size_t first, std::size_t last) const;

 private:
  static constexpr std::uint64_t kLeastRoom = std::uint64_t{256} << 20;
  // Spills about `bytes` and returns the pool reserve for with_room();
  // whether to try again.
  bool make_room(Env& env, std::uint64_t bytes, bool& reserve_retried, std::size_t from);
  void relieve_now(Env& env, std::uint64_t frame_bytes);
  // Splits `range` of every spool while it is over `limit` and can be split.
  void split_oversized(Env& env, std::size_t range, std::uint64_t limit);
  // After the finish step over ranges [first, last) ran out of device memory
  // finishing `groups` groups (empty: not counted): later steps load at
  // most half its bytes; a lone range is split by one hash bit at a time
  // until its rows divide, and past KeyedSpool::kMaximumDepth finished in
  // twice the parts when its groups were counted. False when it cannot
  // narrow: one group (or none), a keyless spool, uncounted groups past
  // the deepest split, parts past kMaximumPartBits, or a split that runs
  // out of device memory even from the host.
  bool narrow_finish(Env& env, std::size_t first, std::size_t last,
                     std::optional<std::uint64_t> groups);
  [[nodiscard]] std::uint64_t bytes(std::size_t first, std::size_t last) const;
  [[nodiscard]] std::uint64_t rows(std::size_t range) const;
  [[nodiscard]] std::uint64_t resident_bytes() const;
  [[nodiscard]] bool resident(std::size_t range) const;
  [[nodiscard]] std::uint64_t resident_bytes(std::size_t range) const;
  // The resident bytes of ranges [first, last) over every spool.
  [[nodiscard]] std::uint64_t resident_bytes(std::size_t first, std::size_t last) const;
  // Reduces (by the owners) and spills ranges [first, last) in blobs sized
  // from the range `limit`; a range a spool cannot spill stays as it was in
  // that spool.
  void spill_from(Env& env, std::size_t first, std::size_t last, std::uint64_t limit);
  // Spills `range` of every spool in blobs of `blob` bytes; whether every
  // spool's spill ran (one that runs out of device memory leaves the
  // range as it was in that spool).
  bool spill_range(Env& env, std::size_t range, std::uint64_t blob);
  // The spill blob size for the range `limit`.
  [[nodiscard]] static std::uint64_t blob_bytes(std::uint64_t limit);

  std::vector<KeyedSpool*> spools_;
  std::uint64_t working_{};
  // The most bytes a finish step loads: what a step that ran out of device
  // memory left (narrow_finish).
  std::uint64_t finish_cap_ = std::numeric_limits<std::uint64_t>::max();
  // The deepest range finished in parts (by its first hash) and its part
  // bits.
  std::optional<std::uint64_t> parted_;
  std::uint32_t part_bits_{};
  Reducer reduce_;
  std::uint64_t reserve_{};
  std::uint64_t relieves_{};
};

// The device headroom Env reports, or the test hooks' override.
[[nodiscard]] std::uint64_t hull_device_headroom(Env& env);
// The most device bytes one range should hold, and a finish or a batched
// reduction load at once: the headroom over `working` device bytes per
// stored byte (or the test hooks' limit), and at least the bytes floor.
[[nodiscard]] std::uint64_t hull_range_limit(Env& env, std::uint64_t working);
// The most device bytes one batched reduction of many ranges loads at once:
// the headroom over `working`, and at least the bytes floor (the test hooks'
// range limit does not apply: it cuts ranges, not batches of them).
[[nodiscard]] std::uint64_t hull_batch_bytes(Env& env, std::uint64_t working);

}
