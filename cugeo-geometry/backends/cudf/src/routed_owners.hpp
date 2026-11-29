// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The owner of each block a router lent from a context's resource instead of
// passing the allocation through, so that a free from any thread, and after
// the router was displaced, returns the block to that owner.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace cugeo::geometry::cudf::detail {

template <class Owner>
class RoutedOwners final {
 public:
  // Records `owner` (shared-owned) for `pointer` and returns the record's
  // sequence, distinct from every earlier record's; on failure runs
  // undo(pointer) and rethrows. A null pointer is not recorded (sequence 0).
  template <class Undo>
  std::uint64_t remember(Owner* owner, void* pointer, Undo&& undo) {
    if (pointer == nullptr) return 0;
    auto const sequence = next_sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
    try {
      auto& shard = shard_of(pointer);
      std::lock_guard lock{shard.mutex};
      shard.owners.emplace(pointer, Entry{owner->shared_from_this(), sequence});
      routed_.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
      undo(pointer);
      throw;
    }
    return sequence;
  }

  // The owner recorded for `pointer`, now forgotten, or null when the block
  // was passed through.
  std::shared_ptr<Owner> forget(void* pointer) noexcept { return forget(pointer, 0); }

  // As forget(pointer), only while `pointer`'s record is the one `sequence`
  // names (remember's result): never a later record of a reused address.
  std::shared_ptr<Owner> forget(void* pointer, std::uint64_t sequence) noexcept {
    // A routed pointer is counted before its allocation returns, and so
    // before anyone can free it.
    if (routed_.load(std::memory_order_relaxed) == 0) return {};
    auto& shard = shard_of(pointer);
    std::lock_guard lock{shard.mutex};
    auto const found = shard.owners.find(pointer);
    if (found == shard.owners.end()) return {};
    if (sequence != 0 && found->second.sequence != sequence) return {};
    auto owner = std::move(found->second.owner);
    shard.owners.erase(found);
    routed_.fetch_sub(1, std::memory_order_relaxed);
    return owner;
  }

 private:
  struct Entry final {
    std::shared_ptr<Owner> owner;
    std::uint64_t sequence;
  };
  struct Shard final {
    std::mutex mutex;
    std::unordered_map<void*, Entry> owners;
  };
  static constexpr std::size_t kShards = 64;

  Shard& shard_of(void* pointer) noexcept {
    return shards_[(std::hash<void*>{}(pointer) >> 8) % kShards];
  }

  std::array<Shard, kShards> shards_;
  std::atomic<std::size_t> routed_{0};
  std::atomic<std::uint64_t> next_sequence_{0};
};

}
