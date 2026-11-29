// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// router_coverage::Counter: a RouterObserver (device_memory_router.hpp) that
// counts the allocations a router serves, and their bytes, per
// RouterAllocation class. Thread-safe; snapshot() reads each count relaxed,
// so a snapshot taken while allocations run is not one instant's.
//
#pragma once

#include "device_memory_router.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace router_coverage {

using cugeo::geometry::cudf::detail::RouterAllocation;

struct Tally final {
  std::uint64_t allocations{};
  std::uint64_t bytes{};
};

struct Counts final {
  Tally routed;
  Tally unrouted_in_call;
  Tally unrouted_outside_call;

  Counts operator-(Counts const& earlier) const {
    auto const minus = [](Tally a, Tally b) {
      return Tally{a.allocations - b.allocations, a.bytes - b.bytes};
    };
    return {minus(routed, earlier.routed), minus(unrouted_in_call, earlier.unrouted_in_call),
            minus(unrouted_outside_call, earlier.unrouted_outside_call)};
  }
  Counts& operator+=(Counts const& more) {
    auto const plus = [](Tally& a, Tally b) {
      a.allocations += b.allocations;
      a.bytes += b.bytes;
    };
    plus(routed, more.routed);
    plus(unrouted_in_call, more.unrouted_in_call);
    plus(unrouted_outside_call, more.unrouted_outside_call);
    return *this;
  }
};

class Counter final : public cugeo::geometry::cudf::detail::RouterObserver {
 public:
  void allocated(RouterAllocation kind, void const*, std::size_t bytes) noexcept override {
    auto& slot = slots_[static_cast<std::size_t>(kind)];
    slot.allocations.fetch_add(1, std::memory_order_relaxed);
    slot.bytes.fetch_add(bytes, std::memory_order_relaxed);
  }

  [[nodiscard]] Counts snapshot() const {
    auto const read = [this](RouterAllocation kind) {
      auto const& slot = slots_[static_cast<std::size_t>(kind)];
      return Tally{slot.allocations.load(std::memory_order_relaxed),
                   slot.bytes.load(std::memory_order_relaxed)};
    };
    return {read(RouterAllocation::routed), read(RouterAllocation::unrouted_in_call),
            read(RouterAllocation::unrouted_outside_call)};
  }

 private:
  struct Slot final {
    std::atomic<std::uint64_t> allocations{0};
    std::atomic<std::uint64_t> bytes{0};
  };
  Slot slots_[3];
};

}
