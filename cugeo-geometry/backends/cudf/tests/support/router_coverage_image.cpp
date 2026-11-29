// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The router coverage image: libcugeo_geometry_cudf's objects and this file, linked
// with libcugeo_geometry_cudf's export map, so a process that selects it as
// CUGEO_GEOMETRY_CUDF_LIBRARY runs the Rust and SQL query tier unchanged on it.
//
// From load on, it counts every allocation this image's routers serve, by
// RouterAllocation class (device_memory_router.hpp). At process exit, once
// one was counted, it appends one line to the file
// CUGEO_GEOMETRY_CUDF_ROUTER_COVERAGE_REPORT names (standard error when unset):
//
//   routed A B unrouted_in_call A B unrouted_outside_call A B router_current R
//
// A is an allocation count, B their bytes, and R 1 when the router was still
// device 0's current resource at exit, else 0. A process that counted nothing
// writes no line.

#include "device_memory_router.hpp"
#include "support/router_allocation_counter.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void report() noexcept;

class Reporter final : public cugeo::geometry::cudf::detail::RouterObserver {
 public:
  void allocated(cugeo::geometry::cudf::detail::RouterAllocation kind, void const* owner,
                 std::size_t bytes) noexcept override {
    counter_.allocated(kind, owner, bytes);
    // Registered at the first allocation, after RMM's device resource map
    // exists, so the report runs before that map is destroyed.
    if (!registered_.exchange(true, std::memory_order_acq_rel)) std::atexit(report);
  }

  void write(std::FILE* stream) const noexcept {
    auto const counts = counter_.snapshot();
    auto const value = [](std::uint64_t count) { return static_cast<unsigned long long>(count); };
    std::fprintf(stream,
                 "routed %llu %llu unrouted_in_call %llu %llu unrouted_outside_call %llu %llu "
                 "router_current %d\n",
                 value(counts.routed.allocations), value(counts.routed.bytes),
                 value(counts.unrouted_in_call.allocations), value(counts.unrouted_in_call.bytes),
                 value(counts.unrouted_outside_call.allocations),
                 value(counts.unrouted_outside_call.bytes),
                 cugeo::geometry::cudf::detail::device_temporaries_routed(0) ? 1 : 0);
  }

 private:
  router_coverage::Counter counter_;
  std::atomic<bool> registered_{false};
};

// Leaked: libcudf may allocate during static destruction.
Reporter& reporter() {
  static auto* const value = new Reporter;
  return *value;
}

void report() noexcept {
  auto const* path = std::getenv("CUGEO_GEOMETRY_CUDF_ROUTER_COVERAGE_REPORT");
  if (path == nullptr || *path == '\0') {
    reporter().write(stderr);
    return;
  }
  if (auto* file = std::fopen(path, "a")) {
    reporter().write(file);
    std::fclose(file);
  }
}

[[maybe_unused]] bool const observing = [] {
  cugeo::geometry::cudf::detail::observe_router_allocations(&reporter());
  return true;
}();

}
