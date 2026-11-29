// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Routes libcudf's temporaries to a context's device memory limit.
//
// libcudf allocates its temporaries (hash tables, sort buffers, Parquet
// decode scratch) from RMM's current device resource, not from the resource
// a call passes. The first context on a device installs, once per device for
// the rest of the process, a router as that resource, but only while RMM's
// initial resource is still current there. The router passes every
// allocation to that initial resource, except those made on a thread inside a
// call on a context (a DeviceMemoryBinding is live): those come from the
// context's resource (its application allocator, when it has one), count
// toward its limit, and are freed through it from any thread, even after an
// application has displaced the router.

// An application's resource is never replaced, wrapped or restored by the
// router. A displaced router sets libcudf_temporaries_routed to 0.

#include "device_memory_limit.hpp"

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail {

// Installs the router as device_ordinal's current resource unless it was
// installed before, or RMM's initial resource is no longer current there.
void route_device_temporaries(std::int32_t device_ordinal);

// Whether the router is device_ordinal's current resource.
[[nodiscard]] bool device_temporaries_routed(std::int32_t device_ordinal) noexcept;

// A router for device_ordinal over `passthrough`, installed nowhere: it
// routes as the installed router does, so it can stand where an application
// resource would be measured instead of RMM's initial resource.
[[nodiscard]] ::cuda::mr::any_resource<::cuda::mr::device_accessible> make_device_memory_router(
    ::cuda::mr::any_resource<::cuda::mr::device_accessible> passthrough, std::int32_t device_ordinal);

// How a router served one allocation: from the bound context's resource, or
// passed through on a thread inside a call of this library's (staging_call.hpp)
// or on a thread outside every call.
enum class RouterAllocation : std::uint8_t { routed, unrouted_in_call, unrouted_outside_call };

// Sees every allocation a router of this image serves, on the allocating
// thread, after it succeeded. `owner` identifies the context limit a routed
// allocation is charged to, and is null otherwise.
class RouterObserver {
 public:
  virtual void allocated(RouterAllocation kind, void const* owner, std::size_t bytes) noexcept = 0;

 protected:
  ~RouterObserver() = default;
};

// Sets the observer of every router of this image (null: none) and returns
// the previous one. An observer must outlive every allocation that may read
// it: set and clear it while no router allocation is in flight.
RouterObserver* observe_router_allocations(RouterObserver* observer) noexcept;

// Binds the calling thread to a limit for its lifetime and restores the
// previous binding (bindings nest). A null limit, or one that routes no
// device's temporaries, binds nothing. Binding also checks that
// the router is current, and records on the limit when it is not.
class DeviceMemoryBinding final {
 public:
  explicit DeviceMemoryBinding(DeviceMemoryLimit const* limit) noexcept;
  DeviceMemoryBinding(DeviceMemoryBinding const&) = delete;
  DeviceMemoryBinding& operator=(DeviceMemoryBinding const&) = delete;
  ~DeviceMemoryBinding() noexcept { release(); }

  void release() noexcept;

 private:
  std::shared_ptr<LimitedDeviceResource::State> bound_;
  LimitedDeviceResource::State* previous_{};
  bool active_{};
};

struct RouterState;

// The routed blocks allocated on the constructing thread while it lives.
// Scopes nest and share one buffer per thread: a block is the innermost
// scope's, and a scope that ends without release() leaves its blocks to the
// enclosing scope.
class RoutedCallScope final {
 public:
  RoutedCallScope() noexcept;
  RoutedCallScope(RoutedCallScope const&) = delete;
  RoutedCallScope& operator=(RoutedCallScope const&) = delete;
  ~RoutedCallScope();

  // Returns each of its blocks still live, as the router recorded it (never a
  // later block at the same address), to its context, after synchronizing
  // the stream it was allocated on, once per run of blocks on one stream (a
  // block whose stream fails to synchronize stays). Leaves the scope empty.
  void release() noexcept;

  // The router's: notes a block it routed on this thread (`stream`: none for
  // a synchronous allocation). A note that cannot be kept leaves the block
  // to its holder.
  static void note(std::shared_ptr<RouterState> const& router, void* pointer, std::size_t bytes,
                   std::size_t alignment, std::optional<::cuda::stream_ref> stream,
                   std::uint64_t sequence) noexcept;

 private:
  // The scope's first block in the thread's buffer.
  std::size_t begin_;
};

// Runs `call`, a libcudf call. When it throws, the routed blocks it allocated
// on the calling thread that are still live are returned to their contexts
// (RoutedCallScope::release) and the exception propagates unchanged. Blocks
// allocated before or outside the call are never touched; a call that
// returns changes nothing. Every object the call allocates into must be the
// call's own, destroyed before it returns or throws (a libcudf groupby is
// constructed inside it): a block an outside holder keeps would be freed
// again by that holder.
//
// Works around cuCollections' open_addressing_impl::retrieve_all (bundled
// with libcudf, under its hash groupby), which does not deallocate d_num_out
// when its temp-storage allocation throws ("open_addressing_impl::retrieve_all
// leaks d_num_out when the temp-storage allocation throws", to be filed on
// NVIDIA/cuCollections). Remove it once the bundled cuco releases d_num_out
// on that path.
template <class Call>
decltype(auto) releasing_routed_on_throw(Call&& call) {
  RoutedCallScope scope;
  try {
    return std::forward<Call>(call)();
  } catch (...) {
    scope.release();
    throw;
  }
}

}
