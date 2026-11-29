// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Routes libcudf's pinned host staging to a context's host allocator.
//
// libcudf takes pinned host memory from its process resource
// (::cudf::get_pinned_memory_resource), not from a resource a call passes.
// While at least one call on a context with a host allocator runs (a
// HostStagingBinding is live on some thread), a router is that resource, over
// the resource current when the first of those calls began; when the last
// returns, normally or by an exception, that resource is restored. Between
// such calls the process resource is the application's. The router passes
// every allocation through, except those made on a bound thread: those come
// from the thread's host allocator, and are freed through it from any thread,
// also after the router stopped being libcudf's resource. A block goes back
// to its allocator only after the work enqueued on its release stream before
// a stream-ordered free has completed. On a bound thread the free records an
// event on that stream and the block goes back once the event completes:
// checked at the thread's next routed allocation or free, and waited for
// before its binding ends, and before a refused allocation is retried once.
// On any other thread the free synchronizes the stream. If a wait fails, the
// block and its allocator are kept for the process. One router exists per
// resource it was installed over, for the process lifetime.

#include "host_allocator_resource.hpp"

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Whether the calling thread is inside a call on a context with a host
// allocator: its pinned allocations are that allocator's to refuse.
[[nodiscard]] bool host_staging_bound() noexcept;

// How many times freeing a lent block has blocked a thread: a stream
// synchronization on an unbound thread (or when an event cannot be
// recorded), or a wait for a deferred block's event that had not completed.
// Cumulative for the process.
[[nodiscard]] std::uint64_t host_staging_release_waits() noexcept;

// Runs `replace(state)`, which may replace libcudf's pinned resource, under the
// routers' lock and only while no call on a context with a host allocator is
// in flight, so no router is libcudf's resource then; returns whether it ran.
bool replace_while_unrouted(void (*replace)(void*), void* state);

// Binds the calling thread to a context's host allocator for its lifetime and
// restores the previous binding (bindings nest), making the router libcudf's
// pinned resource while any binding is live. A null allocator binds nothing.
// Records on the allocator when libcudf's staging was not routed for the
// whole binding: the router could not be installed, or an application
// resource replaced it.
class HostStagingBinding final {
 public:
  explicit HostStagingBinding(HostAllocator* allocator) noexcept;
  HostStagingBinding(HostStagingBinding const&) = delete;
  HostStagingBinding& operator=(HostStagingBinding const&) = delete;
  ~HostStagingBinding() noexcept { release(); }

  void release() noexcept;

 private:
  HostAllocator* allocator_{};
  HostAllocator* previous_{};
  bool entered_{};
  bool active_{};
};

}
