// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pinned_staging_router.hpp"

#include "api_boundary.hpp"
#include "routed_owners.hpp"

#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

thread_local HostAllocator* bound_host = nullptr;

std::atomic<std::uint64_t> release_waits{0};

// A lent block released on a bound thread with a stream-ordered free: it
// goes back to its allocator once `event`, recorded on the release stream
// behind the release, completes.
struct DeferredReturn final {
  std::shared_ptr<HostAllocator> owner;
  void* pointer{};
  std::size_t bytes{};
  std::size_t alignment{};
  cudaEvent_t event{};
};

// The calling thread's deferred blocks. Its HostStagingBinding returns them
// before the binding ends, so none outlives the bound call that released it.
thread_local std::vector<DeferredReturn> deferred_returns;

// Returns the block when `status` shows the work before its release
// completed; otherwise keeps the block and its allocator for the process, as
// work might still use it.
void finish_return(DeferredReturn& entry, cudaError_t status) noexcept {
  static_cast<void>(cudaEventDestroy(entry.event));
  if (status == cudaSuccess) {
    entry.owner->deallocate(entry.pointer, entry.bytes, entry.alignment);
    return;
  }
  static_cast<void>(cudaGetLastError());
  static_cast<void>(new std::shared_ptr<HostAllocator>(std::move(entry.owner)));
}

// Returns this thread's deferred blocks whose events completed; with `wait`,
// waits for the others first, so none remains.
void return_deferred(bool wait) noexcept {
  auto& pending = deferred_returns;
  std::size_t kept = 0;
  for (std::size_t i = 0; i < pending.size(); ++i) {
    auto status = cudaEventQuery(pending[i].event);
    if (status == cudaErrorNotReady) {
      if (!wait) {
        if (kept != i) pending[kept] = std::move(pending[i]);
        ++kept;
        continue;
      }
      release_waits.fetch_add(1, std::memory_order_relaxed);
      status = cudaEventSynchronize(pending[i].event);
    }
    finish_return(pending[i], status);
  }
  pending.resize(kept);
}

// Queues `owner`'s block behind an event recorded on `stream`; false, with
// nothing queued, when the event cannot be made or recorded or the queue
// cannot grow.
bool defer_return(std::shared_ptr<HostAllocator>& owner, void* pointer, std::size_t bytes,
                  std::size_t alignment, ::cuda::stream_ref stream) noexcept {
  cudaEvent_t event{};
  if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (cudaEventRecord(event, stream.get()) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    static_cast<void>(cudaEventDestroy(event));
    return false;
  }
  try {
    deferred_returns.push_back(DeferredReturn{owner, pointer, bytes, alignment, event});
  } catch (...) {
    static_cast<void>(cudaEventDestroy(event));
    return false;
  }
  owner.reset();
  return true;
}

// Copyable handle (::cuda::mr resources must be copyable); copies share state.
class PinnedStagingRouter final {
 public:
  struct Shared final {
    explicit Shared(rmm::host_device_async_resource_ref previous) noexcept
        : passthrough(previous) {}

    rmm::host_device_async_resource_ref passthrough;
    RoutedOwners<HostAllocator> owners;
  };

  explicit PinnedStagingRouter(Shared& shared) noexcept : shared_(&shared) {}

  [[nodiscard]] rmm::host_device_async_resource_ref passthrough() const noexcept {
    return shared_->passthrough;
  }

  friend void get_property(PinnedStagingRouter const&, ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(PinnedStagingRouter const&, ::cuda::mr::host_accessible) noexcept {}
  friend bool operator==(PinnedStagingRouter const& left,
                         PinnedStagingRouter const& right) noexcept {
    return left.shared_ == right.shared_;
  }
  friend bool operator!=(PinnedStagingRouter const& left,
                         PinnedStagingRouter const& right) noexcept {
    return !(left == right);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    if (auto* bound = bound_host) return lend(bound, bytes, alignment);
    return shared_->passthrough.allocate(stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    if (auto owner = shared_->owners.forget(pointer)) {
      // The allocator may reuse the block at once: work enqueued on the
      // release stream must be done with it first. A bound thread returns it
      // when an event behind the release completes, by the end of its call;
      // any other thread waits for the stream here.
      if (bound_host != nullptr && defer_return(owner, pointer, bytes, alignment, stream)) {
        return_deferred(false);
        return;
      }
      release_waits.fetch_add(1, std::memory_order_relaxed);
      if (cudaStreamSynchronize(stream.get()) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        static_cast<void>(new std::shared_ptr<HostAllocator>(std::move(owner)));
        return;
      }
      owner->deallocate(pointer, bytes, alignment);
      return;
    }
    shared_->passthrough.deallocate(stream, pointer, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    if (auto* bound = bound_host) return lend(bound, bytes, alignment);
    return shared_->passthrough.allocate_sync(bytes, alignment);
  }

  // The caller has retired every use of the block (CCCL's synchronous
  // deallocation), so a lent block goes back at once.
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    if (auto owner = shared_->owners.forget(pointer)) {
      owner->deallocate(pointer, bytes, alignment);
      return;
    }
    shared_->passthrough.deallocate_sync(pointer, bytes, alignment);
  }

 private:
  // A refusal while this thread holds deferred blocks is retried once after
  // they are returned, as it would be had they been returned at release.
  void* lend(HostAllocator* bound, std::size_t bytes, std::size_t alignment) {
    return_deferred(false);
    void* block = nullptr;
    try {
      block = bound->allocate(bytes, alignment);
    } catch (HostAllocationFailed const&) {
      if (deferred_returns.empty()) throw;
      return_deferred(true);
      block = bound->allocate(bytes, alignment);
    }
    (void)shared_->owners.remember(bound, block, [&](void* pointer) {
      bound->deallocate(pointer, bytes, alignment);
    });
    return block;
  }

  Shared* shared_;
};

static_assert(::cuda::mr::resource_with<PinnedStagingRouter, ::cuda::mr::device_accessible,
                                      ::cuda::mr::host_accessible>);

std::mutex install_mutex;
// Process lifetime: blocks lent through a router may be freed through it
// after it stopped being libcudf's resource. Guarded by install_mutex.
std::vector<PinnedStagingRouter*> routers;
std::size_t bound_calls = 0;
PinnedStagingRouter* installed_router{};
std::optional<rmm::host_device_async_resource_ref> restored;

PinnedStagingRouter* router_over(rmm::host_device_async_resource_ref resource) {
  for (auto* router : routers) {
    if (rmm::host_device_async_resource_ref{*router} == resource) return router;
  }
  for (auto* router : routers) {
    if (router->passthrough() == resource) return router;
  }
  routers.reserve(routers.size() + 1);
  auto* shared = new PinnedStagingRouter::Shared{resource};
  auto* router = new PinnedStagingRouter{*shared};
  routers.push_back(router);
  return router;
}

bool router_current() {
  return installed_router != nullptr &&
         ::cudf::get_pinned_memory_resource() == rmm::host_device_async_resource_ref{*installed_router};
}

// Counts a bound call in; returns whether the router is libcudf's resource.
// The application must not set libcudf's pinned resource while a bound call
// is in flight; libcudf offers only an exchange, so a set racing the one here
// is detected by what the exchange returns and put back.
bool enter_bound_call() {
  std::lock_guard lock{install_mutex};
  if (bound_calls == 0) {
    auto const current = ::cudf::get_pinned_memory_resource();
    auto* router = router_over(current);
    rmm::host_device_async_resource_ref const routed{*router};
    restored.reset();
    if (routed != current) {
      auto const replaced = ::cudf::set_pinned_memory_resource(routed);
      if (replaced == current) {
        restored = current;
      } else {
        static_cast<void>(::cudf::set_pinned_memory_resource(replaced));
      }
    }
    installed_router = router;
  }
  ++bound_calls;
  try {
    return router_current();
  } catch (...) {
    return false;
  }
}

// Counts a bound call out; returns whether the router was still libcudf's
// resource. When the last call leaves with the router current, the resource
// it replaced is restored; a resource the application set meanwhile is never
// replaced: one found here, or one returned by the restoring exchange, which
// is put back.
bool leave_bound_call() noexcept {
  std::lock_guard lock{install_mutex};
  bool routed = false;
  try {
    routed = router_current();
  } catch (...) {
  }
  if (--bound_calls == 0) {
    if (routed && restored.has_value()) {
      try {
        auto const replaced = ::cudf::set_pinned_memory_resource(*restored);
        if (replaced != rmm::host_device_async_resource_ref{*installed_router}) {
          static_cast<void>(::cudf::set_pinned_memory_resource(replaced));
          routed = false;
        }
      } catch (...) {
        routed = false;
      }
    }
    installed_router = nullptr;
    restored.reset();
  }
  return routed;
}

}

bool host_staging_bound() noexcept { return bound_host != nullptr; }

std::uint64_t host_staging_release_waits() noexcept {
  return release_waits.load(std::memory_order_relaxed);
}

bool replace_while_unrouted(void (*replace)(void*), void* state) {
  std::lock_guard lock{install_mutex};
  if (bound_calls != 0) return false;
  replace(state);
  return true;
}

HostStagingBinding::HostStagingBinding(HostAllocator* allocator) noexcept
    : allocator_(allocator) {
  if (allocator == nullptr) return;
  bool routed = false;
  try {
    routed = enter_bound_call();
    entered_ = true;
  } catch (...) {
  }
  if (!routed) allocator->note_staging_displaced();
  previous_ = bound_host;
  bound_host = allocator;
  active_ = true;
}

void HostStagingBinding::release() noexcept {
  if (!active_) return;
  return_deferred(true);
  bound_host = previous_;
  active_ = false;
  if (entered_ && !leave_bound_call()) allocator_->note_staging_displaced();
  entered_ = false;
}

}
