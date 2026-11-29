// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_memory_router.hpp"

#include "device_memory_limit_state.hpp"
#include "routed_owners.hpp"
#include "staging_call.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// A router's state. Copies share it: a copy the application displaced still
// frees the allocations it routed to their contexts.
struct RouterState final {
  RouterState(::cuda::mr::any_resource<::cuda::mr::device_accessible> initial, std::int32_t ordinal)
      : passthrough(std::move(initial)), device(ordinal) {}

  ::cuda::mr::any_resource<::cuda::mr::device_accessible> passthrough;
  // The device whose current resource this router is.
  std::int32_t const device;
  RoutedOwners<LimitedDeviceResource::State> owners;
};

namespace {

thread_local LimitedDeviceResource::State* bound_limit = nullptr;
// The thread's RoutedCallScope blocks, innermost scope last, and its live
// scopes.
struct RoutedBlock final {
  std::shared_ptr<RouterState> router;
  void* pointer;
  std::size_t bytes;
  std::size_t alignment;
  std::optional<::cuda::stream_ref> stream;
  std::uint64_t sequence;
};
thread_local std::vector<RoutedBlock> routed_blocks;
thread_local std::size_t routed_scopes = 0;

std::atomic<RouterObserver*> router_observer{nullptr};

void observe(LimitedDeviceResource::State const* bound, std::size_t bytes) noexcept {
  auto* const observer = router_observer.load(std::memory_order_acquire);
  if (observer == nullptr) return;
  auto const kind = bound != nullptr      ? RouterAllocation::routed
                    : inside_staging_call() ? RouterAllocation::unrouted_in_call
                                            : RouterAllocation::unrouted_outside_call;
  observer->allocated(kind, bound, bytes);
}

class DeviceMemoryRouter final {
 public:
  explicit DeviceMemoryRouter(std::shared_ptr<RouterState> shared) noexcept
      : shared_(std::move(shared)) {}

  RMM_CONSTEXPR_FRIEND void get_property(DeviceMemoryRouter const&,
                                         ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(DeviceMemoryRouter const& left,
                         DeviceMemoryRouter const& right) noexcept {
    return left.shared_ == right.shared_;
  }
  friend bool operator!=(DeviceMemoryRouter const& left,
                         DeviceMemoryRouter const& right) noexcept {
    return !(left == right);
  }

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    auto* const bound = bound_here();
    void* pointer = nullptr;
    if (bound != nullptr) {
      pointer = bound->allocate(stream, bytes, alignment);
      auto const sequence = shared_->owners.remember(
          bound, pointer, [&](void* lent) { bound->deallocate(stream, lent, bytes, alignment); });
      RoutedCallScope::note(shared_, pointer, bytes, alignment, stream, sequence);
    } else {
      pointer = passthrough().allocate(stream, bytes, alignment);
    }
    observe(bound, bytes);
    return pointer;
  }

  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    if (auto owner = shared_->owners.forget(pointer)) {
      owner->deallocate(stream, pointer, bytes, alignment);
      return;
    }
    passthrough().deallocate(stream, pointer, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    auto* const bound = bound_here();
    void* pointer = nullptr;
    if (bound != nullptr) {
      pointer = bound->allocate_sync(bytes, alignment);
      auto const sequence = shared_->owners.remember(
          bound, pointer, [&](void* lent) { bound->deallocate_sync(lent, bytes, alignment); });
      RoutedCallScope::note(shared_, pointer, bytes, alignment, std::nullopt, sequence);
    } else {
      pointer = passthrough().allocate_sync(bytes, alignment);
    }
    observe(bound, bytes);
    return pointer;
  }

  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    if (auto owner = shared_->owners.forget(pointer)) {
      owner->deallocate_sync(pointer, bytes, alignment);
      return;
    }
    passthrough().deallocate_sync(pointer, bytes, alignment);
  }

 private:
  // The context bound to the calling thread, if it routes this device's
  // temporaries: another device's allocations on that thread pass through.
  LimitedDeviceResource::State* bound_here() const noexcept {
    auto* bound = bound_limit;
    return bound != nullptr && bound->routed_device == shared_->device ? bound : nullptr;
  }

  rmm::device_async_resource_ref passthrough() noexcept {
    return rmm::device_async_resource_ref{shared_->passthrough};
  }

  std::shared_ptr<RouterState> shared_;
};

static_assert(::cuda::mr::resource_with<DeviceMemoryRouter, ::cuda::mr::device_accessible>);

struct Routers final {
  std::mutex mutex;
  std::map<std::int32_t, std::optional<DeviceMemoryRouter>> by_device;
};

// Leaked: routed frees may arrive during static destruction.
Routers& routers() {
  static auto* const value = new Routers;
  return *value;
}

std::optional<DeviceMemoryRouter> installed_router(std::int32_t device_ordinal) {
  auto& all = routers();
  std::lock_guard lock{all.mutex};
  auto const found = all.by_device.find(device_ordinal);
  return found != all.by_device.end() ? found->second : std::nullopt;
}

}

::cuda::mr::any_resource<::cuda::mr::device_accessible> make_device_memory_router(
    ::cuda::mr::any_resource<::cuda::mr::device_accessible> passthrough, std::int32_t device_ordinal) {
  return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{DeviceMemoryRouter{
      std::make_shared<RouterState>(std::move(passthrough), device_ordinal)}};
}

RouterObserver* observe_router_allocations(RouterObserver* observer) noexcept {
  return router_observer.exchange(observer, std::memory_order_acq_rel);
}

void route_device_temporaries(std::int32_t device_ordinal) {
  auto& all = routers();
  std::lock_guard lock{all.mutex};
  if (all.by_device.contains(device_ordinal)) return;
  auto& slot = all.by_device[device_ordinal];
  // Compare and replace under one registry lock to preserve an application's
  // resource. set_per_device_resource cannot perform that atomic operation.
  std::lock_guard registry{rmm::mr::detail::ref_map_lock()};
  auto& map = rmm::mr::detail::get_ref_map();
  auto const initial = rmm::device_async_resource_ref{rmm::mr::detail::initial_resource()};
  auto const current = map.find(device_ordinal);
  if (current != map.end() && rmm::device_async_resource_ref{current->second} != initial) return;
  DeviceMemoryRouter router{std::make_shared<RouterState>(
      ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
          rmm::mr::detail::initial_resource()},
      device_ordinal)};
  ::cuda::mr::any_resource<::cuda::mr::device_accessible> installed{router};
  if (current == map.end()) {
    map.emplace(device_ordinal, std::move(installed));
  } else {
    current->second = std::move(installed);
  }
  slot = std::move(router);
}

namespace {

bool current(DeviceMemoryRouter const& router, std::int32_t device_ordinal) {
  return rmm::mr::get_per_device_resource_ref(rmm::cuda_device_id{device_ordinal}) ==
         rmm::device_async_resource_ref{const_cast<DeviceMemoryRouter&>(router)};
}

// A displaced router belongs to this image; a context from another image
// has no local router and retains that image's routing state.
bool displaced(std::int32_t device_ordinal) noexcept {
  try {
    auto router = installed_router(device_ordinal);
    return router.has_value() && !current(*router, device_ordinal);
  } catch (...) {
    return true;
  }
}

}

bool device_temporaries_routed(std::int32_t device_ordinal) noexcept {
  try {
    auto router = installed_router(device_ordinal);
    return router.has_value() && current(*router, device_ordinal);
  } catch (...) {
    return false;
  }
}

DeviceMemoryBinding::DeviceMemoryBinding(DeviceMemoryLimit const* limit) noexcept {
  if (limit == nullptr || limit->routed_device() < 0) return;
  bound_ = limit->state();
  if (displaced(limit->routed_device())) {
    bound_->temporaries_routed.store(false, std::memory_order_relaxed);
  }
  previous_ = bound_limit;
  bound_limit = bound_.get();
  active_ = true;
}

void DeviceMemoryBinding::release() noexcept {
  if (!active_) return;
  bound_limit = previous_;
  active_ = false;
}

RoutedCallScope::RoutedCallScope() noexcept : begin_(routed_blocks.size()) { ++routed_scopes; }

RoutedCallScope::~RoutedCallScope() {
  if (--routed_scopes == 0) routed_blocks.clear();
}

void RoutedCallScope::note(std::shared_ptr<RouterState> const& router, void* pointer,
                           std::size_t bytes, std::size_t alignment,
                           std::optional<::cuda::stream_ref> stream,
                           std::uint64_t sequence) noexcept {
  if (routed_scopes == 0 || sequence == 0) return;
  try {
    routed_blocks.push_back({router, pointer, bytes, alignment, stream, sequence});
  } catch (...) {
    // Unnoted, it stays with its holder.
  }
}

void RoutedCallScope::release() noexcept {
  std::optional<::cuda::stream_ref> synchronized;
  bool usable = false;
  for (auto block = routed_blocks.begin() + static_cast<std::ptrdiff_t>(begin_);
       block != routed_blocks.end(); ++block) {
    if (block->stream.has_value() && block->stream != synchronized) {
      synchronized = block->stream;
      usable = cudaStreamSynchronize(block->stream->get()) == cudaSuccess;
    }
    if (block->stream.has_value() && !usable) continue;
    auto owner = block->router->owners.forget(block->pointer, block->sequence);
    if (owner == nullptr) continue;
    if (block->stream.has_value()) {
      owner->deallocate(*block->stream, block->pointer, block->bytes, block->alignment);
    } else {
      owner->deallocate_sync(block->pointer, block->bytes, block->alignment);
    }
  }
  routed_blocks.resize(begin_);
}

}
