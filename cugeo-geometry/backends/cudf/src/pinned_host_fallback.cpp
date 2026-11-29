// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pinned_host_fallback.hpp"

#include "api_boundary.hpp"
#include "pinned_staging_router.hpp"
#include "staging_call.hpp"

#include <cudf/io/config_utils.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/detail/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

std::atomic<bool> fallback_reported{false};

// The CUDA device a failed pinned allocation was made for: the bound call's,
// else the thread's current device; -1 when neither is known.
int allocating_device() noexcept {
  if (auto const device = staging_call_device(); device >= 0) return device;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return -1;
  }
  return device;
}

// Per-device cache of cudaDevAttrPageableMemoryAccess: 0 unread, 1 without,
// 2 with. Devices past the cache are read at each call.
constexpr int kCachedDevices = 64;
std::array<std::atomic<std::uint8_t>, kCachedDevices> pageable_access_cache{};

void report_first_fallback(std::size_t bytes) noexcept {
  if (fallback_reported.exchange(true, std::memory_order_relaxed)) return;
  std::fprintf(stderr,
               "cugeo-geometry-cudf: pinned-host allocation of %zu bytes failed; "
               "serving libcudf pinned staging from pageable memory "
               "(reported once per process)\n",
               bytes);
  std::fflush(stderr);
}

}

void* PinnedHostFallbackResource::allocate(::cuda::stream_ref stream,
                                           std::size_t bytes,
                                           std::size_t alignment) {
  // An unsupported alignment is a caller error: let the upstream report it.
  if (bytes == 0 || !rmm::is_supported_base_resource_alignment(alignment)) {
    return state_->upstream_.allocate(stream, bytes, alignment);
  }
  auto const fail = [&](HostAllocationFailed const& failure) -> HostAllocationFailed {
    state_->host_allocation_failures_.fetch_add(1, std::memory_order_relaxed);
    return failure;
  };
  try {
    void* ptr = state_->upstream_.allocate(stream, bytes, alignment);
    state_->upstream_allocations_.fetch_add(1, std::memory_order_relaxed);
    return ptr;
  } catch (HostAllocationFailed const&) {
    state_->host_allocation_failures_.fetch_add(1, std::memory_order_relaxed);
    throw;
  } catch (std::bad_alloc const&) {
    // rmm::bad_alloc and rmm::out_of_memory derive from std::bad_alloc. Pinned
    // staging is optional; pageable host memory serves the same copies,
    // except a context's host allocator's: its refusal is the call's.
    if (host_staging_bound()) {
      throw fail(host_allocation_failure(
          "host pinned memory: the context's host allocator refused %zu bytes", bytes));
    }
    auto const device = allocating_device();
    if (!state_->platform_.pageable_memory_access(device)) {
      // A kernel may be handed this block (libcudf's tdigest aggregation uses
      // the pinned resource for device temporaries) and cannot read pageable
      // memory: only this library's calls, which run no such aggregation,
      // are served, as libcudf's configuration allows.
      if (!inside_staging_call()) throw;
      if (auto const* route = state_->platform_.kernel_pinned_route(); route != nullptr) {
        throw fail(host_allocation_failure(
            "host pinned memory: a %zu-byte staging allocation failed and pageable "
            "staging is not permitted (device %d lacks pageable memory access and %s)",
            bytes, device, route));
      }
    }
  }
  // Same minimum alignment as the pinned upstream.
  auto const pageable_alignment =
      std::max(alignment, std::size_t{rmm::CUDA_ALLOCATION_ALIGNMENT});
  void* ptr{};
  try {
    ptr = state_->pageable_->allocate(bytes, pageable_alignment);
  } catch (std::bad_alloc const&) {
    throw fail(host_allocation_failure(
        "host pinned memory: a %zu-byte staging allocation failed, and so did "
        "its pageable fallback",
        bytes));
  }
  try {
    std::lock_guard lock{state_->mutex_};
    state_->pageable_blocks_.emplace(
        ptr, PinnedHostFallbackState::PageableBlock{bytes, pageable_alignment});
  } catch (...) {
    state_->pageable_->deallocate(ptr, bytes, pageable_alignment);
    throw;
  }
  state_->pageable_allocations_.fetch_add(1, std::memory_order_relaxed);
  state_->pageable_live_.fetch_add(1, std::memory_order_relaxed);
  report_first_fallback(bytes);
  return ptr;
}

void PinnedHostFallbackResource::deallocate(::cuda::stream_ref stream, void* ptr,
                                            std::size_t bytes,
                                            std::size_t alignment) noexcept {
  if (ptr == nullptr) return;
  PinnedHostFallbackState::PageableBlock block{};
  bool pageable = false;
  {
    std::lock_guard lock{state_->mutex_};
    auto const found = state_->pageable_blocks_.find(ptr);
    if (found != state_->pageable_blocks_.end()) {
      pageable = true;
      block = found->second;
      state_->pageable_blocks_.erase(found);
    }
  }
  if (!pageable) {
    state_->upstream_.deallocate(stream, ptr, bytes, alignment);
    return;
  }
  state_->pageable_live_.fetch_sub(1, std::memory_order_relaxed);
  // Free only after work enqueued on this stream before the release completes;
  // if the stream cannot be synchronized, keep the block rather than free
  // memory that work might still use.
  if (state_->synchronize_pageable_release_ &&
      cudaStreamSynchronize(stream.get()) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    state_->pageable_retained_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  state_->pageable_->deallocate(ptr, block.bytes, block.alignment);
}

void* PinnedHostFallbackResource::allocate_sync(std::size_t bytes,
                                                std::size_t alignment) {
  return allocate(::cuda::stream_ref{cudaStream_t{cudaStreamDefault}}, bytes,
                  alignment);
}

void PinnedHostFallbackResource::deallocate_sync(void* ptr, std::size_t bytes,
                                                 std::size_t alignment) noexcept {
  deallocate(::cuda::stream_ref{cudaStream_t{cudaStreamDefault}}, ptr, bytes,
             alignment);
}

PinnedHostFallbackStats PinnedHostFallbackState::stats() const noexcept {
  return {upstream_allocations_.load(std::memory_order_relaxed),
          pageable_allocations_.load(std::memory_order_relaxed),
          pageable_live_.load(std::memory_order_relaxed),
          pageable_retained_.load(std::memory_order_relaxed),
          host_allocation_failures_.load(std::memory_order_relaxed)};
}

bool device_pageable_memory_access(int ordinal) noexcept {
  if (ordinal < 0) return false;
  if (ordinal < kCachedDevices) {
    if (auto const cached = pageable_access_cache[ordinal].load(std::memory_order_relaxed);
        cached != 0) {
      return cached == 2;
    }
  }
  int access = 0;
  if (cudaDeviceGetAttribute(&access, cudaDevAttrPageableMemoryAccess, ordinal) !=
      cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (ordinal < kCachedDevices) {
    pageable_access_cache[ordinal].store(access != 0 ? 2 : 1, std::memory_order_relaxed);
  }
  return access != 0;
}

bool device_reads_pageable_in_stream_order(int ordinal) noexcept {
  if (ordinal < 0) return false;
  int host_page_tables = 0;
  if (cudaDeviceGetAttribute(&host_page_tables,
                             cudaDevAttrPageableMemoryAccessUsesHostPageTables,
                             ordinal) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return host_page_tables != 0;
}

int visible_device_count() noexcept {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  return devices;
}

namespace {

std::atomic<bool> stream_ordered_device_visible{false};

void raise_if_lower() noexcept {
  try {
    if (::cudf::get_allocate_host_as_pinned_threshold() < kStreamOrderedHostVectorBytes) {
      ::cudf::set_allocate_host_as_pinned_threshold(kStreamOrderedHostVectorBytes);
    }
  } catch (...) {
  }
}

}

void raise_host_as_pinned_threshold(HostPageTablePlatform const& platform) noexcept {
  bool stream_ordered = false;
  auto const devices = platform.device_count();
  for (int device = 0; device < devices && !stream_ordered; ++device) {
    stream_ordered = platform.reads_pageable_in_stream_order(device);
  }
  stream_ordered_device_visible.store(stream_ordered, std::memory_order_relaxed);
  if (stream_ordered) raise_if_lower();
}

void reapply_host_as_pinned_threshold() noexcept {
  if (stream_ordered_device_visible.load(std::memory_order_relaxed)) raise_if_lower();
}

char const* kernel_pinned_route(std::size_t kernel_pinned_copy_threshold,
                                bool integrated_memory_optimization) noexcept {
  if (kernel_pinned_copy_threshold != 0) {
    return "libcudf's kernel pinned-copy threshold is nonzero";
  }
  if (integrated_memory_optimization) {
    return "libcudf's integrated memory optimization is enabled";
  }
  return nullptr;
}

char const* libcudf_kernel_pinned_route() noexcept {
  std::size_t threshold = 1;
  bool integrated = true;
  try {
    threshold = ::cudf::get_kernel_pinned_copy_threshold();
  } catch (...) {
  }
  try {
    integrated = ::cudf::io::integrated_memory_optimization::is_enabled();
  } catch (...) {
  }
  return kernel_pinned_route(threshold, integrated);
}

bool every_device_pageable_memory_access() noexcept {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  bool access = devices > 0;
  for (int device = 0; device < devices; ++device) {
    access = access && device_pageable_memory_access(device);
  }
  return access;
}

namespace {

// Installs run under the routers' lock (replace_while_unrouted). Process
// lifetime: libcudf and its callers may hold references to the process
// resource until exit, so an installed adaptor is never destroyed.
std::mutex installed_mutex;
std::vector<PinnedHostFallbackResource*> installed_fallbacks;
std::atomic<PinnedHostFallbackResource*> installed_fallback{};
std::atomic<bool> default_pool_unreserved{false};
std::atomic<std::uint64_t> default_resource_failures{0};

constexpr std::uint64_t no_pool_request = std::numeric_limits<std::uint64_t>::max();
std::atomic<std::uint64_t> requested_pool_bytes{no_pool_request};

// libcudf's current pinned resource. Creating libcudf's default resource
// reserves its pool's initial block with one pinned allocation (of the
// requested size unless LIBCUDF_PINNED_POOL_SIZE is set); when that fails,
// or libcudf rejects the requested size against LIBCUDF_PINNED_POOL_MAX_SIZE,
// the default resource is created without a pool, which allocates pinned
// memory per request. When even that cannot be created (the environment's
// pool size overrides the configured one), no staging can run: host
// exhaustion, or CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT when libcudf rejects the
// environment's sizes. A failed creation leaves libcudf without a default
// resource, so a later call tries again.
rmm::host_device_async_resource_ref current_pinned_resource() {
  bool reserved = true;
  if (auto const bytes = requested_pool_bytes.load(std::memory_order_relaxed);
      bytes != no_pool_request) {
    try {
      static_cast<void>(::cudf::config_default_pinned_memory_resource(
          ::cudf::pinned_mr_options{static_cast<std::size_t>(bytes)}));
    } catch (std::exception const&) {
      reserved = false;
    }
  }
  // After the requested pool failed, getting the resource would create the
  // default-sized pool instead of the pool-less resource.
  if (reserved) {
    try {
      return ::cudf::get_pinned_memory_resource();
    } catch (std::exception const&) {
    }
  }
  try {
    if (::cudf::config_default_pinned_memory_resource(::cudf::pinned_mr_options{0})) {
      default_pool_unreserved.store(true, std::memory_order_relaxed);
    }
    return ::cudf::get_pinned_memory_resource();
  } catch (std::bad_alloc const&) {
  } catch (std::exception const&) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "libcudf rejected its default pinned pool sizes "
                      "(LIBCUDF_PINNED_POOL_SIZE, LIBCUDF_PINNED_POOL_MAX_SIZE)");
  }
  default_resource_failures.fetch_add(1, std::memory_order_relaxed);
  if (auto const* size = std::getenv("LIBCUDF_PINNED_POOL_SIZE"); size != nullptr) {
    throw host_allocation_failure(
        "host pinned memory: libcudf's default pinned pool could not reserve its "
        "initial block (LIBCUDF_PINNED_POOL_SIZE=%.32s), which also keeps the "
        "pool from being created without one",
        size);
  }
  throw host_allocation_failure(
      "host pinned memory: libcudf's default pinned pool could not reserve its "
      "initial block, nor be created without one");
}

// The adaptor among installed_fallbacks that libcudf's current resource is,
// or null. Caller holds installed_mutex.
PinnedHostFallbackResource* installed_adaptor(
    rmm::host_device_async_resource_ref current) noexcept {
  for (auto* each : installed_fallbacks) {
    if (current == rmm::host_device_async_resource_ref{*each}) return each;
  }
  return nullptr;
}

void install(void*) {
  auto const current = current_pinned_resource();
  std::lock_guard lock{installed_mutex};
  // An adaptor of this image's own, made current again (an application that
  // restores the resource it replaced), is reused rather than wrapped again.
  if (auto* own = installed_adaptor(current); own != nullptr) {
    installed_fallback.store(own, std::memory_order_release);
    return;
  }
  installed_fallbacks.reserve(installed_fallbacks.size() + 1);
  auto* state = new PinnedHostFallbackState{current};
  auto* fallback = new PinnedHostFallbackResource{*state};
  ::cudf::set_pinned_memory_resource(*fallback);
  installed_fallbacks.push_back(fallback);
  installed_fallback.store(fallback, std::memory_order_release);
}

}

bool request_pinned_host_pool_size(std::uint64_t initial_bytes) noexcept {
  if (initial_bytes > kMaximumPinnedPoolBytes) return false;
  requested_pool_bytes.store(initial_bytes, std::memory_order_relaxed);
  return true;
}

bool install_process_pinned_host_fallback(HostPageTablePlatform const& platform) {
  raise_host_as_pinned_threshold(platform);
  try {
    static_cast<void>(replace_while_unrouted(install, nullptr));
  } catch (HostAllocationFailed const&) {
    throw;
  } catch (StatusError const&) {
    throw;
  } catch (...) {
  }
  return pinned_host_staging_state().wrapped;
}

PinnedHostStagingState pinned_host_staging_state() noexcept {
  PinnedHostStagingState state{};
  state.default_pool_unreserved =
      default_pool_unreserved.load(std::memory_order_relaxed);
  state.stats.host_allocation_failures =
      default_resource_failures.load(std::memory_order_relaxed);
  auto* fallback = installed_fallback.load(std::memory_order_acquire);
  if (fallback == nullptr) return state;
  try {
    state.wrapped = ::cudf::get_pinned_memory_resource() ==
                    rmm::host_device_async_resource_ref{*fallback};
  } catch (...) {
  }
  state.pageable_permitted = every_device_pageable_memory_access();
  std::lock_guard lock{installed_mutex};
  for (auto* each : installed_fallbacks) {
    auto const stats = each->state().stats();
    state.stats.upstream_allocations += stats.upstream_allocations;
    state.stats.pageable_allocations += stats.pageable_allocations;
    state.stats.pageable_live += stats.pageable_live;
    state.stats.pageable_retained += stats.pageable_retained;
    state.stats.host_allocation_failures += stats.host_allocation_failures;
  }
  return state;
}

PinnedHostFallbackState const* installed_process_pinned_host_fallback() noexcept {
  auto const* fallback = installed_fallback.load(std::memory_order_acquire);
  return fallback == nullptr ? nullptr : &fallback->state();
}

}
