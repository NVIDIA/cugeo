// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <rmm/aligned.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace cugeo::geometry::cudf::detail {

struct PinnedHostFallbackStats final {
  std::uint64_t upstream_allocations{};
  std::uint64_t pageable_allocations{};
  std::uint64_t pageable_live{};
  // Pageable blocks whose stream could not be synchronized at release. They are
  // retained, never freed, because work on that stream might still use them.
  std::uint64_t pageable_retained{};
  // Requests neither the upstream nor pageable memory served: each raised
  // HostAllocationFailed.
  std::uint64_t host_allocation_failures{};
};

// Wraps a pinned-host resource. Pinned memory is a staging optimization for
// libcudf, so an upstream allocation failure for a valid request
// (rmm::bad_alloc, including rmm::out_of_memory, as a failed cudaHostAlloc
// reports it) is served from pageable host memory instead of failing the
// caller, where the device accessibility below permits it. Otherwise:
//  - a caller outside this library's calls gets the upstream's exception
//    unchanged, as libcudf raises it without the adaptor;
//  - a call of this library's (staging_call.hpp) gets HostAllocationFailed (api_boundary.hpp), as it does when the
//    pageable allocation fails too, and on a thread inside a call on a
//    context with a host allocator, whose refusal fails the call.
// A HostAllocationFailed from the upstream passes through. Requests with an
// unsupported alignment are passed to the upstream unchanged, so its
// programming-error diagnostics are not masked.
//
// Stream safety (defence in depth): before a pageable block is freed, the
// deallocation stream is synchronized, so no work enqueued on it before the
// release can observe the free. Whether the driver still reads a pageable
// source after an asynchronous copy call returns depends on the device (see
// kStreamOrderedHostVectorBytes); the synchronization makes the adaptor
// independent of that. It is cheap because a
// pageable block exists only after a pinned allocation has already failed.
//
// Device accessibility: the adaptor must advertise device_accessible to stand
// in for the pinned resource, but a pageable block is directly usable from
// kernels only when the device reports cudaDevAttrPageableMemoryAccess (HMM or
// ATS). libcudf hands pinned blocks to kernels (rather than to copies) when
//  - ::cudf::get_kernel_pinned_copy_threshold() is nonzero (small copies use a
//    copy kernel),
//  - hostdevice_vector keeps a single copy (integrated GPUs, or
//    LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION=ON), and
//  - the tdigest aggregation uses the pinned resource as device temporary
//    memory for groups it clusters on the CPU.
// So the decision is per allocation, by the device of the allocating call
// (the bound call's device, else the thread's current CUDA device):
//  - a device with pageable access: pageable service for every caller;
//  - a device without it: pageable service only for this library's calls,
//    which run no tdigest aggregation, and only while neither of the first
//    two routes is configured (read from libcudf when the pinned allocation
//    fails); with one configured, HostAllocationFailed naming it.

// Whether CUDA device `ordinal` reports cudaDevAttrPageableMemoryAccess,
// cached per device once read; false for a negative ordinal or a failed query
// (not cached).
[[nodiscard]] bool device_pageable_memory_access(int ordinal) noexcept;

// Null when neither route by which libcudf hands a pinned block to a kernel
// by configuration is active; otherwise which is. Pure: libcudf's kernel
// pinned-copy threshold and whether its integrated memory optimization is on.
[[nodiscard]] char const* kernel_pinned_route(std::size_t kernel_pinned_copy_threshold,
                                              bool integrated_memory_optimization) noexcept;

// kernel_pinned_route of libcudf's current settings
// (::cudf::get_kernel_pinned_copy_threshold,
// ::cudf::io::integrated_memory_optimization::is_enabled; an unreadable setting
// counts as enabled).
[[nodiscard]] char const* libcudf_kernel_pinned_route() noexcept;

// The facts the adaptor decides pageable service by, read when a pinned
// allocation fails. The defaults read the device and libcudf; tests
// substitute them.
struct PinnedHostFallbackPlatform final {
  bool (*pageable_memory_access)(int ordinal) noexcept = device_pageable_memory_access;
  char const* (*kernel_pinned_route)() noexcept = libcudf_kernel_pinned_route;
};

// Shared state of every copy of one PinnedHostFallbackResource. It must
// outlive the resource and all blocks allocated through it.
class PinnedHostFallbackState final {
 public:
  // pageable: the source of pageable blocks; it must outlive the state.
  // synchronize_pageable_release=false exists only for the negative-control
  // test that proves the release synchronization is observable.
  explicit PinnedHostFallbackState(
      rmm::host_device_async_resource_ref upstream,
      std::pmr::memory_resource* pageable = std::pmr::new_delete_resource(),
      PinnedHostFallbackPlatform platform = {},
      bool synchronize_pageable_release = true) noexcept
      : upstream_{upstream},
        pageable_{pageable},
        platform_{platform},
        synchronize_pageable_release_{synchronize_pageable_release} {}
  PinnedHostFallbackState(PinnedHostFallbackState const&) = delete;
  PinnedHostFallbackState& operator=(PinnedHostFallbackState const&) = delete;

  [[nodiscard]] rmm::host_device_async_resource_ref upstream() const noexcept {
    return upstream_;
  }
  [[nodiscard]] PinnedHostFallbackStats stats() const noexcept;

 private:
  friend class PinnedHostFallbackResource;
  struct PageableBlock final {
    std::size_t bytes;
    std::size_t alignment;
  };
  rmm::host_device_async_resource_ref upstream_;
  std::pmr::memory_resource* pageable_;
  PinnedHostFallbackPlatform platform_;
  bool synchronize_pageable_release_;
  // Guards pageable_blocks_ only; never held across an upstream call.
  mutable std::mutex mutex_;
  std::pmr::unordered_map<void*, PageableBlock> pageable_blocks_{
      std::pmr::new_delete_resource()};
  std::atomic<std::uint64_t> upstream_allocations_{};
  std::atomic<std::uint64_t> pageable_allocations_{};
  std::atomic<std::uint64_t> pageable_live_{};
  std::atomic<std::uint64_t> pageable_retained_{};
  std::atomic<std::uint64_t> host_allocation_failures_{};
};

// Copyable handle (::cuda::mr resources must be copyable); copies share state.
class PinnedHostFallbackResource final {
 public:
  explicit PinnedHostFallbackResource(PinnedHostFallbackState& state) noexcept
      : state_{&state} {}

  void* allocate(::cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);
  void deallocate(::cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;
  // Same default stream as RMM's and libcudf's pinned resources.
  void* allocate_sync(std::size_t bytes,
                      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT);
  void deallocate_sync(void* ptr, std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept;

  [[nodiscard]] PinnedHostFallbackState& state() const noexcept {
    return *state_;
  }

  bool operator==(PinnedHostFallbackResource const& other) const noexcept {
    return state_ == other.state_;
  }
  bool operator!=(PinnedHostFallbackResource const& other) const noexcept {
    return state_ != other.state_;
  }

  friend void get_property(PinnedHostFallbackResource const&,
                           ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(PinnedHostFallbackResource const&,
                           ::cuda::mr::host_accessible) noexcept {}

 private:
  PinnedHostFallbackState* state_;
};

static_assert(::cuda::mr::resource_with<PinnedHostFallbackResource,
                                      ::cuda::mr::device_accessible,
                                      ::cuda::mr::host_accessible>);

// Every visible CUDA device reports cudaDevAttrPageableMemoryAccess (false
// without a device).
[[nodiscard]] bool every_device_pageable_memory_access() noexcept;

// The least allocate-host-as-pinned threshold libcudf runs with while a
// visible device reports cudaDevAttrPageableMemoryAccessUsesHostPageTables.
// Such a device reads a pageable source of a stream-ordered copy when the copy
// runs, and libcudf's memcpy_batch_async copies pageable sources with
// cudaMemcpySrcAccessOrderStream from call sites that free them first
// (https://github.com/rapidsai/cudf/pull/23718 synchronizes some of them).
// Covered: libcudf host_vectors up to this size, which come from its pinned
// resource and are freed in stream order. Not covered: larger host_vectors,
// and pageable sources that are not host_vectors (the std::vector policies of
// preprocessed_table::create). Remove when the minimum supported libcudf's
// memcpy_batch_async stops copying pageable sources with
// cudaMemcpySrcAccessOrderStream.
inline constexpr std::size_t kStreamOrderedHostVectorBytes = std::size_t{16} << 20;

// Whether CUDA device `ordinal` reports
// cudaDevAttrPageableMemoryAccessUsesHostPageTables; false for a negative
// ordinal or a failed query.
[[nodiscard]] bool device_reads_pageable_in_stream_order(int ordinal) noexcept;

// The number of visible CUDA devices; 0 when it cannot be read.
[[nodiscard]] int visible_device_count() noexcept;

// The facts the raise decides by. The defaults read the CUDA devices; tests
// substitute them.
struct HostPageTablePlatform final {
  int (*device_count)() noexcept = visible_device_count;
  bool (*reads_pageable_in_stream_order)(int ordinal) noexcept =
      device_reads_pageable_in_stream_order;
};

// Records whether `reads_pageable_in_stream_order` holds for some device
// below `device_count`, and if so raises libcudf's process-wide
// allocate-host-as-pinned threshold (::cudf::set_allocate_host_as_pinned_threshold)
// to kStreamOrderedHostVectorBytes when it is lower. libcudf offers no atomic
// exchange: the threshold is read and then set, so a larger value the
// application sets in between is replaced. A failure libcudf raises reading
// the threshold (a malformed LIBCUDF_ALLOCATE_HOST_AS_PINNED_THRESHOLD)
// leaves it as it is.
void raise_host_as_pinned_threshold(HostPageTablePlatform const& platform = {}) noexcept;

// Raises the threshold as above when the last raise_host_as_pinned_threshold
// found such a device, without reading the devices again. A call on a context
// runs it as it starts (NativePrimaryContextScope), so a lower value the
// application sets after context creation holds only until the next call.
void reapply_host_as_pinned_threshold() noexcept;

// The largest initial pool size libcudf can take: it rounds the size and 16
// times it (the pool's maximum) up to 256 bytes in size_t.
inline constexpr std::uint64_t kMaximumPinnedPoolBytes =
    (std::numeric_limits<std::size_t>::max() - (rmm::CUDA_ALLOCATION_ALIGNMENT - 1)) / 16;

// Records the initial size of libcudf's default pinned pool that the next
// install_process_pinned_host_fallback applies, if libcudf has not created
// its default resource yet (::cudf::config_default_pinned_memory_resource;
// LIBCUDF_PINNED_POOL_SIZE overrides it). False, recording nothing, above
// kMaximumPinnedPoolBytes.
[[nodiscard]] bool request_pinned_host_pool_size(std::uint64_t initial_bytes) noexcept;

// Wraps libcudf's current process pinned-memory resource in a
// process-lifetime PinnedHostFallbackResource unless it already is one this
// image installed.
// Installed adaptors are never destroyed. Obtaining the current resource
// makes libcudf create its default pinned resource, with the requested pool
// size; if the pool cannot reserve its initial block (a pinned allocation that
// failed), the default resource is created without a pool instead
// (::cudf::config_default_pinned_memory_resource with pool size 0, which
// LIBCUDF_PINNED_POOL_SIZE overrides), and that is wrapped. Throws
// HostAllocationFailed, naming the pool reservation, when no default resource
// can be created at all, and StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) when libcudf
// rejects the environment's pool sizes; other failures leave libcudf's
// resource unwrapped.
// Runs only while no call on a context with a host allocator is in flight.
// First raises libcudf's allocate-host-as-pinned threshold as
// raise_host_as_pinned_threshold(platform) does.
// Returns whether libcudf's resource is wrapped on return.
bool install_process_pinned_host_fallback(HostPageTablePlatform const& platform = {});

// Process-wide staging state, cumulative over every adaptor this image
// installed; host_allocation_failures also counts failed creations of
// libcudf's default resource.
struct PinnedHostStagingState final {
  // libcudf's current pinned resource is the adaptor this image installed or
  // reused most recently.
  bool wrapped{};
  // Every visible device has pageable memory access, so the adaptors serve
  // pageable memory to every caller; otherwise, on a device without it, only
  // to this library's calls, and only while libcudf configures no kernel
  // pinned route.
  bool pageable_permitted{};
  // libcudf's default resource was created without a pool (see install).
  bool default_pool_unreserved{};
  PinnedHostFallbackStats stats{};
};
[[nodiscard]] PinnedHostStagingState pinned_host_staging_state() noexcept;

// State of the adaptor this image installed or reused most recently, or null.
[[nodiscard]] PinnedHostFallbackState const* installed_process_pinned_host_fallback() noexcept;

}
