// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The pinned-host fallback adaptor (pinned_host_fallback.hpp), its
// installation over libcudf's pinned resource, and the classification of host
// staging exhaustion as CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED. Failures are injected
// in-process by refusing upstream resources and heaps, and pageable memory
// access through the adaptor's platform seam; the test creates no real
// pinned-memory pressure. Mode "integrated" runs only the check that needs
// LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION=ON. Run with
// LIBCUDF_PINNED_POOL_SIZE=0 and LIBCUDF_PINNED_POOL_MAX_SIZE=0 so libcudf's
// default resource reserves no pool.
#include "api_boundary.hpp"
#include "pinned_host_fallback.hpp"
#include "pinned_staging_router.hpp"
#include "staging_call.hpp"
#include "support/failing_resource.hpp"
#include "support/refusing_heap.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory_resource>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::PinnedHostFallbackPlatform;
using cugeo::geometry::cudf::detail::PinnedHostFallbackResource;
using cugeo::geometry::cudf::detail::PinnedHostFallbackState;
using cugeo::geometry::cudf::detail::StagingCallBinding;
using cugeo::geometry::cuda::test_support::StreamGate;

::cuda::stream_ref ref(rmm::cuda_stream const& stream) {
  return ::cuda::stream_ref{stream.value()};
}

void expect(bool condition, char const* message) {
  if (!condition) {
    std::cerr << "pinned_host_fallback_test: " << message << '\n';
    std::exit(1);
  }
}

void check(cudaError_t status, char const* message) {
  if (status != cudaSuccess) {
    std::cerr << "pinned_host_fallback_test: " << message << ": "
              << cudaGetErrorName(status) << '\n';
    std::exit(1);
  }
}

enum class Refusal { none, invalid_value, out_of_memory };

// The pageable-access attribute, forced, recording the device it was asked
// about.
std::atomic<int> asked_device{-2};
bool with_access(int ordinal) noexcept {
  asked_device = ordinal;
  return true;
}
bool without_access(int ordinal) noexcept {
  asked_device = ordinal;
  return false;
}
char const* no_kernel_route() noexcept { return nullptr; }
// A device with pageable access: every caller is served.
constexpr PinnedHostFallbackPlatform kPageableDevice{with_access, no_kernel_route};
// A device without it, deciding by libcudf's real settings.
constexpr PinnedHostFallbackPlatform kPinnedOnlyDevice{
    without_access, cugeo::geometry::cudf::detail::libcudf_kernel_pinned_route};

// Upstream that refuses as a failed cudaHostAlloc does, or forwards to real
// pinned memory (at most a few KiB here) while counting.
class ScriptedUpstream final {
 public:
  struct State {
    Refusal refusal{Refusal::invalid_value};
    rmm::mr::pinned_host_memory_resource pinned{};
    std::atomic<std::uint64_t> refusals{};
    std::atomic<std::uint64_t> allocations{};
    std::atomic<std::uint64_t> deallocations{};
  };
  explicit ScriptedUpstream(State& state) noexcept : state_{&state} {}

  void* allocate(::cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    switch (state_->refusal) {
      case Refusal::invalid_value:
        ++state_->refusals;
        throw rmm::bad_alloc{"CUDA error (failed to allocate " +
                             std::to_string(bytes) +
                             " bytes): cudaErrorInvalidValue invalid argument"};
      case Refusal::out_of_memory:
        ++state_->refusals;
        throw rmm::out_of_memory{"cudaErrorMemoryAllocation out of memory"};
      case Refusal::none: break;
    }
    ++state_->allocations;
    return state_->pinned.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    ++state_->deallocations;
    state_->pinned.deallocate(stream, ptr, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes,
                      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    return allocate(::cuda::stream_ref{cudaStreamLegacy}, bytes, alignment);
  }
  void deallocate_sync(void* ptr, std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    deallocate(::cuda::stream_ref{cudaStreamLegacy}, ptr, bytes, alignment);
  }
  bool operator==(ScriptedUpstream const& other) const noexcept {
    return state_ == other.state_;
  }
  bool operator!=(ScriptedUpstream const& other) const noexcept {
    return state_ != other.state_;
  }
  friend void get_property(ScriptedUpstream const&,
                           ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(ScriptedUpstream const&,
                           ::cuda::mr::host_accessible) noexcept {}

 private:
  State* state_;
};

// Copy host -> device -> host through fallback blocks with the CUDA 13 batch
// API and stream-ordered source access, as libcudf's cuda_memcpy_async does.
void batch_copy(void* dst, void const* src, std::size_t bytes,
                cudaStream_t stream) {
  void* dsts[] = {dst};
  void const* srcs[] = {src};
  std::size_t sizes[] = {bytes};
  cudaMemcpyAttributes attributes{};
  attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  attributes.flags = cudaMemcpyFlagDefault;
  std::size_t attribute_index = 0;
  check(cudaMemcpyBatchAsync(dsts, srcs, sizes, 1, &attributes,
                             &attribute_index, 1, stream),
        "batch copy");
}

void refused_allocation_is_served_pageable(Refusal refusal) {
  ScriptedUpstream::State upstream_state;
  upstream_state.refusal = refusal;
  ScriptedUpstream upstream{upstream_state};
  PinnedHostFallbackState state{upstream, std::pmr::new_delete_resource(), kPageableDevice};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;

  constexpr std::size_t kCount = 1 << 16;
  constexpr std::size_t kBytes = kCount * sizeof(std::uint32_t);
  auto* source = static_cast<std::uint32_t*>(
      fallback.allocate(ref(stream), kBytes, 64));
  auto* sink = static_cast<std::uint32_t*>(fallback.allocate(ref(stream), kBytes));
  expect(source != nullptr && sink != nullptr, "fallback returned null");
  expect(reinterpret_cast<std::uintptr_t>(source) % rmm::CUDA_ALLOCATION_ALIGNMENT == 0,
         "fallback ignored the requested alignment");
  expect(reinterpret_cast<std::uintptr_t>(sink) %
                 rmm::CUDA_ALLOCATION_ALIGNMENT == 0,
         "fallback ignored the default alignment");
  // A smaller requested alignment still gets the upstream's 256-byte minimum.
  auto* small = fallback.allocate(ref(stream), 24, 8);
  expect(reinterpret_cast<std::uintptr_t>(small) %
                 rmm::CUDA_ALLOCATION_ALIGNMENT == 0,
         "pageable block below the pinned minimum alignment");
  fallback.deallocate(ref(stream), small, 24, 8);
  auto stats = state.stats();
  expect(upstream_state.refusals == 3 && stats.pageable_allocations == 3 &&
             stats.pageable_live == 2 && stats.upstream_allocations == 0,
         "refusals were not served from pageable memory");

  std::iota(source, source + kCount, std::uint32_t{7});
  std::memset(sink, 0, kBytes);
  rmm::device_uvector<std::uint32_t> device{kCount, ref(stream)};
  batch_copy(device.data(), source, kBytes, stream.value());
  batch_copy(sink, device.data(), kBytes, stream.value());
  stream.synchronize();
  for (std::size_t i = 0; i < kCount; ++i) {
    expect(sink[i] == static_cast<std::uint32_t>(i + 7),
           "pageable round trip mismatch");
  }
  fallback.deallocate(ref(stream), source, kBytes, 64);
  fallback.deallocate(ref(stream), sink, kBytes);
  stats = state.stats();
  expect(stats.pageable_live == 0 && stats.pageable_retained == 0 &&
             upstream_state.deallocations == 0,
         "pageable blocks were not released locally");
}

// Contract: a pageable release returns only after the deallocation stream has
// completed the work enqueued before it. A host function holds the stream shut
// for kGate; no copy is issued, so nothing but the release itself can wait.
// Returns how long the release took and whether the stream was idle right
// after it returned.
struct ReleaseObservation {
  std::chrono::milliseconds elapsed{};
  cudaError_t stream_after_release{cudaErrorUnknown};
};

constexpr std::chrono::milliseconds kGate{300};

ReleaseObservation release_behind_gate(bool synchronize_pageable_release) {
  ScriptedUpstream::State upstream_state;  // refuses: every block is pageable
  ScriptedUpstream upstream{upstream_state};
  PinnedHostFallbackState state{upstream, std::pmr::new_delete_resource(), kPageableDevice,
                                synchronize_pageable_release};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;
  constexpr std::size_t kBytes = 1 << 20;
  void* block = fallback.allocate(ref(stream), kBytes);
  expect(state.stats().pageable_live == 1, "gate block is not pageable");

  StreamGate gate{stream.value(), std::chrono::seconds(30)};
  // Taken before the timer starts, so the gate cannot open less than kGate
  // after it even if this thread is descheduled.
  auto const start = std::chrono::steady_clock::now();
  std::thread timer{[&] {
    std::this_thread::sleep_for(kGate);
    gate.open();
  }};
  fallback.deallocate(ref(stream), block, kBytes);
  ReleaseObservation observation;
  observation.stream_after_release = cudaStreamQuery(stream.value());
  observation.elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start);
  timer.join();
  check(cudaStreamSynchronize(stream.value()), "drain gate");
  expect(!gate.expired(), "the stream gate held until the timer opened it");
  static_cast<void>(cudaGetLastError());
  expect(state.stats().pageable_live == 0 && state.stats().pageable_retained == 0,
         "gate block accounting");
  return observation;
}

void pageable_release_waits_for_its_stream() {
  auto const synchronized = release_behind_gate(true);
  expect(synchronized.stream_after_release == cudaSuccess,
         "stream still busy after a pageable release returned");
  expect(synchronized.elapsed >= kGate,
         "pageable release returned before the stream gate opened");

  // Negative control: without the synchronization the same observation must
  // fail, proving the assertions above can detect an early free.
  auto const unsynchronized = release_behind_gate(false);
  expect(unsynchronized.stream_after_release == cudaErrorNotReady &&
             unsynchronized.elapsed < kGate / 2,
         "negative control: an unsynchronized release was not observed early");
}

// Unsupported alignment is a caller error that must reach the caller, not be
// served from pageable memory.
void invalid_alignment_is_not_masked() {
  ScriptedUpstream::State upstream_state;
  upstream_state.refusal = Refusal::none;
  ScriptedUpstream upstream{upstream_state};
  PinnedHostFallbackState state{upstream};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;
  bool thrown = false;
  try {
    static_cast<void>(fallback.allocate(ref(stream), 4096, 3));
  } catch (std::exception const&) {
    thrown = true;
  }
  expect(thrown && state.stats().pageable_allocations == 0,
         "invalid alignment was masked by the pageable fallback");
}

void kernel_route_policy() {
  using cugeo::geometry::cudf::detail::kernel_pinned_route;
  expect(kernel_pinned_route(0, false) == nullptr,
         "copy-only routes must permit pageable staging");
  expect(std::strstr(kernel_pinned_route(1, false), "threshold") != nullptr,
         "a nonzero kernel pinned-copy threshold must be named");
  expect(std::strstr(kernel_pinned_route(0, true), "integrated") != nullptr,
         "the integrated memory optimization must be named");
  int device = 0;
  check(cudaGetDevice(&device), "current device");
  int access = 0;
  check(cudaDeviceGetAttribute(&access, cudaDevAttrPageableMemoryAccess, device),
        "pageable access attribute");
  expect(cugeo::geometry::cudf::detail::device_pageable_memory_access(device) == (access != 0) &&
             cugeo::geometry::cudf::detail::device_pageable_memory_access(device) == (access != 0),
         "the cached pageable access attribute differs from the device's");
  expect(!cugeo::geometry::cudf::detail::device_pageable_memory_access(-1),
         "a negative ordinal has pageable access");
  auto const* route = cugeo::geometry::cudf::detail::libcudf_kernel_pinned_route();
  std::cout << "pinned_host_fallback_test: pageable_memory_access=" << access
            << " every_device=" << cugeo::geometry::cudf::detail::every_device_pageable_memory_access()
            << " libcudf_kernel_pinned_route=" << (route == nullptr ? "none" : route) << '\n';
}

// libcudf's allocate-host-as-pinned threshold after the raise
// (pinned_host_fallback.hpp, include/cugeo/geometry/cudf/api.h host_allocator): at
// least 16 MiB when some visible device reads pageable memory through the
// host's page tables, a larger value kept, unchanged without such a device,
// and raised again by reapply_host_as_pinned_threshold after a raise that
// found one. The device facts are injected through HostPageTablePlatform.
constexpr std::size_t kRaisedThreshold = std::size_t{16} << 20;

int two_devices() noexcept { return 2; }
bool only_last_reads_in_stream_order(int ordinal) noexcept { return ordinal == 1; }
bool none_reads_in_stream_order(int) noexcept { return false; }

constexpr cugeo::geometry::cudf::detail::HostPageTablePlatform kStreamOrderedPlatform{
    two_devices, only_last_reads_in_stream_order};
constexpr cugeo::geometry::cudf::detail::HostPageTablePlatform kStagingPlatform{
    two_devices, none_reads_in_stream_order};

bool any_device_uses_host_page_tables() {
  int devices = 0;
  check(cudaGetDeviceCount(&devices), "device count");
  for (int device = 0; device < devices; ++device) {
    int host_page_tables = 0;
    check(cudaDeviceGetAttribute(&host_page_tables,
                                 cudaDevAttrPageableMemoryAccessUsesHostPageTables,
                                 device),
          "host page tables attribute");
    if (host_page_tables != 0) return true;
  }
  return false;
}

void host_as_pinned_threshold_is_raised() {
  using cugeo::geometry::cudf::detail::raise_host_as_pinned_threshold;
  using cugeo::geometry::cudf::detail::reapply_host_as_pinned_threshold;
  auto const original = ::cudf::get_allocate_host_as_pinned_threshold();
  struct Case {
    std::size_t preset;
    bool stream_ordered;
    std::size_t expected;
    char const* what;
  };
  for (auto const& c : {
           Case{0, true, kRaisedThreshold, "the default threshold was not raised"},
           Case{8192, true, kRaisedThreshold, "a smaller threshold was not raised"},
           Case{kRaisedThreshold - 1, true, kRaisedThreshold,
                "a threshold one byte short was not raised"},
           Case{kRaisedThreshold, true, kRaisedThreshold, "the raised threshold changed"},
           Case{kRaisedThreshold * 4, true, kRaisedThreshold * 4,
                "a larger threshold was lowered"},
           Case{0, false, 0, "the threshold changed without a stream-ordered device"},
           Case{8192, false, 8192, "the threshold changed without a stream-ordered device"},
       }) {
    ::cudf::set_allocate_host_as_pinned_threshold(c.preset);
    raise_host_as_pinned_threshold(c.stream_ordered ? kStreamOrderedPlatform
                                                    : kStagingPlatform);
    expect(::cudf::get_allocate_host_as_pinned_threshold() == c.expected, c.what);
  }

  raise_host_as_pinned_threshold(kStreamOrderedPlatform);
  ::cudf::set_allocate_host_as_pinned_threshold(8192);
  reapply_host_as_pinned_threshold();
  expect(::cudf::get_allocate_host_as_pinned_threshold() == kRaisedThreshold,
         "a threshold lowered after the raise was not raised again");
  ::cudf::set_allocate_host_as_pinned_threshold(kRaisedThreshold * 4);
  reapply_host_as_pinned_threshold();
  expect(::cudf::get_allocate_host_as_pinned_threshold() == kRaisedThreshold * 4,
         "reapplying the raise lowered a larger threshold");
  raise_host_as_pinned_threshold(kStagingPlatform);
  ::cudf::set_allocate_host_as_pinned_threshold(8192);
  reapply_host_as_pinned_threshold();
  expect(::cudf::get_allocate_host_as_pinned_threshold() == 8192,
         "the raise was reapplied without a stream-ordered device");

  ::cudf::set_allocate_host_as_pinned_threshold(8192);
  raise_host_as_pinned_threshold();
  expect(::cudf::get_allocate_host_as_pinned_threshold() ==
             (any_device_uses_host_page_tables() ? kRaisedThreshold : 8192),
         "the raise does not follow the devices' host page tables attribute");
  std::cout << "pinned_host_fallback_test: host_page_tables="
            << any_device_uses_host_page_tables() << '\n';
  ::cudf::set_allocate_host_as_pinned_threshold(original);
}

// cudf/io/config_utils.hpp: AUTO (also unset) uses cudaDevAttrIntegrated;
// ON and OFF explicitly override the hardware default.
bool integrated_optimization_expected(int device) {
  int integrated = 0;
  check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device),
        "integrated attribute");
  auto const* setting = std::getenv("LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION");
  bool const automatic = setting == nullptr || std::strcmp(setting, "AUTO") == 0;
  expect(automatic || std::strcmp(setting, "ON") == 0 || std::strcmp(setting, "OFF") == 0,
         "integrated optimization setting must be AUTO, ON or OFF");
  std::cout << "pinned_host_fallback_test: integrated=" << integrated
            << " LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION="
            << (setting == nullptr ? "unset" : setting) << '\n';
  return automatic ? integrated != 0 : std::strcmp(setting, "ON") == 0;
}

// api.h's device rule: a bound caller may use pageable staging unless the
// device lacks pageable access and libcudf configures an integrated route.
bool pageable_service_expected(int device) {
  bool const integrated = integrated_optimization_expected(device);
  int access = 0;
  check(cudaDeviceGetAttribute(&access, cudaDevAttrPageableMemoryAccess, device),
        "pageable access attribute");
  return access != 0 || !integrated;
}

// A refused pinned allocation for a device without pageable memory access,
// on a thread outside this library's calls, fails as libcudf raises it
// without the adaptor; inside a call it is served from pageable memory only
// without a kernel pinned route (api.h device rule). On a device with access
// both are served. The device asked about is the call's,
// else the thread's current device.
void pageable_service_follows_the_device() {
  int current = 0;
  check(cudaGetDevice(&current), "current device");
  bool const integrated = integrated_optimization_expected(current);
  auto const* route = cugeo::geometry::cudf::detail::libcudf_kernel_pinned_route();
  expect((route != nullptr) == integrated,
         "libcudf kernel pinned route differs from CUDA attributes and configuration");
  if (integrated) {
    expect(std::strstr(route, "integrated memory optimization") != nullptr,
           "the integrated kernel pinned route is not named");
  }
  ScriptedUpstream::State upstream_state;  // refuses (invalid value)
  ScriptedUpstream upstream{upstream_state};
  cugeo::geometry::cudf::test::FailingResource pageable;
  PinnedHostFallbackState state{upstream, &pageable, kPinnedOnlyDevice};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;

  bool upstream_error = false;
  try {
    static_cast<void>(fallback.allocate(ref(stream), 4096));
  } catch (cugeo::geometry::cudf::detail::HostAllocationFailed const&) {
  } catch (rmm::bad_alloc const& error) {
    upstream_error = std::strstr(error.what(), "cudaErrorInvalidValue") != nullptr;
  }
  auto stats = state.stats();
  expect(upstream_error && asked_device == current && pageable.requests() == 0 &&
             stats.pageable_allocations == 0 && stats.host_allocation_failures == 0,
         "an unbound allocation without pageable access did not fail as libcudf's");

  auto const allocate_and_release = [&](std::size_t bytes) {
    void* block = fallback.allocate(ref(stream), bytes);
    fallback.deallocate(ref(stream), block, bytes);
  };
  auto const bound_allocation = [&](std::size_t bytes) {
    cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
    try {
      allocate_and_release(bytes);
    } catch (std::bad_alloc const& error) {
      status = cugeo::geometry::cudf::detail::allocation_failure_status(error);
      if (integrated) {
        expect(std::strstr(error.what(), "integrated memory optimization") != nullptr,
               "kernel pinned route refusal did not name the integrated optimization");
      }
    }
    expect(status == (integrated ? CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_SUCCESS),
           "bound allocation did not follow the kernel pinned route contract");
  };
  {
    StagingCallBinding const call{current};
    bound_allocation(4096);
  }
  stats = state.stats();
  expect(asked_device == current && pageable.requests() == (integrated ? 0U : 1U) &&
             stats.pageable_allocations == (integrated ? 0U : 1U) &&
             stats.host_allocation_failures == (integrated ? 1U : 0U),
         "a bound allocation did not follow the device rule or its accounting");
  expect(!cugeo::geometry::cudf::detail::inside_staging_call(), "the call binding outlived it");

  // Every entry point's boundary() is a call, with the attribute read for
  // the thread's current device.
  asked_device = -2;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    allocate_and_release(4096);
  });
  expect(status == (integrated ? CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_SUCCESS),
         "boundary() did not classify the kernel pinned route outcome");
  if (integrated) {
    expect(std::strstr(diagnostic.message, "integrated memory optimization") != nullptr,
           "boundary() did not name the integrated optimization");
  }
  expect(asked_device == current && pageable.requests() == (integrated ? 0U : 2U) &&
             state.stats().pageable_allocations == (integrated ? 0U : 2U) &&
             state.stats().host_allocation_failures == (integrated ? 2U : 0U),
         "boundary() did not follow the device rule or its accounting");
  expect(!cugeo::geometry::cudf::detail::inside_staging_call(), "boundary() left the thread marked");

  {
    StagingCallBinding const outer{5};
    {
      StagingCallBinding const inner{3};
      expect(cugeo::geometry::cudf::detail::staging_call_device() == 3, "nested call binding");
      asked_device = -2;
      bound_allocation(64);
      expect(asked_device == 3, "the attribute was not read for the call's device");
    }
    expect(cugeo::geometry::cudf::detail::staging_call_device() == 5, "an inner binding did not restore");
  }

  expect(pageable.outstanding() == 0 && state.stats().pageable_live == 0 &&
             state.stats().pageable_retained == 0,
         "device-rule checks left pageable allocations outstanding");

  PinnedHostFallbackPlatform const accessible_platform{
      with_access, cugeo::geometry::cudf::detail::libcudf_kernel_pinned_route};
  PinnedHostFallbackState accessible_state{upstream, &pageable, accessible_platform};
  PinnedHostFallbackResource accessible{accessible_state};
  void* block = accessible.allocate(ref(stream), 4096);
  accessible.deallocate(ref(stream), block, 4096);
  expect(accessible_state.stats().pageable_allocations == 1,
         "an unbound allocation with pageable access was not served pageable");
}

// Inside a call, without pageable access, a configured kernel pinned route
// refuses pageable service as CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED naming it; with
// pageable access the route does not matter.
void refused_kernel_route(char const* named) {
  ScriptedUpstream::State upstream_state;  // refuses (invalid value)
  ScriptedUpstream upstream{upstream_state};
  cugeo::geometry::cudf::test::FailingResource pageable;
  PinnedHostFallbackState state{upstream, &pageable, kPinnedOnlyDevice};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;
  StagingCallBinding const call{0};
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    static_cast<void>(fallback.allocate(ref(stream), 4096));
  });
  expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
             std::strstr(diagnostic.message, named) != nullptr &&
             std::strstr(diagnostic.message, "lacks pageable memory access") != nullptr,
         "a configured kernel pinned route is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED naming it");
  expect(pageable.requests() == 0 && state.stats().host_allocation_failures == 1,
         "a kernel pinned route refusal requested pageable memory or was not counted");

  PinnedHostFallbackState accessible_state{upstream, &pageable, kPageableDevice};
  PinnedHostFallbackResource accessible{accessible_state};
  void* block = accessible.allocate(ref(stream), 4096);
  accessible.deallocate(ref(stream), block, 4096);
  expect(accessible_state.stats().pageable_allocations == 1,
         "a kernel pinned route refused a device with pageable access");
}

void kernel_pinned_copy_threshold_refuses() {
  auto const threshold = ::cudf::get_kernel_pinned_copy_threshold();
  ::cudf::set_kernel_pinned_copy_threshold(1);
  refused_kernel_route("kernel pinned-copy threshold");
  ::cudf::set_kernel_pinned_copy_threshold(threshold);
}

// A staging allocation that neither the pinned upstream nor pageable memory
// can serve is host exhaustion, counted and reported as
// CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED; an adaptor over it passes it through.
void pageable_failure_is_host_allocation_failure() {
  using cugeo::geometry::cudf::test::FailingResource;
  ScriptedUpstream::State upstream_state;  // refuses (invalid value)
  ScriptedUpstream upstream{upstream_state};
  FailingResource pageable{0, FailingResource::Refuse::from_then_on};
  PinnedHostFallbackState state{upstream, &pageable, kPageableDevice};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    static_cast<void>(fallback.allocate(ref(stream), 4096));
  });
  expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
             std::strstr(diagnostic.message, "pageable fallback") != nullptr,
         "a failed pageable fallback is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED");
  auto stats = state.stats();
  expect(upstream_state.refusals == 1 && pageable.refusals() == 1 &&
             stats.host_allocation_failures == 1 && stats.pageable_allocations == 0 &&
             stats.pageable_live == 0,
         "a failed pageable fallback was not counted");

  PinnedHostFallbackState outer_state{fallback, std::pmr::new_delete_resource(),
                                      kPageableDevice};
  PinnedHostFallbackResource outer{outer_state};
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    static_cast<void>(outer.allocate(ref(stream), 4096));
  });
  expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
             outer_state.stats().host_allocation_failures == 1 &&
             outer_state.stats().pageable_allocations == 0,
         "an outer adaptor served or reclassified a host allocation failure");
  expect(state.stats().host_allocation_failures == 2,
         "the inner adaptor did not count the second failure");

  // Host exhaustion that passes: the next request is served.
  FailingResource recovering{0};
  PinnedHostFallbackState recovering_state{upstream, &recovering, kPageableDevice};
  PinnedHostFallbackResource recovering_fallback{recovering_state};
  bool failed = false;
  try {
    static_cast<void>(recovering_fallback.allocate(ref(stream), 4096));
  } catch (cugeo::geometry::cudf::detail::HostAllocationFailed const&) {
    failed = true;
  }
  void* block = recovering_fallback.allocate(ref(stream), 4096);
  recovering_fallback.deallocate(ref(stream), block, 4096);
  stats = recovering_state.stats();
  expect(failed && stats.host_allocation_failures == 1 && stats.pageable_allocations == 1 &&
             stats.pageable_live == 0 && recovering.outstanding() == 0,
         "a transient pageable failure was not followed by service");
}

// Reporting host exhaustion allocates nothing: with the heap refusing too (so
// the pageable fallback, std::pmr::new_delete_resource, refuses as well), the
// failure is still CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED with its message, and counted.
void host_exhaustion_report_survives_a_refusing_heap() {
  ScriptedUpstream::State upstream_state;  // refuses (invalid value)
  ScriptedUpstream upstream{upstream_state};
  PinnedHostFallbackState state{upstream, std::pmr::new_delete_resource(), kPageableDevice};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    cugeo::geometry::cudf::test::RefusingHeap const refusing;
    static_cast<void>(fallback.allocate(ref(stream), 4096));
  });
  expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
             std::strstr(diagnostic.message, "4096-byte staging allocation failed, and so "
                                             "did its pageable fallback") != nullptr,
         "host exhaustion under a refusing heap is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED");
  auto const stats = state.stats();
  expect(upstream_state.refusals == 1 && stats.host_allocation_failures == 1 &&
             stats.pageable_allocations == 0 && stats.pageable_live == 0,
         "host exhaustion under a refusing heap was not counted once");
}

// The catch sites that return a status instead of reaching boundary()
// classify by type: HostAllocationFailed is host exhaustion with its own
// message; every other std::bad_alloc, rmm::out_of_memory included, is
// device allocation failure under the site's message.
void allocation_failures_classify_by_type() {
  using cugeo::geometry::cudf::detail::allocation_failure_message;
  using cugeo::geometry::cudf::detail::allocation_failure_status;
  cugeo::geometry::cudf::detail::HostAllocationFailed const host{"host pinned memory: refused"};
  rmm::out_of_memory const device{"device pool"};
  std::bad_alloc const other;
  expect(allocation_failure_status(host) == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
             std::strcmp(allocation_failure_message(host, "site"),
                         "host pinned memory: refused") == 0,
         "host exhaustion at a catch site is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED");
  expect(allocation_failure_status(device) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED &&
             allocation_failure_status(other) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED &&
             std::strcmp(allocation_failure_message(device, "site"), "site") == 0,
         "a device allocation failure at a catch site is not CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED");
}

void successful_upstream_is_unchanged() {
  ScriptedUpstream::State upstream_state;
  upstream_state.refusal = Refusal::none;
  ScriptedUpstream upstream{upstream_state};
  PinnedHostFallbackState state{upstream};
  PinnedHostFallbackResource fallback{state};
  rmm::cuda_stream stream;

  // A block the upstream handed out before the adaptor saw it is still
  // released through the upstream.
  void* earlier = upstream.allocate(ref(stream), 4096);
  void* pinned = fallback.allocate(ref(stream), 4096);
  unsigned int flags{};
  expect(cudaHostGetFlags(&flags, pinned) == cudaSuccess,
         "successful upstream allocation was not pinned");
  fallback.deallocate(ref(stream), pinned, 4096);
  fallback.deallocate(ref(stream), earlier, 4096);
  auto const stats = state.stats();
  expect(upstream_state.allocations >= 2 && upstream_state.deallocations == 2 &&
             stats.pageable_allocations == 0 && stats.upstream_allocations >= 1,
         "successful upstream traffic changed");
}

// Process installation over libcudf's resource, then libcudf's own pinned
// staging paths under refusal.
void installed_fallback_serves_libcudf() {
  int device = 0;
  check(cudaGetDevice(&device), "current device");
  bool const service = pageable_service_expected(device);
  ScriptedUpstream::State upstream_state;  // refuses (invalid value)
  ScriptedUpstream refusing{upstream_state};
  auto const original = ::cudf::set_pinned_memory_resource(refusing);
  {
  // libcudf's staging here obeys api.h's device rule for this library's calls.
  StagingCallBinding const call{device};
  rmm::cuda_stream stream;

  // Without the fallback libcudf's pinned staging fails.
  bool failed = false;
  try {
    auto vector = ::cudf::detail::make_pinned_vector_async<int>(64, ref(stream));
  } catch (std::bad_alloc const&) {
    failed = true;
  }
  expect(failed && upstream_state.refusals == 1,
         "injected refusal did not reach libcudf pinned staging");

  auto const threshold = ::cudf::get_allocate_host_as_pinned_threshold();
  ::cudf::set_allocate_host_as_pinned_threshold(8192);
  expect(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback(kStreamOrderedPlatform),
         "fallback not installed");
  expect(::cudf::get_allocate_host_as_pinned_threshold() == kRaisedThreshold,
         "install did not raise the threshold for a stream-ordered device");
  ::cudf::set_allocate_host_as_pinned_threshold(8192);
  static_cast<void>(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback());
  expect(::cudf::get_allocate_host_as_pinned_threshold() ==
             (any_device_uses_host_page_tables() ? kRaisedThreshold : 8192),
         "install did not raise the threshold as the devices require");
  ::cudf::set_allocate_host_as_pinned_threshold(threshold);
  auto const* installed = cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback();
  expect(installed != nullptr, "fallback not recorded");
  auto const wrapped = ::cudf::get_pinned_memory_resource();
  expect(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback(),
         "second install did not report the wrap");
  expect(::cudf::get_pinned_memory_resource() == wrapped &&
             cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback() == installed,
         "second install was not idempotent");
  expect(installed->upstream() ==
             rmm::host_device_async_resource_ref{refusing},
         "fallback does not wrap the previous process resource");

  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
    // Round trip through libcudf's pinned vectors and copy helper.
    constexpr std::size_t kCount = 4096;
    auto staged = ::cudf::detail::make_pinned_vector_async<std::int64_t>(kCount, ref(stream));
    std::iota(staged.begin(), staged.end(), std::int64_t{-100});
    rmm::device_uvector<std::int64_t> device{kCount, ref(stream)};
    ::cudf::detail::cuda_memcpy_async<std::int64_t>(
        ::cudf::device_span<std::int64_t>{device.data(), kCount},
        ::cudf::host_span<std::int64_t const>{staged.data(), kCount, true},
        ref(stream));
    auto back = ::cudf::detail::make_pinned_vector_async(device, ref(stream));
    stream.synchronize();
    for (std::size_t i = 0; i < kCount; ++i) {
      expect(back[i] == static_cast<std::int64_t>(i) - 100, "libcudf round trip");
    }

    // A public libcudf operation that stages through pinned memory.
    auto const refusals_before = upstream_state.refusals.load();
    std::vector<std::int32_t> left(1000), right(777);
    std::iota(left.begin(), left.end(), 0);
    std::iota(right.begin(), right.end(), 1000);
    rmm::device_uvector<std::int32_t> d_left{left.size(), ref(stream)};
    rmm::device_uvector<std::int32_t> d_right{right.size(), ref(stream)};
    check(cudaMemcpyAsync(d_left.data(), left.data(), left.size() * 4,
                          cudaMemcpyHostToDevice, stream.value()),
          "upload left");
    check(cudaMemcpyAsync(d_right.data(), right.data(), right.size() * 4,
                          cudaMemcpyHostToDevice, stream.value()),
          "upload right");
    auto const type = ::cudf::data_type{::cudf::type_id::INT32};
    ::cudf::column_view left_view{type, static_cast<::cudf::size_type>(left.size()),
                                d_left.data(), nullptr, 0};
    ::cudf::column_view right_view{type, static_cast<::cudf::size_type>(right.size()),
                                 d_right.data(), nullptr, 0};
    // More than four inputs select libcudf's fused path, which stages its
    // device-view offsets in pinned memory.
    auto const left_parts = ::cudf::split(left_view, {200, 400, 600, 800});
    std::vector<::cudf::column_view> views{left_parts.begin(), left_parts.end()};
    views.push_back(right_view);
    auto joined = ::cudf::concatenate(views, ref(stream));
    std::vector<std::int32_t> result(joined->size());
    check(cudaMemcpyAsync(result.data(), joined->view().data<std::int32_t>(),
                          result.size() * 4, cudaMemcpyDeviceToHost, stream.value()),
          "download");
    stream.synchronize();
    for (std::size_t i = 0; i < result.size(); ++i) {
      expect(result[i] == static_cast<std::int32_t>(i), "concatenate result");
    }
    expect(upstream_state.refusals > refusals_before,
           "concatenate did not stage through the refused pinned resource");
    auto const stats = installed->stats();
    expect(stats.pageable_allocations >= 3 && stats.pageable_live == 2 &&
               stats.pageable_retained == 0,
           "libcudf staging was not served by the fallback");
    auto const process = cugeo::geometry::cudf::detail::pinned_host_staging_state();
    expect(process.wrapped &&
               process.pageable_permitted ==
                   cugeo::geometry::cudf::detail::every_device_pageable_memory_access() &&
               !process.default_pool_unreserved &&
               process.stats.pageable_allocations == stats.pageable_allocations &&
               process.stats.pageable_live == 2,
           "process staging state does not report the installed fallback");
  });
  expect(status == (service ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED),
         "installed fallback did not follow the device rule");
  if (!service) {
    expect(std::strstr(diagnostic.message, "integrated memory optimization") != nullptr,
           "installed fallback refusal did not name the integrated optimization");
    auto const stats = installed->stats();
    expect(stats.pageable_allocations == 0 && stats.upstream_allocations == 0 &&
               stats.host_allocation_failures == 1 && upstream_state.refusals == 2,
           "installed fallback refusal was not counted without pageable service");
    auto const process = cugeo::geometry::cudf::detail::pinned_host_staging_state();
    expect(process.wrapped && !process.pageable_permitted &&
               !process.default_pool_unreserved &&
               process.stats.host_allocation_failures == stats.host_allocation_failures &&
               process.stats.pageable_allocations == 0,
           "process staging state does not report the installed refusal");
  }
  expect(installed->stats().pageable_live == 0 &&
             installed->stats().pageable_retained == 0,
         "installed fallback left pageable blocks outstanding");
  }
  // The installed adaptor wraps stack objects of this test: restore the
  // resource libcudf had before the test replaced it.
  ::cudf::set_pinned_memory_resource(original);
  expect(::cudf::get_pinned_memory_resource() == original,
         "process pinned resource was not restored");
}

// An application that sets its own resource and later restores the one it
// replaced (Sirius's order) makes a backend adaptor current again; install
// reuses it rather than wrapping it, so no allocation passes two adaptors.
void a_restored_adaptor_is_reused() {
  int device = 0;
  check(cudaGetDevice(&device), "current device");
  bool const service = pageable_service_expected(device);
  ScriptedUpstream::State base_state;
  base_state.refusal = Refusal::none;
  ScriptedUpstream base{base_state};
  ScriptedUpstream::State application_state;
  application_state.refusal = Refusal::none;
  ScriptedUpstream application{application_state};
  auto const original = ::cudf::set_pinned_memory_resource(base);
  {
    expect(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback(),
           "fallback over the base resource not installed");
    auto const* first = cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback();
    auto const first_resource = ::cudf::get_pinned_memory_resource();
    expect(first->upstream() == rmm::host_device_async_resource_ref{base},
           "first adaptor does not wrap the base resource");

    auto const replaced = ::cudf::set_pinned_memory_resource(application);
    expect(replaced == first_resource, "the application did not replace the adaptor");
    expect(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback(),
           "fallback over the application resource not installed");
    auto const* second = cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback();
    expect(second != first &&
               second->upstream() == rmm::host_device_async_resource_ref{application},
           "the application's resource was not wrapped by its own adaptor");

    ::cudf::set_pinned_memory_resource(replaced);
    expect(cugeo::geometry::cudf::detail::install_process_pinned_host_fallback(),
           "install over a restored adaptor did not report the wrap");
    expect(::cudf::get_pinned_memory_resource() == first_resource &&
               cugeo::geometry::cudf::detail::installed_process_pinned_host_fallback() == first,
           "install wrapped a restored adaptor instead of reusing it");

    StagingCallBinding const call{device};
    rmm::cuda_stream stream;
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const through_current = [&] {
      return cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
        auto current = ::cudf::get_pinned_memory_resource();
        void* block = current.allocate(ref(stream), 4096, rmm::CUDA_ALLOCATION_ALIGNMENT);
        current.deallocate(ref(stream), block, 4096, rmm::CUDA_ALLOCATION_ALIGNMENT);
        stream.synchronize();
      });
    };
    auto const before = cugeo::geometry::cudf::detail::pinned_host_staging_state().stats;
    expect(through_current() == CUGEO_GEOMETRY_CUDF_SUCCESS, "reused adaptor refused pinned memory");
    auto after = cugeo::geometry::cudf::detail::pinned_host_staging_state().stats;
    expect(after.upstream_allocations == before.upstream_allocations + 1 &&
               after.pageable_allocations == before.pageable_allocations &&
               base_state.allocations == 1 && application_state.allocations == 0,
           "a pinned allocation was counted by more than one adaptor");
    base_state.refusal = Refusal::invalid_value;
    auto const status = through_current();
    expect(status == (service ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED),
           "reused adaptor did not follow the device rule");
    if (!service) {
      expect(std::strstr(diagnostic.message, "integrated memory optimization") != nullptr,
             "reused adaptor refusal did not name the integrated optimization");
    }
    auto const refused = cugeo::geometry::cudf::detail::pinned_host_staging_state().stats;
    expect(refused.upstream_allocations == after.upstream_allocations &&
               refused.pageable_allocations == after.pageable_allocations + (service ? 1U : 0U) &&
               refused.host_allocation_failures ==
                   after.host_allocation_failures + (service ? 0U : 1U) &&
               base_state.refusals == 1,
           "a fallback outcome was counted by more than one adaptor");
    expect(first->stats().pageable_live == 0 && first->stats().pageable_retained == 0 &&
               base_state.allocations == base_state.deallocations &&
               application_state.allocations == 0,
           "reused adaptor left blocks outstanding or used the application's resource");
    expect(cugeo::geometry::cudf::detail::pinned_host_staging_state().wrapped &&
               ::cudf::get_pinned_memory_resource() == first_resource,
           "a reused adaptor is not reported as wrapping libcudf's resource");
  }
  ::cudf::set_pinned_memory_resource(original);
  expect(::cudf::get_pinned_memory_resource() == original,
         "reused adaptor's process pinned resource was not restored");
}

}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "integrated") == 0) {
    auto const* route = cugeo::geometry::cudf::detail::libcudf_kernel_pinned_route();
    expect(route != nullptr && std::strstr(route, "integrated") != nullptr,
           "mode integrated needs LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION=ON");
    refused_kernel_route("integrated memory optimization");
    std::cout << "pinned_host_fallback_test integrated: ok\n";
    return 0;
  }
  expect(argc == 1, "usage: pinned_host_fallback_test [integrated]");
  refused_allocation_is_served_pageable(Refusal::invalid_value);
  refused_allocation_is_served_pageable(Refusal::out_of_memory);
  invalid_alignment_is_not_masked();
  pageable_failure_is_host_allocation_failure();
  host_exhaustion_report_survives_a_refusing_heap();
  allocation_failures_classify_by_type();
  kernel_route_policy();
  host_as_pinned_threshold_is_raised();
  pageable_service_follows_the_device();
  kernel_pinned_copy_threshold_refuses();
  pageable_release_waits_for_its_stream();
  successful_upstream_is_unchanged();
  installed_fallback_serves_libcudf();
  a_restored_adaptor_is_reused();
  std::cout << "pinned_host_fallback_test: ok\n";
  return 0;
}
