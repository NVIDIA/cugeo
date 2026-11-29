// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_context_state.hpp"

#include "pinned_host_fallback.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cuda_status.hpp"
#include "native_authority.hpp"
#include "cugeo/geometry/cudf/native_authority.h"
#include "spatial_status.hpp"
#include "spatial_child_allocator.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>
#include <kvikio/bounce_buffer.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

std::atomic<std::uint64_t> retirement_calls{};
std::atomic<std::uint64_t> retirement_errors{};
std::atomic<std::uint64_t> retirement_error_mask{};
std::atomic<std::uint64_t> retirement_abandoned{};

void record_retirement(CUresult status, unsigned bit) noexcept {
  retirement_calls.fetch_add(1, std::memory_order_relaxed);
  if (status != CUDA_SUCCESS) {
    retirement_errors.fetch_add(1, std::memory_order_relaxed);
    retirement_error_mask.fetch_or(std::uint64_t{1} << bit,
                                   std::memory_order_relaxed);
  }
}

void record_identity_error(unsigned bit) noexcept {
  retirement_errors.fetch_add(1, std::memory_order_relaxed);
  retirement_error_mask.fetch_or(std::uint64_t{1} << bit,
                                 std::memory_order_relaxed);
}

NativeOps const kRealNativeOps{
    cuInit, cuDeviceGetCount, cuDeviceGet, cuDevicePrimaryCtxRetain,
    cuDevicePrimaryCtxRelease, cuCtxPushCurrent, cuCtxPopCurrent, cuStreamCreate,
    cuStreamSynchronize, cuStreamDestroy, cuEventCreate, cuEventRecord,
    cuEventDestroy, cuMemAlloc, cuMemFree, cugeo_geometry_cuda_context_create,
    cugeo_geometry_cuda_context_release, cugeo_geometry_cuda_context_cuda_identity, &real_device_pool_ops(),
    cuDeviceGetAttribute};

cugeo_geometry_cudf_status map_cuda(CUresult status) noexcept {
  switch (status) {
    case CUDA_ERROR_INVALID_DEVICE:
    case CUDA_ERROR_NO_DEVICE: return CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH;
    default: return cuda_status_class(status);
  }
}

void require_cuda(CUresult status, char const* message) {
  if (status == CUDA_SUCCESS) return;
  char const* name = nullptr;
  if (cuGetErrorName(status, &name) != CUDA_SUCCESS || name == nullptr) name = "CUDA_ERROR";
  throw StatusError(map_cuda(status), std::string{message} + ": " + name);
}

bool query_profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

double elapsed_ms(std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

char const* device_reservation_outcome_name(cugeo_geometry_cudf_device_reservation_outcome outcome) noexcept {
  switch (outcome) {
    case CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED: return "reserved";
    case CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE: return "not_applicable";
    case CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED: return "refused";
    default: return "none";
  }
}

cugeo_geometry_cuda_diagnostic sdk_diagnostic() noexcept {
  cugeo_geometry_cuda_diagnostic result{};
  result.struct_size = sizeof(result);
  return result;
}

}

NativePrimaryContextScope::NativePrimaryContextScope(CUcontext context,
                                                     int device_ordinal,
                                                     NativeOps const& ops,
                                                     DeviceMemoryLimit const* limit,
                                                     HostAllocator* host)
    : expected_(context),
      ops_(ops),
      host_(host),
      call_binding_(device_ordinal),
      binding_(limit),
      host_binding_(std::in_place, host) {
  reapply_host_as_pinned_threshold();
  require_cuda(ops_.push_current(context), "push primary CUDA context");
  active_ = true;
}

NativePrimaryContextScope::~NativePrimaryContextScope() noexcept {
  if (!active_) return;
  // As finish(): the host binding returns its deferred blocks, which waits on
  // CUDA events and calls the application's allocator, while the call's
  // context is still current.
  binding_.release();
  host_binding_.reset();
  call_binding_.release();
  CUcontext ignored{};
  auto const status = ops_.pop_current(&ignored);
  record_retirement(status, 6);
  if (status == CUDA_SUCCESS && ignored != expected_) record_identity_error(7);
}

void NativePrimaryContextScope::pause_host_staging() noexcept { host_binding_.reset(); }

void NativePrimaryContextScope::resume_host_staging() noexcept {
  if (host_binding_.has_value()) return;
  reapply_host_as_pinned_threshold();
  host_binding_.emplace(host_);
}

void NativePrimaryContextScope::finish() {
  binding_.release();
  host_binding_.reset();
  call_binding_.release();
  CUcontext popped{};
  auto const status = ops_.pop_current(&popped);
  if (status == CUDA_SUCCESS) active_ = false;
  require_cuda(status, "pop primary CUDA context");
  if (popped != expected_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "popped CUDA context identity");
  }
}

NativeValidationStatusLease::NativeValidationStatusLease(
    std::unique_lock<std::mutex> lock, CUdeviceptr address,
    std::size_t size_bytes) noexcept
    : lock_(std::move(lock)), address_(address), size_bytes_(size_bytes) {}

NativeContextState::~NativeContextState() noexcept { retire(); }

void NativeContextState::initialize(cugeo_geometry_cudf_context_desc const& descriptor,
                                    NativeOps const& selected_ops) {
  auto const initialize_start = std::chrono::steady_clock::now();
  ops_ = &selected_ops;
  maximum_rows_ = descriptor.maximum_rows;
  device_ordinal_ = descriptor.device_ordinal;
  require_cuda(ops_->init(0), "initialize CUDA driver");
  int device_count = 0;
  require_cuda(ops_->device_get_count(&device_count), "enumerate CUDA devices");
  if (device_ordinal_ < 0 || device_ordinal_ >= device_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "CUDA device ordinal unavailable");
  }
  require_cuda(ops_->device_get(&device_, device_ordinal_), "select CUDA device");
  require_cuda(ops_->primary_retain(&primary_, device_),
               "retain primary CUDA context");
  auto const primary_ms = elapsed_ms(initialize_start);
  NativePrimaryContextScope current(primary_, device_ordinal_, *ops_);
  int integrated = 0;
  require_cuda(ops_->device_get_attribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, device_),
               "query integrated CUDA device");
  device_limit_ = descriptor.device_memory_limit_bytes;
  integrated_ = integrated != 0 || device_integrated_override();
  auto const growth_bound = integrated_ ? integrated_device_limit(0) : 0;
  // libcudf's pinned staging degrades to pageable memory instead of failing
  // a call. A context is still created when that cannot be arranged, but not
  // when libcudf has no pinned resource at all: every staging call would fail.
  static_cast<void>(install_process_pinned_host_fallback());
  require_cuda(ops_->stream_create(&stream_, CU_STREAM_NON_BLOCKING),
               "create nonblocking execution stream");
  require_cuda(ops_->event_create(&readiness_, CU_EVENT_DISABLE_TIMING),
               "create readiness event");
  require_cuda(ops_->event_create(&retirement_, CU_EVENT_DISABLE_TIMING),
               "create retirement event");
  require_cuda(ops_->event_record(readiness_, stream_), "record readiness event");

  auto const host_policy =
      descriptor.pinned_host_policy == CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE
          ? pinned_host_policy::disabled
          : pinned_host_policy::application_managed;
  pinned_host_process_.acquire(host_policy, descriptor.pinned_host_bytes);

  if (descriptor.input_device_bytes != 0) {
    require_cuda(ops_->mem_alloc(&validation_status_, kNativeValidationStatusBytes),
                 "allocate input validation status");
  }
  if (descriptor.device_allocator != nullptr) {
    allocator_.emplace(*descriptor.device_allocator);
    limit_ = std::make_unique<DeviceMemoryLimit>(
        ::cuda::mr::any_resource<::cuda::mr::device_accessible>{*allocator_}, device_limit_,
        [allocator = *allocator_] { return allocator.reserve_bytes(); }, growth_bound);
  } else {
    auto const* pool = device_pool(device_ordinal_, *ops_->device_pool);
    limit_ = pool != nullptr
                 ? std::make_unique<DeviceMemoryLimit>(*pool, device_limit_, growth_bound)
                 : std::make_unique<DeviceMemoryLimit>(
                       ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
                           rmm::mr::cuda_memory_resource{}},
                       device_limit_, std::function<std::uint64_t()>{}, growth_bound);
    admission_pool_ = pool != nullptr ? pool->handle() : nullptr;
    if (pool != nullptr) {
      add_idle_release_stream(stream_, ops_->stream_synchronize);
      idle_release_stream_ = true;
    }
  }
  if (descriptor.device_reclaimer != nullptr) {
    limit_->reclaim_through(*descriptor.device_reclaimer);
  }
  if (descriptor.host_allocator != nullptr) {
    host_ = std::make_shared<HostAllocator>(*descriptor.host_allocator);
  }
  route_device_temporaries(device_ordinal_);
  limit_->route_temporaries_of(device_ordinal_, device_temporaries_routed(device_ordinal_));
  limit_->bind_sync_stream(primary_, stream_);
  limited_resource_ = std::make_unique<LimitedDeviceResource>(limit_->resource());
  coordinate_transforms_->initialize(
      descriptor, {primary_, ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_)},
                   rmm::device_async_resource_ref{*limited_resource_}});
  auto const spatial_start = std::chrono::steady_clock::now();
  if (descriptor.spatial_device_bytes != 0) {
    cugeo_geometry_cuda_context_options options{};
    options.struct_size = sizeof(options);
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = device_ordinal_;
    options.owned_device_bytes = descriptor.spatial_device_bytes;

    options.host_output_bytes = descriptor.pinned_host_bytes == 0
                                    ? CUGEO_GEOMETRY_CUDF_NATIVE_HOST_NONE_SENTINEL
                                    : descriptor.pinned_host_bytes;
    options.output_rows = descriptor.maximum_rows;
    options.point_tile = std::min<std::uint64_t>(descriptor.maximum_rows,
                                                  CUGEO_GEOMETRY_CUDF_NATIVE_POINT_TILE_LIMIT);
    options.work_per_launch = CUGEO_GEOMETRY_CUDF_NATIVE_WORK_PER_LAUNCH;
    // Callback allocations charge the shared limit directly. A child without
    // that resource instead charges through its owned-byte reports.
    auto child_limit = limit_->child_state();
    options.owned_device_limit = DeviceMemoryLimit::spatial_owned_limit;
    options.owned_device_limit_state = child_limit.get();
    options.owned_device_limit_release = DeviceMemoryLimit::spatial_release;
    std::optional<SpatialChildAllocator> child_allocator;
    if (allocator_.has_value() || limit_->pool() != nullptr) {
      child_allocator.emplace(*limit_);
      options.device_allocator = &child_allocator->callbacks();
      options.owned_device_limit = SpatialChildAllocator::owned_limit;
    }
    options.device_memory_pool = admission_pool_;
    std::optional<SpatialChildPinnedAllocator> child_pinned;
    if (host_ != nullptr) {
      child_pinned.emplace(host_);
      options.pinned_allocator = &child_pinned->callbacks();
    }
    auto diagnostic = sdk_diagnostic();
    auto const created = ops_->spatial_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &spatial_, &diagnostic);
    if (created == CUGEO_GEOMETRY_CUDA_SUCCESS) {
      static_cast<void>(child_limit.release());
      if (child_allocator.has_value()) child_allocator->hand_over();
      if (child_pinned.has_value()) child_pinned->hand_over();
    }
    require_spatial_status(created, "create cugeo-geometry-cuda child context");
    CUcontext child_context{};
    std::int32_t child_device = -1;
    diagnostic = sdk_diagnostic();
    require_spatial_status(
        ops_->spatial_identity(spatial_, &child_context, &child_device,
                               &diagnostic),
        "inspect cugeo-geometry-cuda child context");
    if (child_context != primary_ || child_device != device_ordinal_) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "cugeo-geometry-cuda child CUDA identity mismatch");
    }
  }
  auto const spatial_ms = elapsed_ms(spatial_start);
  auto const memory_start = std::chrono::steady_clock::now();
  memory_resources_ = descriptor.input_device_bytes != 0 ||
                      descriptor.relational_device_bytes != 0 ||
                      descriptor.export_device_bytes != 0;
  bootstrap_envelope envelope{};
  envelope.device_cap_bytes = limited(descriptor.composite_device_bytes);
  envelope.process_device_obligations_bytes =
      descriptor.input_device_bytes == 0 ? 0 : kNativeValidationStatusBytes;
  envelope.pinned_host = host_policy;
  envelope.pinned_host_reserved_bytes = descriptor.pinned_host_bytes;
  envelope.pinned_host_limit_bytes = descriptor.pinned_host_bytes;
  envelope.input_device_limit_bytes = limited(descriptor.input_device_bytes);
  envelope.export_device_limit_bytes = limited(descriptor.export_device_bytes);
  try {
    coordinator_ = std::make_unique<memory_coordinator>(envelope);
  } catch (memory_error const& error) {
    auto const status =
        error.code() == memory_error_code::resource_initialization_failed
            ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
            : CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    throw StatusError(status, "initialize memory coordinator");
  }
  current.finish();
  if (query_profile_enabled()) {
    std::fprintf(stderr,
                 "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"native_context_create\","
                 "\"primary_ms\":%.3f,\"spatial_ms\":%.3f,\"memory_ms\":%.3f,"
                 "\"elapsed_ms\":%.3f}\n",
                 primary_ms, spatial_ms, elapsed_ms(memory_start),
                 elapsed_ms(initialize_start));
  }
}

void NativeContextState::reserve_device(std::uint64_t requested_bytes,
                                        cugeo_geometry_cudf_device_reservation& output) {
  auto const start = std::chrono::steady_clock::now();
  auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_reservation);
  record.requested_bytes = requested_bytes;
  record.outcome = CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE;
  // Publishes the record; throws when a reading, the release or the trim of
  // the growth failed.
  auto const conclude = [&](CUresult failure) {
    record.elapsed_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             start)
            .count());
    output = record;
    {
      std::lock_guard lock{reservation_mutex_};
      reservation_ = record;
    }
    if (query_profile_enabled()) {
      std::fprintf(stderr,
                   "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"device_reserve\","
                   "\"requested_bytes\":%llu,\"target_bytes\":%llu,"
                   "\"reserve_before_bytes\":%llu,\"reserve_after_bytes\":%llu,"
                   "\"elapsed_ms\":%.3f,\"outcome\":\"%s\",\"cuda_status\":%d}\n",
                   static_cast<unsigned long long>(record.requested_bytes),
                   static_cast<unsigned long long>(record.target_bytes),
                   static_cast<unsigned long long>(record.reserve_before_bytes),
                   static_cast<unsigned long long>(record.reserve_after_bytes),
                   static_cast<double>(record.elapsed_ns) / 1e6,
                   device_reservation_outcome_name(record.outcome),
                   static_cast<int>(record.cuda_status));
      std::fflush(stderr);
    }
    if (failure != CUDA_SUCCESS) {
      throw StatusError(cuda_status_class(failure),
                        "device reservation: pool reading, release or trim");
    }
  };
  auto const* pool = allocator_.has_value() ? nullptr : limit_->pool();
  if (!integrated_ || pool == nullptr) {
    conclude(CUDA_SUCCESS);
    return;
  }
  auto const limit = limit_->limit_bytes();
  record.target_bytes = limit == 0 ? requested_bytes : std::min(requested_bytes, limit);
  // No idle release trims the growth before it is read, and the reserve
  // waits for the next execution's end.
  IdleReleaseHold const idle_hold{IdleReleaseHold::Work::reservation};
  auto scope = primary_scope();
  auto const growth = pool->grow(stream_, record.target_bytes);
  // The pool's growth came out of the device's free bytes.
  invalidate_device_free_samples();
  record.reserve_before_bytes = growth.reserve_before;
  record.reserve_after_bytes = growth.reserve_after;
  auto const refused = growth.allocation != CUDA_SUCCESS || growth.failure != CUDA_SUCCESS;
  record.outcome = refused ? CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED : CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED;
  record.cuda_status = static_cast<std::int32_t>(
      growth.allocation != CUDA_SUCCESS ? growth.allocation : growth.failure);
  conclude(growth.failure);
  scope.finish();
}

cugeo_geometry_cudf_device_reservation NativeContextState::last_reservation() const {
  std::lock_guard lock{reservation_mutex_};
  return reservation_;
}

thread_local NativeContextState const* NativeContextState::input_bound_ = nullptr;

void NativeContextState::bind_input_stream() {
  {
    std::lock_guard lock(input_stream_mutex_);
    if (input_stream_ == nullptr) {
      auto scope = primary_scope();
      require_cuda(ops_->stream_create(&input_stream_, CU_STREAM_NON_BLOCKING),
                   "create nonblocking input stream");
      if (admission_pool_ != nullptr) {
        add_idle_release_stream(input_stream_, ops_->stream_synchronize);
        idle_release_input_stream_ = true;
      }
      scope.finish();
    }
  }
  input_bound_ = this;
}

void NativeContextState::refuse_on_input_stream(char const* subject) const {
  if (input_bound_ != this) return;
  throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                    std::string{subject} + " on a thread bound to the input stream");
}

void NativeContextState::unbind_input_stream() {
  if (input_bound_ != this) return;
  input_bound_ = nullptr;
  require_cuda(ops_->stream_synchronize(input_stream_), "synchronize input stream");
}

void NativeContextState::retire() noexcept {
  // First, so no idle release synchronizes the streams once they are
  // destroyed or abandoned below.
  if (std::exchange(idle_release_stream_, false)) remove_idle_release_stream(stream_);
  if (std::exchange(idle_release_input_stream_, false)) {
    remove_idle_release_stream(input_stream_);
  }
  if (primary_ == nullptr) return;
  if (query_profile_enabled() && limit_ != nullptr) {
    auto const reservation = [&]() noexcept {
      try {
        return last_reservation();
      } catch (...) {
        return cugeo_geometry_cudf_device_reservation{};
      }
    }();
    std::fprintf(stderr,
                 "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"device_memory\","
                 "\"limit_bytes\":%llu,\"peak_bytes\":%llu,\"used_bytes\":%llu,"
                 "\"libcudf_temporaries_routed\":%u,\"reservation_target_bytes\":%llu,"
                 "\"reservation_outcome\":\"%s\"}\n",
                 static_cast<unsigned long long>(limit_->limit_bytes()),
                 static_cast<unsigned long long>(limit_->peak_bytes()),
                 static_cast<unsigned long long>(limit_->used_bytes()),
                 unsigned(limit_->temporaries_routed()),
                 static_cast<unsigned long long>(reservation.target_bytes),
                 device_reservation_outcome_name(reservation.outcome));
  }
  if (query_profile_enabled()) {
    // Degraded mode only: normal runs never print this stage. Counters are
    // cumulative over the process's adaptors.
    auto const staging = pinned_host_staging_state();
    if (staging.stats.pageable_allocations != 0 ||
        staging.stats.pageable_retained != 0 ||
        staging.stats.host_allocation_failures != 0 ||
        staging.default_pool_unreserved) {
      std::fprintf(stderr,
                   "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"pinned_host_fallback\","
                   "\"pageable_allocations\":%llu,\"pageable_live\":%llu,"
                   "\"pageable_retained\":%llu,\"host_allocation_failures\":%llu,"
                   "\"default_pool_unreserved\":%u}\n",
                   static_cast<unsigned long long>(staging.stats.pageable_allocations),
                   static_cast<unsigned long long>(staging.stats.pageable_live),
                   static_cast<unsigned long long>(staging.stats.pageable_retained),
                   static_cast<unsigned long long>(staging.stats.host_allocation_failures),
                   unsigned(staging.default_pool_unreserved));
      std::fflush(stderr);
    }
  }
  if (pending_work_quarantined()) {
    // The retained leases name the stream, which stays alive with them.
    (void)retained_leases_.forget();
    abandon_closure();
    return;
  }
  auto const push_status = ops_->push_current(primary_);
  record_retirement(push_status, 0);
  bool const pushed = push_status == CUDA_SUCCESS;
  // Their device memory goes back to the limited resource on stream_, which
  // the synchronization below drains.
  if (pushed) coordinate_transforms_->release_operations();
  if (stream_ != nullptr && pushed) {
    if (retirement_ != nullptr) {
      auto const record_status = ops_->event_record(retirement_, stream_);
      record_retirement(record_status, 1);
    }
    auto const sync_status = ops_->stream_synchronize(stream_);
    record_retirement(sync_status, 2);
  }
  if (input_stream_ != nullptr && pushed) {
    record_retirement(ops_->stream_synchronize(input_stream_), 2);
  }
  // Every retained lease's consumer stream is stream_: each is released
  // again while the stream exists. One whose release still fails stays live
  // in the SDK naming the stream, so the stream and the closure stay alive.
  std::size_t unreleased_leases = 0;
  if (pushed) {
    try {
      unreleased_leases = retained_leases_.retire();
    } catch (...) {
      unreleased_leases = retained_leases_.forget();
    }
  } else {
    unreleased_leases = retained_leases_.forget();
  }
  if (unreleased_leases != 0) {
    quarantine_pending_work();
    if (pushed) {
      CUcontext popped{};
      auto const pop_status = ops_->pop_current(&popped);
      record_retirement(pop_status, 5);
      if (pop_status == CUDA_SUCCESS && popped != primary_) record_identity_error(7);
    }
    abandon_closure();
    return;
  }
  if (coordinator_ != nullptr) {
    try {
      auto const memory = coordinator_->telemetry();
      bool const retired =
          memory.live_queries == 0 &&
          memory.admitted_device_bytes ==
              memory.bootstrap.process_device_obligations_bytes;
      if (!retired) record_identity_error(8);
    } catch (...) {
      record_identity_error(8);
    }
    coordinator_.reset();
  }
  if (spatial_ != nullptr && pushed) {
    ops_->spatial_release(spatial_);
    spatial_ = nullptr;
  }
  // The stream is retired, and a child released here for the last time has
  // drained its own: a trim cannot return blocks whose stream-ordered frees
  // the host has not yet observed, so the child goes first. Under the release
  // policy the reserve those frees left goes back to the device (the pool
  // itself is the device's, see device_memory_pool.hpp).
  if (limit_ != nullptr && pushed) limit_->release_idle_reserve();
  if (validation_status_ != 0 && pushed) {
    record_retirement(ops_->mem_free(validation_status_), 9);
    validation_status_ = 0;
  }
  if (retirement_ != nullptr && pushed) {
    record_retirement(ops_->event_destroy(retirement_), 3);
    retirement_ = nullptr;
  }
  if (readiness_ != nullptr && pushed) {
    record_retirement(ops_->event_destroy(readiness_), 3);
    readiness_ = nullptr;
  }
  if (stream_ != nullptr && pushed) {
    record_retirement(ops_->stream_destroy(stream_), 4);
    stream_ = nullptr;
  }
  if (input_stream_ != nullptr && pushed) {
    record_retirement(ops_->stream_destroy(input_stream_), 4);
    input_stream_ = nullptr;
  }
  if (pushed) {
    CUcontext popped{};
    auto const pop_status = ops_->pop_current(&popped);
    record_retirement(pop_status, 5);
    if (pop_status == CUDA_SUCCESS && popped != primary_) record_identity_error(7);
  }
  record_retirement(ops_->primary_release(device_), 6);
  primary_ = nullptr;
}

void NativeContextState::abandon_closure() noexcept {
  // No CUDA cleanup is safe after a blocking stream-retirement attempt has
  // failed, nor while a lease whose release failed stays live in the SDK
  // naming the execution stream. Leak the bounded context closure, including
  // its stream, primary-context retain and coordinator, so neither pending
  // work nor that lease can observe freed allocations, callbacks, streams or
  // host-side accounting state.
  retirement_abandoned.fetch_add(1, std::memory_order_relaxed);
  (void)coordinator_.release();
  (void)coordinate_transforms_.release();
  (void)limited_resource_.release();
  (void)limit_.release();
  if (host_ != nullptr) (void)new std::shared_ptr<HostAllocator>(std::move(host_));
  spatial_ = nullptr;
  validation_status_ = 0;
  retirement_ = nullptr;
  readiness_ = nullptr;
  stream_ = nullptr;
  input_stream_ = nullptr;
  primary_ = nullptr;
}

void NativeContextState::publish() noexcept {
  limit_->arm_reclaimer();
  if (allocator_.has_value()) allocator_->arm_release();
  if (host_ != nullptr) host_->arm_release();
}

NativePrimaryContextScope NativeContextState::primary_scope() const {
  if (pending_work_quarantined()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native context quarantined");
  }
  return NativePrimaryContextScope(primary_, device_ordinal_, *ops_, limit_.get(),
                                   host_.get());
}

persistent_input_reservation NativeContextState::admit_input(
    persistent_input_request request) {
  return coordinator_->admit_input(request);
}

query_reservation NativeContextState::admit_query(query_envelope request) {
  if (pending_work_quarantined()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "native context has quarantined pending work");
  }
  if (!memory_resources_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "context has no query memory resource");
  }
  return coordinator_->admit(request, rmm_upstream_resource{*limited_resource_});
}

rmm::device_async_resource_ref NativeContextState::input_resource() const {
  if (!memory_resources_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "context has no input memory resource");
  }
  return rmm::device_async_resource_ref{*limited_resource_};
}

rmm_upstream_resource NativeContextState::export_upstream_resource() const {
  if (!memory_resources_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "context has no export memory resource");
  }
  return rmm_upstream_resource{*limited_resource_};
}

NativeValidationStatusLease NativeContextState::acquire_validation_status() {
  if (validation_status_ == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "context has no input validation status");
  }
  std::unique_lock lock{validation_mutex_};
  if (pending_work_quarantined()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native context quarantined");
  }
  return NativeValidationStatusLease{std::move(lock), validation_status_,
                                     kNativeValidationStatusBytes};
}

void destroy_native_state(void* opaque) noexcept {
  delete static_cast<NativeContextState*>(opaque);
}

NativeOps const& real_native_ops() noexcept { return kRealNativeOps; }

namespace {

void require_cuda_step(CUresult status, char const* subject, char const* step) {
  if (status != CUDA_SUCCESS) require_cuda(status, (std::string{subject} + " " + step).c_str());
}

// Runs work, a noexcept callable returning its CUDA runtime status, under
// device_ordinal's primary context. After releasing the retain, and popping
// once when the push succeeded, raises the first failure in the order push,
// work, pop, popped context identity (CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH), release.
template <typename Work>
void run_under_primary_context(int device_ordinal, NativeOps const& ops, char const* subject,
                               Work&& work) {
  static_assert(noexcept(work()), "an exception would skip the pop and the release");
  CUdevice device{};
  require_cuda_step(ops.device_get(&device, device_ordinal), subject, "device");
  CUcontext primary{};
  require_cuda_step(ops.primary_retain(&primary, device), subject, "primary context");
  auto const pushed = ops.push_current(primary);
  auto worked = cudaSuccess;
  auto popped_status = CUDA_SUCCESS;
  CUcontext popped{};
  if (pushed == CUDA_SUCCESS) {
    worked = work();
    popped_status = ops.pop_current(&popped);
  }
  auto const released = ops.primary_release(device);
  require_cuda_step(pushed, subject, "push");
  detail::require_cuda(worked, subject);
  require_cuda_step(popped_status, subject, "pop");
  if (popped != primary) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      std::string{subject} + ": popped CUDA context identity");
  }
  require_cuda_step(released, subject, "primary context release");
}

}

std::uint64_t trim_process_io_pinned_cache(int device_ordinal, NativeOps const& ops,
                                          std::uint64_t (*clear)()) {
  require_cuda(ops.init(0), "I/O pinned cache trim driver");
  std::exception_ptr failure;
  std::uint64_t released{};
  run_under_primary_context(device_ordinal, ops, "I/O pinned cache trim", [&]() noexcept {
    try {
      released = clear();
    } catch (...) {
      failure = std::current_exception();
    }
    return cudaSuccess;
  });
  if (failure) std::rethrow_exception(failure);
  return released;
}

std::uint64_t trim_process_io_pinned_cache(int device_ordinal) {
  return trim_process_io_pinned_cache(device_ordinal, real_native_ops(), []() -> std::uint64_t {
    return kvikio::CudaPinnedBounceBufferPool::instance().clear();
  });
}

std::uint64_t release_process_device_reserve(int device_ordinal, NativeOps const& ops) {
  auto const* pool = existing_device_pool(device_ordinal);
  if (pool == nullptr) return 0;
  // A pool exists only after a context initialized the driver on its device.
  // The reserve is returned under the device's primary context, as a
  // context's retirement does.
  std::uint64_t released{};
  run_under_primary_context(device_ordinal, ops, "device reserve release", [&]() noexcept {
    released = pool->release_reserve();
    return cudaSuccess;
  });
  return released;
}

std::uint64_t process_device_free_bytes(int device_ordinal, NativeOps const& ops) {
  return process_device_free_bytes(device_ordinal, ops, cugeo_geometry_cuda_device_free_memory_get);
}

std::uint64_t process_device_free_bytes(int device_ordinal, NativeOps const& ops,
                                        DeviceFreeReader reader) {
  static_cast<void>(device_free_cap());
  // read_device_free_bytes reads the current device: the query runs under
  // the device's primary context, the one every context on the device adopts.
  require_cuda(ops.init(0), "device free memory driver");
  std::uint64_t free_bytes{};
  run_under_primary_context(device_ordinal, ops, "device free memory", [&]() noexcept {
    // The SDK reports driver exhaustion as CUGEO_GEOMETRY_CUDA_CAPACITY and every other
    // failure as CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, the two classes require_cuda tells apart.
    auto const status = read_device_free_bytes(free_bytes, reader);
    return status == CUGEO_GEOMETRY_CUDA_SUCCESS    ? cudaSuccess
           : status == CUGEO_GEOMETRY_CUDA_CAPACITY ? cudaErrorMemoryAllocation
                                      : cudaErrorUnknown;
  });
  return free_bytes;
}

std::uint64_t process_device_reserve_bytes(int device_ordinal) {
  // Pool attributes need no current context.
  auto const* pool = existing_device_pool(device_ordinal);
  return pool != nullptr ? pool->reserve_bytes() : 0;
}

void* create_native_state_for_test(cugeo_geometry_cudf_context_desc const& descriptor,
                                   NativeOps const& ops) {
  auto state = std::make_unique<NativeContextState>();
  state->initialize(descriptor, ops);
  return state.release();
}

void* create_native_state_for_test(cugeo_geometry_cudf_context_desc const& descriptor,
                                   NativeOps const& ops,
                                   cugeo::geometry::cudf_interop::lease_retainer& retainer) {
  auto state = std::make_unique<NativeContextState>(retainer);
  state->initialize(descriptor, ops);
  return state.release();
}

void destroy_native_state_for_test(void* state) noexcept {
  delete static_cast<NativeContextState*>(state);
}

NativeRetirementTelemetry native_retirement_telemetry() noexcept {
  return NativeRetirementTelemetry{
      retirement_calls.load(std::memory_order_relaxed),
      retirement_errors.load(std::memory_order_relaxed),
      retirement_error_mask.load(std::memory_order_relaxed),
      retirement_abandoned.load(std::memory_order_relaxed)};
}

void reset_native_retirement_telemetry() noexcept {
  retirement_calls.store(0, std::memory_order_relaxed);
  retirement_errors.store(0, std::memory_order_relaxed);
  retirement_error_mask.store(0, std::memory_order_relaxed);
  retirement_abandoned.store(0, std::memory_order_relaxed);
}

}
