// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "coordinate_transforms.hpp"
#include "device_allocator_resource.hpp"
#include "device_memory_limit.hpp"
#include "device_memory_router.hpp"
#include "host_allocator_resource.hpp"
#include "native_ops.hpp"
#include "pinned_staging_router.hpp"
#include "pinned_host_process.hpp"
#include "prepared_geometry.hpp"
#include "staging_call.hpp"
#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

namespace cugeo::geometry::cudf::detail {

inline constexpr std::uint64_t kNativeValidationStatusBytes = 16;

// Makes the context's primary CUDA context current, marks the thread as in a
// call of this library's on the context's device, and binds the thread's
// libcudf temporaries to its device memory limit and its libcudf pinned
// staging to its host allocator (null: none). First reapplies the raise of
// libcudf's allocate-host-as-pinned threshold
// (reapply_host_as_pinned_threshold, pinned_host_fallback.hpp).
class NativePrimaryContextScope final {
 public:
  NativePrimaryContextScope(CUcontext context, int device_ordinal, NativeOps const& ops,
                            DeviceMemoryLimit const* limit = nullptr,
                            HostAllocator* host = nullptr);
  NativePrimaryContextScope(NativePrimaryContextScope const&) = delete;
  NativePrimaryContextScope& operator=(NativePrimaryContextScope const&) = delete;
  ~NativePrimaryContextScope() noexcept;

  void finish();
  // Leaves the context's host staging call while the thread waits outside
  // any call on the context (a result stream between its calls), and enters
  // it again. The CUDA context and device memory bindings are the thread's
  // and stay.
  void pause_host_staging() noexcept;
  void resume_host_staging() noexcept;

 private:
  CUcontext expected_{};
  NativeOps const& ops_;
  bool active_{};
  HostAllocator* host_{};
  StagingCallBinding call_binding_;
  DeviceMemoryBinding binding_;
  std::optional<HostStagingBinding> host_binding_;
};

// Serializes use of the context-owned validation word across the complete
// clear/launch/read sequence. The lease never owns the device allocation.
class NativeValidationStatusLease final {
 public:
  NativeValidationStatusLease(NativeValidationStatusLease const&) = delete;
  NativeValidationStatusLease& operator=(NativeValidationStatusLease const&) = delete;
  NativeValidationStatusLease(NativeValidationStatusLease&&) noexcept = default;
  NativeValidationStatusLease& operator=(NativeValidationStatusLease&&) = delete;

  [[nodiscard]] CUdeviceptr address() const noexcept { return address_; }
  [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }

 private:
  friend class NativeContextState;
  NativeValidationStatusLease(std::unique_lock<std::mutex> lock,
                              CUdeviceptr address,
                              std::size_t size_bytes) noexcept;

  std::unique_lock<std::mutex> lock_;
  CUdeviceptr address_{};
  std::size_t size_bytes_{};
};

class NativeContextState final {
 public:
  NativeContextState() = default;
  // Retains the context's failed lease releases in an account of retainer
  // in place of retained_device_leases(); retainer must outlive the context.
  explicit NativeContextState(cugeo::geometry::cudf_interop::lease_retainer& retainer) noexcept
      : retained_leases_{retainer} {}
  NativeContextState(NativeContextState const&) = delete;
  NativeContextState& operator=(NativeContextState const&) = delete;
  ~NativeContextState() noexcept;

  void initialize(cugeo_geometry_cudf_context_desc const& descriptor,
                  NativeOps const& selected_ops = real_native_ops());
  void retire() noexcept;
  // Publishing arms the application allocator's release after its last allocation.
  void publish() noexcept;

  [[nodiscard]] std::int32_t device_ordinal() const noexcept {
    return device_ordinal_;
  }
  [[nodiscard]] CUcontext cuda_context() const noexcept { return primary_; }
  // The stream the calling thread's work on the context runs on: the input
  // stream on a thread bind_input_stream() bound, else the context stream.
  [[nodiscard]] CUstream execution_stream() const noexcept {
    return input_bound_ == this ? input_stream_ : stream_;
  }
  // The context's own execution stream, published in its info.
  [[nodiscard]] CUstream context_stream() const noexcept { return stream_; }
  // Runs the calling thread's later work on the context on the input stream,
  // created at the first binding. Throws the creation's StatusError
  // (cuda_status_class) and what primary_scope() throws.
  void bind_input_stream();
  // Throws CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH naming `subject` on a thread
  // bind_input_stream() bound: spatial geometry is created only on the
  // execution's thread, since executions reconcile the spatial child's
  // memory around their own work.
  void refuse_on_input_stream(char const* subject) const;
  // Unbinds the calling thread, then synchronizes the input stream, so the
  // work the thread enqueued there is complete. Throws the synchronization's
  // StatusError (cuda_status_class).
  void unbind_input_stream();
  [[nodiscard]] NativeOps const& operations() const noexcept { return *ops_; }
  [[nodiscard]] std::uint64_t maximum_rows() const noexcept {
    return maximum_rows_;
  }
  [[nodiscard]] cugeo_geometry_cuda_context* spatial_context() const noexcept { return spatial_; }
  [[nodiscard]] NativePrimaryContextScope primary_scope() const;
  [[nodiscard]] memory_coordinator& memory() noexcept { return *coordinator_; }
  [[nodiscard]] memory_coordinator const& memory() const noexcept {
    return *coordinator_;
  }
  [[nodiscard]] persistent_input_reservation admit_input(
      persistent_input_request request);
  [[nodiscard]] query_reservation admit_query(query_envelope request);
  // `bytes` under the descriptor's device memory limit (none: `bytes`). The
  // context's composite, input and export limits are their descriptor
  // envelopes so bounded, and a query publishes its export envelope so
  // bounded. An integrated device's bound bounds none of them: the bytes it
  // allows move with the upstream's reserve, which device_memory() charges.
  [[nodiscard]] std::uint64_t limited(std::uint64_t bytes) const noexcept {
    return device_limit_ == 0 ? bytes : std::min(bytes, device_limit_);
  }
  [[nodiscard]] rmm::device_async_resource_ref input_resource() const;
  // The context's device memory limit (cugeo_geometry_cudf_context_desc).
  [[nodiscard]] DeviceMemoryLimit const& device_memory() const noexcept { return *limit_; }
  // The application's host allocator, or null without one.
  [[nodiscard]] HostAllocator* host_memory() const noexcept { return host_.get(); }
  // Whether the descriptor gives an application device allocator
  // (cugeo_geometry_cudf_context_desc.device_allocator), which every device byte the
  // context owns comes from.
  [[nodiscard]] bool application_device_allocator() const noexcept {
    return allocator_.has_value();
  }
  // The pool whose memory table admission and the cugeo-geometry-cuda child accept
  // without a CUDA context: the device's pool, or null (an application
  // allocator's memory is recognised by ownership, see
  // DeviceMemoryLimit::owned_allocation).
  [[nodiscard]] CUmemoryPool admission_pool() const noexcept { return admission_pool_; }
  // Device bytes the context may still allocate: the limit's headroom or the
  // device's free bytes, whichever is smaller. Every figure that sizes work
  // from free device memory reads this. Throws what device_free_bytes throws.
  [[nodiscard]] std::uint64_t available_device_bytes() const {
    return limit_ != nullptr ? limit_->available_bytes() : device_free_bytes();
  }
  // Private backend access for result export reservations. This is the exact
  // context-owned upstream selected at context creation; it is never installed
  // as ambient RMM state.
  [[nodiscard]] rmm_upstream_resource export_upstream_resource() const;
  [[nodiscard]] NativeValidationStatusLease acquire_validation_status();
  // A failed blocking retirement attempt makes all CUDA-owned state unsafe to
  // destroy. Marking the context quarantined causes retire() to abandon the
  // retained physical closure instead of freeing resources still in flight.
  void quarantine_pending_work() noexcept {
    quarantined_.store(true, std::memory_order_release);
  }
  [[nodiscard]] bool pending_work_quarantined() const noexcept {
    return quarantined_.load(std::memory_order_acquire);
  }
  // The context's account of device leases whose release failed, all
  // borrowed on its execution stream. Each execution retries them; retire()
  // releases them again before it destroys the stream, and when one still
  // fails it leaves the stream and the context closure alive, as for
  // quarantined pending work.
  [[nodiscard]] cugeo::geometry::cudf_interop::lease_retainer::account& retained_leases() noexcept {
    return retained_leases_;
  }

  // Device bytes the latest projected Parquet read produced (its decoded
  // columns, before any WKB release). A streamed stage sizes its chunk read
  // from the chunks it receives; this adds the reader's own peak, which the
  // published chunk (its WKB released) understates.
  void note_input_read(std::uint64_t bytes) noexcept {
    last_input_read_bytes_.store(bytes, std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t last_input_read_bytes() const noexcept {
    return last_input_read_bytes_.load(std::memory_order_relaxed);
  }
  // The context's live prepared geometry objects.
  [[nodiscard]] PreparedGeometryRegistry& prepared_geometries() noexcept {
    return prepared_geometries_;
  }
  // The context's SRID catalog and prepared coordinate operations.
  [[nodiscard]] CoordinateTransforms const& coordinate_transforms() const noexcept {
    return *coordinate_transforms_;
  }
  // cugeo_geometry_cudf_device_reserve_grow: grows the process pool's reserve by up to
  // `requested_bytes` capped at the limit in force, where the device is
  // integrated and the context allocates from the process pool; otherwise
  // NOT_APPLICABLE. Fills `output`'s payload, records it as the context's
  // last reservation and prints the device_reserve profile record before it
  // throws: StatusError (cuda_status_class) when a usage reading, before or
  // after the growth, the release, the synchronization or the trim back
  // failed, and what primary_scope() and its finish throw.
  void reserve_device(std::uint64_t requested_bytes, cugeo_geometry_cudf_device_reservation& output);
  // The context's last reservation; outcome NONE before any.
  [[nodiscard]] cugeo_geometry_cudf_device_reservation last_reservation() const;

 private:
  // Ends retirement with no CUDA cleanup: the closure, its stream and its
  // primary-context retain stay alive, so pending work or a lease the SDK
  // still holds on the stream never observes freed state.
  void abandon_closure() noexcept;

  NativeOps const* ops_{&real_native_ops()};
  std::int32_t device_ordinal_{-1};
  std::uint64_t maximum_rows_{};
  std::uint64_t device_limit_{};
  // CU_DEVICE_ATTRIBUTE_INTEGRATED, or CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED.
  bool integrated_{};
  CUdevice device_{};
  CUcontext primary_{};
  CUstream stream_{};
  // A chunk producer's read-ahead runs here beside executions on stream_.
  CUstream input_stream_{};
  std::mutex input_stream_mutex_;
  // input_stream_ is registered with the process pool's idle release.
  bool idle_release_input_stream_{false};
  static thread_local NativeContextState const* input_bound_;
  CUevent readiness_{};
  CUevent retirement_{};
  CUdeviceptr validation_status_{};
  cugeo_geometry_cuda_context* spatial_{};
  // Whether the descriptor gave the context input, relational or export
  // bytes: only then does it have RMM resources.
  bool memory_resources_{};
  // The application's device allocator, when the descriptor gives one.
  std::optional<DeviceAllocatorResource> allocator_;
  // The application's host allocator, when the descriptor gives one: the
  // source of the context's pinned host staging.
  std::shared_ptr<HostAllocator> host_;
  CUmemoryPool admission_pool_{};
  // Every context resource allocates through it: from the device's pool, or
  // the application's allocator.
  std::unique_ptr<DeviceMemoryLimit> limit_;
  std::unique_ptr<LimitedDeviceResource> limited_resource_;
  PinnedHostProcessLease pinned_host_process_;
  std::unique_ptr<memory_coordinator> coordinator_;
  std::mutex validation_mutex_;
  std::atomic<bool> quarantined_{false};
  // stream_ is registered with the process pool's idle release.
  bool idle_release_stream_{false};
  cugeo::geometry::cudf_interop::lease_retainer::account retained_leases_{
      cugeo::geometry::cudf_interop::retained_device_leases()};
  std::atomic<std::uint64_t> last_input_read_bytes_{0};
  PreparedGeometryRegistry prepared_geometries_;
  std::unique_ptr<CoordinateTransforms> coordinate_transforms_{
      std::make_unique<CoordinateTransforms>()};
  mutable std::mutex reservation_mutex_;
  cugeo_geometry_cudf_device_reservation reservation_{};
};

void destroy_native_state(void* opaque) noexcept;

// Clears the available CUDA-pinned POSIX cache under a retained primary
// context. Cleanup errors precede a throwing clear; bytes return only after
// successful cleanup. The overload substitutes work for private error controls.
std::uint64_t trim_process_io_pinned_cache(int device_ordinal);
std::uint64_t trim_process_io_pinned_cache(int device_ordinal, NativeOps const& ops,
                                          std::uint64_t (*clear)());

}
