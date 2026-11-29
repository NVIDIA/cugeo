// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: SDK context creation over the embedding's CUDA context, the device
// lease release and the retention of leases whose release failed, and checked
// CUDA driver calls.
// Does not own: geometry decoding, relational tables, selection or the
// mapping of SDK statuses to an engine's errors.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/session_options.hpp>
#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cugeo::geometry::cudf_interop {
// A failed driver call, compatible with std::runtime_error catches.
class driver_error final : public std::runtime_error {
 public:
  explicit driver_error(CUresult status);
  CUresult status() const noexcept { return status_; }
 private:
  CUresult status_;
};

// Returns on CUDA_SUCCESS; otherwise throws driver_error retaining the
// original CUresult and naming the driver error.
void check_cuda(CUresult status);

// One SDK context bound to the CUDA context current on the creating thread,
// with the CUDA C++ provider and the caller's session_options. Every SDK device
// allocation of the context and its children comes from the resource it was
// opened with, on the stream the SDK passes to the allocator. Children
// (geometry, indexes, results) retain the context and that resource, so
// they may outlive the session.
class spatial_session {
 public:
  // Opens a session. diagnostic is an initialized cugeo_geometry_cuda_diagnostic. Returns
  // CUGEO_GEOMETRY_CUDA_SUCCESS and sets *output; on any other status *output is null and
  // diagnostic names the failure, except on public-contract mismatch, which
  // returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED before accessing diagnostic or any SDK record:
  // - CUGEO_GEOMETRY_CUDA_UNSUPPORTED for a managed resource, before any SDK call: the SDK
  //   takes no device spans from managed memory;
  // - CUGEO_GEOMETRY_CUDA_DEVICE_ERROR when no CUDA context is current, a driver query
  //   fails, or the SDK binds a CUDA context other than the current one;
  // - what cugeo_geometry_cuda_context_create or cugeo_geometry_cuda_context_cuda_identity returns.
  [[nodiscard]] static cugeo_geometry_cuda_status open(const session_options& options, engine_resource resource,
      std::unique_ptr<spatial_session>* output, cugeo_geometry_cuda_diagnostic* diagnostic);
  cugeo_geometry_cuda_context* get() const { return context_.get(); }
  CUcontext cuda_context() const { return cuda_; }
  int32_t device() const { return device_; }
 private:
  spatial_session() = default;
  cugeo::geometry::cuda::context context_;
  CUcontext cuda_ = nullptr;
  int32_t device_ = 0;
};

// The release of an SDK device lease, as lease_owner calls it:
// cugeo_geometry_cuda_device_lease_release, which blocks on the stream the lease was
// borrowed on, so every device read of the borrowed memory must be enqueued
// there first.
[[nodiscard]] lease_ops<cugeo_geometry_cuda_device_lease> device_lease_ops() noexcept;

// Keeps device leases whose release failed. The SDK keeps a failed lease live
// for a retry, so the retainer neither frees nor forgets a lease until a
// release succeeds or its account forgets it. A forgotten record with caller
// keepalive storage transfers to unowned retention: that storage must remain
// live until release establishes completion. Taking a failed lease transfers its prepared record without allocation. A lease is retained either
// unowned, through quarantine(), or by an account, through
// account::quarantine(). A release blocks on the lease's consumer stream and
// runs with the retainer unlocked, so one account's retry or retire never
// waits on another account's stream. Each retry or retire releases and
// settles only the entries it collected, which no other call holds, so
// concurrent calls on one account release no lease twice, even when the SDK
// reuses a freed lease's address for a new one. Thread-safe.
class lease_retainer {
 public:
  class account;
  using release_function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_device_lease*, cugeo_geometry_cuda_diagnostic*);
  // release is how a retry releases a lease; the default is
  // cugeo_geometry_cuda_device_lease_release.
  explicit lease_retainer(release_function release = cugeo_geometry_cuda_device_lease_release) noexcept;
  ~lease_retainer();
  lease_retainer(const lease_retainer&) = delete;
  lease_retainer& operator=(const lease_retainer&) = delete;
  // The quarantine lease_owner hands unowned failed leases to. It holds this
  // retainer, which must outlive every owner using it.
  [[nodiscard]] lease_quarantine<cugeo_geometry_cuda_device_lease> quarantine() noexcept;
  // Every retained lease, owned or not, including those a retry is
  // releasing.
  [[nodiscard]] std::size_t size() const;
  // Releases every unowned retained lease again and forgets the ones that
  // now succeed. Returns the number of unowned leases still retained. Throws
  // std::bad_alloc before releasing any lease when it cannot record them.
  std::size_t retry();

 private:
  static void take(void* retainer, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept;
  void keep(const account* holder, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept;
  // Releases holder's entries again; then forgets those released and, when
  // forget is set, every other entry of holder. Returns holder's entries
  // that a release did not free.
  std::size_t release_again(const account* holder, bool forget);
  std::size_t forget(const account* holder) noexcept;
  release_function release_;
  mutable std::mutex mutex_;
  lease_ticket<cugeo_geometry_cuda_device_lease> leases_;
  lease_ticket<cugeo_geometry_cuda_device_lease>* tail_ = &leases_;
  std::uint64_t calls_ = 0;
};

// One holder's share of a lease_retainer, such as an execution context's:
// the leases whose failed release goes to its quarantine(). Only its own
// retry() and retire() release them again, so they block on the consumer
// streams of this holder's leases alone. The holder ends the account before
// any of those streams is destroyed: retire() while they exist, or forget()
// when they are abandoned with the leases. Destroying the account forgets
// what is left. It must not outlive its retainer. Thread-safe.
class lease_retainer::account {
 public:
  explicit account(lease_retainer& retainer) noexcept;
  ~account();
  account(const account&) = delete;
  account& operator=(const account&) = delete;
  // The quarantine lease_owner hands this account's failed leases to; it
  // holds this account, which must outlive every owner using it.
  [[nodiscard]] lease_quarantine<cugeo_geometry_cuda_device_lease> quarantine() noexcept;
  // This account's retained leases, including those a retry is releasing.
  [[nodiscard]] std::size_t size() const;
  // Releases this account's leases again and forgets the ones that now
  // succeed. Returns the number still retained. Throws std::bad_alloc before
  // releasing any lease when it cannot record them.
  std::size_t retry();
  // Releases this account's leases again, then forgets every one: a lease
  // whose release fails again stays live in the SDK, unreachable. Returns the
  // number so forgotten; caller keepalive records transfer as in forget().
  // Call it while the leases' consumer streams exist.
  // Throws std::bad_alloc before releasing any lease when it cannot record
  // them; the leases are then still retained.
  std::size_t retire();
  // Ends this account without releasing its leases. Records with caller
  // keepalive storage transfer to unowned retention; other leases stay live
  // in the SDK, unreachable. In-flight releases settle before their records
  // can be destroyed. Returns the number removed from this account.
  std::size_t forget() noexcept;

 private:
  static void take(void* account, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept;
  lease_retainer* retainer_;
};

// The process-wide retainer, never destroyed.
[[nodiscard]] lease_retainer& retained_device_leases() noexcept;

// Transfers a prepared failed lease into unowned retention without allocating.
void retain_device_lease(void*, lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept;

// An owner of one SDK device lease, written through acquire's output by a
// borrow call such as cugeo_geometry_cuda_result_borrow_rows_device. A lease whose release
// fails goes to `retained` (an account's quarantine()), or unowned to
// retained_device_leases(); Raise is the failure policy of lease_owner.
template <class Raise = throw_error>
using device_lease_owner = lease_owner<cugeo_geometry_cuda_device_lease, Raise>;
template <class Raise = throw_error>
[[nodiscard]] device_lease_owner<Raise> make_device_lease_owner(
    lease_quarantine<cugeo_geometry_cuda_device_lease> retained) {
  return device_lease_owner<Raise>{device_lease_ops(), retained};
}
} // namespace cugeo::geometry::cudf_interop
