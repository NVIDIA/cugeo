// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: owners of SDK handles, pair cursors and device leases that retire
// them on every path, and the pair-cursor page advance that halves the page
// capacity on a retryable capacity refusal.
// Does not own: the SDK calls behind the operation tables, quarantine
// storage, or the mapping of a failure to an engine's error.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/failure.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace cugeo::geometry::cudf_interop {
// The failure policy of the owners and next_pair_page: Raise::raise(status,
// diagnostic, subject) is [[noreturn]] and receives an SDK failure with the
// SDK's diagnostic; CUGEO_GEOMETRY_CUDA_SUCCESS with an empty diagnostic when a provider
// broke its contract (success without an output, a cursor that does not report
// DONE); or CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED with an empty owner-created diagnostic
// when lease_owner cannot reserve storage. throw_error raises error through
// throw_sdk; an engine passes its own policy to raise its own errors.
struct throw_error final {
  [[noreturn]] static void raise(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, const char* subject) {
    throw_sdk(status, diagnostic, subject);
  }
};

// The operation tables are copied by value into each owner. Callbacks are
// non-null, state stays live until the owner retires its last value, and
// owners call them from noexcept destructors.
template <class Handle>
struct handle_ops final {
  void* state{};
  void (*release)(void*, Handle*) noexcept{};
};
template <class Cursor>
struct cursor_ops final {
  void* state{};
  cugeo_geometry_cuda_status (*cancel)(void*, Cursor*, cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*release)(void*, Cursor*) noexcept{};
};
template <class Lease>
struct lease_ops final {
  void* state{};
  cugeo_geometry_cuda_status (*release)(void*, Lease*, cugeo_geometry_cuda_diagnostic*) noexcept{};
};
// A transferable host ownership record. Reserve it before a borrow or an
// adopted-pointer transfer; next links records retained after failed release.
// keepalive owns caller storage read or written before blocking release completes.
template <class Lease>
struct lease_record;
template <class Lease>
using lease_ticket = std::unique_ptr<lease_record<Lease>>;
template <class Lease>
struct lease_record final {
  Lease* value{};
  lease_ticket<Lease> next;
  std::shared_ptr<void> keepalive;
  const void* holder{};
  std::uint64_t releasing{};
  std::size_t slot{};
  bool forgetting{};
};
// Takes the prepared record of a lease whose release failed without
// allocating. The callback keeps the record until release succeeds.
template <class Lease>
struct lease_quarantine final {
  void* state{};
  void (*take)(void*, lease_ticket<Lease>) noexcept{};
};

// Owns one handle, released exactly once: by reset, by move assignment or by
// the destructor.
template <class Handle, class Raise = throw_error>
class handle_owner final {
 public:
  explicit handle_owner(handle_ops<Handle> ops, Handle* value = nullptr) noexcept : ops_(ops), value_(value) {}
  handle_owner(const handle_owner&) = delete;
  handle_owner& operator=(const handle_owner&) = delete;
  handle_owner(handle_owner&& other) noexcept : ops_(other.ops_), value_(std::exchange(other.value_, nullptr)) {}
  handle_owner& operator=(handle_owner&& other) noexcept {
    if (this == &other) return *this;
    reset();
    ops_ = other.ops_;
    value_ = std::exchange(other.value_, nullptr);
    return *this;
  }
  ~handle_owner() noexcept { reset(); }

  [[nodiscard]] Handle* get() const noexcept { return value_; }
  [[nodiscard]] explicit operator bool() const noexcept { return value_ != nullptr; }
  void reset(Handle* replacement = nullptr) noexcept {
    if (replacement == value_) return;
    auto* retired = std::exchange(value_, replacement);
    if (retired != nullptr) ops_.release(ops_.state, retired);
  }
  // Releases the current handle, then calls acquire(Handle** output,
  // cugeo_geometry_cuda_diagnostic*) noexcept and owns what it wrote to output, also when
  // it failed. Raises its status, or CUGEO_GEOMETRY_CUDA_SUCCESS when output stayed null.
  template <class Acquire>
  void acquire(Acquire&& acquire, const char* subject) {
    static_assert(std::is_nothrow_invocable_r_v<cugeo_geometry_cuda_status, Acquire&&, Handle**, cugeo_geometry_cuda_diagnostic*>);
    reset();
    Handle* acquired{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = std::invoke(std::forward<Acquire>(acquire), &acquired, &diagnostic);
    value_ = acquired;
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || value_ == nullptr) Raise::raise(status, diagnostic, subject);
  }

 private:
  handle_ops<Handle> ops_;
  Handle* value_{};
};

// Owns one cursor. A cursor not marked done is cancelled before its release,
// so a cursor abandoned by an exception stops its device work; a failed
// cancel still releases it.
template <class Cursor, class Raise = throw_error>
class cursor_owner final {
 public:
  explicit cursor_owner(cursor_ops<Cursor> ops, Cursor* value = nullptr) noexcept : ops_(ops), value_(value) {}
  cursor_owner(const cursor_owner&) = delete;
  cursor_owner& operator=(const cursor_owner&) = delete;
  cursor_owner(cursor_owner&& other) noexcept
      : ops_(other.ops_), value_(std::exchange(other.value_, nullptr)), done_(std::exchange(other.done_, false)) {}
  cursor_owner& operator=(cursor_owner&& other) noexcept {
    if (this == &other) return *this;
    reset();
    ops_ = other.ops_;
    value_ = std::exchange(other.value_, nullptr);
    done_ = std::exchange(other.done_, false);
    return *this;
  }
  ~cursor_owner() noexcept { reset(); }

  [[nodiscard]] Cursor* get() const noexcept { return value_; }
  [[nodiscard]] explicit operator bool() const noexcept { return value_ != nullptr; }
  void reset(Cursor* replacement = nullptr) noexcept {
    if (replacement == value_) return;
    auto* retired = std::exchange(value_, nullptr);
    const auto retired_done = std::exchange(done_, false);
    if (retired != nullptr) {
      if (!retired_done) {
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        (void)ops_.cancel(ops_.state, retired, &diagnostic);
      }
      ops_.release(ops_.state, retired);
    }
    value_ = replacement;
  }
  // As handle_owner::acquire; a failed creation that wrote a cursor leaves
  // it active, so it is cancelled before its release.
  template <class Acquire>
  void acquire(Acquire&& acquire, const char* subject) {
    static_assert(std::is_nothrow_invocable_r_v<cugeo_geometry_cuda_status, Acquire&&, Cursor**, cugeo_geometry_cuda_diagnostic*>);
    reset();
    Cursor* acquired{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = std::invoke(std::forward<Acquire>(acquire), &acquired, &diagnostic);
    value_ = acquired;
    done_ = false;
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || value_ == nullptr) Raise::raise(status, diagnostic, subject);
  }
  // Records the outcome of the caller's state inspection. A failed
  // inspection raises its status with diagnostic; a cursor that does not
  // report DONE, or no cursor, raises CUGEO_GEOMETRY_CUDA_SUCCESS. Either leaves the cursor
  // active.
  void mark_done(cugeo_geometry_cuda_status inspection_status, bool provider_reports_done, const cugeo_geometry_cuda_diagnostic& diagnostic,
                 const char* subject) {
    if (inspection_status != CUGEO_GEOMETRY_CUDA_SUCCESS) Raise::raise(inspection_status, diagnostic, subject);
    if (value_ == nullptr || !provider_reports_done) {
      Raise::raise(CUGEO_GEOMETRY_CUDA_SUCCESS, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), subject);
    }
    done_ = true;
  }

 private:
  cursor_ops<Cursor> ops_;
  Cursor* value_{};
  bool done_{};
};

// Owns one device lease and its prepared retention record. Release blocks on
// the consumer stream; failure transfers the record to quarantine and leaves
// the owner empty and able to acquire again.
template <class Lease, class Raise = throw_error>
class lease_owner final {
 public:
  lease_owner(lease_ops<Lease> ops, lease_quarantine<Lease> quarantine) noexcept
      : ops_(ops), quarantine_(quarantine) {}
  lease_owner(const lease_owner&) = delete;
  lease_owner& operator=(const lease_owner&) = delete;
  lease_owner(lease_owner&& other) noexcept
      : ops_(other.ops_), quarantine_(other.quarantine_), ticket_(std::move(other.ticket_)) {}
  lease_owner& operator=(lease_owner&& other) noexcept {
    if (this == &other) return *this;
    retire_noexcept();
    ops_ = other.ops_;
    quarantine_ = other.quarantine_;
    ticket_ = std::move(other.ticket_);
    return *this;
  }
  ~lease_owner() noexcept { retire_noexcept(); }

  [[nodiscard]] Lease* get() const noexcept { return ticket_ ? ticket_->value : nullptr; }
  [[nodiscard]] explicit operator bool() const noexcept { return get() != nullptr; }
  // Retires the current lease and reserves retention storage before returning
  // an output slot for one borrow or pointer adoption. Owns any value written
  // there, even on failure. Storage exhaustion raises
  // CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED through Raise before returning a slot.
  // keepalive must own caller destinations, scratch and their required
  // resource/context lifetime until completion;
  // failed release transfers it with the record, without allocating.
  [[nodiscard]] Lease** output(const char* subject, std::shared_ptr<void> keepalive = {}) {
    retire_noexcept();
    if (!ticket_) {
      try {
        ticket_ = std::make_unique<lease_record<Lease>>();
      } catch (const std::bad_alloc&) {
        Raise::raise(CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), subject);
      }
    }
    ticket_->keepalive = std::move(keepalive);
    return &ticket_->value;
  }
  // Reserves storage through output before invoking acquire(Lease**,
  // cugeo_geometry_cuda_diagnostic*) noexcept. A failed borrow that wrote a lease leaves it
  // owned; destruction retires it without replacing the raised failure.
  template <class Acquire>
  void acquire(Acquire&& acquire, const char* subject, std::shared_ptr<void> keepalive = {}) {
    static_assert(std::is_nothrow_invocable_r_v<cugeo_geometry_cuda_status, Acquire&&, Lease**, cugeo_geometry_cuda_diagnostic*>);
    auto** acquired = output(subject, std::move(keepalive));
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = std::invoke(std::forward<Acquire>(acquire), acquired, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || get() == nullptr) Raise::raise(status, diagnostic, subject);
  }
  // Releases the lease, if any. Failure transfers prepared storage without
  // allocating and raises the release status. Success keeps storage for reuse.
  void release(const char* subject) {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = retire(diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) Raise::raise(status, diagnostic, subject);
  }

 private:
  cugeo_geometry_cuda_status retire(cugeo_geometry_cuda_diagnostic& diagnostic) noexcept {
    if (!ticket_) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    auto* lease = std::exchange(ticket_->value, nullptr);
    if (lease == nullptr) {
      ticket_->keepalive.reset();
      return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    const auto status = ops_.release(ops_.state, lease, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      ticket_->value = lease;
      quarantine_.take(quarantine_.state, std::move(ticket_));
    } else {
      ticket_->keepalive.reset();
    }
    return status;
  }
  void retire_noexcept() noexcept {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    (void)retire(diagnostic);
  }
  lease_ops<Lease> ops_;
  lease_quarantine<Lease> quarantine_;
  lease_ticket<Lease> ticket_;
};

// Calls cugeo_geometry_cuda_pair_cursor_next(cursor, capacity, page, stats, diagnostic).
// A CUGEO_GEOMETRY_CUDA_CAPACITY refusal that published no page while the cursor stays
// CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE is retried at half the capacity, down to 1; capacity
// keeps the last capacity tried. Returns the status of the last call, with
// *page, stats (when not null) and diagnostic from that call: CUGEO_GEOMETRY_CUDA_CAPACITY
// at capacity 1 means not even one pair fits. Raises the status of a failed
// cugeo_geometry_cuda_pair_cursor_get_info, and CUGEO_GEOMETRY_CUDA_CAPACITY when the refusal left the
// cursor in any state other than ACTIVE.
// inject_capacity, for tests: when it returns true before an attempt, that
// attempt makes no SDK call and reports CUGEO_GEOMETRY_CUDA_CAPACITY with no page, so the
// halving runs against the real cursor.
template <class Raise = throw_error>
cugeo_geometry_cuda_status next_pair_page(cugeo_geometry_cuda_pair_cursor* cursor, uint64_t& capacity, cugeo_geometry_cuda_result** page, cugeo_geometry_cuda_stats* stats,
                            cugeo_geometry_cuda_diagnostic& diagnostic, const char* subject,
                            bool (*inject_capacity)(void*) noexcept = nullptr, void* inject_state = nullptr) {
  for (;;) {
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    if (stats != nullptr) *stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    const auto status = inject_capacity != nullptr && inject_capacity(inject_state)
        ? (*page = nullptr, cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_CAPACITY})
        : cugeo_geometry_cuda_pair_cursor_next(cursor, capacity, page, stats, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_CAPACITY || *page != nullptr || capacity <= 1) return status;
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_info>();
    auto inspection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto inspected = cugeo_geometry_cuda_pair_cursor_get_info(cursor, &info, &inspection);
    if (inspected != CUGEO_GEOMETRY_CUDA_SUCCESS) Raise::raise(inspected, inspection, subject);
    if (info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) Raise::raise(CUGEO_GEOMETRY_CUDA_CAPACITY, inspection, subject);
    capacity = std::max<uint64_t>(1, capacity / 2);
  }
}
} // namespace cugeo::geometry::cudf_interop
