// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Device-lease test support for the lease contract of
// cugeo/geometry/cuda/cuda_interop/leases.h: a lease is valid until a successful
// blocking release, and a failed release leaves it live and retryable.
//
// FakeLeases is the provider side: the leases a fake provider table's
// acquire and borrow entries publish and its lease_release entry takes back.
// acquire(owner) returns a new non-null lease, distinct from every lease this
// FakeLeases has published, and charges bytes_per_lease to `owner` (the
// provider context), which reserved_bytes(owner) reports, for example as
// host_reserved_bytes from the table's memory_info.
// release(owner, lease) returns statuses this fake chooses, not ones
// leases.h specifies:
//   - CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR when `lease` is not live (never acquired, or
//     already released), changing nothing; a real provider keeps no registry,
//     and such a release is undefined behaviour there;
//   - CUGEO_GEOMETRY_CUDA_WRONG_OWNER when `lease` is live but another owner's, changing
//     nothing;
//   - the status armed by fail_next_release(), once, keeping the lease live
//     and its charge in place;
//   - CUGEO_GEOMETRY_CUDA_SUCCESS otherwise, ending the lease, refunding its charge and
//     counting it in released().
// The first two are misuse and count in refused(), so a test whose SDK
// ignores the release status on a cleanup path still sees it; such a test
// asserts refused() == 0 and live() == 0 at its end. A released lease's
// address stays reserved until destruction, so a stale handle never names a
// later lease. The destructor frees every lease. Not synchronized: serialize
// calls.
//
// OwnedLease is the consumer side: it holds one cugeo_geometry_cuda_device_lease the SDK
// published through out(), and releases it on destruction if the test has
// not. out() aborts when the guard already holds a lease. release() returns
// the SDK's status; the guard is empty after a success and keeps the lease
// after a failure, so destruction retries it.
//
// C++17; needs the SDK headers and cuda.h. OwnedLease calls
// cugeo_geometry_cuda_device_lease_release, so its user links the SDK.
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <vector>

namespace cugeo::geometry::cuda::test_support {

class FakeLeases {
public:
    explicit FakeLeases(std::uint64_t bytes_per_lease) : bytes_per_lease_(bytes_per_lease) {}
    FakeLeases(const FakeLeases&) = delete;
    FakeLeases& operator=(const FakeLeases&) = delete;

    void* acquire(const void* owner) {
        auto lease = std::make_unique<Lease>(Lease{owner});
        void* handle = lease.get();
        live_.emplace(handle, std::move(lease));
        reserved_[owner] += bytes_per_lease_;
        return handle;
    }
    cugeo_geometry_cuda_status release(const void* owner, void* lease) {
        const auto found = live_.find(lease);
        if (found == live_.end()) {
            ++refused_;
            return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
        }
        if (found->second->owner != owner) {
            ++refused_;
            return CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
        }
        if (armed_ != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            const cugeo_geometry_cuda_status status = armed_;
            armed_ = CUGEO_GEOMETRY_CUDA_SUCCESS;
            return status;
        }
        reserved_[owner] -= bytes_per_lease_;
        retired_.push_back(std::move(found->second));
        live_.erase(found);
        ++released_;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    // The next release() of a live lease of its owner returns `status`.
    void fail_next_release(cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR) { armed_ = status; }

    std::uint64_t reserved_bytes(const void* owner) const {
        const auto found = reserved_.find(owner);
        return found == reserved_.end() ? 0 : found->second;
    }
    std::size_t live() const { return live_.size(); }
    std::size_t released() const { return released_; }
    std::size_t refused() const { return refused_; }

private:
    struct Lease {
        const void* owner;
    };
    const std::uint64_t bytes_per_lease_;
    std::unordered_map<const void*, std::unique_ptr<Lease>> live_;
    std::vector<std::unique_ptr<Lease>> retired_;
    std::unordered_map<const void*, std::uint64_t> reserved_;
    std::size_t released_ = 0;
    std::size_t refused_ = 0;
    cugeo_geometry_cuda_status armed_ = CUGEO_GEOMETRY_CUDA_SUCCESS;
};

class OwnedLease {
public:
    OwnedLease() = default;
    OwnedLease(const OwnedLease&) = delete;
    OwnedLease& operator=(const OwnedLease&) = delete;
    ~OwnedLease() {
        if (value_) cugeo_geometry_cuda_device_lease_release(value_, nullptr);
    }

    // The output slot of an SDK borrow call.
    cugeo_geometry_cuda_device_lease** out() noexcept {
        if (value_) std::abort();
        return &value_;
    }
    cugeo_geometry_cuda_device_lease* get() const noexcept { return value_; }
    cugeo_geometry_cuda_status release(cugeo_geometry_cuda_diagnostic* diagnostic = nullptr) noexcept {
        const cugeo_geometry_cuda_status status = cugeo_geometry_cuda_device_lease_release(value_, diagnostic);
        if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) value_ = nullptr;
        return status;
    }

private:
    cugeo_geometry_cuda_device_lease* value_ = nullptr;
};

}  // namespace cugeo::geometry::cuda::test_support
