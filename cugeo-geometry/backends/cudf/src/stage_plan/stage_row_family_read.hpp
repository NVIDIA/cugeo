// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "provider_lifecycle.hpp"

#include <cstdint>
#include <memory>
#include <new>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

// The row-family diagnostic's one-byte host destination and the row-map/gather
// scratch it needs. The failed lease's prepared ticket retains both through
// a successful blocking release, even after the caller has unwound.
template <class Scratch>
struct RowFamilyRead final {
  // Scratch destruction must return its charged allocations before the
  // reservation, resource adaptors and physical context can retire.
  std::shared_ptr<void> resource_owner;
  std::uint8_t family{};
  Scratch scratch;
};

// Prepare scratch before borrowing geometry storage, then enqueue one family
// read on that lease's consumer stream. prepare and read may throw; borrow is
// the SDK's noexcept operation. All failure-path retention uses the existing
// prepared lease ticket. Returns the byte only after blocking release succeeds.
template <class Lease, class Scratch, class Prepare, class Borrow, class Read>
std::uint8_t read_row_family(ProviderDeviceLeaseOwner<Lease>& lease,
                             std::shared_ptr<void> resource_owner, Scratch scratch,
                             Prepare&& prepare, Borrow&& borrow,
                             Read&& read) {
  std::shared_ptr<RowFamilyRead<Scratch>> pending;
  try {
    pending = std::make_shared<RowFamilyRead<Scratch>>(
        RowFamilyRead<Scratch>{std::move(resource_owner), 0, std::move(scratch)});
  } catch (std::bad_alloc const&) {
    ProviderFailure::raise(CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
                           cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(),
                           "borrow geometry storage");
  }
  (void)lease.output("borrow geometry storage", pending);
  std::forward<Prepare>(prepare)(pending->scratch);
  lease.acquire(std::forward<Borrow>(borrow), "borrow geometry storage", pending);
  std::forward<Read>(read)(pending->family, pending->scratch);
  lease.release("release geometry storage");
  return pending->family;
}

}
