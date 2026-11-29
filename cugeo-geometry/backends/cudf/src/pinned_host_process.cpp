// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pinned_host_process.hpp"

#include "api_boundary.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <mutex>

namespace cugeo::geometry::cudf::detail {
namespace {

struct PinnedHostProcessState {
  std::mutex mutex;
  pinned_host_policy policy{pinned_host_policy::disabled};
  std::uint64_t reserved_bytes{};
  std::uint64_t live_leases{};
};

PinnedHostProcessState process_state;

}

PinnedHostProcessLease::~PinnedHostProcessLease() noexcept { release(); }

void PinnedHostProcessLease::acquire(pinned_host_policy policy,
                                     std::uint64_t reserved_bytes) {
  if (active_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "pinned-host process lease already active");
  }
  bool const valid =
      (policy == pinned_host_policy::disabled && reserved_bytes == 0) ||
      (policy == pinned_host_policy::application_managed && reserved_bytes > 0);
  if (!valid) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "invalid pinned-host process envelope");
  }

  std::lock_guard lock{process_state.mutex};
  if (process_state.live_leases != 0 &&
      (process_state.policy != policy ||
       process_state.reserved_bytes != reserved_bytes)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "incompatible pinned-host process envelope");
  }
  if (process_state.live_leases == 0) {
    process_state.policy = policy;
    process_state.reserved_bytes = reserved_bytes;
  }
  ++process_state.live_leases;
  policy_ = policy;
  reserved_bytes_ = reserved_bytes;
  active_ = true;
}

void PinnedHostProcessLease::release() noexcept {
  if (!active_) return;
  std::lock_guard lock{process_state.mutex};
  if (process_state.live_leases != 0 && process_state.policy == policy_ &&
      process_state.reserved_bytes == reserved_bytes_) {
    --process_state.live_leases;
    if (process_state.live_leases == 0) {
      process_state.policy = pinned_host_policy::disabled;
      process_state.reserved_bytes = 0;
    }
  }
  active_ = false;
}

}
