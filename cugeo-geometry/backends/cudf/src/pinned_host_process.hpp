// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Shares one application-declared pinned-host envelope across every live native
// context in this process. The lease records policy only; it never configures or
// replaces libcudf's process-global pinned-memory resource.
class PinnedHostProcessLease final {
 public:
  PinnedHostProcessLease() = default;
  PinnedHostProcessLease(PinnedHostProcessLease const&) = delete;
  PinnedHostProcessLease& operator=(PinnedHostProcessLease const&) = delete;
  PinnedHostProcessLease(PinnedHostProcessLease&&) = delete;
  PinnedHostProcessLease& operator=(PinnedHostProcessLease&&) = delete;
  ~PinnedHostProcessLease() noexcept;

  void acquire(pinned_host_policy policy, std::uint64_t reserved_bytes);
  void release() noexcept;

  [[nodiscard]] bool active() const noexcept { return active_; }

 private:
  pinned_host_policy policy_{pinned_host_policy::disabled};
  std::uint64_t reserved_bytes_{};
  bool active_{};
};

}
