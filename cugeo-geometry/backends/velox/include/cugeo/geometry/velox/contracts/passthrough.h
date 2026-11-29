// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: plain query-local device delivery observations.
// Does not own: spatial semantics, GPU work, resource allocation, registration.
#pragma once
#include <atomic>
#include <cstdint>

namespace cugeo::geometry::velox {
struct DeliveryObservations {
  std::atomic<uint64_t> deviceBatches{0};
  std::atomic<uint64_t> deviceRows{0};
};

} // namespace cugeo::geometry::velox
