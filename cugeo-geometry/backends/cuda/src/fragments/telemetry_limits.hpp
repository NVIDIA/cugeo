// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <climits>

namespace cugeo_geometry_cuda::fragments {
// A lane can skip at most one 32-edge directory block per work step and a
// coalesced warp contains at most 32 lanes. This bound proves the uint64 warp
// reduction cannot wrap before its checked global update.
constexpr uint64_t maximum_edge_telemetry_work_per_launch=UINT64_MAX/(32ull*32ull);
constexpr bool edge_telemetry_work_is_bounded(uint64_t work) noexcept {
    return work && work<=maximum_edge_telemetry_work_per_launch;
}
}
