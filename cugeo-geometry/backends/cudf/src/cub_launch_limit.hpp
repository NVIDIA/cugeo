// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// CUB launches ceil(items / tile) blocks in a 32-bit grid.x capped at 2^31 - 1, which INT32_MAX items fit at any tile size.
inline constexpr std::uint64_t kCubLaunchItems = INT32_MAX;

}
