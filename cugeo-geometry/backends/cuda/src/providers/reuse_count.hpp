// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <climits>

namespace cugeo_geometry_cuda::cuda_cpp {
// Kept independent of provider state so the overflow boundary is directly
// testable. Failure leaves the published monotone count unchanged.
inline bool increment_reuse_count(uint64_t& count) noexcept {
    if (count==UINT64_MAX) return false;
    ++count;
    return true;
}
}
