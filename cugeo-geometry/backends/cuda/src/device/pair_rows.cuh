// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the range rule of device pair row maps, shared by every pass that
// reads them (device/pair_rows.cu, device/distance_pairs.cu).
// Does not own: span validation or the error it decides
// (providers/pair_rows.hpp).

#include <stdint.h>

namespace cugeo_geometry_cuda::pair_rows {

// The failure key of pair `i` with rows `left` and `right`: 2 * i when the
// left row is outside [0, left_extent), else 2 * i + 1 when the right row is
// outside [0, right_extent), else all ones. UINT64_MAX (a missing operand) is
// never outside. The minimum key over all pairs names the earliest failing
// pair, its left side first.
__device__ __forceinline__ unsigned long long bad_key(uint64_t left, uint64_t left_extent,
                                                      uint64_t right, uint64_t right_extent,
                                                      uint64_t i) {
    if (left != UINT64_MAX && left >= left_extent) return 2 * i;
    if (right != UINT64_MAX && right >= right_extent) return 2 * i + 1;
    return ~0ull;
}

}  // namespace cugeo_geometry_cuda::pair_rows
