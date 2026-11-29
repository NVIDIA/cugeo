// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

// CountRows uses signed Int64 output, independently of the uint64 telemetry
// bound. This predicate never forms a potentially overflowing product.
constexpr bool cugeo_geometry_cuda_cpp_signed_pair_count_fits(uint64_t points,uint64_t regions) {
    return !points || regions<=uint64_t(INT64_MAX)/points;
}
