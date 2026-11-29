// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Writes each row's validity byte and, for `value_bytes` 1, 4, 8 or 16, its
// value (zero under a NULL row); `value_bytes` 0 writes the validity only,
// and returns CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, enqueueing nothing, beyond
// INT32_MAX rows (kCubLaunchItems).
cugeo_geometry_cudf_status launch_host_normalize(std::uint64_t value_bytes,
                                   std::uint64_t rows,
                                   CUdeviceptr source_values,
                                   CUdeviceptr source_validity,
                                   CUdeviceptr output_values,
                                   CUdeviceptr output_validity,
                                   CUstream stream) noexcept;

// Writes each of `rows` DECIMAL64 values at `input` to `output` as the
// DECIMAL128 value of the same unscaled integer, on `stream`; a row the LSB0
// bitmask `mask` (0: every row valid) marks NULL is written as zero, unread.
cugeo_geometry_cudf_status launch_decimal128_widen(std::uint64_t rows, CUdeviceptr input, CUdeviceptr mask,
                                     CUdeviceptr output, CUstream stream) noexcept;

}
