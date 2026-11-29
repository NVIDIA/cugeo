// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Writes rows * n + 1 Int64 offsets to `output`: entry r * n + i is
// r * child + input[i] (i < n), and the last is rows * child. `input` holds
// the n + 1 offsets of one row, starting at 0, and child = input[n].
[[nodiscard]] cudaError_t repeat_geoarrow_offsets(std::int64_t const* input, std::uint64_t n,
                                                  std::int64_t child, std::uint64_t rows,
                                                  std::int64_t* output, cudaStream_t stream);

// Writes rows * n binary64 values to `output`: entry j is input[j % n].
[[nodiscard]] cudaError_t repeat_geoarrow_ordinates(double const* input, std::uint64_t n,
                                                    std::uint64_t rows, double* output,
                                                    cudaStream_t stream);

}
