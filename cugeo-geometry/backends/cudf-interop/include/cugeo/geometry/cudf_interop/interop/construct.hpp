// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cudf/column/column_view.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cuda/stream_ref>
#include <span>

namespace cugeo::geometry::cudf_interop {
// Constructs XY/SRID0 geometry from Float64 ordinates, each of length rows
// or 1 for broadcast. Slices and NULL bitmaps are retained; nonfinite bits
// follow the SDK constructor contract. Blocks until the SDK owns its output;
// inputs may then be released. Returns the SDK status and clears *output on
// failure. Throws std::invalid_argument for a non-Float64 operand or wrong
// arity. The SDK context supplies storage and reports descriptor/owner errors.
[[nodiscard]] cugeo_geometry_cuda_status construct_geometry(cugeo_geometry_cuda_context* context, CUcontext cuda,
    int32_t device, cugeo_geometry_cuda_geometry_constructor operation, uint64_t rows,
    std::span<const ::cudf::column_view> ordinates, cugeo_geometry_cuda_geometry_identity identity,
    ::cuda::stream_ref producer, cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_diagnostic* diagnostic);
} // namespace cugeo::geometry::cudf_interop
