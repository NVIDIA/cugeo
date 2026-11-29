// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Initializes one already-allocated fixed-width literal column. All work is
// enqueued on `stream`; this function never waits for device completion.
cugeo_geometry_cudf_status launch_literal_materialization(
    std::uint32_t logical_type, std::uint64_t rows, std::uint64_t value_bits,
    bool valid, CUdeviceptr values, CUdeviceptr null_mask,
    std::uint64_t null_mask_bytes, CUstream stream,
    bool* work_may_be_enqueued) noexcept;

// Build-tree test hooks for CUDA launch-error state. The first leaves one
// deliberate invalid-launch error pending; the second consumes its deliberate
// error through the same checked-launch policy as production.
cugeo_geometry_cudf_status poison_literal_materialization_launch_error(CUstream stream) noexcept;
cugeo_geometry_cudf_status checked_literal_materialization_launch_error(CUstream stream) noexcept;

}
