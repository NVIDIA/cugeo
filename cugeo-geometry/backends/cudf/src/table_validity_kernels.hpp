// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "table_materialization_ops.hpp"

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_status launch_table_content_validation_kernel(
    DeviceContentRequest const&, CUdeviceptr, ::cuda::stream_ref) noexcept;
// Packs `request` into its LSB0 output mask on `stream`;
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, enqueueing nothing, beyond INT32_MAX words (kCubLaunchItems).
cugeo_geometry_cudf_status launch_table_mask_pack_kernel(
    DeviceMaskPackRequest const&, ::cuda::stream_ref) noexcept;
// The flagged rows of launch_status_flags_kernel, in device memory: their
// count, the lowest one as (row << 8 | its status byte), and the lowest
// refusal. The caller sets rows to 0 and first/refusal to UINT64_MAX.
struct DeviceFlagSummary final {
  unsigned long long rows;
  unsigned long long first;
  unsigned long long refusal;
};
struct DeviceRejectionMarks final {
  unsigned present{};
  unsigned invalid{};
};
// Validates mark domains and records nonzero marks without changing input.
// summary is zeroed by the caller and remains live until stream retires.
cugeo_geometry_cudf_status launch_rejection_marks_kernel(std::uint8_t const*, std::uint64_t rows,
    cugeo_geometry_cudf_rejection_encoding, DeviceRejectionMarks* summary, ::cuda::stream_ref) noexcept;
// Rewrites rows status bytes in place on stream: a byte at least
// first_failure stays under keep_status and is 1 otherwise; other bytes are 0.
// Accumulates the flagged rows and lowest refusal_statuses bit into summary
// when non-null; null requests only device normalization.
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, enqueueing nothing, beyond INT32_MAX rows
// (kCubLaunchItems), which also keeps row << 8 exact.
cugeo_geometry_cudf_status launch_status_flags_kernel(std::uint8_t* statuses, std::uint64_t rows,
                                        std::uint8_t first_failure, bool keep_status,
                                        std::uint64_t refusal_statuses,
                                        DeviceFlagSummary* summary,
                                        ::cuda::stream_ref) noexcept;

}
