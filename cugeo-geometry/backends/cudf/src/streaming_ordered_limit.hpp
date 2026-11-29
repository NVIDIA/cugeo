// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ordered_limit.hpp"
#include "streaming_ordered_limit_kernels.hpp"

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace cudf {
class column;
class table_view;
}

namespace cugeo::geometry::cudf::detail {

// The ordered-limit row selection of a TopK over streamed input. Positions
// (INT32, not nullable) of rows of `values` in the order of `keys`; each
// key's ties are ordered by the next key, and which of the rows the last key
// leaves tied completes the limit is unspecified. When every key column has a
// type boundary_ordered_limit_supports takes, the work runs in `scratch`,
// which the caller keeps across calls so its capacity is reused; otherwise
// the keys are sorted (ordered_limit_rows). Output and temporary storage use
// `resource` on `stream`.

// The first `limit` rows, 0 < limit < rows (else CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT), in
// no particular order: a chunk's TopK candidates. One host read per call on
// the selection path.
[[nodiscard]] std::unique_ptr<::cudf::column> select_ordered_limit(
    ::cudf::table_view const& values, std::span<OrderedLimitKey const> keys,
    std::uint64_t limit, BoundaryOrderedLimitScratch& scratch,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    BoundaryOrderedLimitTelemetry& telemetry);

// The first min(limit, rows) rows in key order: merged TopK candidates or a
// TopK's winners. No host read on the selection path.
[[nodiscard]] std::unique_ptr<::cudf::column> order_ordered_limit(
    ::cudf::table_view const& values, std::span<OrderedLimitKey const> keys,
    std::uint64_t limit, BoundaryOrderedLimitScratch& scratch,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    BoundaryOrderedLimitTelemetry& telemetry);

}
