// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Nanoseconds round to microseconds with ties to even.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream_ref>

#include <memory>

namespace cugeo::geometry::cudf::detail {

[[nodiscard]] std::unique_ptr<::cudf::column> round_nanoseconds_to_microseconds(
    ::cudf::column_view const& nanoseconds, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

}
