// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filegdb_columns.hpp"

namespace cugeo::geometry::cudf::detail::filegdb {
struct GeometrySpans final {
  rmm::device_buffer offsets, lengths, validity;
};
// Converts the already located payloads to the SDK's uint64 spans and Arrow
// bitmap without rereading records; rows were admitted by validate_columns.
// Queued reads borrow spans until stream
// completion; all outputs use resource and remain owned by the result.
GeometrySpans geometry_spans(ValueSpan const* spans, std::uint64_t rows,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref resource);
}
