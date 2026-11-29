// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A keyless AGGREGATE's one-row reductions (stage_aggregate.cpp,
// keyless_group): the SUM state in stage_keyless_sum.cu, MIN and MAX in
// stage_keyless_reductions.cu. CUDA lazy loading loads a translation unit's
// whole module on the first launch of any of its kernels, so each sits in a
// translation unit of its own: a keyless COUNT or SUM merge loads only the
// SUM reduction, not the exact sums' module (stage_exact_sums.cu), the
// runtime's largest, nor the MIN and MAX instantiations.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// The sum of the non-NULL values of `values` (NULL adds zero) as a one-row
// non-null column of `type`: a keyless aggregate's SUM state. `values` is
// INT64 or DECIMAL128 summed in its own type, or 32-, 64- or 128-bit integer
// storage (INT32, INT64, DECIMAL64, DURATION_*, DECIMAL128) widened to `type`
// DECIMAL128 (its coefficient, not rescaled). One cub::DeviceReduce on
// `stream` over the widened values, read on the device only; wraps on
// overflow, as the group-by's SUM.
[[nodiscard]] std::unique_ptr<::cudf::column> valid_sum(::cudf::column_view values,
                                                      ::cudf::data_type type,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr);

// The MIN (or, with `maximum`, MAX) of the non-NULL values of `values`, at
// least one of which is non-NULL, as a non-null one-row column of its type and
// scale. One cub::DeviceReduce on `stream`, read on the device only, for
// integer, BOOL8, timestamp, duration and Decimal storage; nullptr for any
// other type (Float64, text), which the caller reduces itself.
[[nodiscard]] std::unique_ptr<::cudf::column> valid_extreme(::cudf::column_view values, bool maximum,
                                                          ::cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr);

// The MIN (or, where `maximum[j]`, MAX) of each of `columns` (STRING, each
// holding a non-NULL value) as one-row columns, ordered as libcudf orders
// text (::cudf::string_view::compare, bytewise). Each winning row is found by a
// cub::DeviceReduce on `stream`; all winners' byte ranges come to the host in
// one read, which sizes their copies.
[[nodiscard]] std::vector<std::unique_ptr<::cudf::column>> text_extremes(
    std::vector<::cudf::column_view> const& columns, std::vector<bool> const& maximum,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

}
