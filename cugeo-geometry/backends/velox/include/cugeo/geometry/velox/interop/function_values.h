// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: demanded-row masks and provider-validity adaptation.
// Does not own: semantic selection, spatial computation or operator scheduling.
#pragma once
#include <cugeo/geometry/function.h>
#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>
namespace cugeo::geometry::velox {
std::unique_ptr<::cudf::column> demandedRows(::cudf::table_view, const CuGeoGeometryFunctionRecipe&,
    ::cuda::stream_ref, rmm::device_async_resource_ref);
void applyProviderValidity(::cudf::column&, const ::cudf::column_view&,
    ::cuda::stream_ref, rmm::device_async_resource_ref);
// Places dense row k at the k-th row where demand is true; every other row is
// NULL. Each dense NULL stays NULL. A fixed-width result holds zero payload
// under every NULL row. Allocates the result from the resource on the stream.
std::unique_ptr<::cudf::column> restoreDemandedRows(::cudf::column_view dense,
    ::cudf::column_view demand,::cuda::stream_ref,rmm::device_async_resource_ref);
// Writes zero bytes under every NULL row of a fixed-width column in stream
// order. Valid values, the mask and the null count are unchanged; nothing is
// allocated.
void zeroNullPayloads(::cudf::mutable_column_view, ::cuda::stream_ref);
std::unique_ptr<::cudf::column> nullColumn(uint32_t kind, ::cudf::size_type,
    ::cuda::stream_ref, rmm::device_async_resource_ref);
} // namespace cugeo::geometry::velox
