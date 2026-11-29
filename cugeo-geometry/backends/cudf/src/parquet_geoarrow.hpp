// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geoarrow_ingest.hpp"
#include "source_metadata.hpp"

#include <cudf/io/types.hpp>
#include <optional>

namespace cugeo::geometry::cudf::detail {

[[nodiscard]] std::optional<GeoArrowFamily> parquet_geoarrow_family(
    SourceColumnMetadata const&) noexcept;

[[nodiscard]] std::uint32_t parquet_geoarrow_axes(::cudf::io::column_name_info const&);

// Describes a native field for the shared batch normalization. Physical
// nesting and coordinate names must match its encoding. Declared/physical
// axes mismatches are DATA_CONTRACT, nonplanar edges NOT_EXECUTABLE and
// malformed layouts TYPE_MISMATCH. The returned view borrows the column.
// Reads no device buffer.
[[nodiscard]] GeoArrowInput describe_parquet_geoarrow(
    SourceColumnMetadata const&, ::cudf::column_view const&,
    ::cudf::io::column_name_info const&);

}
