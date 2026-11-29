// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "table_records.hpp"
#include "source_metadata.hpp"
#include <cudf/column/column.hpp>
#include <cuda/stream_ref>
#include <memory>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail {
class NativeContextState;
struct NativeDeviceAllocationEvidence;
TableTextIndex append_text(TablePreflight&, std::string_view);
NativeDeviceAllocationEvidence evidence(void const*, std::uint64_t) noexcept;
// Publishes owned ordinary source columns under fresh table/row identities.
// Metadata is in column order; zero columns retain the explicit row count.
// Input writes must be complete on stream. The context owns accounting and
// retires table storage through its existing native-table owner.
Unpublished<cugeo_geometry_cudf_table> source_columns_table(
    cugeo_geometry_cudf_context* context, NativeContextState& native, SourceTableMetadata selected,
    std::string_view input_id, std::string_view row_domain_name,
    std::vector<std::unique_ptr<::cudf::column>> columns, std::uint64_t rows,
    ::cuda::stream_ref stream);
}
