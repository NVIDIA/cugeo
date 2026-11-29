// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Device scan of root WKB/EWKB headers (cugeo_geometry_cudf_table_scan_wkb_dimensions).

#include <cudf/column/column_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Bit d set for each CugeoGeometryCuda dimension d (XY 0, XYZ 1, XYM 2, XYZM 3)
// among the present rows of a STRING (binary) column; bit 4 for a row whose
// root header is short or unrecognized. Blocks on stream.
[[nodiscard]] std::uint32_t scan_wkb_dimensions(::cudf::column_view const& column,
                                                cudaStream_t stream,
                                                rmm::device_async_resource_ref resource);

}
