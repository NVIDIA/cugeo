// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Maps decoder status using its final row report. An encoded label the
// decode cannot retain (encoded_label_gap under `uniform`) is a capability
// gap; declarations, explicit overrides and malformed records keep their
// decode status.
[[nodiscard]] cugeo_geometry_cudf_status wkb_decode_status(
    cugeo_geometry_cuda_status status, cugeo_geometry_cuda_cuda_wkb_column_desc const& input,
    UniformSrid uniform = UniformSrid::Undeclared) noexcept;

// ST_GeomFromWKB accepts trailing bytes and non-finite coordinates; do not
// classify them as malformed input.
[[nodiscard]] bool postgis_rejects_wkb(std::uint8_t status) noexcept;

// Parser-rejected records yield CUGEO_GEOMETRY_CUDF_INVALID_WKB (SQLSTATE XX000); unsupported
// decodes yield CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Diagnostics name the fault, not the row.
[[nodiscard]] StatusError wkb_record_error(std::uint8_t status,
                                           cugeo_geometry_cudf_diagnostic_reason reason = CUGEO_GEOMETRY_CUDF_REASON_NONE);

}
