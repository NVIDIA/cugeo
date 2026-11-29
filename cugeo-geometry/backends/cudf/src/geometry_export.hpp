// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Raises a failed geometry export's status as StatusError with the SDK's
// message, classified by map_geometry_export_status.
[[noreturn]] inline void raise_geometry_export_failure(cugeo_geometry_cuda_status status,
                                                       cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  throw StatusError(map_geometry_export_status(status),
                    spatial_diagnostic_message(diagnostic, "CugeoGeometryCuda geometry export"));
}

// geometry_export::run, raising every CugeoGeometryCuda failure, capacity included,
// through raise_geometry_export_failure. geometry_type is the declared GeoArrow
// type (cugeo_geometry_cudf_geometry_type), 0 for none; decimal_digits the WKT
// maxdecimaldigits, 0 outside WKT.
inline void run_geometry_export(cugeo::geometry::cudf_interop::geometry_export& exported,
                                cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
                                std::uint32_t encoding, std::uint32_t flags, std::uint64_t first,
                                std::uint64_t count, std::span<const int32_t> effective_srids,
                                std::uint32_t geometry_type = 0,
                                std::uint32_t decimal_digits = 0)
{
  cugeo_geometry_cuda_diagnostic diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const status = exported.run(context, geometry, encoding, flags, first, count, geometry_type,
                                   decimal_digits, effective_srids, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) raise_geometry_export_failure(status, diagnostic);
}

}
