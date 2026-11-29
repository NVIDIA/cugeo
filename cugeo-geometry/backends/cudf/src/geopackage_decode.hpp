// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "geopackage_plan.hpp"
#include "api_boundary.hpp"
#include <cugeo/geometry/cuda/api.h>
#include <cudf/column/column.hpp>
#include <memory>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail { class NativeContextState; class PendingRejections; }
namespace cugeo::geometry::cudf::gpkg {
struct Decoded {
  std::vector<std::unique_ptr<::cudf::column>> columns;
  cugeo::geometry::cudf::detail::Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> geometry;
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
};
// Decodes selected dense row occurrences on the context stream/resource.
// Ordinary projections skip geometry. Outputs own their storage; input reads
// retire before return or failure. Only status/size summaries reach the host.
Decoded read(cugeo_geometry_cudf_context&, cugeo::geometry::cudf::detail::NativeContextState&, File&, Plan const&,
             std::uint64_t first, std::uint64_t count, std::span<unsigned const> fields,
             unsigned kind, cugeo_geometry_cuda_geometry_identity const* identity, bool admit,
             cugeo::geometry::cudf::detail::PendingRejections&);
}
