// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The coordinate transformation of an image built without
// CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ: no operation is ever prepared.

#include "coordinate_transforms.hpp"

#include "api_boundary.hpp"

namespace cugeo::geometry::cudf::detail {

struct CoordinateTransforms::Operations final {};

CoordinateTransforms::CoordinateTransforms() = default;
CoordinateTransforms::~CoordinateTransforms() = default;

bool CoordinateTransforms::available() const noexcept { return false; }

CoordinateOperation CoordinateTransforms::prepare(std::string_view, std::string_view) const {
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                    "spatial:transform requires a coordinate transformation executor");
}

void CoordinateTransforms::transform(CoordinateOperation const&, void const*, std::size_t,
                                     std::size_t, std::size_t, std::size_t, std::size_t,
                                     double*, std::uint8_t*, std::uint8_t*,
                                     std::uint8_t const*, ::cuda::stream_ref) const {
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                    "spatial:transform requires a coordinate transformation executor");
}

std::size_t CoordinateTransforms::prepared_operations() const { return 0; }

void CoordinateTransforms::release_operations() noexcept {}

}  // namespace cugeo::geometry::cudf::detail
