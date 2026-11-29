// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/ellipsoid_patch_exporter.h>

#include <pxr/base/vt/dictionary.h>
#include <pxr/usd/usd/prim.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cugeo_proj_usd::detail
{

inline constexpr double kWgs84SemiMajorMetres = 6378137.0;
inline constexpr double kEllipsoidPatchCoordinateBudgetMetres = 1.0e-6;
inline constexpr const char* kEllipsoidPatchChordBoundMethod =
    "wgs84-ecef-global-hessian-v1";

struct EllipsoidPatchTessellation
{
    std::vector<double> longitudesDegrees;
    std::vector<double> latitudesDegrees;
    std::vector<std::int64_t> stableVertexIds;
    HostMeshTopology topology;
    std::size_t longitudeSegmentCount = 0;
    std::size_t latitudeSegmentCount = 0;
    double longitudeSpanDegrees = 0.0;
    double conservativeChordErrorBoundMetres = 0.0;
};

struct EllipsoidPatchMetadata
{
    EllipsoidPatchRegion region;
    std::uint64_t stableIdNamespace = 0;
    std::size_t longitudeSegmentCount = 0;
    std::size_t latitudeSegmentCount = 0;
    double longitudeSpanDegrees = 0.0;
    double requestedChordErrorMetres = 0.0;
    double conservativeChordErrorBoundMetres = 0.0;
    double coordinateOperationErrorBudgetMetres =
        kEllipsoidPatchCoordinateBudgetMetres;
    double conservativeFloatReconstructionBoundMetres = 0.0;
};

// The WGS 84 geodetic-to-ECEF parameterization F(lambda, phi) has a global
// operator-norm Hessian bound below 16*a. Linear interpolation over a parameter
// triangle therefore differs from F by at most
//   8*a*(delta_lambda^2 + delta_phi^2).
// The implementation independently limits each angular step so the resulting
// conservative bound is no larger than the requested chord error.
EllipsoidPatchTessellation tessellateEllipsoidPatch(
    const EllipsoidPatchRegion& region,
    double maximumChordErrorMetres,
    std::uint64_t stableIdNamespace,
    std::size_t maximumVertices
);

std::array<double, 3> wgs84EllipsoidSurfacePoint(
    double longitudeDegrees,
    double latitudeDegrees
) noexcept;

void addEllipsoidPatchMetadata(
    pxr::VtDictionary& metadata,
    const EllipsoidPatchMetadata& patch
);

void verifyEllipsoidPatchMetadata(
    const pxr::UsdPrim& root,
    const EllipsoidPatchMetadata& patch
);

} // namespace cugeo_proj_usd::detail
