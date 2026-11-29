// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>

namespace cugeo_proj_usd
{

// This controls only the local representation of an already-computed
// EPSG:4978 position. It does not select or declare another CRS.
enum class GeocentricLocalFramePolicy
{
    ecefAxes,
    eastNorthUp,
};

struct Wgs84EnuAnchor
{
    double longitudeDegrees = 0.0;
    double latitudeDegrees = 0.0;
    double ellipsoidalHeightMetres = 0.0;
};

struct Wgs84EnuFrame
{
    Wgs84EnuAnchor anchor;
    std::array<double, 3> ecefOriginMetres{};
    // Three row vectors expressed in ECEF: East, North, and Up. OpenUSD uses
    // row-vector transforms, so these are also rows 0..2 of the local-to-ECEF
    // GfMatrix4d; ecefOriginMetres is row 3's translation.
    std::array<double, 9> localAxisEcefRows{};
};

// Construct an orthonormal WGS 84 ellipsoidal East/North/Up representation.
// Throws std::invalid_argument for a non-finite or non-canonical anchor and
// std::overflow_error if its ECEF origin cannot be represented as fp64.
Wgs84EnuFrame makeWgs84EnuFrame(const Wgs84EnuAnchor& anchor);

} // namespace cugeo_proj_usd
