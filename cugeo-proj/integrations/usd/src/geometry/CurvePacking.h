// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "authoring/MetadataAuthoring.h"

#include <cugeo_proj_usd/curve_tile_exporter.h>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>

#include <cstddef>

namespace cugeo_proj_usd::detail
{

struct PreparedCurveTopology
{
    pxr::VtIntArray curveVertexCounts;
    pxr::TfToken type;
    pxr::TfToken basis;
    pxr::TfToken wrap;
    pxr::TfToken widthsInterpolation;
    pxr::VtFloatArray widthsMetres;
    pxr::TfToken ribbonNormalsInterpolation;
    pxr::VtVec3fArray ribbonNormals;
    PreparedFeatureMetadata sourceFeatures;
};

PreparedCurveTopology prepareCurveTopology(
    const HostCurveTopology& source,
    std::size_t controlPointCount
);

const char* curveTypeName(CurveType value) noexcept;
const char* curveBasisName(CurveBasis value) noexcept;
const char* curveWrapName(CurveWrap value) noexcept;
const char* curvePrimvarInterpolationName(CurvePrimvarInterpolation value) noexcept;

} // namespace cugeo_proj_usd::detail
