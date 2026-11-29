// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geometry/CurvePacking.h"

#include <cugeo_proj_usd/curve_tile_exporter.h>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/basisCurves.h>

#include <usdex/core/NameAlgo.h>

#include <cstddef>
#include <string>

namespace cugeo_proj_usd::detail
{

struct AuthoredCurveGeometry
{
    pxr::UsdGeomBasisCurves curves;
    pxr::VtVec3fArray localBounds;
};

AuthoredCurveGeometry authorCurveGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const PreparedCurveTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableControlPointIds,
    usdex::core::NameCache& names
);

void verifyCurveGeometry(
    const pxr::UsdStagePtr& stage,
    const pxr::SdfPath& curvePath,
    const PreparedCurveTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableControlPointIds
);

} // namespace cugeo_proj_usd::detail
