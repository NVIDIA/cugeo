// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/CurveAuthoring.h"

#include <usdex/core/CurvesAlgo.h>
#include <usdex/core/PrimvarData.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/usd/usdGeom/boundable.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr const char* kStableControlPointIdName = "cugeo_proj:sourceControlPointId";
constexpr const char* kSourceFeatureIdName = "cugeo_proj:sourceFeatureId";

void verifyPrimvar(
    const pxr::UsdGeomPrimvarsAPI& primvars,
    const pxr::TfToken& name,
    const pxr::TfToken& interpolation,
    const pxr::VtFloatArray& expected
)
{
    const pxr::UsdGeomPrimvar primvar = primvars.GetPrimvar(name);
    if (expected.empty())
    {
        if (primvar && primvar.HasAuthoredValue())
        {
            throw std::runtime_error("persisted curves unexpectedly contain widths");
        }
        return;
    }
    pxr::VtFloatArray values;
    if (!primvar || primvar.GetInterpolation() != interpolation ||
        !primvar.Get(&values) || values != expected)
    {
        throw std::runtime_error("persisted curve widths are inconsistent");
    }
}

void verifyPrimvar(
    const pxr::UsdGeomPrimvarsAPI& primvars,
    const pxr::TfToken& name,
    const pxr::TfToken& interpolation,
    const pxr::VtVec3fArray& expected
)
{
    const pxr::UsdGeomPrimvar primvar = primvars.GetPrimvar(name);
    if (expected.empty())
    {
        if (primvar && primvar.HasAuthoredValue())
        {
            throw std::runtime_error("persisted curves unexpectedly contain ribbon normals");
        }
        return;
    }
    pxr::VtVec3fArray values;
    if (!primvar || primvar.GetInterpolation() != interpolation ||
        !primvar.Get(&values) || values != expected)
    {
        throw std::runtime_error("persisted curve ribbon normals are inconsistent");
    }
}

} // namespace

AuthoredCurveGeometry authorCurveGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const PreparedCurveTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableControlPointIds,
    usdex::core::NameCache& names
)
{
    if (!parent || points.empty() || stableControlPointIds.size() != points.size())
    {
        throw std::invalid_argument(
            "curve authoring requires a valid parent and one stable ID per control point"
        );
    }
    std::unordered_set<std::int64_t> uniqueIds;
    uniqueIds.reserve(stableControlPointIds.size());
    for (const std::int64_t id : stableControlPointIds)
    {
        if (!uniqueIds.insert(id).second)
        {
            throw std::invalid_argument(
                "curve stable control-point IDs must be unique within a tile"
            );
        }
    }

    std::optional<const usdex::core::FloatPrimvarData> widths;
    if (!topology.widthsMetres.empty())
    {
        widths.emplace(topology.widthsInterpolation, topology.widthsMetres);
        if (!widths->isValid())
        {
            throw std::runtime_error("prepared curve widths are invalid");
        }
    }
    std::optional<const usdex::core::Vec3fPrimvarData> normals;
    if (!topology.ribbonNormals.empty())
    {
        normals.emplace(topology.ribbonNormalsInterpolation, topology.ribbonNormals);
        if (!normals->isValid())
        {
            throw std::runtime_error("prepared curve ribbon normals are invalid");
        }
    }

    const pxr::UsdGeomBasisCurves curves = topology.type == pxr::UsdGeomTokens->linear
        ? usdex::core::defineLinearBasisCurves(
            parent, name, topology.curveVertexCounts, points, topology.wrap,
            widths, normals
        )
        : usdex::core::defineCubicBasisCurves(
            parent, name, topology.curveVertexCounts, points, topology.basis,
            topology.wrap, widths, normals
        );
    if (!curves)
    {
        throw std::runtime_error("OpenUSD Exchange rejected the prepared basis curves");
    }

    const pxr::TfToken idName = names.getPropertyName(
        curves.GetPrim(), kStableControlPointIdName
    );
    if (idName != pxr::TfToken(kStableControlPointIdName))
    {
        throw std::runtime_error("stable curve control-point ID property name was unavailable");
    }
    const usdex::core::Int64PrimvarData idData(
        pxr::UsdGeomTokens->vertex, stableControlPointIds
    );
    if (!idData.createPrimvar(curves.GetPrim(), idName.GetString()))
    {
        throw std::runtime_error("failed to author stable curve control-point IDs");
    }
    authorFeatureIdPrimvar(
        curves.GetPrim(), topology.sourceFeatures, kSourceFeatureIdName, names
    );

    pxr::VtVec3fArray localBounds;
    pxr::VtVec3fArray computedBounds;
    if (!curves.GetExtentAttr().Get(&localBounds) || localBounds.size() != 2 ||
        !pxr::UsdGeomBoundable::ComputeExtentFromPlugins(
            curves, pxr::UsdTimeCode::Default(), &computedBounds
        ) || computedBounds != localBounds)
    {
        throw std::runtime_error(
            "OpenUSD Exchange authored an unexpected curve extent"
        );
    }
    return AuthoredCurveGeometry{ curves, std::move(localBounds) };
}

void verifyCurveGeometry(
    const pxr::UsdStagePtr& stage,
    const pxr::SdfPath& curvePath,
    const PreparedCurveTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableControlPointIds
)
{
    if (!stage)
    {
        throw std::runtime_error("persisted curve stage could not be reopened");
    }
    const pxr::UsdGeomBasisCurves curves(stage->GetPrimAtPath(curvePath));
    if (!curves)
    {
        throw std::runtime_error("persisted curve prim is missing or has the wrong type");
    }

    pxr::VtIntArray counts;
    pxr::VtVec3fArray reopenedPoints;
    pxr::VtVec3fArray extent;
    pxr::TfToken type;
    pxr::TfToken wrap;
    if (!curves.GetCurveVertexCountsAttr().Get(&counts) ||
        !curves.GetPointsAttr().Get(&reopenedPoints) ||
        !curves.GetExtentAttr().Get(&extent) ||
        !curves.GetTypeAttr().Get(&type) || !curves.GetWrapAttr().Get(&wrap) ||
        counts != topology.curveVertexCounts || reopenedPoints != points ||
        type != topology.type || wrap != topology.wrap)
    {
        throw std::runtime_error(
            "persisted curve topology, points, or extent are inconsistent"
        );
    }
    pxr::TfToken basis;
    if (topology.type == pxr::UsdGeomTokens->linear)
    {
        if (curves.GetBasisAttr().HasAuthoredValue())
        {
            throw std::runtime_error("persisted linear curves unexpectedly author a basis");
        }
    }
    else if (!curves.GetBasisAttr().Get(&basis) || basis != topology.basis)
    {
        throw std::runtime_error("persisted cubic curve basis is inconsistent");
    }

    pxr::VtVec3fArray computedExtent;
    if (!pxr::UsdGeomBoundable::ComputeExtentFromPlugins(
            curves, pxr::UsdTimeCode::Default(), &computedExtent
        ) || computedExtent != extent)
    {
        throw std::runtime_error(
            "persisted curve extent does not match its points and widths"
        );
    }

    const pxr::UsdGeomPrimvarsAPI primvars(curves.GetPrim());
    verifyPrimvar(
        primvars, pxr::UsdGeomTokens->widths,
        topology.widthsInterpolation, topology.widthsMetres
    );
    verifyPrimvar(
        primvars, pxr::UsdGeomTokens->normals,
        topology.ribbonNormalsInterpolation, topology.ribbonNormals
    );
    pxr::VtInt64Array ids;
    const pxr::UsdGeomPrimvar idPrimvar = primvars.GetPrimvar(
        pxr::TfToken(kStableControlPointIdName)
    );
    if (!idPrimvar || idPrimvar.GetInterpolation() != pxr::UsdGeomTokens->vertex ||
        !idPrimvar.Get(&ids) || ids != stableControlPointIds)
    {
        throw std::runtime_error(
            "persisted curve stable control-point IDs are inconsistent"
        );
    }
    verifyFeatureIdPrimvar(
        curves.GetPrim(), topology.sourceFeatures, kSourceFeatureIdName
    );
    if (!topology.ribbonNormals.empty())
    {
        pxr::TfToken orientation;
        if (!curves.GetOrientationAttr().Get(&orientation) ||
            orientation != pxr::UsdGeomTokens->rightHanded)
        {
            throw std::runtime_error(
                "persisted ribbon curves do not declare right-handed orientation"
            );
        }
    }
}

} // namespace cugeo_proj_usd::detail
