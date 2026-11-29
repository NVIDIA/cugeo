// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/CurvePacking.h"

#include <pxr/base/gf/vec3d.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr double kUnitNormalTolerance = 1.0e-4;

pxr::TfToken typeToken(CurveType value)
{
    switch (value)
    {
        case CurveType::linear:
            return pxr::UsdGeomTokens->linear;
        case CurveType::cubic:
            return pxr::UsdGeomTokens->cubic;
    }
    throw std::invalid_argument("unknown curve type");
}

pxr::TfToken basisToken(CurveBasis value)
{
    switch (value)
    {
        case CurveBasis::none:
            return {};
        case CurveBasis::bezier:
            return pxr::UsdGeomTokens->bezier;
        case CurveBasis::bspline:
            return pxr::UsdGeomTokens->bspline;
        case CurveBasis::catmullRom:
            return pxr::UsdGeomTokens->catmullRom;
    }
    throw std::invalid_argument("unknown curve basis");
}

pxr::TfToken wrapToken(CurveWrap value)
{
    switch (value)
    {
        case CurveWrap::nonperiodic:
            return pxr::UsdGeomTokens->nonperiodic;
        case CurveWrap::periodic:
            return pxr::UsdGeomTokens->periodic;
        case CurveWrap::pinned:
            return pxr::UsdGeomTokens->pinned;
    }
    throw std::invalid_argument("unknown curve wrap");
}

pxr::TfToken interpolationToken(CurvePrimvarInterpolation value)
{
    switch (value)
    {
        case CurvePrimvarInterpolation::constant:
            return pxr::UsdGeomTokens->constant;
        case CurvePrimvarInterpolation::uniform:
            return pxr::UsdGeomTokens->uniform;
        case CurvePrimvarInterpolation::varying:
            return pxr::UsdGeomTokens->varying;
        case CurvePrimvarInterpolation::vertex:
            return pxr::UsdGeomTokens->vertex;
    }
    throw std::invalid_argument("unknown curve primvar interpolation");
}

std::size_t checkedAdd(std::size_t left, std::size_t right, const char* message)
{
    if (left > std::numeric_limits<std::size_t>::max() - right)
    {
        throw std::invalid_argument(message);
    }
    return left + right;
}

std::size_t varyingCount(const PreparedCurveTopology& topology)
{
    if (topology.type == pxr::UsdGeomTokens->linear)
    {
        std::size_t total = 0;
        for (const int count : topology.curveVertexCounts)
        {
            total = checkedAdd(
                total, static_cast<std::size_t>(count),
                "curve varying primvar count overflows size_t"
            );
        }
        return total;
    }

    const std::size_t step = topology.basis == pxr::UsdGeomTokens->bezier ? 3 : 1;
    std::size_t total = 0;
    for (const int countValue : topology.curveVertexCounts)
    {
        const std::size_t count = static_cast<std::size_t>(countValue);
        const std::size_t values = topology.wrap == pxr::UsdGeomTokens->periodic
            ? count / step
            : (count - 4) / step + 2;
        total = checkedAdd(total, values, "curve varying primvar count overflows size_t");
    }
    return total;
}

std::size_t expectedPrimvarCount(
    const PreparedCurveTopology& topology,
    const pxr::TfToken& interpolation,
    std::size_t controlPointCount
)
{
    if (interpolation == pxr::UsdGeomTokens->constant)
    {
        return 1;
    }
    if (interpolation == pxr::UsdGeomTokens->uniform)
    {
        return topology.curveVertexCounts.size();
    }
    if (interpolation == pxr::UsdGeomTokens->varying)
    {
        return varyingCount(topology);
    }
    if (interpolation == pxr::UsdGeomTokens->vertex)
    {
        return controlPointCount;
    }
    throw std::invalid_argument("unknown curve primvar interpolation token");
}

void validatePrimvarInterpolation(
    const PreparedCurveTopology& topology,
    const pxr::TfToken& interpolation,
    bool normals
)
{
    if (normals && interpolation == pxr::UsdGeomTokens->constant)
    {
        throw std::invalid_argument("constant curve ribbon normals are not supported");
    }
    if (topology.wrap == pxr::UsdGeomTokens->pinned &&
        interpolation == pxr::UsdGeomTokens->varying)
    {
        throw std::invalid_argument(
            "varying primvars on pinned curves are not supported by this OpenUSD runtime"
        );
    }
}

void validateCurveCount(
    int count,
    std::size_t curve,
    const pxr::TfToken& type,
    const pxr::TfToken& basis,
    const pxr::TfToken& wrap
)
{
    bool valid = false;
    if (type == pxr::UsdGeomTokens->linear)
    {
        valid = wrap == pxr::UsdGeomTokens->nonperiodic ? count >= 2 : count >= 3;
    }
    else if (basis == pxr::UsdGeomTokens->bezier)
    {
        valid = wrap == pxr::UsdGeomTokens->nonperiodic
            ? count >= 4 && (count - 4) % 3 == 0
            : count >= 6 && count % 3 == 0;
    }
    else if (wrap == pxr::UsdGeomTokens->nonperiodic)
    {
        valid = count >= 4;
    }
    else if (wrap == pxr::UsdGeomTokens->periodic)
    {
        valid = count >= 3;
    }
    else
    {
        valid = count >= 2;
    }
    if (!valid)
    {
        throw std::invalid_argument(
            "curve " + std::to_string(curve) +
            " has an invalid control-point count for its type, basis, and wrap"
        );
    }
}

} // namespace

const char* curveTypeName(CurveType value) noexcept
{
    switch (value)
    {
        case CurveType::linear:
            return "linear";
        case CurveType::cubic:
            return "cubic";
    }
    return "unknown";
}

const char* curveBasisName(CurveBasis value) noexcept
{
    switch (value)
    {
        case CurveBasis::none:
            return "none";
        case CurveBasis::bezier:
            return "bezier";
        case CurveBasis::bspline:
            return "bspline";
        case CurveBasis::catmullRom:
            return "catmullRom";
    }
    return "unknown";
}

const char* curveWrapName(CurveWrap value) noexcept
{
    switch (value)
    {
        case CurveWrap::nonperiodic:
            return "nonperiodic";
        case CurveWrap::periodic:
            return "periodic";
        case CurveWrap::pinned:
            return "pinned";
    }
    return "unknown";
}

const char* curvePrimvarInterpolationName(CurvePrimvarInterpolation value) noexcept
{
    switch (value)
    {
        case CurvePrimvarInterpolation::constant:
            return "constant";
        case CurvePrimvarInterpolation::uniform:
            return "uniform";
        case CurvePrimvarInterpolation::varying:
            return "varying";
        case CurvePrimvarInterpolation::vertex:
            return "vertex";
    }
    return "unknown";
}

PreparedCurveTopology prepareCurveTopology(
    const HostCurveTopology& source,
    std::size_t controlPointCount
)
{
    if (controlPointCount == 0 ||
        controlPointCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("curve control-point count must be in [1, INT_MAX]");
    }
    if (source.curveVertexCounts.empty())
    {
        throw std::invalid_argument("curve topology must contain at least one curve");
    }

    PreparedCurveTopology result;
    result.type = typeToken(source.type);
    result.basis = basisToken(source.basis);
    result.wrap = wrapToken(source.wrap);
    const pxr::TfToken requestedWidthsInterpolation = interpolationToken(
        source.widths.interpolation
    );
    const pxr::TfToken requestedNormalsInterpolation = interpolationToken(
        source.ribbonNormals.interpolation
    );

    if (result.type == pxr::UsdGeomTokens->linear)
    {
        if (!result.basis.IsEmpty() || result.wrap == pxr::UsdGeomTokens->pinned)
        {
            throw std::invalid_argument(
                "linear curves require basis none and nonperiodic or periodic wrap"
            );
        }
    }
    else
    {
        if (result.basis.IsEmpty())
        {
            throw std::invalid_argument("cubic curves require an explicit basis");
        }
        if (result.basis == pxr::UsdGeomTokens->bezier &&
            result.wrap == pxr::UsdGeomTokens->pinned)
        {
            throw std::invalid_argument("pinned Bezier curves are not supported");
        }
    }

    std::size_t total = 0;
    result.curveVertexCounts.reserve(source.curveVertexCounts.size());
    for (std::size_t curve = 0; curve < source.curveVertexCounts.size(); ++curve)
    {
        const int count = source.curveVertexCounts[curve];
        validateCurveCount(count, curve, result.type, result.basis, result.wrap);
        total = checkedAdd(
            total, static_cast<std::size_t>(count),
            "curve control-point count overflows size_t"
        );
        result.curveVertexCounts.push_back(count);
    }
    if (total != controlPointCount)
    {
        throw std::invalid_argument(
            "curve vertex counts do not match the control-point count"
        );
    }

    if (!source.widths.metres.empty())
    {
        validatePrimvarInterpolation(result, requestedWidthsInterpolation, false);
        if (source.widths.metres.size() != expectedPrimvarCount(
                result, requestedWidthsInterpolation, controlPointCount
            ))
        {
            throw std::invalid_argument(
                "curve width count does not match its declared interpolation"
            );
        }
        result.widthsInterpolation = requestedWidthsInterpolation;
        result.widthsMetres.reserve(source.widths.metres.size());
        for (const float width : source.widths.metres)
        {
            if (!std::isfinite(width) || width < 0.0f)
            {
                throw std::invalid_argument(
                    "curve widths must be finite nonnegative metre values"
                );
            }
            result.widthsMetres.push_back(width);
        }
    }

    if (!source.ribbonNormals.targetUsdNormals.empty())
    {
        validatePrimvarInterpolation(result, requestedNormalsInterpolation, true);
        if (source.ribbonNormals.targetUsdNormals.size() != expectedPrimvarCount(
                result, requestedNormalsInterpolation, controlPointCount
            ))
        {
            throw std::invalid_argument(
                "curve ribbon-normal count does not match its declared interpolation"
            );
        }
        result.ribbonNormalsInterpolation = requestedNormalsInterpolation;
        result.ribbonNormals.reserve(source.ribbonNormals.targetUsdNormals.size());
        for (const auto& normal : source.ribbonNormals.targetUsdNormals)
        {
            if (!std::isfinite(normal[0]) || !std::isfinite(normal[1]) ||
                !std::isfinite(normal[2]))
            {
                throw std::invalid_argument("curve ribbon normals must be finite");
            }
            const pxr::GfVec3d value(normal[0], normal[1], normal[2]);
            if (std::abs(value.GetLength() - 1.0) > kUnitNormalTolerance)
            {
                throw std::invalid_argument(
                    "curve ribbon normals must be unit vectors in target USD space"
                );
            }
            result.ribbonNormals.emplace_back(normal[0], normal[1], normal[2]);
        }
    }
    result.sourceFeatures = prepareFeatureMetadata(
        source.sourceFeatures,
        result.curveVertexCounts.size(),
        "curve"
    );
    return result;
}

} // namespace cugeo_proj_usd::detail
