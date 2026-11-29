// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/InstancerPacking.h"

#include <pxr/usd/sdf/path.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr double kUnitQuaternionTolerance = 1.0e-5;

std::string prototypeIdentity(const PointInstancerPrototype& prototype)
{
    return prototype.assetPath + "\n" + prototype.primPath;
}

} // namespace

PreparedPointInstancerData preparePointInstancerData(
    const HostPointInstancerData& source,
    std::size_t instanceCount
)
{
    if (instanceCount == 0 ||
        instanceCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("point-instancer count must be in [1, INT_MAX]");
    }
    if (source.prototypes.empty() ||
        source.prototypes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument(
            "point instancer must contain between one and INT_MAX prototypes"
        );
    }
    if (source.prototypeIndices.size() != instanceCount)
    {
        throw std::invalid_argument(
            "point-instancer prototype-index count must match the instance count"
        );
    }
    if (!source.targetUsdOrientations.empty() &&
        source.targetUsdOrientations.size() != instanceCount)
    {
        throw std::invalid_argument(
            "point-instancer orientation count must match the instance count"
        );
    }
    if (!source.targetUsdScales.empty() && source.targetUsdScales.size() != instanceCount)
    {
        throw std::invalid_argument(
            "point-instancer scale count must match the instance count"
        );
    }

    PreparedPointInstancerData result;
    result.prototypes = source.prototypes;
    std::unordered_set<std::string> names;
    std::unordered_set<std::string> identities;
    names.reserve(source.prototypes.size());
    identities.reserve(source.prototypes.size());
    for (const PointInstancerPrototype& prototype : source.prototypes)
    {
        const pxr::SdfPath primPath(prototype.primPath);
        if (prototype.name.empty() || !pxr::SdfPath::IsValidIdentifier(prototype.name) ||
            !names.insert(prototype.name).second)
        {
            throw std::invalid_argument(
                "prototype names must be unique canonical USD identifiers"
            );
        }
        if (prototype.assetPath.empty() ||
            prototype.assetPath.find('\0') != std::string::npos)
        {
            throw std::invalid_argument("prototype asset paths must be nonempty");
        }
        if (!primPath.IsAbsolutePath() || !primPath.IsPrimPath() ||
            primPath.ContainsPrimVariantSelection())
        {
            throw std::invalid_argument(
                "prototype prim paths must be absolute variant-free prim paths"
            );
        }
        if (!identities.insert(prototypeIdentity(prototype)).second)
        {
            throw std::invalid_argument(
                "point-instancer prototype asset/prim identities must be unique"
            );
        }
    }

    result.prototypeIndices.reserve(instanceCount);
    for (const int index : source.prototypeIndices)
    {
        if (index < 0 || static_cast<std::size_t>(index) >= source.prototypes.size())
        {
            throw std::invalid_argument(
                "point-instancer prototype index is outside the prototype catalog"
            );
        }
        result.prototypeIndices.push_back(index);
    }

    result.orientations.reserve(source.targetUsdOrientations.size());
    for (const auto& orientation : source.targetUsdOrientations)
    {
        double squaredLength = 0.0;
        for (const float component : orientation)
        {
            if (!std::isfinite(component))
            {
                throw std::invalid_argument(
                    "point-instancer target-frame orientations must be finite"
                );
            }
            squaredLength += static_cast<double>(component) * component;
        }
        if (std::abs(std::sqrt(squaredLength) - 1.0) > kUnitQuaternionTolerance)
        {
            throw std::invalid_argument(
                "point-instancer target-frame orientations must be unit quaternions"
            );
        }
        result.orientations.emplace_back(
            orientation[0],
            pxr::GfVec3f(orientation[1], orientation[2], orientation[3])
        );
    }

    result.scales.reserve(source.targetUsdScales.size());
    for (const auto& scale : source.targetUsdScales)
    {
        if (!std::isfinite(scale[0]) || !std::isfinite(scale[1]) ||
            !std::isfinite(scale[2]) || scale[0] <= 0.0f || scale[1] <= 0.0f ||
            scale[2] <= 0.0f)
        {
            throw std::invalid_argument(
                "point-instancer scales must be positive finite target-frame values"
            );
        }
        result.scales.emplace_back(scale[0], scale[1], scale[2]);
    }
    return result;
}

} // namespace cugeo_proj_usd::detail
