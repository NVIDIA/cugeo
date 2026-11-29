// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/InstancerAuthoring.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/usd/sdf/reference.h>
#include <pxr/usd/usd/references.h>
#include <pxr/usd/usdGeom/boundable.h>
#include <pxr/usd/usdGeom/scope.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformable.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace cugeo_proj_usd::detail
{
namespace
{

void verifyOptionalArrays(
    const pxr::UsdGeomPointInstancer& instancer,
    const PreparedPointInstancerData& data
)
{
    pxr::VtQuatfArray orientations;
    if (data.orientations.empty())
    {
        if (instancer.GetOrientationsfAttr().HasAuthoredValue() ||
            instancer.GetOrientationsAttr().HasAuthoredValue())
        {
            throw std::runtime_error(
                "persisted point instancer unexpectedly contains orientations"
            );
        }
    }
    else if (!instancer.GetOrientationsfAttr().Get(&orientations) ||
             orientations != data.orientations ||
             instancer.GetOrientationsAttr().HasAuthoredValue())
    {
        throw std::runtime_error(
            "persisted point-instancer orientations are inconsistent"
        );
    }

    pxr::VtVec3fArray scales;
    if (data.scales.empty())
    {
        if (instancer.GetScalesAttr().HasAuthoredValue())
        {
            throw std::runtime_error(
                "persisted point instancer unexpectedly contains scales"
            );
        }
    }
    else if (!instancer.GetScalesAttr().Get(&scales) || scales != data.scales)
    {
        throw std::runtime_error("persisted point-instancer scales are inconsistent");
    }
}

pxr::VtVec3fArray computeAndValidateExtent(
    const pxr::UsdGeomPointInstancer& instancer
)
{
    pxr::VtVec3fArray extent;
    if (!instancer.ComputeExtentAtTime(
            &extent, pxr::UsdTimeCode::Default(), pxr::UsdTimeCode::Default()
        ) || extent.size() != 2)
    {
        throw std::runtime_error(
            "OpenUSD could not compute the prototype-aware point-instancer extent"
        );
    }
    for (const pxr::GfVec3f& bound : extent)
    {
        if (!std::isfinite(bound[0]) || !std::isfinite(bound[1]) ||
            !std::isfinite(bound[2]))
        {
            throw std::runtime_error(
                "point-instancer extent contains a non-finite component"
            );
        }
    }
    return extent;
}

} // namespace

AuthoredPointInstancerGeometry authorPointInstancerGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const PreparedPointInstancerData& data,
    const pxr::VtVec3fArray& positions,
    const pxr::VtInt64Array& stableInstanceIds,
    usdex::core::NameCache& names
)
{
    if (!parent || positions.empty() || stableInstanceIds.size() != positions.size() ||
        data.prototypeIndices.size() != positions.size())
    {
        throw std::invalid_argument(
            "point-instancer authoring requires a valid parent and one index/ID per position"
        );
    }
    std::unordered_set<std::int64_t> uniqueIds;
    uniqueIds.reserve(stableInstanceIds.size());
    for (const std::int64_t id : stableInstanceIds)
    {
        if (!uniqueIds.insert(id).second)
        {
            throw std::invalid_argument(
                "point-instancer stable IDs must be unique within a tile"
            );
        }
    }

    const pxr::SdfPath instancerPath = parent.GetPath().AppendChild(pxr::TfToken(name));
    const pxr::UsdGeomPointInstancer instancer = pxr::UsdGeomPointInstancer::Define(
        parent.GetStage(), instancerPath
    );
    if (!instancer || !instancer.CreateProtoIndicesAttr().Set(data.prototypeIndices) ||
        !instancer.CreatePositionsAttr().Set(positions) ||
        !instancer.CreateIdsAttr().Set(stableInstanceIds))
    {
        throw std::runtime_error("failed to define required PointInstancer data");
    }
    if ((!data.orientations.empty() &&
         !instancer.CreateOrientationsfAttr().Set(data.orientations)) ||
        (!data.scales.empty() && !instancer.CreateScalesAttr().Set(data.scales)))
    {
        throw std::runtime_error("failed to author optional PointInstancer transforms");
    }

    const pxr::TfToken prototypesName = names.getPrimName(
        instancer.GetPrim(), "Prototypes"
    );
    const pxr::UsdGeomScope prototypes = usdex::core::defineScope(
        instancer.GetPrim(), prototypesName.GetString()
    );
    if (!prototypes)
    {
        throw std::runtime_error("failed to define the PointInstancer prototype scope");
    }

    pxr::SdfPathVector prototypePaths;
    prototypePaths.reserve(data.prototypes.size());
    for (const PointInstancerPrototype& source : data.prototypes)
    {
        const pxr::TfToken prototypeName = names.getPrimName(
            prototypes.GetPrim(), source.name
        );
        if (prototypeName.GetString() != source.name)
        {
            throw std::runtime_error(
                "prepared PointInstancer prototype name was unavailable"
            );
        }
        const pxr::UsdGeomXform prototype = usdex::core::defineXform(
            prototypes.GetPrim(), prototypeName.GetString()
        );
        if (!prototype || !prototype.GetPrim().GetReferences().AddReference(
                pxr::SdfReference(source.assetPath, pxr::SdfPath(source.primPath))
            ))
        {
            throw std::runtime_error("failed to compose a PointInstancer prototype");
        }
        if (prototype.GetPrim().GetPrimStack().size() < 2)
        {
            throw std::runtime_error(
                "PointInstancer prototype reference did not resolve to a composed prim"
            );
        }
        prototypePaths.push_back(prototype.GetPath());
    }
    if (!instancer.CreatePrototypesRel().SetTargets(prototypePaths))
    {
        throw std::runtime_error("failed to author PointInstancer prototype targets");
    }

    pxr::VtVec3fArray extent = computeAndValidateExtent(instancer);
    if (!instancer.CreateExtentAttr().Set(extent))
    {
        throw std::runtime_error("failed to author the PointInstancer extent");
    }
    pxr::VtVec3fArray pluginExtent;
    if (!pxr::UsdGeomBoundable::ComputeExtentFromPlugins(
            instancer, pxr::UsdTimeCode::Default(), &pluginExtent
        ) || pluginExtent != extent)
    {
        throw std::runtime_error(
            "authored PointInstancer extent does not match OpenUSD computation"
        );
    }
    return AuthoredPointInstancerGeometry{
        instancer, std::move(extent), std::move(prototypePaths)
    };
}

void verifyPointInstancerGeometry(
    const pxr::UsdStagePtr& stage,
    const pxr::SdfPath& instancerPath,
    const PreparedPointInstancerData& data,
    const pxr::VtVec3fArray& positions,
    const pxr::VtInt64Array& stableInstanceIds,
    const pxr::SdfPathVector& prototypePaths
)
{
    if (!stage)
    {
        throw std::runtime_error("persisted PointInstancer stage could not be reopened");
    }
    const pxr::UsdGeomPointInstancer instancer(stage->GetPrimAtPath(instancerPath));
    if (!instancer)
    {
        throw std::runtime_error(
            "persisted PointInstancer prim is missing or has the wrong type"
        );
    }

    pxr::VtIntArray prototypeIndices;
    pxr::VtVec3fArray reopenedPositions;
    pxr::VtInt64Array ids;
    pxr::VtVec3fArray extent;
    pxr::SdfPathVector targets;
    if (!instancer.GetProtoIndicesAttr().Get(&prototypeIndices) ||
        !instancer.GetPositionsAttr().Get(&reopenedPositions) ||
        !instancer.GetIdsAttr().Get(&ids) || !instancer.GetExtentAttr().Get(&extent) ||
        !instancer.GetPrototypesRel().GetTargets(&targets) ||
        prototypeIndices != data.prototypeIndices || reopenedPositions != positions ||
        ids != stableInstanceIds || targets != prototypePaths)
    {
        throw std::runtime_error(
            "persisted PointInstancer required data is inconsistent"
        );
    }
    verifyOptionalArrays(instancer, data);

    for (const pxr::SdfPath& path : prototypePaths)
    {
        const pxr::UsdPrim prototype = stage->GetPrimAtPath(path);
        if (!prototype || prototype.GetPrimStack().size() < 2 ||
            !pxr::UsdGeomXformable(prototype))
        {
            throw std::runtime_error(
                "persisted PointInstancer prototype reference is unresolved or not Xformable"
            );
        }
    }

    const pxr::VtVec3fArray computedExtent = computeAndValidateExtent(instancer);
    pxr::VtVec3fArray pluginExtent;
    if (computedExtent != extent ||
        !pxr::UsdGeomBoundable::ComputeExtentFromPlugins(
            instancer, pxr::UsdTimeCode::Default(), &pluginExtent
        ) || pluginExtent != extent)
    {
        throw std::runtime_error(
            "persisted PointInstancer extent does not match its prototypes and transforms"
        );
    }
}

} // namespace cugeo_proj_usd::detail
