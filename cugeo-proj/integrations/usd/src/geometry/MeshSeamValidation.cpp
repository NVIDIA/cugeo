// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/mesh_tile_exporter.h>

#include "authoring/UsdAuthoringLock.h"

#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cugeo_proj_usd
{
namespace
{

constexpr const char* kMeshMetadataSchema = "cugeo.proj.usd.mesh-metadata.v1";

const pxr::VtValue& requireMetadata(
    const pxr::VtDictionary& metadata,
    const char* name
)
{
    const auto value = metadata.find(name);
    if (value == metadata.end())
    {
        throw std::runtime_error(std::string("mesh seam metadata is missing ") + name);
    }
    return value->second;
}

std::string requireString(const pxr::VtDictionary& metadata, const char* name)
{
    const pxr::VtValue& value = requireMetadata(metadata, name);
    if (!value.IsHolding<std::string>())
    {
        throw std::runtime_error(std::string("mesh seam metadata member has wrong type: ") + name);
    }
    return value.UncheckedGet<std::string>();
}

} // namespace

MeshSeamValidationResult validateMeshTileSeams(
    const std::vector<std::string>& assetPaths
)
{
    if (assetPaths.size() < 2)
    {
        throw std::invalid_argument("mesh seam validation requires at least two assets");
    }
    const std::lock_guard<std::mutex> lock(detail::usdAuthoringMutex());

    MeshSeamValidationResult result;
    result.assetCount = assetPaths.size();
    std::unordered_map<std::int64_t, pxr::GfVec3f> positions;
    std::unordered_set<std::int64_t> sharedIds;
    bool haveOrigin = false;

    for (const std::string& assetPath : assetPaths)
    {
        if (assetPath.empty() || !std::filesystem::is_regular_file(assetPath))
        {
            throw std::invalid_argument("mesh seam asset path is not a regular file");
        }
        const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(assetPath);
        const pxr::UsdPrim root = stage ? stage->GetDefaultPrim() : pxr::UsdPrim();
        if (!root)
        {
            throw std::runtime_error("mesh seam asset has no valid default prim");
        }
        const pxr::VtValue metadataValue = root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
        if (!metadataValue.IsHolding<pxr::VtDictionary>())
        {
            throw std::runtime_error("mesh seam asset has no cugeo_proj metadata dictionary");
        }
        const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
        if (requireString(metadata, "schema") != kMeshMetadataSchema ||
            requireString(metadata, "seamPolicy") != "shared-explicit-origin-exact-local-point")
        {
            throw std::runtime_error("mesh seam asset does not declare the supported seam contract");
        }
        const std::string group = requireString(metadata, "seamGroup");
        if (group.empty())
        {
            throw std::runtime_error("mesh seam group may not be empty");
        }
        if (result.seamGroup.empty())
        {
            result.seamGroup = group;
        }
        else if (result.seamGroup != group)
        {
            throw std::runtime_error("mesh seam assets belong to different seam groups");
        }

        const pxr::GfVec3d origin = usdex::core::getLocalTransform(root).GetTranslation();
        const std::array<double, 3> originArray{ origin[0], origin[1], origin[2] };
        if (!haveOrigin)
        {
            result.commonOriginMetres = originArray;
            haveOrigin = true;
        }
        else if (result.commonOriginMetres != originArray)
        {
            throw std::runtime_error("mesh seam assets do not use an identical explicit origin");
        }

        pxr::UsdGeomMesh mesh;
        for (const pxr::UsdPrim& child : root.GetChildren())
        {
            const pxr::UsdGeomMesh candidate(child);
            if (candidate)
            {
                if (mesh)
                {
                    throw std::runtime_error("mesh seam asset has more than one direct mesh");
                }
                mesh = candidate;
            }
        }
        pxr::VtVec3fArray points;
        pxr::VtInt64Array ids;
        const pxr::UsdGeomPrimvar idPrimvar = mesh
            ? pxr::UsdGeomPrimvarsAPI(mesh.GetPrim()).GetPrimvar(
                  pxr::TfToken("cugeo_proj:sourceVertexId")
              )
            : pxr::UsdGeomPrimvar();
        if (!mesh || !mesh.GetPointsAttr().Get(&points) || !idPrimvar ||
            idPrimvar.GetInterpolation() != pxr::UsdGeomTokens->vertex ||
            !idPrimvar.Get(&ids) || points.size() != ids.size())
        {
            throw std::runtime_error("mesh seam asset lacks consistent points and stable IDs");
        }
        std::unordered_set<std::int64_t> idsInAsset;
        for (std::size_t index = 0; index < ids.size(); ++index)
        {
            if (!idsInAsset.insert(ids[index]).second)
            {
                throw std::runtime_error("mesh seam asset contains duplicate stable IDs");
            }
            const auto [position, inserted] = positions.emplace(ids[index], points[index]);
            if (!inserted)
            {
                if (position->second != points[index])
                {
                    throw std::runtime_error(
                        "shared stable mesh vertex ID has contradictory local positions"
                    );
                }
                sharedIds.insert(ids[index]);
            }
        }
    }
    if (sharedIds.empty())
    {
        throw std::runtime_error("mesh seam assets do not share any stable vertex IDs");
    }
    result.sharedVertexIdCount = sharedIds.size();
    return result;
}

} // namespace cugeo_proj_usd
