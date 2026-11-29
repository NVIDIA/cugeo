// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/MeshAuthoring.h"

#include <usdex/core/MeshAlgo.h>
#include <usdex/core/AssetStructure.h>
#include <usdex/core/MaterialAlgo.h>
#include <usdex/core/PrimvarData.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/sdf/reference.h>
#include <pxr/usd/usdGeom/pointBased.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/scope.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/tokens.h>
#include <pxr/usd/usdUtils/pipeline.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr double kExchangeNondegenerateVectorArea = 1.0e-14;
constexpr const char* kSourceFeatureIdName = "cugeo_proj:sourceFeatureId";

void requireNondegenerateFaces(
    const PreparedMeshTopology& topology,
    const pxr::VtVec3fArray& points
)
{
    std::size_t offset = 0;
    for (std::size_t face = 0; face < topology.faceVertexCounts.size(); ++face)
    {
        const int count = topology.faceVertexCounts[face];
        const pxr::GfVec3d first(points[topology.faceVertexIndices[offset]]);
        pxr::GfVec3d vectorArea(0.0);
        for (int corner = 1; corner < count - 1; ++corner)
        {
            const pxr::GfVec3d edgeA(
                pxr::GfVec3d(points[topology.faceVertexIndices[offset + corner]]) - first
            );
            const pxr::GfVec3d edgeB(
                pxr::GfVec3d(points[topology.faceVertexIndices[offset + corner + 1]]) - first
            );
            vectorArea += pxr::GfCross(edgeA, edgeB);
        }
        if (!(vectorArea.GetLength() > kExchangeNondegenerateVectorArea))
        {
            throw std::runtime_error(
                "mesh face " + std::to_string(face) +
                " is degenerate after local float32 representation"
            );
        }
        offset += static_cast<std::size_t>(count);
    }
}

} // namespace

AuthoredMeshGeometry authorMeshGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const PreparedMeshTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableVertexIds,
    usdex::core::NameCache& names
)
{
    if (!parent || points.empty() || stableVertexIds.size() != points.size())
    {
        throw std::invalid_argument(
            "mesh authoring requires a valid parent and one stable ID per vertex"
        );
    }
    std::unordered_set<std::int64_t> uniqueIds;
    uniqueIds.reserve(stableVertexIds.size());
    for (const std::int64_t id : stableVertexIds)
    {
        if (!uniqueIds.insert(id).second)
        {
            throw std::invalid_argument("mesh stable vertex IDs must be unique within a tile");
        }
    }

    requireNondegenerateFaces(topology, points);
    const usdex::core::Vec3fPrimvarData normals = usdex::core::computeMeshNormals(
        topology.faceVertexCounts,
        topology.faceVertexIndices,
        points,
        topology.normalInterpolation
    );
    if (!normals.isValid())
    {
        throw std::runtime_error("OpenUSD Exchange could not recompute mesh normals");
    }

    pxr::UsdGeomMesh mesh;
    if (topology.uvInterpolation.IsEmpty())
    {
        mesh = usdex::core::definePolyMesh(
            parent,
            name,
            topology.faceVertexCounts,
            topology.faceVertexIndices,
            points,
            normals
        );
    }
    else
    {
        const usdex::core::Vec2fPrimvarData uvs(
            topology.uvInterpolation, topology.textureCoordinates
        );
        if (!uvs.isValid())
        {
            throw std::runtime_error("mesh UV primvar is invalid after winding conversion");
        }
        mesh = usdex::core::definePolyMesh(
            parent,
            name,
            topology.faceVertexCounts,
            topology.faceVertexIndices,
            points,
            normals,
            uvs
        );
    }
    if (!mesh)
    {
        throw std::runtime_error("OpenUSD Exchange rejected the prepared polygon mesh");
    }

    const usdex::core::Int64PrimvarData idData(
        pxr::UsdGeomTokens->vertex, stableVertexIds
    );
    if (!idData.createPrimvar(mesh.GetPrim(), "cugeo_proj:sourceVertexId"))
    {
        throw std::runtime_error("failed to author stable mesh vertex IDs");
    }
    authorFeatureIdPrimvar(
        mesh.GetPrim(), topology.sourceFeatures, kSourceFeatureIdName, names
    );

    std::vector<pxr::SdfPath> materialPaths;
    std::vector<std::string> externalMaterialAssetPaths;
    std::vector<pxr::SdfPath> externalMaterialPrimPaths;
    if (!topology.subsetNames.empty())
    {
        const auto subsets = usdex::core::definePartitionedSubsets(
            mesh,
            topology.subsetNames,
            topology.subsetFaceIndices
        );
        if (subsets.size() != topology.subsetNames.size())
        {
            throw std::runtime_error("failed to author the complete mesh material partition");
        }

        const pxr::TfToken looksName = names.getPrimName(
            parent, pxr::UsdUtilsGetMaterialsScopeName().GetString()
        );
        const pxr::UsdGeomScope looks = usdex::core::defineScope(
            parent, looksName.GetString()
        );
        if (!looks)
        {
            throw std::runtime_error("failed to author the mesh material scope");
        }

        std::vector<pxr::UsdShadeMaterial> materials;
        materials.reserve(topology.subsetNames.size());
        materialPaths.reserve(topology.subsetNames.size());
        externalMaterialAssetPaths.reserve(topology.subsetNames.size());
        externalMaterialPrimPaths.reserve(topology.subsetNames.size());
        for (std::size_t index = 0; index < topology.subsetNames.size(); ++index)
        {
            const pxr::TfToken materialName = names.getPrimName(
                looks.GetPrim(), topology.subsetNames[index].GetString()
            );
            pxr::UsdShadeMaterial material;
            if (topology.subsetMaterialSources[index] ==
                MeshMaterialSource::inlineOpenPbr)
            {
                material = usdex::core::definePbrMaterial(
                    looks.GetPrim(),
                    materialName.GetString(),
                    topology.subsetBaseColors[index],
                    topology.subsetOpacities[index],
                    topology.subsetRoughnesses[index],
                    topology.subsetMetallics[index]
                );
                externalMaterialAssetPaths.emplace_back();
                externalMaterialPrimPaths.emplace_back();
            }
            else
            {
                const pxr::UsdPrim reference = usdex::core::defineReference(
                    looks.GetPrim(),
                    materialName.GetString(),
                    topology.subsetExternalMaterialAssetPaths[index],
                    topology.subsetExternalMaterialPrimPaths[index]
                );
                material = pxr::UsdShadeMaterial(reference);
                if (material)
                {
                    const pxr::SdfPrimSpecHandle spec =
                        parent.GetStage()->GetRootLayer()->GetPrimAtPath(
                            material.GetPath()
                        );
                    const pxr::SdfReferenceVector references = spec
                        ? spec->GetReferenceList().GetAddedOrExplicitItems()
                        : pxr::SdfReferenceVector{};
                    if (references.size() != 1)
                    {
                        throw std::runtime_error(
                            "external mesh material did not author exactly one reference"
                        );
                    }
                    externalMaterialAssetPaths.push_back(
                        references.front().GetAssetPath()
                    );
                    externalMaterialPrimPaths.push_back(
                        references.front().GetPrimPath()
                    );
                }
            }
            if (!material)
            {
                throw std::runtime_error(
                    "failed to author or reference a mesh material"
                );
            }
            materialPaths.push_back(material.GetPath());
            materials.push_back(material);
        }
        if (!usdex::core::bindMaterialSubsets(subsets, materials))
        {
            throw std::runtime_error("failed to bind materials to the mesh face partition");
        }
    }

    pxr::VtVec3fArray expectedBounds;
    if (!pxr::UsdGeomPointBased::ComputeExtent(points, &expectedBounds) ||
        expectedBounds.size() != 2)
    {
        throw std::runtime_error("could not compute the final local mesh extent");
    }
    pxr::VtVec3fArray authoredBounds;
    if (!mesh.GetExtentAttr().Get(&authoredBounds) || authoredBounds != expectedBounds)
    {
        throw std::runtime_error("OpenUSD Exchange authored an unexpected mesh extent");
    }
    pxr::TfToken orientation;
    pxr::TfToken subdivision;
    if (!mesh.GetOrientationAttr().Get(&orientation) ||
        orientation != pxr::UsdGeomTokens->rightHanded ||
        !mesh.GetSubdivisionSchemeAttr().Get(&subdivision) ||
        subdivision != pxr::UsdGeomTokens->none)
    {
        throw std::runtime_error("mesh orientation or subdivision contract was not authored");
    }
    return AuthoredMeshGeometry{
        mesh,
        std::move(authoredBounds),
        std::move(materialPaths),
        std::move(externalMaterialAssetPaths),
        std::move(externalMaterialPrimPaths)
    };
}

void verifyMeshGeometry(
    const pxr::UsdStagePtr& stage,
    const pxr::SdfPath& meshPath,
    const PreparedMeshTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableVertexIds,
    const AuthoredMeshGeometry& authored
)
{
    if (!stage)
    {
        throw std::runtime_error("persisted mesh stage could not be reopened");
    }
    const pxr::UsdGeomMesh mesh(stage->GetPrimAtPath(meshPath));
    if (!mesh)
    {
        throw std::runtime_error("persisted mesh prim is missing or has the wrong type");
    }
    pxr::VtIntArray counts;
    pxr::VtIntArray indices;
    pxr::VtVec3fArray reopenedPoints;
    pxr::VtVec3fArray extent;
    if (!mesh.GetFaceVertexCountsAttr().Get(&counts) ||
        !mesh.GetFaceVertexIndicesAttr().Get(&indices) ||
        !mesh.GetPointsAttr().Get(&reopenedPoints) ||
        !mesh.GetExtentAttr().Get(&extent) ||
        counts != topology.faceVertexCounts ||
        indices != topology.faceVertexIndices ||
        reopenedPoints != points)
    {
        throw std::runtime_error("persisted mesh topology, points, or extent are inconsistent");
    }
    pxr::VtVec3fArray expectedExtent;
    if (!pxr::UsdGeomPointBased::ComputeExtent(points, &expectedExtent) ||
        extent != expectedExtent)
    {
        throw std::runtime_error("persisted mesh extent does not match its final points");
    }

    const pxr::UsdGeomPrimvarsAPI primvars(mesh.GetPrim());
    pxr::VtInt64Array ids;
    const pxr::UsdGeomPrimvar idPrimvar = primvars.GetPrimvar(
        pxr::TfToken("cugeo_proj:sourceVertexId")
    );
    if (!idPrimvar || idPrimvar.GetInterpolation() != pxr::UsdGeomTokens->vertex ||
        !idPrimvar.Get(&ids) || ids != stableVertexIds)
    {
        throw std::runtime_error("persisted mesh stable vertex IDs are inconsistent");
    }
    verifyFeatureIdPrimvar(
        mesh.GetPrim(), topology.sourceFeatures, kSourceFeatureIdName
    );

    const pxr::UsdGeomPrimvar normalPrimvar = primvars.GetPrimvar(pxr::UsdGeomTokens->normals);
    pxr::VtVec3fArray normals;
    if (!normalPrimvar || normalPrimvar.GetInterpolation() != topology.normalInterpolation ||
        !normalPrimvar.Get(&normals) || normals.empty())
    {
        throw std::runtime_error("persisted mesh recomputed normals are inconsistent");
    }

    const pxr::TfToken uvName = pxr::UsdUtilsGetPrimaryUVSetName();
    const pxr::UsdGeomPrimvar uvPrimvar = primvars.GetPrimvar(uvName);
    if (topology.uvInterpolation.IsEmpty())
    {
        if (uvPrimvar && uvPrimvar.HasAuthoredValue())
        {
            throw std::runtime_error("persisted mesh unexpectedly contains primary UV data");
        }
    }
    else
    {
        pxr::VtVec2fArray uvs;
        if (!uvPrimvar || uvPrimvar.GetInterpolation() != topology.uvInterpolation ||
            !uvPrimvar.Get(&uvs) || uvs != topology.textureCoordinates)
        {
            throw std::runtime_error("persisted mesh primary UV data are inconsistent");
        }
    }

    const std::vector<pxr::UsdGeomSubset> subsets =
        pxr::UsdGeomSubset::GetAllGeomSubsets(mesh);
    if (subsets.size() != topology.subsetNames.size())
    {
        throw std::runtime_error("persisted mesh material subset count is inconsistent");
    }
    if (authored.materialPaths.size() != topology.subsetNames.size() ||
        authored.externalMaterialAssetPaths.size() != topology.subsetNames.size() ||
        authored.externalMaterialPrimPaths.size() != topology.subsetNames.size())
    {
        throw std::runtime_error("persisted mesh material definition count is inconsistent");
    }
    if (!topology.subsetNames.empty())
    {
        std::string reason;
        if (pxr::UsdGeomSubset::GetFamilyType(
                mesh, pxr::UsdShadeTokens->materialBind
            ) != pxr::UsdGeomTokens->partition ||
            !pxr::UsdGeomSubset::ValidateFamily(
                mesh,
                pxr::UsdGeomTokens->face,
                pxr::UsdShadeTokens->materialBind,
                &reason
            ))
        {
            throw std::runtime_error(
                "persisted mesh materialBind family is not a valid face partition: " +
                reason
            );
        }
    }
    for (const pxr::UsdGeomSubset& subset : subsets)
    {
        const auto expected = std::find(
            topology.subsetNames.begin(),
            topology.subsetNames.end(),
            subset.GetPrim().GetName()
        );
        pxr::VtIntArray faces;
        pxr::TfToken elementType;
        pxr::TfToken familyName;
        if (expected == topology.subsetNames.end() ||
            !subset.GetIndicesAttr().Get(&faces) ||
            !subset.GetElementTypeAttr().Get(&elementType) ||
            !subset.GetFamilyNameAttr().Get(&familyName) ||
            elementType != pxr::UsdGeomTokens->face ||
            familyName != pxr::UsdShadeTokens->materialBind ||
            faces != topology.subsetFaceIndices[static_cast<std::size_t>(
                expected - topology.subsetNames.begin()
            )])
        {
            throw std::runtime_error("persisted mesh material subset is inconsistent");
        }

        const std::size_t index = static_cast<std::size_t>(
            expected - topology.subsetNames.begin()
        );
        const pxr::UsdShadeMaterialBindingAPI binding(subset.GetPrim());
        const pxr::UsdShadeMaterial material = binding.ComputeBoundMaterial();
        if (!binding || !material ||
            material.GetPath() != authored.materialPaths[index] ||
            !usdex::core::computeEffectivePreviewSurfaceShader(material) ||
            !usdex::core::computeEffectiveMtlxSurfaceShader(material))
        {
            throw std::runtime_error(
                "persisted mesh subset does not resolve its expected dual-context material"
            );
        }
        if (topology.subsetMaterialSources[index] ==
            MeshMaterialSource::inlineOpenPbr)
        {
            pxr::GfVec3f color;
            float opacity = 0.0f;
            float roughness = 0.0f;
            float metallic = 0.0f;
            if (!authored.externalMaterialAssetPaths[index].empty() ||
                !authored.externalMaterialPrimPaths[index].IsEmpty() ||
                !material.GetInput(pxr::TfToken("color")).Get(&color) ||
                !material.GetInput(pxr::TfToken("opacity")).Get(&opacity) ||
                !material.GetInput(pxr::TfToken("roughness")).Get(&roughness) ||
                !material.GetInput(pxr::TfToken("metallic")).Get(&metallic) ||
                color != topology.subsetBaseColors[index] ||
                opacity != topology.subsetOpacities[index] ||
                roughness != topology.subsetRoughnesses[index] ||
                metallic != topology.subsetMetallics[index])
            {
                throw std::runtime_error(
                    "persisted mesh material inputs do not match the requested appearance"
                );
            }
        }
        else
        {
            const pxr::SdfPrimSpecHandle spec =
                stage->GetRootLayer()->GetPrimAtPath(material.GetPath());
            const pxr::SdfReferenceVector references = spec
                ? spec->GetReferenceList().GetAddedOrExplicitItems()
                : pxr::SdfReferenceVector{};
            if (references.size() != 1 ||
                references.front().GetAssetPath() !=
                    authored.externalMaterialAssetPaths[index] ||
                references.front().GetPrimPath() !=
                    authored.externalMaterialPrimPaths[index])
            {
                throw std::runtime_error(
                    "persisted external material reference changed"
                );
            }
        }
    }
}

const char* meshMaterialModelName(
    const PreparedMeshTopology& topology
) noexcept
{
    const std::size_t externalCount = static_cast<std::size_t>(std::count(
        topology.subsetMaterialSources.begin(),
        topology.subsetMaterialSources.end(),
        MeshMaterialSource::externalReference
    ));
    if (topology.subsetNames.empty())
    {
        return "none";
    }
    if (externalCount == 0)
    {
        return "inline-openpbr-with-preview-fallback";
    }
    if (externalCount == topology.subsetNames.size())
    {
        return "external-library-reference";
    }
    return "mixed-inline-and-external-library";
}

void addMeshMaterialMetadata(
    pxr::VtDictionary& metadata,
    const PreparedMeshTopology& topology,
    const AuthoredMeshGeometry& authored
)
{
    if (authored.materialPaths.size() != topology.subsetNames.size() ||
        authored.externalMaterialAssetPaths.size() != topology.subsetNames.size() ||
        authored.externalMaterialPrimPaths.size() != topology.subsetNames.size())
    {
        throw std::logic_error(
            "mesh material metadata requires one source record per subset"
        );
    }
    metadata["materialSubsetCount"] = pxr::VtValue(
        static_cast<std::int64_t>(topology.subsetNames.size())
    );
    metadata["materialSubsetPolicy"] = pxr::VtValue(
        topology.subsetNames.empty()
            ? std::string("none")
            : std::string("complete-materialBind-face-partition")
    );
    metadata["materialBindingCount"] = pxr::VtValue(
        static_cast<std::int64_t>(authored.materialPaths.size())
    );
    metadata["materialModel"] = pxr::VtValue(
        std::string(meshMaterialModelName(topology))
    );
    metadata["materialBindingPolicy"] = pxr::VtValue(
        authored.materialPaths.empty()
            ? std::string("none")
            : std::string("direct-all-purpose-per-subset")
    );
    metadata["materialScopePath"] = pxr::VtValue(
        authored.materialPaths.empty()
            ? std::string()
            : authored.materialPaths.front().GetParentPath().GetString()
    );

    pxr::VtStringArray externalAssetPaths;
    pxr::VtStringArray externalPrimPaths;
    externalAssetPaths.reserve(authored.externalMaterialAssetPaths.size());
    externalPrimPaths.reserve(authored.externalMaterialPrimPaths.size());
    for (std::size_t index = 0;
         index < authored.externalMaterialAssetPaths.size();
         ++index)
    {
        const bool hasAsset = !authored.externalMaterialAssetPaths[index].empty();
        const bool hasPrim = !authored.externalMaterialPrimPaths[index].IsEmpty();
        if (hasAsset != hasPrim)
        {
            throw std::logic_error(
                "mesh external material metadata source is incomplete"
            );
        }
        if (hasAsset)
        {
            externalAssetPaths.push_back(
                authored.externalMaterialAssetPaths[index]
            );
            externalPrimPaths.push_back(
                authored.externalMaterialPrimPaths[index].GetString()
            );
        }
    }
    metadata["externalMaterialReferenceCount"] = pxr::VtValue(
        static_cast<std::int64_t>(externalAssetPaths.size())
    );
    metadata["externalMaterialAssetPaths"] = pxr::VtValue(externalAssetPaths);
    metadata["externalMaterialPrimPaths"] = pxr::VtValue(externalPrimPaths);
}

} // namespace cugeo_proj_usd::detail
