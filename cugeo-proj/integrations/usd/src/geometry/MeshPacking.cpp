// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/MeshPacking.h"

#include <pxr/usd/usdGeom/tokens.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cugeo_proj_usd::detail
{
namespace
{

bool inUnitInterval(float value) noexcept
{
    return std::isfinite(value) && value >= 0.0f && value <= 1.0f;
}

pxr::TfToken normalInterpolationToken(MeshNormalInterpolation value)
{
    switch (value)
    {
        case MeshNormalInterpolation::uniform:
            return pxr::UsdGeomTokens->uniform;
        case MeshNormalInterpolation::vertex:
            return pxr::UsdGeomTokens->vertex;
        case MeshNormalInterpolation::faceVarying:
            return pxr::UsdGeomTokens->faceVarying;
    }
    throw std::invalid_argument("unknown mesh normal interpolation");
}

pxr::TfToken uvInterpolationToken(MeshUvInterpolation value)
{
    switch (value)
    {
        case MeshUvInterpolation::none:
            return pxr::TfToken();
        case MeshUvInterpolation::vertex:
            return pxr::UsdGeomTokens->vertex;
        case MeshUvInterpolation::faceVarying:
            return pxr::UsdGeomTokens->faceVarying;
    }
    throw std::invalid_argument("unknown mesh UV interpolation");
}

void reversePerFace(
    pxr::VtIntArray& indices,
    const pxr::VtIntArray& counts
)
{
    std::size_t offset = 0;
    for (const int count : counts)
    {
        std::reverse(indices.begin() + static_cast<std::ptrdiff_t>(offset),
                     indices.begin() + static_cast<std::ptrdiff_t>(offset + count));
        offset += static_cast<std::size_t>(count);
    }
}

void reverseFaceVarying(
    pxr::VtVec2fArray& values,
    const pxr::VtIntArray& counts
)
{
    std::size_t offset = 0;
    for (const int count : counts)
    {
        std::reverse(values.begin() + static_cast<std::ptrdiff_t>(offset),
                     values.begin() + static_cast<std::ptrdiff_t>(offset + count));
        offset += static_cast<std::size_t>(count);
    }
}

} // namespace

const char* meshNormalInterpolationName(MeshNormalInterpolation value) noexcept
{
    switch (value)
    {
        case MeshNormalInterpolation::uniform:
            return "uniform";
        case MeshNormalInterpolation::vertex:
            return "vertex";
        case MeshNormalInterpolation::faceVarying:
            return "faceVarying";
    }
    return "unknown";
}

const char* meshUvInterpolationName(MeshUvInterpolation value) noexcept
{
    switch (value)
    {
        case MeshUvInterpolation::none:
            return "none";
        case MeshUvInterpolation::vertex:
            return "vertex";
        case MeshUvInterpolation::faceVarying:
            return "faceVarying";
    }
    return "unknown";
}

PreparedMeshTopology prepareMeshTopology(
    const HostMeshTopology& source,
    std::size_t vertexCount
)
{
    if (vertexCount == 0 || vertexCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("mesh vertex count must be in [1, INT_MAX]");
    }
    if (source.faceVertexCounts.empty() || source.faceVertexIndices.empty())
    {
        throw std::invalid_argument("mesh topology must contain at least one face and face vertex");
    }
    if (source.sourceOrientation != MeshSourceOrientation::rightHanded &&
        source.sourceOrientation != MeshSourceOrientation::leftHanded)
    {
        throw std::invalid_argument("unknown mesh source orientation");
    }

    std::size_t expectedIndices = 0;
    for (std::size_t face = 0; face < source.faceVertexCounts.size(); ++face)
    {
        const int count = source.faceVertexCounts[face];
        if (count < 3)
        {
            throw std::invalid_argument(
                "mesh face " + std::to_string(face) + " has fewer than three vertices"
            );
        }
        if (expectedIndices > std::numeric_limits<std::size_t>::max() -
                static_cast<std::size_t>(count))
        {
            throw std::invalid_argument("mesh face-vertex count overflows size_t");
        }
        expectedIndices += static_cast<std::size_t>(count);
    }
    if (expectedIndices != source.faceVertexIndices.size())
    {
        throw std::invalid_argument("mesh face counts do not match the face-vertex index count");
    }

    std::vector<bool> referenced(vertexCount, false);
    std::size_t faceOffset = 0;
    for (std::size_t face = 0; face < source.faceVertexCounts.size(); ++face)
    {
        std::unordered_set<int> faceVertices;
        const int count = source.faceVertexCounts[face];
        for (int corner = 0; corner < count; ++corner)
        {
            const int index = source.faceVertexIndices[
                faceOffset + static_cast<std::size_t>(corner)
            ];
            if (index < 0 || static_cast<std::size_t>(index) >= vertexCount)
            {
                throw std::invalid_argument("mesh face-vertex index is outside the vertex array");
            }
            if (!faceVertices.insert(index).second)
            {
                throw std::invalid_argument(
                    "mesh face " + std::to_string(face) +
                    " references one vertex more than once"
                );
            }
            referenced[static_cast<std::size_t>(index)] = true;
        }
        faceOffset += static_cast<std::size_t>(count);
    }
    if (std::find(referenced.begin(), referenced.end(), false) != referenced.end())
    {
        throw std::invalid_argument("mesh contains a vertex that is not referenced by topology");
    }

    const std::size_t expectedUvs = source.uvInterpolation == MeshUvInterpolation::none
        ? 0
        : source.uvInterpolation == MeshUvInterpolation::vertex
            ? vertexCount
            : expectedIndices;
    if (source.textureCoordinates.size() != expectedUvs)
    {
        throw std::invalid_argument(
            "mesh UV count does not match its declared interpolation"
        );
    }

    PreparedMeshTopology result;
    result.faceVertexCounts.assign(
        source.faceVertexCounts.begin(), source.faceVertexCounts.end()
    );
    result.faceVertexIndices.assign(
        source.faceVertexIndices.begin(), source.faceVertexIndices.end()
    );
    result.normalInterpolation = normalInterpolationToken(source.normalInterpolation);
    result.uvInterpolation = uvInterpolationToken(source.uvInterpolation);
    result.textureCoordinates.reserve(source.textureCoordinates.size());
    for (const auto& uv : source.textureCoordinates)
    {
        if (!std::isfinite(uv[0]) || !std::isfinite(uv[1]))
        {
            throw std::invalid_argument("mesh texture coordinates must be finite");
        }
        result.textureCoordinates.emplace_back(uv[0], uv[1]);
    }

    if (!source.materialSubsets.empty())
    {
        std::vector<bool> assigned(source.faceVertexCounts.size(), false);
        std::unordered_set<std::string> names;
        result.subsetNames.reserve(source.materialSubsets.size());
        result.subsetFaceIndices.reserve(source.materialSubsets.size());
        result.subsetBaseColors.reserve(source.materialSubsets.size());
        result.subsetOpacities.reserve(source.materialSubsets.size());
        result.subsetRoughnesses.reserve(source.materialSubsets.size());
        result.subsetMetallics.reserve(source.materialSubsets.size());
        result.subsetMaterialSources.reserve(source.materialSubsets.size());
        result.subsetExternalMaterialAssetPaths.reserve(
            source.materialSubsets.size()
        );
        result.subsetExternalMaterialPrimPaths.reserve(
            source.materialSubsets.size()
        );
        for (const MeshFaceSubset& subset : source.materialSubsets)
        {
            if (subset.name.empty() || !pxr::SdfPath::IsValidIdentifier(subset.name) ||
                !names.insert(subset.name).second)
            {
                throw std::invalid_argument(
                    "mesh material subset names must be unique canonical USD identifiers"
                );
            }
            if (subset.faceIndices.empty())
            {
                throw std::invalid_argument("mesh material subsets may not be empty");
            }
            const bool inlineMaterial =
                subset.materialSource == MeshMaterialSource::inlineOpenPbr;
            const bool externalMaterial =
                subset.materialSource == MeshMaterialSource::externalReference;
            if (!inlineMaterial && !externalMaterial)
            {
                throw std::invalid_argument("unknown mesh material source");
            }
            if (inlineMaterial &&
                (!subset.externalMaterialAssetPath.empty() ||
                 !subset.externalMaterialPrimPath.empty()))
            {
                throw std::invalid_argument(
                    "inline mesh materials may not declare an external source"
                );
            }
            const pxr::SdfPath externalPrimPath(
                subset.externalMaterialPrimPath
            );
            if (externalMaterial &&
                (subset.externalMaterialAssetPath.empty() ||
                 subset.externalMaterialPrimPath.empty() ||
                 !externalPrimPath.IsAbsolutePath() ||
                 !externalPrimPath.IsPrimPath()))
            {
                throw std::invalid_argument(
                    "external mesh materials require an asset identifier and absolute prim path"
                );
            }
            if (inlineMaterial &&
                (!inUnitInterval(subset.baseColor[0]) ||
                 !inUnitInterval(subset.baseColor[1]) ||
                 !inUnitInterval(subset.baseColor[2]) ||
                 !inUnitInterval(subset.opacity) ||
                 !inUnitInterval(subset.roughness) ||
                 !inUnitInterval(subset.metallic)))
            {
                throw std::invalid_argument(
                    "mesh OpenPBR material inputs must be finite values in [0, 1]"
                );
            }
            pxr::VtIntArray faces;
            faces.reserve(subset.faceIndices.size());
            for (const int face : subset.faceIndices)
            {
                if (face < 0 || static_cast<std::size_t>(face) >= assigned.size() ||
                    assigned[static_cast<std::size_t>(face)])
                {
                    throw std::invalid_argument(
                        "mesh material subsets must be a disjoint face partition"
                    );
                }
                assigned[static_cast<std::size_t>(face)] = true;
                faces.push_back(face);
            }
            result.subsetNames.emplace_back(subset.name);
            result.subsetFaceIndices.push_back(std::move(faces));
            result.subsetBaseColors.emplace_back(
                subset.baseColor[0], subset.baseColor[1], subset.baseColor[2]
            );
            result.subsetOpacities.push_back(subset.opacity);
            result.subsetRoughnesses.push_back(subset.roughness);
            result.subsetMetallics.push_back(subset.metallic);
            result.subsetMaterialSources.push_back(subset.materialSource);
            result.subsetExternalMaterialAssetPaths.push_back(
                subset.externalMaterialAssetPath
            );
            result.subsetExternalMaterialPrimPaths.push_back(
                externalMaterial ? externalPrimPath : pxr::SdfPath{}
            );
        }
        if (std::find(assigned.begin(), assigned.end(), false) != assigned.end())
        {
            throw std::invalid_argument(
                "mesh material subsets must assign every face exactly once"
            );
        }
    }

    if (source.sourceOrientation == MeshSourceOrientation::leftHanded)
    {
        reversePerFace(result.faceVertexIndices, result.faceVertexCounts);
        if (source.uvInterpolation == MeshUvInterpolation::faceVarying)
        {
            reverseFaceVarying(result.textureCoordinates, result.faceVertexCounts);
        }
        result.windingReversed = true;
    }
    result.sourceFeatures = prepareFeatureMetadata(
        source.sourceFeatures,
        result.faceVertexCounts.size(),
        "mesh face"
    );
    return result;
}

} // namespace cugeo_proj_usd::detail
