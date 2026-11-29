// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "authoring/MetadataAuthoring.h"

#include <cugeo_proj_usd/mesh_tile_exporter.h>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>

#include <cstddef>
#include <string>
#include <vector>

namespace cugeo_proj_usd::detail
{

struct PreparedMeshTopology
{
    pxr::VtIntArray faceVertexCounts;
    pxr::VtIntArray faceVertexIndices;
    pxr::TfToken normalInterpolation;
    pxr::TfToken uvInterpolation;
    pxr::VtVec2fArray textureCoordinates;
    std::vector<pxr::TfToken> subsetNames;
    std::vector<pxr::VtIntArray> subsetFaceIndices;
    std::vector<pxr::GfVec3f> subsetBaseColors;
    std::vector<float> subsetOpacities;
    std::vector<float> subsetRoughnesses;
    std::vector<float> subsetMetallics;
    std::vector<MeshMaterialSource> subsetMaterialSources;
    std::vector<std::string> subsetExternalMaterialAssetPaths;
    std::vector<pxr::SdfPath> subsetExternalMaterialPrimPaths;
    PreparedFeatureMetadata sourceFeatures;
    bool windingReversed = false;
};

PreparedMeshTopology prepareMeshTopology(
    const HostMeshTopology& source,
    std::size_t vertexCount
);

const char* meshNormalInterpolationName(MeshNormalInterpolation value) noexcept;
const char* meshUvInterpolationName(MeshUvInterpolation value) noexcept;

} // namespace cugeo_proj_usd::detail
