// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geometry/MeshPacking.h"

#include <cugeo_proj_usd/mesh_tile_exporter.h>

#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/sdf/path.h>

#include <usdex/core/NameAlgo.h>

#include <cstddef>
#include <string>
#include <vector>

namespace cugeo_proj_usd::detail
{

struct AuthoredMeshGeometry
{
    pxr::UsdGeomMesh mesh;
    pxr::VtVec3fArray localBounds;
    std::vector<pxr::SdfPath> materialPaths;
    std::vector<std::string> externalMaterialAssetPaths;
    std::vector<pxr::SdfPath> externalMaterialPrimPaths;
};

AuthoredMeshGeometry authorMeshGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const PreparedMeshTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableVertexIds,
    usdex::core::NameCache& names
);

void verifyMeshGeometry(
    const pxr::UsdStagePtr& stage,
    const pxr::SdfPath& meshPath,
    const PreparedMeshTopology& topology,
    const pxr::VtVec3fArray& points,
    const pxr::VtInt64Array& stableVertexIds,
    const AuthoredMeshGeometry& authored
);

const char* meshMaterialModelName(
    const PreparedMeshTopology& topology
) noexcept;

void addMeshMaterialMetadata(
    pxr::VtDictionary& metadata,
    const PreparedMeshTopology& topology,
    const AuthoredMeshGeometry& authored
);

} // namespace cugeo_proj_usd::detail
