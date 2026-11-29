// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geometry/InstancerPacking.h"

#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/pointInstancer.h>

#include <usdex/core/NameAlgo.h>

#include <string>
#include <vector>

namespace cugeo_proj_usd::detail
{

struct AuthoredPointInstancerGeometry
{
    pxr::UsdGeomPointInstancer instancer;
    pxr::VtVec3fArray localBounds;
    pxr::SdfPathVector prototypePaths;
};

AuthoredPointInstancerGeometry authorPointInstancerGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const PreparedPointInstancerData& data,
    const pxr::VtVec3fArray& positions,
    const pxr::VtInt64Array& stableInstanceIds,
    usdex::core::NameCache& names
);

void verifyPointInstancerGeometry(
    const pxr::UsdStagePtr& stage,
    const pxr::SdfPath& instancerPath,
    const PreparedPointInstancerData& data,
    const pxr::VtVec3fArray& positions,
    const pxr::VtInt64Array& stableInstanceIds,
    const pxr::SdfPathVector& prototypePaths
);

} // namespace cugeo_proj_usd::detail
