// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pxr/base/vt/array.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usdGeom/points.h>

#include <usdex/core/NameAlgo.h>

#include <string>

namespace cugeo_proj_usd::detail
{

struct AuthoredPointGeometry
{
    pxr::UsdGeomPoints points;
    pxr::VtVec3fArray localBounds;
};

AuthoredPointGeometry authorPointGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const pxr::VtVec3fArray& positions,
    const pxr::VtInt64Array& stableIds,
    bool idsAuthored,
    usdex::core::NameCache& names
);

} // namespace cugeo_proj_usd::detail
