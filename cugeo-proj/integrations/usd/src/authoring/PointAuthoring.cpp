// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/PointAuthoring.h"

#include <usdex/core/PointsAlgo.h>

#include <stdexcept>
#include <utility>

namespace cugeo_proj_usd::detail
{

AuthoredPointGeometry authorPointGeometry(
    const pxr::UsdPrim& parent,
    const std::string& name,
    const pxr::VtVec3fArray& positions,
    const pxr::VtInt64Array& stableIds,
    bool idsAuthored,
    usdex::core::NameCache& names
)
{
    if (!parent || positions.empty() ||
        (idsAuthored && stableIds.size() != positions.size()) ||
        (!idsAuthored && !stableIds.empty()))
    {
        throw std::invalid_argument(
            "point authoring requires a valid parent and optional one-to-one stable IDs"
        );
    }
    const pxr::TfToken pointName = names.getPrimName(parent, name);
    const pxr::UsdGeomPoints pointCloud = idsAuthored
        ? usdex::core::definePointCloud(parent, pointName.GetString(), positions, stableIds)
        : usdex::core::definePointCloud(parent, pointName.GetString(), positions);
    if (!pointCloud)
    {
        throw std::runtime_error("OpenUSD Exchange rejected the packed point cloud");
    }
    pxr::VtVec3fArray localBounds;
    if (!pointCloud.GetExtentAttr().Get(&localBounds) || localBounds.size() != 2)
    {
        throw std::runtime_error("OpenUSD Exchange did not author the point-cloud extent");
    }
    return { pointCloud, std::move(localBounds) };
}

} // namespace cugeo_proj_usd::detail
