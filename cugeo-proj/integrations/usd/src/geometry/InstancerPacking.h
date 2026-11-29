// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/point_instancer_tile_exporter.h>

#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/vt/array.h>

#include <cstddef>
#include <vector>

namespace cugeo_proj_usd::detail
{

struct PreparedPointInstancerData
{
    std::vector<PointInstancerPrototype> prototypes;
    pxr::VtIntArray prototypeIndices;
    pxr::VtQuatfArray orientations;
    pxr::VtVec3fArray scales;
};

PreparedPointInstancerData preparePointInstancerData(
    const HostPointInstancerData& source,
    std::size_t instanceCount
);

} // namespace cugeo_proj_usd::detail
