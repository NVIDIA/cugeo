// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cugeo_proj_usd
{

// Opaque source feature identity and tags. The adapter preserves the strings;
// it does not parse OSM/PBF, interpret tags, derive styling, or assign height.
struct SourceFeature
{
    std::int64_t id = 0;
    std::map<std::string, std::string> tags;
};

// elementFeatureIds is uniform over the geometry's logical elements: one ID
// per mesh face or BasisCurves curve. Catalog entries must be strictly ordered
// by ID and exactly cover the IDs used by the elements. Empty vectors disable
// source-feature metadata as a unit.
struct HostFeatureMetadata
{
    std::vector<std::int64_t> elementFeatureIds;
    std::vector<SourceFeature> catalog;
};

} // namespace cugeo_proj_usd
