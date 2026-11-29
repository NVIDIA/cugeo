// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>

namespace cugeo_proj_usd::detail
{

// Operation, representation and count facts of one published point tile, read
// from its cugeo_proj metadata. bounds holds the world minimum then maximum in
// metres; origin is the fp64 tile origin in metres.
struct TileRecord
{
    std::filesystem::path path;
    std::string defaultPrimName;
    std::string planExplain;
    std::string semanticFingerprint;
    std::string sourceCrs;
    std::string targetCrs;
    std::string adapterVersion;
    std::string cugeoProjVersion;
    std::size_t cugeoProjAbi = 0;
    std::string preparedExplain;
    std::string axisMapping;
    double targetXUnitToMetre = 0.0;
    double targetYUnitToMetre = 0.0;
    std::string heightPolicy;
    std::string invalidRowPolicy;
    std::string originPolicy;
    std::string geocentricLocalFramePolicy;
    std::string hostArrayStorage;
    bool idsAuthored = false;
    std::array<double, 3> origin{};
    double requestedQuantizationErrorMetres = 0.0;
    double observedHorizontalQuantizationErrorMetres = 0.0;
    double observedVerticalQuantizationErrorMetres = 0.0;
    std::size_t sourceCount = 0;
    std::size_t authoredCount = 0;
    std::size_t failedCount = 0;
    std::size_t droppedCount = 0;
    std::array<double, 6> bounds{};
};

// Opens the .usdc point tile at input and checks its cugeo_proj metadata against
// the stage, the fp64 local-to-world transform, the UsdGeomPoints child, its
// stable IDs, extent and reconstructed world bounds. path is absolute but not
// canonical. Throws std::invalid_argument when input is not an existing .usdc
// file and std::runtime_error for any missing, mistyped or contradictory fact.
TileRecord inspectTile(const std::string& input);

// Readers of a cugeo_proj metadata dictionary. Each throws std::runtime_error
// when name is missing or holds another type. metadataNonnegativeDouble also
// requires a finite value that is not negative, and positive when
// requirePositive is set; metadataCount requires a non-negative int64.
const pxr::VtValue& requiredMetadata(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
);
double metadataNonnegativeDouble(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path,
    bool requirePositive = false
);
std::string metadataString(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
);
std::size_t metadataCount(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
);

} // namespace cugeo_proj_usd::detail
