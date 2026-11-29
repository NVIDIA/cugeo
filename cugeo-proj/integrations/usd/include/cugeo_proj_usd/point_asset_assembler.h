// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/existing_asset_policy.h>
#include <cugeo_proj_usd/publication_durability.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace cugeo_proj_usd
{

enum class PointTileScheme
{
    externalPayloads,
    packagedPayloads,
};

struct PointAssetOptions
{
    std::string outputPath;
    std::string defaultPrimName = "World";
    std::string sourceLabel;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
    PointTileScheme tileScheme = PointTileScheme::externalPayloads;
    PublicationDurability publicationDurability = PublicationDurability::none;
};

struct PointAssetResult
{
    std::string outputPath;
    std::size_t tileCount = 0;
    std::size_t sourceCount = 0;
    std::size_t authoredCount = 0;
    std::size_t failedCount = 0;
    std::size_t droppedCount = 0;
    std::array<double, 6> worldBoundsMetres{};
    std::string semanticFingerprint;
    std::string sourceCrs;
    std::string targetCrs;
    std::string cugeoProjVersion;
    std::size_t cugeoProjAbi = 0;
    std::string preparedExplain;
    std::string axisMapping;
    double targetXUnitToMetre = 0.0;
    double targetYUnitToMetre = 0.0;
    std::string heightPolicy;
    std::string invalidRowPolicy;
    std::string geocentricLocalFramePolicy;
    std::string hostArrayStorage;
    double requestedQuantizationErrorMetres = 0.0;
    double observedHorizontalQuantizationErrorMetres = 0.0;
    double observedVerticalQuantizationErrorMetres = 0.0;
    bool reusedExisting = false;
    bool rootPublicationDurable = false;
};

struct PointPackageOptions
{
    std::string outputDirectory;
    std::string rootFileName = "root.usdc";
    std::string defaultPrimName = "World";
    std::string sourceLabel;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
    PublicationDurability publicationDurability = PublicationDurability::none;
};

struct PointPackageResult
{
    std::string outputDirectory;
    std::string rootPath;
    PointAssetResult assembly;
    bool reusedExisting = false;
    bool packagePublicationDurable = false;
};

// Inspect compatible cugeo-proj point-tile assets and author a lightweight root
// assembly containing relative payload arcs. Tiles remain independently
// loadable. Existing output behavior is explicit: fail, reopen and verify for
// deterministic resume, or replace atomically. A new root is written beside
// its final path and published by rename only after it can be reopened from
// disk with payloads unloaded. `dataAndDirectory` durability flushes the root
// before publication and the parent directory before successful return.
PointAssetResult assemblePointTiles(
    const PointAssetOptions& options,
    const std::vector<std::string>& tilePaths
);

// Copy already-validated tile assets into deterministic package-relative names,
// author their root assembly inside a sibling temporary directory, reopen the
// complete composition, and publish the whole directory with one rename.
// Existing packages may fail closed or be byte-for-byte verified and reused.
// Replacing a nonempty directory is rejected because it is not one atomic
// filesystem operation. `dataAndDirectory` durability covers the copied tile
// files, root, package directories, ownership marker, and published parent
// entry.
PointPackageResult publishPointTilePackage(
    const PointPackageOptions& options,
    const std::vector<std::string>& tilePaths
);

// Remove only the exact deterministic temporary directory whose ownership
// marker names outputDirectory. Call this under application-level exclusion
// after an interrupted publisher; it never removes a published package.
bool cleanupPointTilePackageTemporary(const std::string& outputDirectory);

} // namespace cugeo_proj_usd
