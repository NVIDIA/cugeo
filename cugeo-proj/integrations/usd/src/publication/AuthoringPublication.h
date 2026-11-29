// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/existing_asset_policy.h>
#include <cugeo_proj_usd/point_tile_exporter.h>
#include <cugeo_proj_usd/publication_durability.h>

#include "publication/TemporaryAsset.h"

#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/usd/stage.h>

#include <chrono>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>

namespace cugeo_proj_usd::detail
{

enum class AuthoredLayer
{
    tile,
    assembly,
};

// Creator string recorded in the layer metadata of every layer this adapter
// authors: "cugeo-proj-usd/<version> using cugeo-proj/<version>" for a tile
// and "cugeo-proj-usd/<version> point payload assembly" for an assembly root.
std::string authoringMetadata(AuthoredLayer layer);

// True when name is already the valid USD prim name OpenUSD Exchange derives
// from it. Takes the adapter OpenUSD authoring mutex.
bool isCanonicalPrimName(const std::string& name);

// Creates the Z-up metre stage at path with defaultPrimName as its default
// prim and authoringMetadata as its creator string; throws std::runtime_error
// naming stageName when OpenUSD Exchange fails.
pxr::UsdStageRefPtr createAuthoringStage(
    const std::filesystem::path& path,
    const pxr::TfToken& defaultPrimName,
    const std::string& authoringMetadata,
    const char* stageName
);

double elapsedMilliseconds(const std::chrono::steady_clock::time_point& start);

struct TilePublicationPolicy
{
    bool collectTimings = false;
    PublicationDurability durability = PublicationDurability::none;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
};

// Authors one tile layer at the temporary sibling of result.outputPath and
// publishes it there. Construction blocks on the adapter OpenUSD authoring
// mutex and holds it until destruction, reserves the temporary layer with its
// ownership marker, and starts a TfErrorMark. Destruction without a successful
// publish() removes the temporary layer and marker. assetName names the tile
// kind in diagnostics, for example "mesh tile". Durability flushes and stage
// timings are added to result.timings when collectTimings is set.
//
// Call order: createStage, author the layer, save, reopen and verify the
// temporary layer, requireCleanReopen, publish.
class AuthoringPublication
{
public:
    AuthoringPublication(
        PointTileResult& result,
        const TilePublicationPolicy& policy,
        std::string assetName
    );

    AuthoringPublication(const AuthoringPublication&) = delete;
    AuthoringPublication& operator=(const AuthoringPublication&) = delete;

    const std::filesystem::path& temporaryPath() const noexcept;

    // createAuthoringStage at the temporary path with the tile creator string.
    pxr::UsdStageRefPtr createStage(
        const pxr::TfToken& defaultPrimName,
        const char* stageName
    ) const;

    // Saves the stage with comment and throws if OpenUSD reported an error
    // since construction.
    void save(const pxr::UsdStageRefPtr& stage, const char* comment);

    // Throws if OpenUSD reported an error while the caller reopened the saved
    // layer, then flushes the temporary layer data under dataAndDirectory.
    void requireCleanReopen();

    // Publishes the temporary layer at result.outputPath under the existing
    // asset policy. Returns true when verifyAndReuse found a byte-identical
    // existing layer, which is kept. replace renames over the output; fail and
    // verifyAndReuse hard-link without clobbering. Sets
    // result.publicationDurable.
    bool publish();

private:
    std::chrono::steady_clock::time_point timingStart() const;
    std::chrono::steady_clock::time_point startAuthoring();
    void makeDurable(const std::function<void()>& operation);

    PointTileResult& result_;
    TilePublicationPolicy policy_;
    std::string assetName_;
    std::chrono::steady_clock::time_point queueStart_;
    std::lock_guard<std::mutex> authoringLock_;
    std::chrono::steady_clock::time_point authoringStart_;
    pxr::TfErrorMark errorMark_;
    std::filesystem::path finalPath_;
    TemporaryAsset temporary_;
    std::string authoringMetadata_;
    std::chrono::steady_clock::time_point publicationStart_;
};

} // namespace cugeo_proj_usd::detail
