// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/AuthoringPublication.h"

#include "authoring/UsdAuthoringLock.h"
#include "publication/AtomicPublication.h"
#include "publication/FileComparison.h"

#include <cugeo/proj/proj.h>

#include <usdex/core/NameAlgo.h>
#include <usdex/core/StageAlgo.h>

#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <stdexcept>
#include <system_error>
#include <utility>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr FileComparisonDiagnostics kTileComparisonDiagnostics{
    "could not inspect temporary tile size: ",
    "could not inspect existing tile size: ",
    "could not open tile assets for exact reuse verification",
};

} // namespace

std::string authoringMetadata(AuthoredLayer layer)
{
    switch (layer)
    {
        case AuthoredLayer::tile:
            return std::string("cugeo-proj-usd/") + version() + " using cugeo-proj/" +
                cugeo_proj_version();
        case AuthoredLayer::assembly:
            return std::string("cugeo-proj-usd/") + version() + " point payload assembly";
    }
    throw std::invalid_argument("unknown authored layer");
}

bool isCanonicalPrimName(const std::string& name)
{
    const std::lock_guard<std::mutex> lock(usdAuthoringMutex());
    return usdex::core::getValidPrimName(name).GetString() == name;
}

pxr::UsdStageRefPtr createAuthoringStage(
    const std::filesystem::path& path,
    const pxr::TfToken& defaultPrimName,
    const std::string& authoringMetadata,
    const char* stageName
)
{
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        path.string(),
        defaultPrimName.GetString(),
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        authoringMetadata
    );
    if (!stage)
    {
        throw std::runtime_error(
            std::string("OpenUSD Exchange failed to create the ") + stageName
        );
    }
    return stage;
}

double elapsedMilliseconds(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
}

AuthoringPublication::AuthoringPublication(
    PointTileResult& result,
    const TilePublicationPolicy& policy,
    std::string assetName
)
    : result_(result),
      policy_(policy),
      assetName_(std::move(assetName)),
      queueStart_(timingStart()),
      authoringLock_(usdAuthoringMutex()),
      authoringStart_(startAuthoring()),
      finalPath_(std::filesystem::weakly_canonical(std::filesystem::absolute(result.outputPath))),
      temporary_(finalPath_)
{
    makeDurable([this]() {
        makePublishedFileDurable(temporary_.markerPath);
    });
    authoringMetadata_ = authoringMetadata(AuthoredLayer::tile);
}

const std::filesystem::path& AuthoringPublication::temporaryPath() const noexcept
{
    return temporary_.path;
}

pxr::UsdStageRefPtr AuthoringPublication::createStage(
    const pxr::TfToken& defaultPrimName,
    const char* stageName
) const
{
    return createAuthoringStage(temporary_.path, defaultPrimName, authoringMetadata_, stageName);
}

void AuthoringPublication::save(const pxr::UsdStageRefPtr& stage, const char* comment)
{
    if (policy_.collectTimings)
    {
        result_.timings.usdAuthoringMilliseconds = elapsedMilliseconds(authoringStart_);
    }
    const auto saveStart = timingStart();
    usdex::core::saveStage(stage, authoringMetadata_, comment);
    if (policy_.collectTimings)
    {
        result_.timings.usdcSaveMilliseconds = elapsedMilliseconds(saveStart);
    }
    publicationStart_ = timingStart();
    if (!errorMark_.IsClean())
    {
        throw std::runtime_error("OpenUSD reported an error while authoring the " + assetName_);
    }
}

void AuthoringPublication::requireCleanReopen()
{
    if (!errorMark_.IsClean())
    {
        throw std::runtime_error("OpenUSD reported an error while reopening the " + assetName_);
    }
    makeDurable([this]() {
        makeFileDataDurable(temporary_.path);
    });
}

bool AuthoringPublication::publish()
{
    const std::filesystem::path& finalPath = finalPath_;
    if (std::filesystem::exists(finalPath))
    {
        if (!std::filesystem::is_regular_file(finalPath))
        {
            throw std::runtime_error(assetName_ + " output became a non-regular file");
        }
        if (policy_.existingAssetPolicy == ExistingAssetPolicy::fail)
        {
            throw std::runtime_error(assetName_ + " output appeared before publication");
        }
        if (policy_.existingAssetPolicy == ExistingAssetPolicy::verifyAndReuse)
        {
            if (!filesEqual(temporary_.path, finalPath, kTileComparisonDiagnostics))
            {
                throw std::runtime_error(
                    "existing " + assetName_ +
                    " is not byte-for-byte identical to the requested export"
                );
            }
            if (!pxr::UsdStage::Open(finalPath.string()))
            {
                throw std::runtime_error(
                    "the verified existing " + assetName_ + " could not be reopened"
                );
            }
            makeDurable([&finalPath]() {
                makePublishedFileDurable(finalPath);
            });
            temporary_.published();
            makeDurable([&finalPath]() {
                makeDirectoryDurable(finalPath.parent_path());
            });
            result_.publicationDurable =
                policy_.durability == PublicationDurability::dataAndDirectory;
            if (policy_.collectTimings)
            {
                result_.timings.publicationMilliseconds = elapsedMilliseconds(publicationStart_);
            }
            return true;
        }
    }

    std::error_code publishError;
    if (policy_.existingAssetPolicy == ExistingAssetPolicy::replace)
    {
        std::filesystem::rename(temporary_.path, finalPath, publishError);
    }
    else
    {
        // A same-directory hard link provides no-clobber atomic publication:
        // either the complete USDC inode appears at finalPath or an existing
        // path wins. The temporary name is removed after the link succeeds.
        std::filesystem::create_hard_link(temporary_.path, finalPath, publishError);
    }
    if (publishError)
    {
        throw std::runtime_error(
            "could not atomically publish the " + assetName_ + ": " + publishError.message()
        );
    }
    makeDurable([&finalPath]() {
        makeDirectoryDurable(finalPath.parent_path());
    });
    temporary_.published();
    makeDurable([&finalPath]() {
        makeDirectoryDurable(finalPath.parent_path());
    });
    if (!pxr::UsdStage::Open(finalPath.string()))
    {
        throw std::runtime_error(
            "the atomically published " + assetName_ + " could not be reopened"
        );
    }
    if (policy_.collectTimings)
    {
        result_.timings.publicationMilliseconds = elapsedMilliseconds(publicationStart_);
    }
    result_.publicationDurable = policy_.durability == PublicationDurability::dataAndDirectory;
    return false;
}

std::chrono::steady_clock::time_point AuthoringPublication::timingStart() const
{
    return policy_.collectTimings ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
}

std::chrono::steady_clock::time_point AuthoringPublication::startAuthoring()
{
    if (policy_.collectTimings)
    {
        result_.timings.authoringQueueWaitMilliseconds = elapsedMilliseconds(queueStart_);
    }
    return timingStart();
}

void AuthoringPublication::makeDurable(const std::function<void()>& operation)
{
    if (policy_.durability != PublicationDurability::dataAndDirectory)
    {
        return;
    }
    const auto start = timingStart();
    operation();
    if (policy_.collectTimings)
    {
        result_.timings.durabilityMilliseconds += elapsedMilliseconds(start);
    }
}

} // namespace cugeo_proj_usd::detail
