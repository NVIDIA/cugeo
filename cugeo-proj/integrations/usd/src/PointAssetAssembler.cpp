// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/point_asset_assembler.h>
#include <cugeo_proj_usd/point_tile_exporter.h>

#include "TileMetadataValidation.h"
#include "authoring/UsdAuthoringLock.h"
#include "publication/AtomicPublication.h"
#include "publication/AuthoringPublication.h"
#include "publication/TemporaryAsset.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/kind/registry.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/payload.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/usd/modelAPI.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xform.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <unistd.h>
#endif

namespace cugeo_proj_usd
{
namespace
{

constexpr const char* kRootMetadataSchema = "cugeo.proj.usd.root-metadata.v1";

std::atomic<std::uint64_t> gRootTemporaryCounter{ 0 };

void addCount(std::size_t value, std::size_t& total)
{
    if (value > std::numeric_limits<std::size_t>::max() - total)
    {
        throw std::overflow_error("point asset aggregate count overflow");
    }
    total += value;
}

std::int64_t metadataCount(std::size_t value)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
    {
        throw std::overflow_error("point asset count cannot be represented as USD int64 metadata");
    }
    return static_cast<std::int64_t>(value);
}

std::filesystem::path temporaryRoot(const std::filesystem::path& output)
{
#if defined(__unix__)
    const auto process = static_cast<unsigned long long>(::getpid());
#else
    const auto process = 0ULL;
#endif
    for (unsigned int attempt = 0; attempt < 100; ++attempt)
    {
        const auto sequence = gRootTemporaryCounter.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path candidate = output.parent_path() /
            ("." + output.stem().string() + ".cugeo-proj-root-tmp-" +
             std::to_string(process) + "-" + std::to_string(sequence) + ".usdc");
        if (!std::filesystem::exists(candidate))
        {
            return candidate;
        }
    }
    throw std::runtime_error("could not reserve a temporary root asset path");
}

void requireExactString(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::string& expected,
    const std::filesystem::path& path
)
{
    if (detail::metadataString(metadata, name, path) != expected)
    {
        throw std::runtime_error("existing root metadata '" + name + "' does not match resume input");
    }
}

void requireExactCount(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    std::size_t expected,
    const std::filesystem::path& path
)
{
    if (detail::metadataCount(metadata, name, path) != expected)
    {
        throw std::runtime_error("existing root metadata '" + name + "' does not match resume input");
    }
}

void requireExactDouble(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    double expected,
    const std::filesystem::path& path,
    bool requirePositive = false
)
{
    if (detail::metadataNonnegativeDouble(metadata, name, path, requirePositive) != expected)
    {
        throw std::runtime_error("existing root metadata '" + name + "' does not match resume input");
    }
}

const char* tileSchemeName(PointTileScheme scheme)
{
    return scheme == PointTileScheme::externalPayloads ? "external-payloads"
                                                        : "packaged-payloads";
}

void verifyExistingRoot(
    const std::filesystem::path& finalPath,
    const PointAssetOptions& options,
    const PointAssetResult& expected,
    const std::vector<detail::TileRecord>& tiles
)
{
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(
        finalPath.string(), pxr::UsdStage::LoadNone
    );
    if (!stage || !stage->GetDefaultPrim() ||
        stage->GetDefaultPrim().GetName().GetString() != options.defaultPrimName ||
        pxr::UsdGeomGetStageUpAxis(stage) != pxr::UsdGeomTokens->z ||
        pxr::UsdGeomGetStageMetersPerUnit(stage) != pxr::UsdGeomLinearUnits::meters)
    {
        throw std::runtime_error("existing root does not match the stage/default-prim contract");
    }
    pxr::TfToken kind;
    if (!pxr::UsdModelAPI(stage->GetDefaultPrim()).GetKind(&kind) ||
        kind != pxr::KindTokens->assembly)
    {
        throw std::runtime_error("existing root default prim is not an assembly");
    }
    const pxr::VtValue metadataValue =
        stage->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        throw std::runtime_error("existing root has no cugeo_proj metadata dictionary");
    }
    const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
    requireExactString(metadata, "schema", kRootMetadataSchema, finalPath);
    requireExactString(metadata, "adapterVersion", version(), finalPath);
    requireExactString(metadata, "exportMode", "bake-to-target", finalPath);
    requireExactString(metadata, "crsSchemaMode", "disabled", finalPath);
    requireExactString(metadata, "tileScheme", tileSchemeName(options.tileScheme), finalPath);
    requireExactString(metadata, "semanticFingerprint", expected.semanticFingerprint, finalPath);
    requireExactString(metadata, "sourceCrs", expected.sourceCrs, finalPath);
    requireExactString(metadata, "targetCrs", expected.targetCrs, finalPath);
    requireExactString(metadata, "planExplain", tiles.front().planExplain, finalPath);
    requireExactString(metadata, "cugeoProjVersion", expected.cugeoProjVersion, finalPath);
    requireExactCount(metadata, "cugeoProjAbi", expected.cugeoProjAbi, finalPath);
    requireExactString(metadata, "preparedExplain", expected.preparedExplain, finalPath);
    requireExactString(metadata, "axisMapping", expected.axisMapping, finalPath);
    requireExactDouble(
        metadata, "targetXUnitToMetre", expected.targetXUnitToMetre, finalPath, true
    );
    requireExactDouble(
        metadata, "targetYUnitToMetre", expected.targetYUnitToMetre, finalPath, true
    );
    requireExactString(metadata, "heightPolicy", expected.heightPolicy, finalPath);
    requireExactString(metadata, "invalidRowPolicy", expected.invalidRowPolicy, finalPath);
    requireExactString(
        metadata,
        "geocentricLocalFramePolicy",
        expected.geocentricLocalFramePolicy,
        finalPath
    );
    requireExactString(metadata, "hostArrayStorage", expected.hostArrayStorage, finalPath);
    requireExactDouble(
        metadata,
        "requestedQuantizationErrorMetres",
        expected.requestedQuantizationErrorMetres,
        finalPath
    );
    requireExactDouble(
        metadata,
        "observedHorizontalQuantizationErrorMetres",
        expected.observedHorizontalQuantizationErrorMetres,
        finalPath
    );
    requireExactDouble(
        metadata,
        "observedVerticalQuantizationErrorMetres",
        expected.observedVerticalQuantizationErrorMetres,
        finalPath
    );
    requireExactString(metadata, "sourceLabel", options.sourceLabel, finalPath);
    requireExactCount(metadata, "tileCount", expected.tileCount, finalPath);
    requireExactCount(metadata, "sourceCount", expected.sourceCount, finalPath);
    requireExactCount(metadata, "authoredCount", expected.authoredCount, finalPath);
    requireExactCount(metadata, "failedCount", expected.failedCount, finalPath);
    requireExactCount(metadata, "droppedCount", expected.droppedCount, finalPath);
    const pxr::VtValue boundsValue = detail::requiredMetadata(
        metadata, "worldBoundsMetres", finalPath
    );
    const pxr::VtVec3dArray expectedBounds{
        pxr::GfVec3d(
            expected.worldBoundsMetres[0],
            expected.worldBoundsMetres[1],
            expected.worldBoundsMetres[2]
        ),
        pxr::GfVec3d(
            expected.worldBoundsMetres[3],
            expected.worldBoundsMetres[4],
            expected.worldBoundsMetres[5]
        ),
    };
    if (!boundsValue.IsHolding<pxr::VtVec3dArray>() ||
        boundsValue.UncheckedGet<pxr::VtVec3dArray>() != expectedBounds)
    {
        throw std::runtime_error("existing root bounds do not match resume input");
    }

    std::set<std::filesystem::path> expectedPayloads;
    for (const detail::TileRecord& tile : tiles)
    {
        expectedPayloads.insert(tile.path);
    }
    std::set<std::filesystem::path> actualPayloads;
    const pxr::SdfLayerHandle layer = stage->GetRootLayer();
    for (const pxr::TfToken& childName : stage->GetDefaultPrim().GetAllChildrenNames())
    {
        const pxr::SdfPath childPath = stage->GetDefaultPrim().GetPath().AppendChild(childName);
        const pxr::SdfPrimSpecHandle spec = layer->GetPrimAtPath(childPath);
        if (!spec || !spec->HasPayloads())
        {
            throw std::runtime_error("existing root child has no payload arc");
        }
        const pxr::SdfPayloadVector payloads = spec->GetPayloadList().GetAddedOrExplicitItems();
        if (payloads.size() != 1 || payloads.front().GetAssetPath().empty() ||
            std::filesystem::path(payloads.front().GetAssetPath()).is_absolute())
        {
            throw std::runtime_error("existing root payload is not one portable relative path");
        }
        const std::filesystem::path resolved = std::filesystem::canonical(
            finalPath.parent_path() / payloads.front().GetAssetPath()
        );
        if (!actualPayloads.insert(resolved).second)
        {
            throw std::runtime_error("existing root contains a duplicate tile payload");
        }
    }
    if (actualPayloads != expectedPayloads)
    {
        std::string detail = "existing root payload targets do not match resume input; expected=";
        for (const auto& path : expectedPayloads)
        {
            detail += path.string() + ";";
        }
        detail += " actual=";
        for (const auto& path : actualPayloads)
        {
            detail += path.string() + ";";
        }
        throw std::runtime_error(detail);
    }
}

} // namespace

PointAssetResult assemblePointTiles(
    const PointAssetOptions& options,
    const std::vector<std::string>& tilePaths
)
{
    detail::validatePublicationDurability(options.publicationDurability);
    if (options.outputPath.empty() || options.defaultPrimName.empty() || tilePaths.empty())
    {
        throw std::invalid_argument("point asset requires output path, default prim, and at least one tile");
    }
    if (!detail::isCanonicalPrimName(options.defaultPrimName))
    {
        throw std::invalid_argument("point asset default prim name must already be canonical");
    }
    PointAssetResult result;
    result.outputPath = std::filesystem::absolute(options.outputPath).string();
    const std::filesystem::path finalPath = std::filesystem::weakly_canonical(result.outputPath);
    result.outputPath = finalPath.string();
    if (finalPath.extension() != ".usdc" || !std::filesystem::is_directory(finalPath.parent_path()))
    {
        throw std::invalid_argument("point asset output must be a .usdc in an existing directory");
    }
    if (std::filesystem::exists(finalPath) &&
        options.existingAssetPolicy == ExistingAssetPolicy::fail)
    {
        throw std::invalid_argument("point asset output already exists and policy is fail");
    }
    if (std::filesystem::exists(finalPath) && !std::filesystem::is_regular_file(finalPath))
    {
        throw std::invalid_argument("point asset output exists but is not a regular file");
    }

    std::vector<detail::TileRecord> tiles;
    tiles.reserve(tilePaths.size());
    std::set<std::filesystem::path> uniqueTilePaths;
    for (const std::string& tilePath : tilePaths)
    {
        detail::TileRecord tile = detail::inspectTile(tilePath);
        tile.path = std::filesystem::canonical(tile.path);
        if (tile.path == finalPath)
        {
            throw std::invalid_argument("root output path cannot also be a tile path");
        }
        if (!uniqueTilePaths.insert(tile.path).second)
        {
            throw std::invalid_argument("a point tile may appear only once in an assembly");
        }
        if (tiles.empty())
        {
            result.semanticFingerprint = tile.semanticFingerprint;
            result.sourceCrs = tile.sourceCrs;
            result.targetCrs = tile.targetCrs;
            result.cugeoProjVersion = tile.cugeoProjVersion;
            result.cugeoProjAbi = tile.cugeoProjAbi;
            result.preparedExplain = tile.preparedExplain;
            result.axisMapping = tile.axisMapping;
            result.targetXUnitToMetre = tile.targetXUnitToMetre;
            result.targetYUnitToMetre = tile.targetYUnitToMetre;
            result.heightPolicy = tile.heightPolicy;
            result.invalidRowPolicy = tile.invalidRowPolicy;
            result.geocentricLocalFramePolicy = tile.geocentricLocalFramePolicy;
            result.hostArrayStorage = tile.hostArrayStorage;
            result.requestedQuantizationErrorMetres =
                tile.requestedQuantizationErrorMetres;
            result.observedHorizontalQuantizationErrorMetres =
                tile.observedHorizontalQuantizationErrorMetres;
            result.observedVerticalQuantizationErrorMetres =
                tile.observedVerticalQuantizationErrorMetres;
            result.worldBoundsMetres = tile.bounds;
        }
        else
        {
            const detail::TileRecord& first = tiles.front();
            if (tile.semanticFingerprint != result.semanticFingerprint ||
                tile.planExplain != first.planExplain ||
                tile.sourceCrs != result.sourceCrs ||
                tile.targetCrs != result.targetCrs ||
                tile.adapterVersion != first.adapterVersion ||
                tile.cugeoProjVersion != result.cugeoProjVersion ||
                tile.cugeoProjAbi != result.cugeoProjAbi ||
                tile.preparedExplain != result.preparedExplain ||
                tile.axisMapping != result.axisMapping ||
                tile.targetXUnitToMetre != result.targetXUnitToMetre ||
                tile.targetYUnitToMetre != result.targetYUnitToMetre ||
                tile.heightPolicy != result.heightPolicy ||
                tile.invalidRowPolicy != result.invalidRowPolicy ||
                tile.geocentricLocalFramePolicy !=
                    result.geocentricLocalFramePolicy ||
                tile.hostArrayStorage != result.hostArrayStorage ||
                tile.requestedQuantizationErrorMetres !=
                    result.requestedQuantizationErrorMetres)
            {
                throw std::invalid_argument(
                    "all point tiles must share one operation and representation contract"
                );
            }
            result.observedHorizontalQuantizationErrorMetres = std::max(
                result.observedHorizontalQuantizationErrorMetres,
                tile.observedHorizontalQuantizationErrorMetres
            );
            result.observedVerticalQuantizationErrorMetres = std::max(
                result.observedVerticalQuantizationErrorMetres,
                tile.observedVerticalQuantizationErrorMetres
            );
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                result.worldBoundsMetres[axis] =
                    std::min(result.worldBoundsMetres[axis], tile.bounds[axis]);
                result.worldBoundsMetres[axis + 3] =
                    std::max(result.worldBoundsMetres[axis + 3], tile.bounds[axis + 3]);
            }
        }
        addCount(tile.sourceCount, result.sourceCount);
        addCount(tile.authoredCount, result.authoredCount);
        addCount(tile.failedCount, result.failedCount);
        addCount(tile.droppedCount, result.droppedCount);
        tiles.push_back(std::move(tile));
    }
    result.tileCount = tiles.size();

    if (std::filesystem::exists(finalPath) &&
        options.existingAssetPolicy == ExistingAssetPolicy::verifyAndReuse)
    {
        verifyExistingRoot(finalPath, options, result, tiles);
        if (options.publicationDurability == PublicationDurability::dataAndDirectory)
        {
            detail::makePublishedFileDurable(finalPath);
            result.rootPublicationDurable = true;
        }
        result.reusedExisting = true;
        return result;
    }

    const std::lock_guard<std::mutex> authoringLock(detail::usdAuthoringMutex());
    pxr::TfErrorMark errorMark;
    detail::TemporaryFileGuard temporary(temporaryRoot(finalPath));
    const std::string authoringMetadata =
        detail::authoringMetadata(detail::AuthoredLayer::assembly);
    const pxr::TfToken defaultPrimName =
        usdex::core::getValidPrimName(options.defaultPrimName);
    pxr::UsdStageRefPtr stage = detail::createAuthoringStage(
        temporary.path, defaultPrimName, authoringMetadata, "point asset root"
    );
    const pxr::SdfPath rootPath = pxr::SdfPath::AbsoluteRootPath().AppendChild(
        defaultPrimName
    );
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        throw std::runtime_error("failed to define the point asset root Xform");
    }
    usdex::core::NameCache names;
    for (const detail::TileRecord& tile : tiles)
    {
        const pxr::TfToken name = names.getPrimName(root.GetPrim(), tile.defaultPrimName);
        if (!usdex::core::definePayload(
                root.GetPrim(), name.GetString(), tile.path.string(), std::nullopt
            ))
        {
            throw std::runtime_error("OpenUSD Exchange failed to author a tile payload");
        }
    }
    if (!usdex::core::configureAssemblyHierarchy(root.GetPrim()))
    {
        throw std::runtime_error("failed to configure the point asset assembly hierarchy");
    }

    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(std::string(kRootMetadataSchema));
    metadata["adapterVersion"] = pxr::VtValue(std::string(version()));
    metadata["exportMode"] = pxr::VtValue(std::string("bake-to-target"));
    metadata["crsSchemaMode"] = pxr::VtValue(std::string("disabled"));
    metadata["tileScheme"] = pxr::VtValue(std::string(tileSchemeName(options.tileScheme)));
    metadata["semanticFingerprint"] = pxr::VtValue(result.semanticFingerprint);
    metadata["sourceCrs"] = pxr::VtValue(result.sourceCrs);
    metadata["targetCrs"] = pxr::VtValue(result.targetCrs);
    metadata["planExplain"] = pxr::VtValue(tiles.front().planExplain);
    metadata["cugeoProjVersion"] = pxr::VtValue(result.cugeoProjVersion);
    metadata["cugeoProjAbi"] = pxr::VtValue(metadataCount(result.cugeoProjAbi));
    metadata["preparedExplain"] = pxr::VtValue(result.preparedExplain);
    metadata["axisMapping"] = pxr::VtValue(result.axisMapping);
    metadata["targetXUnitToMetre"] = pxr::VtValue(result.targetXUnitToMetre);
    metadata["targetYUnitToMetre"] = pxr::VtValue(result.targetYUnitToMetre);
    metadata["heightPolicy"] = pxr::VtValue(result.heightPolicy);
    metadata["invalidRowPolicy"] = pxr::VtValue(result.invalidRowPolicy);
    metadata["geocentricLocalFramePolicy"] = pxr::VtValue(
        result.geocentricLocalFramePolicy
    );
    metadata["hostArrayStorage"] = pxr::VtValue(result.hostArrayStorage);
    metadata["requestedQuantizationErrorMetres"] = pxr::VtValue(
        result.requestedQuantizationErrorMetres
    );
    metadata["observedHorizontalQuantizationErrorMetres"] = pxr::VtValue(
        result.observedHorizontalQuantizationErrorMetres
    );
    metadata["observedVerticalQuantizationErrorMetres"] = pxr::VtValue(
        result.observedVerticalQuantizationErrorMetres
    );
    metadata["tileCount"] = pxr::VtValue(metadataCount(result.tileCount));
    metadata["sourceCount"] = pxr::VtValue(metadataCount(result.sourceCount));
    metadata["authoredCount"] = pxr::VtValue(metadataCount(result.authoredCount));
    metadata["failedCount"] = pxr::VtValue(metadataCount(result.failedCount));
    metadata["droppedCount"] = pxr::VtValue(metadataCount(result.droppedCount));
    metadata["sourceLabel"] = pxr::VtValue(options.sourceLabel);
    metadata["worldBoundsMetres"] = pxr::VtValue(pxr::VtVec3dArray{
        pxr::GfVec3d(result.worldBoundsMetres[0], result.worldBoundsMetres[1], result.worldBoundsMetres[2]),
        pxr::GfVec3d(result.worldBoundsMetres[3], result.worldBoundsMetres[4], result.worldBoundsMetres[5]),
    });
    root.GetPrim().SetCustomDataByKey(pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata));

    usdex::core::saveStage(
        stage,
        authoringMetadata,
        "cugeo-proj point-tile payload assembly"
    );
    if (!errorMark.IsClean())
    {
        throw std::runtime_error("OpenUSD reported an error while authoring the point asset root");
    }
    stage.Reset();
    if (!std::filesystem::is_regular_file(temporary.path) ||
        !pxr::UsdStage::Open(temporary.path.string(), pxr::UsdStage::LoadNone))
    {
        throw std::runtime_error("the point asset root could not be reopened without loading payloads");
    }
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        detail::makeFileDataDurable(temporary.path);
    }
    std::error_code publishError;
    if (options.existingAssetPolicy == ExistingAssetPolicy::replace)
    {
        std::filesystem::rename(temporary.path, finalPath, publishError);
    }
    else
    {
        std::filesystem::create_hard_link(temporary.path, finalPath, publishError);
    }
    if (publishError)
    {
        throw std::runtime_error("could not atomically publish point asset root: " + publishError.message());
    }
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        detail::makeDirectoryDurable(finalPath.parent_path());
    }
    if (options.existingAssetPolicy == ExistingAssetPolicy::replace)
    {
        temporary.armed = false;
    }
    else
    {
        std::error_code cleanupError;
        if (!std::filesystem::remove(temporary.path, cleanupError) || cleanupError)
        {
            throw std::runtime_error(
                "point asset root published but its temporary link could not be retired: " +
                cleanupError.message()
            );
        }
        temporary.armed = false;
    }
    if (options.publicationDurability == PublicationDurability::dataAndDirectory &&
        options.existingAssetPolicy != ExistingAssetPolicy::replace)
    {
        detail::makeDirectoryDurable(finalPath.parent_path());
    }
    result.rootPublicationDurable =
        options.publicationDurability == PublicationDurability::dataAndDirectory;
    if (!pxr::UsdStage::Open(finalPath.string(), pxr::UsdStage::LoadNone))
    {
        throw std::runtime_error("the published point asset root could not be reopened");
    }
    return result;
}

} // namespace cugeo_proj_usd
