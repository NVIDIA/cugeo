// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "assembly_support.h"

#include <cugeo_proj_usd/point_asset_assembler.h>
#include <cugeo_proj_usd/point_tile_exporter.h>

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/PointsAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/pxr.h>
#include <pxr/usd/kind/registry.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/payload.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/usd/modelAPI.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdGeom/xformable.h>

#include <array>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace
{

using namespace cugeo_proj_usd_test;

#if defined(__linux__)
int runFileLimitChild(
    const std::filesystem::path& output,
    const std::filesystem::path& tileA,
    const std::filesystem::path& tileB
)
{
    std::filesystem::remove(output);
    if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR)
    {
        return 10;
    }
    constexpr rlim_t maximumFileBytes = 1024;
    const rlimit limit{ maximumFileBytes, maximumFileBytes };
    if (setrlimit(RLIMIT_FSIZE, &limit) != 0)
    {
        return 11;
    }
    cugeo_proj_usd::PointAssetOptions options;
    options.outputPath = output.string();
    options.defaultPrimName = "World";
    options.sourceLabel = "u3-file-limit-failure-fixture";
    bool rejected = false;
    try
    {
        (void)cugeo_proj_usd::assemblePointTiles(
            options, { tileA.string(), tileB.string() }
        );
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    if (!rejected || std::filesystem::exists(output))
    {
        return 12;
    }
    const std::string temporaryPrefix =
        "." + output.stem().string() + ".cugeo-proj-root-tmp-";
    for (const auto& entry : std::filesystem::directory_iterator(output.parent_path()))
    {
        if (entry.path().filename().string().rfind(temporaryPrefix, 0) == 0)
        {
            return 13;
        }
    }
    return 0;
}
#endif

} // namespace

int main(int argc, char** argv)
{
#if defined(__linux__)
    if (argc == 5 && std::string(argv[1]) == "--file-limit-child")
    {
        return runFileLimitChild(argv[2], argv[3], argv[4]);
    }
#endif
    if (argc != 2)
    {
        std::cerr << "expected one root .usdc output path\n";
        return 2;
    }
    try
    {
        const std::filesystem::path rootPath = std::filesystem::absolute(argv[1]);
        const std::filesystem::path directory = rootPath.parent_path();
        const std::filesystem::path tileA = directory / "cugeo-proj-usd-u3-tile-a.usdc";
        const std::filesystem::path tileB = directory / "cugeo-proj-usd-u3-tile-b.usdc";
        const std::filesystem::path mismatchTile =
            directory / "cugeo-proj-usd-u3-mismatch-tile.usdc";
        const std::filesystem::path mismatchRoot =
            directory / "cugeo-proj-usd-u3-mismatch-root.usdc";
        const std::filesystem::path representationMismatchTile =
            directory / "cugeo-proj-usd-u3-representation-mismatch-tile.usdc";
        const std::filesystem::path representationMismatchRoot =
            directory / "cugeo-proj-usd-u3-representation-mismatch-root.usdc";
        const std::filesystem::path malformedIdsTile =
            directory / "cugeo-proj-usd-u3-malformed-ids-tile.usdc";
        const std::filesystem::path malformedBoundsTile =
            directory / "cugeo-proj-usd-u3-malformed-bounds-tile.usdc";
        const std::filesystem::path malformedRoot =
            directory / "cugeo-proj-usd-u3-malformed-root.usdc";
        const std::filesystem::path geocentricTileA =
            directory / "cugeo-proj-usd-u3-geocentric-tile-a.usdc";
        const std::filesystem::path geocentricTileB =
            directory / "cugeo-proj-usd-u3-geocentric-tile-b.usdc";
        const std::filesystem::path geocentricRoot =
            directory / "cugeo-proj-usd-u3-geocentric-root.usdc";
        const std::filesystem::path enuTile =
            directory / "cugeo-proj-usd-u3-enu-tile.usdc";
        const std::filesystem::path malformedEnuTile =
            directory / "cugeo-proj-usd-u3-malformed-enu-tile.usdc";
        const std::filesystem::path enuRoot =
            directory / "cugeo-proj-usd-u3-enu-root.usdc";
        const std::filesystem::path malformedEnuRoot =
            directory / "cugeo-proj-usd-u3-malformed-enu-root.usdc";
        const std::filesystem::path mixedFrameRoot =
            directory / "cugeo-proj-usd-u3-mixed-frame-root.usdc";
        const std::array<std::filesystem::path, 2> concurrentRoots = {
            directory / "cugeo-proj-usd-u3-concurrent-a.usdc",
            directory / "cugeo-proj-usd-u3-concurrent-b.usdc",
        };
        const std::filesystem::path contendedRoot =
            directory / "cugeo-proj-usd-u3-contended.usdc";
        const std::filesystem::path fileLimitRoot =
            directory / "cugeo-proj-usd-u3-file-limit.usdc";
        const std::filesystem::path packageDirectory =
            directory / "cugeo-proj-usd-u3-package";
        const std::filesystem::path packageTemporary =
            directory / ".cugeo-proj-usd-u3-package.cugeo-proj-package-tmp";
        const std::filesystem::path packageTemporaryMarker =
            std::filesystem::path(packageTemporary.string() + ".owner");
        const std::filesystem::path tileCleanupOutput =
            directory / "cugeo-proj-usd-tile-cleanup-target.usdc";
        const std::filesystem::path tileCleanupTemporary =
            directory / ".cugeo-proj-usd-tile-cleanup-target.cugeo-proj-tile-tmp.usdc";
        const std::filesystem::path tileCleanupMarker =
            std::filesystem::path(tileCleanupTemporary.string() + ".owner");
        constexpr const char* fingerprint = "sha256:u3-compatible-operation";

        std::filesystem::remove(rootPath);
        std::filesystem::remove(mismatchRoot);
        std::filesystem::remove(representationMismatchRoot);
        std::filesystem::remove(malformedRoot);
        std::filesystem::remove(geocentricRoot);
        std::filesystem::remove(enuRoot);
        std::filesystem::remove(malformedEnuRoot);
        std::filesystem::remove(mixedFrameRoot);
        for (const std::filesystem::path& concurrentRoot : concurrentRoots)
        {
            std::filesystem::remove(concurrentRoot);
        }
        std::filesystem::remove(contendedRoot);
        std::filesystem::remove(fileLimitRoot);
        std::filesystem::remove_all(packageDirectory);
        std::filesystem::remove_all(packageTemporary);
        std::filesystem::remove(packageTemporaryMarker);
        std::filesystem::remove(tileCleanupOutput);
        std::filesystem::remove(tileCleanupTemporary);
        std::filesystem::remove(tileCleanupMarker);

        {
            std::ofstream temporary(tileCleanupTemporary, std::ios::binary);
            temporary << "interrupted tile bytes";
            std::ofstream marker(tileCleanupMarker, std::ios::binary);
            marker << "cugeo.proj.usd.tile-temp.v1\n"
                   << std::filesystem::weakly_canonical(tileCleanupOutput).string() << '\n';
        }
        if (!cugeo_proj_usd::cleanupPointTileTemporary(tileCleanupOutput.string()) ||
            cugeo_proj_usd::cleanupPointTileTemporary(tileCleanupOutput.string()) ||
            std::filesystem::exists(tileCleanupTemporary) ||
            std::filesystem::exists(tileCleanupMarker))
        {
            fail("explicit tile-temporary cleanup is not deterministic");
        }

        createTile(tileA, "TileA", "PointsA", fingerprint, 3, 2, 1,
                   { 100.0, 200.0, 0.0, 110.0, 210.0, 3.0 });
        createTile(tileB, "TileB", "PointsB", fingerprint, 4, 4, 0,
                   { -5.0, 300.0, -2.0, 5.0, 320.0, 10.0 });
#if defined(__linux__)
        const pid_t fileLimitPid = fork();
        if (fileLimitPid < 0)
        {
            fail("could not fork the file-limit failure fixture");
        }
        if (fileLimitPid == 0)
        {
            const std::string executable = std::filesystem::absolute(argv[0]).string();
            const std::string output = fileLimitRoot.string();
            const std::string firstTile = tileA.string();
            const std::string secondTile = tileB.string();
            execl(
                executable.c_str(),
                executable.c_str(),
                "--file-limit-child",
                output.c_str(),
                firstTile.c_str(),
                secondTile.c_str(),
                static_cast<char*>(nullptr)
            );
            _exit(127);
        }
        int fileLimitStatus = 0;
        if (waitpid(fileLimitPid, &fileLimitStatus, 0) != fileLimitPid ||
            !WIFEXITED(fileLimitStatus) || WEXITSTATUS(fileLimitStatus) != 0)
        {
            fail("file-limit write failure did not reject and clean the root atomically");
        }
#endif
        createTile(mismatchTile, "MismatchTile", "Points", "sha256:other", 1, 1, 0,
                   { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
        createTile(representationMismatchTile, "RepresentationMismatch", "Points",
                   fingerprint, 1, 1, 0,
                   { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
                   "cugeo.proj.explain.v3", "passthrough-metres");
        createTile(malformedIdsTile, "MalformedIds", "Points", fingerprint, 1, 1, 0,
                   { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
        replaceTileMetadata(malformedIdsTile, "idsAuthored", pxr::VtValue(false));
        createTile(malformedBoundsTile, "MalformedBounds", "Points", fingerprint, 2, 2, 0,
                   { 0.0, 0.0, 0.0, 1.0, 1.0, 1.0 });
        replaceTileMetadata(
            malformedBoundsTile,
            "worldBoundsMetres",
            pxr::VtValue(pxr::VtVec3dArray{
                pxr::GfVec3d(100.0, 100.0, 100.0),
                pxr::GfVec3d(101.0, 101.0, 101.0),
            })
        );
        createTile(geocentricTileA, "EcefA", "Points", "sha256:g0-ecef", 2, 2, 0,
                   { 4.2e6, 100.0, 4.7e6, 4.3e6, 200.0, 4.8e6 },
                   "cugeo.proj.geocentric-plan.v1", "ellipsoidal-to-ecef", "reject");
        createTile(geocentricTileB, "EcefB", "Points", "sha256:g0-ecef", 2, 2, 0,
                   { 4.1e6, 200.0, 4.6e6, 4.4e6, 300.0, 4.9e6 },
                   "cugeo.proj.geocentric-plan.v1", "ellipsoidal-to-ecef", "reject");
        constexpr double wgs84SemiMajorMetres = 6378137.0;
        const std::array<double, 6> enuWorldBounds = {
            wgs84SemiMajorMetres,
            0.0,
            0.0,
            wgs84SemiMajorMetres + 30.0,
            10.0,
            20.0,
        };
        createTile(
            enuTile,
            "EnuTile",
            "Points",
            "sha256:g0-ecef",
            2,
            2,
            0,
            enuWorldBounds,
            "cugeo.proj.geocentric-plan.v1",
            "ellipsoidal-to-ecef",
            "reject",
            true
        );
        createTile(
            malformedEnuTile,
            "MalformedEnuTile",
            "Points",
            "sha256:g0-ecef",
            2,
            2,
            0,
            enuWorldBounds,
            "cugeo.proj.geocentric-plan.v1",
            "ellipsoidal-to-ecef",
            "reject",
            true
        );
        replaceTileMetadata(
            malformedEnuTile,
            "localAxisEcefRows",
            pxr::VtValue(pxr::VtVec3dArray{
                pxr::GfVec3d(1.0, 0.0, 0.0),
                pxr::GfVec3d(0.0, 0.0, 1.0),
                pxr::GfVec3d(1.0, 0.0, 0.0),
            })
        );

        cugeo_proj_usd::PointAssetOptions options;
        options.outputPath = rootPath.string();
        options.defaultPrimName = "World";
        options.sourceLabel = "u3-two-tile-fixture";
        options.publicationDurability =
            cugeo_proj_usd::PublicationDurability::dataAndDirectory;
        const cugeo_proj_usd::PointAssetResult result =
            cugeo_proj_usd::assemblePointTiles(options, { tileA.string(), tileB.string() });
        const std::array<double, 6> expectedBounds = {
            -5.0, 200.0, -2.0, 110.0, 320.0, 10.0
        };
        if (result.tileCount != 2 || result.sourceCount != 7 || result.authoredCount != 6 ||
            result.failedCount != 1 || result.droppedCount != 1 ||
            result.worldBoundsMetres != expectedBounds || result.semanticFingerprint != fingerprint ||
            result.sourceCrs != "EPSG:4326" || result.targetCrs != "EPSG:32631" ||
            !result.rootPublicationDurable ||
            result.heightPolicy != "zero" || result.invalidRowPolicy != "drop" ||
            result.cugeoProjVersion != "0.1.0" || result.cugeoProjAbi != 1 ||
            result.requestedQuantizationErrorMetres != 0.001 ||
            result.observedHorizontalQuantizationErrorMetres != 0.0005 ||
            result.observedVerticalQuantizationErrorMetres != 0.00025)
        {
            fail("point asset result does not match its tile inputs");
        }

        cugeo_proj_usd::PointAssetOptions resumeOptions = options;
        resumeOptions.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::verifyAndReuse;
        const cugeo_proj_usd::PointAssetResult resumed =
            cugeo_proj_usd::assemblePointTiles(resumeOptions, { tileA.string(), tileB.string() });
        if (!resumed.reusedExisting || !resumed.rootPublicationDurable ||
            resumed.outputPath != result.outputPath ||
            resumed.tileCount != result.tileCount ||
            resumed.semanticFingerprint != result.semanticFingerprint)
        {
            fail("verified resume did not reuse the exact existing root");
        }
        cugeo_proj_usd::PointAssetOptions wrongResume = resumeOptions;
        wrongResume.sourceLabel = "different-source-label";
        bool rejectedWrongResume = false;
        try
        {
            (void)cugeo_proj_usd::assemblePointTiles(
                wrongResume, { tileA.string(), tileB.string() }
            );
        }
        catch (const std::runtime_error&)
        {
            rejectedWrongResume = true;
        }
        if (!rejectedWrongResume)
        {
            fail("verified resume accepted an existing root with different inputs");
        }
        bool rejectedImplicitReplacement = false;
        try
        {
            (void)cugeo_proj_usd::assemblePointTiles(
                options, { tileA.string(), tileB.string() }
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedImplicitReplacement = true;
        }
        if (!rejectedImplicitReplacement)
        {
            fail("default existing-output policy did not fail closed");
        }
        cugeo_proj_usd::PointAssetOptions replacementOptions = options;
        replacementOptions.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
        const cugeo_proj_usd::PointAssetResult replacement =
            cugeo_proj_usd::assemblePointTiles(replacementOptions, { tileA.string(), tileB.string() });
        if (replacement.reusedExisting || !replacement.rootPublicationDurable ||
            replacement.semanticFingerprint != fingerprint)
        {
            fail("explicit replacement did not publish a fresh compatible root");
        }

        pxr::UsdStageRefPtr unloaded = pxr::UsdStage::Open(rootPath.string(), pxr::UsdStage::LoadNone);
        if (!unloaded || unloaded->GetDefaultPrim().GetPath() != pxr::SdfPath("/World") ||
            pxr::UsdGeomGetStageUpAxis(unloaded) != pxr::UsdGeomTokens->z ||
            pxr::UsdGeomGetStageMetersPerUnit(unloaded) != pxr::UsdGeomLinearUnits::meters)
        {
            fail("unloaded root stage does not preserve its stage contract");
        }
        pxr::TfToken kind;
        if (!pxr::UsdModelAPI(unloaded->GetDefaultPrim()).GetKind(&kind) ||
            kind != pxr::KindTokens->assembly)
        {
            fail("root default prim is not an assembly model");
        }
        const pxr::TfTokenVector childNames = unloaded->GetDefaultPrim().GetAllChildrenNames();
        if (childNames.size() != 2)
        {
            fail("unloaded root does not contain exactly two payload prims");
        }
        for (const pxr::TfToken& childName : childNames)
        {
            const pxr::SdfPath childPath = pxr::SdfPath("/World").AppendChild(childName);
            const pxr::SdfPrimSpecHandle spec = unloaded->GetRootLayer()->GetPrimAtPath(childPath);
            if (!spec || !spec->HasPayloads())
            {
                fail("root child has no authored payload arc");
            }
            const pxr::SdfPayloadVector payloads = spec->GetPayloadList().GetAddedOrExplicitItems();
            if (payloads.size() != 1 || payloads[0].GetAssetPath().empty() ||
                std::filesystem::path(payloads[0].GetAssetPath()).is_absolute())
            {
                fail("tile payload was not authored as one portable relative asset path");
            }
        }

        const pxr::VtValue metadataValue =
            unloaded->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
        if (!metadataValue.IsHolding<pxr::VtDictionary>())
        {
            fail("root has no canonical cugeo_proj metadata dictionary");
        }
        const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
        const auto schema = metadata.find("schema");
        const auto semantic = metadata.find("semanticFingerprint");
        const auto sourceCrs = metadata.find("sourceCrs");
        const auto targetCrs = metadata.find("targetCrs");
        const auto bounds = metadata.find("worldBoundsMetres");
        if (schema == metadata.end() || !schema->second.IsHolding<std::string>() ||
            schema->second.UncheckedGet<std::string>() != "cugeo.proj.usd.root-metadata.v1" ||
            semantic == metadata.end() || !semantic->second.IsHolding<std::string>() ||
            semantic->second.UncheckedGet<std::string>() != fingerprint ||
            sourceCrs == metadata.end() || !sourceCrs->second.IsHolding<std::string>() ||
            sourceCrs->second.UncheckedGet<std::string>() != "EPSG:4326" ||
            targetCrs == metadata.end() || !targetCrs->second.IsHolding<std::string>() ||
            targetCrs->second.UncheckedGet<std::string>() != "EPSG:32631" ||
            requireCount(metadata, "tileCount") != 2 || requireCount(metadata, "sourceCount") != 7 ||
            requireCount(metadata, "authoredCount") != 6 || requireCount(metadata, "failedCount") != 1 ||
            requireCount(metadata, "droppedCount") != 1 || bounds == metadata.end() ||
            !bounds->second.IsHolding<pxr::VtVec3dArray>() ||
            bounds->second.UncheckedGet<pxr::VtVec3dArray>() != pxr::VtVec3dArray{
                pxr::GfVec3d(-5.0, 200.0, -2.0), pxr::GfVec3d(110.0, 320.0, 10.0)
            })
        {
            fail("root metadata does not contain the deterministic aggregate record");
        }

        pxr::UsdStageRefPtr loaded = pxr::UsdStage::Open(rootPath.string(), pxr::UsdStage::LoadAll);
        if (!loaded || !pxr::UsdGeomPoints(loaded->GetPrimAtPath(pxr::SdfPath("/World/TileA/PointsA"))) ||
            !pxr::UsdGeomPoints(loaded->GetPrimAtPath(pxr::SdfPath("/World/TileB/PointsB"))))
        {
            fail("loaded assembly does not compose both point-tile payloads");
        }

        cugeo_proj_usd::PointAssetOptions mismatchOptions = options;
        mismatchOptions.outputPath = mismatchRoot.string();
        bool rejectedMismatch = false;
        try
        {
            (void)cugeo_proj_usd::assemblePointTiles(
                mismatchOptions, { tileA.string(), mismatchTile.string() }
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedMismatch = true;
        }
        if (!rejectedMismatch || std::filesystem::exists(mismatchRoot))
        {
            fail("assembler did not reject a mixed-operation tile set before publication");
        }
        cugeo_proj_usd::PointAssetOptions representationMismatchOptions = options;
        representationMismatchOptions.outputPath = representationMismatchRoot.string();
        bool rejectedRepresentationMismatch = false;
        try
        {
            (void)cugeo_proj_usd::assemblePointTiles(
                representationMismatchOptions,
                { tileA.string(), representationMismatchTile.string() }
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedRepresentationMismatch = true;
        }
        if (!rejectedRepresentationMismatch ||
            std::filesystem::exists(representationMismatchRoot))
        {
            fail("assembler accepted tiles with conflicting representation policies");
        }
        for (const std::filesystem::path& malformed : {
                 malformedIdsTile, malformedBoundsTile })
        {
            cugeo_proj_usd::PointAssetOptions malformedOptions = options;
            malformedOptions.outputPath = malformedRoot.string();
            bool rejectedMalformed = false;
            try
            {
                (void)cugeo_proj_usd::assemblePointTiles(
                    malformedOptions, { tileA.string(), malformed.string() }
                );
            }
            catch (const std::runtime_error&)
            {
                rejectedMalformed = true;
            }
            if (!rejectedMalformed || std::filesystem::exists(malformedRoot))
            {
                fail("assembler accepted a tile whose geometry contradicted metadata");
            }
        }
        cugeo_proj_usd::PointAssetOptions geocentricAssemblyOptions;
        geocentricAssemblyOptions.outputPath = geocentricRoot.string();
        geocentricAssemblyOptions.defaultPrimName = "EarthFixedWorld";
        geocentricAssemblyOptions.sourceLabel = "u3-geocentric-tile-fixture";
        const cugeo_proj_usd::PointAssetResult geocentricAssembly =
            cugeo_proj_usd::assemblePointTiles(
                geocentricAssemblyOptions,
                { geocentricTileA.string(), geocentricTileB.string() }
            );
        if (geocentricAssembly.semanticFingerprint != "sha256:g0-ecef" ||
            geocentricAssembly.tileCount != 2 || geocentricAssembly.authoredCount != 4 ||
            geocentricAssembly.geocentricLocalFramePolicy != "ecef-axes" ||
            !pxr::UsdStage::Open(geocentricRoot.string(), pxr::UsdStage::LoadAll))
        {
            fail("assembler did not accept compatible geocentric tile metadata");
        }

        cugeo_proj_usd::PointAssetOptions enuAssemblyOptions;
        enuAssemblyOptions.outputPath = enuRoot.string();
        enuAssemblyOptions.defaultPrimName = "EnuWorld";
        enuAssemblyOptions.sourceLabel = "u3-local-enu-fixture";
        const cugeo_proj_usd::PointAssetResult enuAssembly =
            cugeo_proj_usd::assemblePointTiles(enuAssemblyOptions, { enuTile.string() });
        const pxr::UsdStageRefPtr enuStage = pxr::UsdStage::Open(
            enuRoot.string(), pxr::UsdStage::LoadAll
        );
        const pxr::UsdGeomPoints enuPoints(
            enuStage
                ? enuStage->GetPrimAtPath(pxr::SdfPath("/EnuWorld/EnuTile/Points"))
                : pxr::UsdPrim{}
        );
        pxr::VtVec3fArray enuPositions;
        const pxr::UsdGeomXformable enuTileXform(
            enuStage
                ? enuStage->GetPrimAtPath(pxr::SdfPath("/EnuWorld/EnuTile"))
                : pxr::UsdPrim{}
        );
        if (enuAssembly.geocentricLocalFramePolicy != "east-north-up" ||
            !enuStage || !enuPoints || !enuTileXform ||
            !enuPoints.GetPointsAttr().Get(&enuPositions) || enuPositions.size() != 2)
        {
            fail("local ENU payload assembly did not preserve its representation contract");
        }
        const pxr::GfMatrix4d enuLocalToWorld =
            enuTileXform.ComputeLocalToWorldTransform(pxr::UsdTimeCode::Default());
        if (enuLocalToWorld.Transform(pxr::GfVec3d(enuPositions.front())) !=
                pxr::GfVec3d(wgs84SemiMajorMetres, 0.0, 0.0) ||
            enuLocalToWorld.Transform(pxr::GfVec3d(enuPositions.back())) !=
                pxr::GfVec3d(wgs84SemiMajorMetres + 30.0, 10.0, 20.0))
        {
            fail("local ENU payload did not reconstruct its ECEF coordinates");
        }

        cugeo_proj_usd::PointAssetOptions malformedEnuOptions = enuAssemblyOptions;
        malformedEnuOptions.outputPath = malformedEnuRoot.string();
        bool rejectedMalformedEnu = false;
        try
        {
            (void)cugeo_proj_usd::assemblePointTiles(
                malformedEnuOptions, { malformedEnuTile.string() }
            );
        }
        catch (const std::runtime_error&)
        {
            rejectedMalformedEnu = true;
        }
        if (!rejectedMalformedEnu || std::filesystem::exists(malformedEnuRoot))
        {
            fail("assembler accepted corrupted local ENU basis metadata");
        }

        cugeo_proj_usd::PointAssetOptions mixedFrameOptions = enuAssemblyOptions;
        mixedFrameOptions.outputPath = mixedFrameRoot.string();
        bool rejectedMixedFrames = false;
        try
        {
            (void)cugeo_proj_usd::assemblePointTiles(
                mixedFrameOptions, { geocentricTileA.string(), enuTile.string() }
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedMixedFrames = true;
        }
        if (!rejectedMixedFrames || std::filesystem::exists(mixedFrameRoot))
        {
            fail("assembler accepted mixed ECEF-axis and local-ENU tile contracts");
        }

        std::array<cugeo_proj_usd::PointAssetResult, 2> concurrentResults;
        std::array<std::exception_ptr, 2> concurrentErrors;
        std::array<std::thread, 2> concurrentWriters;
        for (std::size_t index = 0; index < concurrentWriters.size(); ++index)
        {
            concurrentWriters[index] = std::thread([&, index] {
                try
                {
                    cugeo_proj_usd::PointAssetOptions concurrentOptions = options;
                    concurrentOptions.outputPath = concurrentRoots[index].string();
                    concurrentOptions.defaultPrimName = index == 0
                        ? "ConcurrentWorldA"
                        : "ConcurrentWorldB";
                    concurrentOptions.sourceLabel = "u3-serialized-authoring-fixture";
                    concurrentResults[index] = cugeo_proj_usd::assemblePointTiles(
                        concurrentOptions, { tileA.string(), tileB.string() }
                    );
                }
                catch (...)
                {
                    concurrentErrors[index] = std::current_exception();
                }
            });
        }
        for (std::thread& writer : concurrentWriters)
        {
            writer.join();
        }
        for (std::size_t index = 0; index < concurrentResults.size(); ++index)
        {
            if (concurrentErrors[index])
            {
                std::rethrow_exception(concurrentErrors[index]);
            }
            if (concurrentResults[index].tileCount != 2 ||
                concurrentResults[index].authoredCount != 6 ||
                !pxr::UsdStage::Open(concurrentRoots[index].string(), pxr::UsdStage::LoadAll))
            {
                fail("serialized concurrent root authoring did not produce both assets");
            }
        }

        std::array<cugeo_proj_usd::PointAssetResult, 2> contendedResults;
        std::array<std::exception_ptr, 2> contendedErrors;
        std::array<std::thread, 2> contendedWriters;
        for (std::size_t index = 0; index < contendedWriters.size(); ++index)
        {
            contendedWriters[index] = std::thread([&, index] {
                try
                {
                    cugeo_proj_usd::PointAssetOptions contendedOptions = options;
                    contendedOptions.outputPath = contendedRoot.string();
                    contendedOptions.defaultPrimName = "ContendedWorld";
                    contendedOptions.sourceLabel = "u3-no-clobber-fixture";
                    contendedResults[index] = cugeo_proj_usd::assemblePointTiles(
                        contendedOptions, { tileA.string(), tileB.string() }
                    );
                }
                catch (...)
                {
                    contendedErrors[index] = std::current_exception();
                }
            });
        }
        for (std::thread& writer : contendedWriters)
        {
            writer.join();
        }
        const std::size_t contendedSuccesses =
            static_cast<std::size_t>(contendedErrors[0] == nullptr) +
            static_cast<std::size_t>(contendedErrors[1] == nullptr);
        if (contendedSuccesses != 1 ||
            !pxr::UsdStage::Open(contendedRoot.string(), pxr::UsdStage::LoadAll))
        {
            fail("contended root publication did not produce exactly one winner");
        }

        std::filesystem::create_directory(packageTemporary);
        {
            std::ofstream marker(packageTemporaryMarker);
            marker << "cugeo.proj.usd.package-temp.v1\n"
                   << std::filesystem::weakly_canonical(packageDirectory).string() << '\n';
        }
        if (!cugeo_proj_usd::cleanupPointTilePackageTemporary(packageDirectory.string()) ||
            cugeo_proj_usd::cleanupPointTilePackageTemporary(packageDirectory.string()) ||
            std::filesystem::exists(packageTemporary) ||
            std::filesystem::exists(packageTemporaryMarker))
        {
            fail("explicit package-temporary cleanup is not deterministic");
        }
        {
            std::ofstream marker(packageTemporaryMarker);
            marker << "cugeo.proj.usd.package-temp.v1\n"
                   << std::filesystem::weakly_canonical(packageDirectory).string() << '\n';
        }
        if (!cugeo_proj_usd::cleanupPointTilePackageTemporary(packageDirectory.string()) ||
            std::filesystem::exists(packageTemporaryMarker) ||
            std::filesystem::exists(packageDirectory))
        {
            fail("marker-only interrupted package cleanup is not recoverable");
        }

        cugeo_proj_usd::PointPackageOptions packageOptions;
        packageOptions.outputDirectory = packageDirectory.string();
        packageOptions.rootFileName = "scene.usdc";
        packageOptions.defaultPrimName = "PackagedWorld";
        packageOptions.sourceLabel = "u3-atomic-package-fixture";
        packageOptions.publicationDurability =
            cugeo_proj_usd::PublicationDurability::dataAndDirectory;
        const cugeo_proj_usd::PointPackageResult package =
            cugeo_proj_usd::publishPointTilePackage(
                packageOptions, { tileA.string(), tileB.string() }
            );
        if (package.reusedExisting || !package.packagePublicationDurable ||
            !package.assembly.rootPublicationDurable || package.assembly.tileCount != 2 ||
            package.assembly.authoredCount != 6 ||
            package.rootPath != (packageDirectory / "scene.usdc").string() ||
            !std::filesystem::is_regular_file(packageDirectory / "tiles/000000.usdc") ||
            !std::filesystem::is_regular_file(packageDirectory / "tiles/000001.usdc") ||
            std::filesystem::exists(packageTemporary) ||
            std::filesystem::exists(packageTemporaryMarker))
        {
            fail("whole-directory package publication did not produce its exact layout");
        }
        const pxr::UsdStageRefPtr packagedStage = pxr::UsdStage::Open(
            package.rootPath, pxr::UsdStage::LoadAll
        );
        if (!packagedStage ||
            !pxr::UsdGeomPoints(
                packagedStage->GetPrimAtPath(pxr::SdfPath("/PackagedWorld/TileA/PointsA"))
            ) ||
            !pxr::UsdGeomPoints(
                packagedStage->GetPrimAtPath(pxr::SdfPath("/PackagedWorld/TileB/PointsB"))
            ))
        {
            fail("atomically published package does not compose its payloads");
        }
        {
            std::ofstream marker(packageTemporaryMarker);
            marker << "cugeo.proj.usd.package-temp.v1\n"
                   << std::filesystem::weakly_canonical(packageDirectory).string() << '\n';
        }
        if (!cugeo_proj_usd::cleanupPointTilePackageTemporary(packageDirectory.string()) ||
            std::filesystem::exists(packageTemporaryMarker) ||
            !std::filesystem::is_directory(packageDirectory))
        {
            fail("post-rename package marker recovery disturbed the published package");
        }
        const pxr::VtValue packagedMetadataValue =
            packagedStage->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
        if (!packagedMetadataValue.IsHolding<pxr::VtDictionary>())
        {
            fail("atomically published package does not declare packaged payloads");
        }
        const pxr::VtDictionary& packagedMetadata =
            packagedMetadataValue.UncheckedGet<pxr::VtDictionary>();
        const auto packagedScheme = packagedMetadata.find("tileScheme");
        if (packagedScheme == packagedMetadata.end() ||
            !packagedScheme->second.IsHolding<std::string>() ||
            packagedScheme->second.UncheckedGet<std::string>() != "packaged-payloads")
        {
            fail("atomically published package does not declare packaged payloads");
        }
        bool rejectedPackageOverwrite = false;
        try
        {
            (void)cugeo_proj_usd::publishPointTilePackage(
                packageOptions, { tileA.string(), tileB.string() }
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedPackageOverwrite = true;
        }
        if (!rejectedPackageOverwrite)
        {
            fail("point package publication did not fail closed on existing output");
        }
        cugeo_proj_usd::PointPackageOptions packageResume = packageOptions;
        packageResume.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::verifyAndReuse;
        const cugeo_proj_usd::PointPackageResult reusedPackage =
            cugeo_proj_usd::publishPointTilePackage(
                packageResume, { tileA.string(), tileB.string() }
            );
        if (!reusedPackage.reusedExisting || !reusedPackage.packagePublicationDurable ||
            !reusedPackage.assembly.rootPublicationDurable ||
            !reusedPackage.assembly.reusedExisting ||
            reusedPackage.assembly.semanticFingerprint != fingerprint)
        {
            fail("point package verified reuse did not validate the complete package");
        }
        cugeo_proj_usd::PointPackageOptions packageReplace = packageOptions;
        packageReplace.existingAssetPolicy = cugeo_proj_usd::ExistingAssetPolicy::replace;
        bool rejectedNonAtomicPackageReplacement = false;
        try
        {
            (void)cugeo_proj_usd::publishPointTilePackage(
                packageReplace, { tileA.string(), tileB.string() }
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedNonAtomicPackageReplacement = true;
        }
        if (!rejectedNonAtomicPackageReplacement)
        {
            fail("point package accepted a non-atomic directory replacement");
        }
        for (const auto& entry : std::filesystem::directory_iterator(directory))
        {
            if (entry.path().filename().string().find(".cugeo-proj-root-tmp-") != std::string::npos)
            {
                fail("root publication left a temporary asset behind");
            }
        }

        std::cout << "tiles=" << result.tileCount << '\n'
                  << "authored_points=" << result.authoredCount << '\n'
                  << "payload_paths=relative\n"
                  << "asset=" << result.outputPath << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "cugeo-proj-usd U3 assembly failure: " << error.what() << '\n';
        return 1;
    }
}
