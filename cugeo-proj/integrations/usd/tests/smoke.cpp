// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.h>

#include <usdex/core/AssetStructure.h>
#include <usdex/core/Core.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/PointsAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/transform.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/pxr.h>
#include <pxr/usd/kind/registry.h>
#include <pxr/usd/sdf/fileFormat.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/modelAPI.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xform.h>

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace
{

constexpr const char* kDefaultPrimName = "CugeoProjUsdSmoke";
constexpr const char* kPointPrimName = "ProjectedPoints";
const pxr::SdfPath kPointPrimPath("/CugeoProjUsdSmoke/ProjectedPoints");
const pxr::GfVec3d kOrigin(481948.63, 3768393.52, 400.0);

int fail(const std::string& message)
{
    std::cerr << "cugeo-proj-usd U0 smoke failure: " << message << '\n';
    return 1;
}

bool sameVec3d(const pxr::GfVec3d& lhs, const pxr::GfVec3d& rhs)
{
    return lhs == rhs;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        return fail("expected exactly one output .usdc path");
    }

    const std::filesystem::path outputPath = std::filesystem::absolute(argv[1]);
    if (outputPath.extension() != ".usdc")
    {
        return fail("output must use the .usdc extension");
    }

    if (cugeo_proj_abi_version() != CUGEO_PROJ_ABI_VERSION)
    {
        return fail("loaded cugeo-proj ABI does not match the compile-time header");
    }
    const std::string usdexVersion = usdex::core::version();
    if (usdexVersion != CUGEO_PROJ_USDEX_EXPECTED_VERSION)
    {
        return fail(
            std::string("loaded OpenUSD Exchange SDK version '") +
            usdexVersion + "' does not match the pinned version '" +
            CUGEO_PROJ_USDEX_EXPECTED_VERSION + "'"
        );
    }
    std::ostringstream openUsdVersion;
    openUsdVersion << PXR_MINOR_VERSION << '.' << std::setfill('0') << std::setw(2)
                   << PXR_PATCH_VERSION;
    if (PXR_MAJOR_VERSION != 0 || openUsdVersion.str() != CUGEO_PROJ_OPENUSD_EXPECTED_VERSION)
    {
        return fail("loaded OpenUSD version does not match the pinned 26.08 lane");
    }

    pxr::TfErrorMark errorMark;
    const std::string authoringMetadata =
        std::string("cugeo-proj-usd/") + cugeo_proj_version() + " U0 dependency smoke";
    const pxr::TfToken defaultPrimName =
        usdex::core::getValidPrimName(kDefaultPrimName);
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        outputPath.string(),
        defaultPrimName.GetString(),
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        authoringMetadata
    );
    if (!stage)
    {
        return fail("OpenUSD Exchange failed to create the stage");
    }

    const pxr::SdfPath defaultPrimPath =
        pxr::SdfPath::AbsoluteRootPath().AppendChild(defaultPrimName);
    const pxr::UsdGeomXform root =
        usdex::core::defineXform(stage, defaultPrimPath);
    if (!root)
    {
        return fail("failed to define the default Xform prim");
    }

    pxr::GfTransform rootTransform;
    rootTransform.SetTranslation(kOrigin);
    if (!usdex::core::setLocalTransform(root, rootTransform))
    {
        return fail("OpenUSD Exchange failed to author the fp64 tile origin");
    }

    usdex::core::NameCache names;
    const pxr::TfToken pointName = names.getPrimName(root.GetPrim(), kPointPrimName);
    if (pointName != pxr::TfToken(kPointPrimName))
    {
        return fail("NameCache did not preserve the valid point-cloud name");
    }

    const pxr::VtVec3fArray points = {
        pxr::GfVec3f(-10.0f, -5.0f, 0.0f),
        pxr::GfVec3f(10.0f, -5.0f, 1.5f),
        pxr::GfVec3f(0.0f, 12.0f, 3.0f),
    };
    const pxr::VtInt64Array ids = { 101, 102, 103 };
    const pxr::UsdGeomPoints pointCloud = usdex::core::definePointCloud(
        root.GetPrim(), pointName.GetString(), points, ids
    );
    if (!pointCloud || pointCloud.GetPath() != kPointPrimPath)
    {
        return fail("OpenUSD Exchange failed to define the named point cloud");
    }
    if (!usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        return fail("OpenUSD Exchange failed to configure the component hierarchy");
    }

    usdex::core::saveStage(
        stage,
        authoringMetadata,
        "cugeo-proj/OpenUSD Exchange SDK dependency and authoring smoke"
    );
    if (!errorMark.IsClean())
    {
        return fail("OpenUSD reported an authoring diagnostic error");
    }
    stage.Reset();

    if (!std::filesystem::is_regular_file(outputPath))
    {
        return fail("the .usdc asset was not persisted");
    }

    stage = pxr::UsdStage::Open(outputPath.string());
    if (!stage)
    {
        return fail("the persisted stage could not be reopened");
    }
    if (!errorMark.IsClean())
    {
        return fail("OpenUSD reported an error while reopening the stage");
    }

    const pxr::UsdPrim defaultPrim = stage->GetDefaultPrim();
    if (!defaultPrim || defaultPrim.GetPath() != defaultPrimPath ||
        !defaultPrim.IsA<pxr::UsdGeomXform>())
    {
        return fail("the reopened default prim is not the expected Xform");
    }
    if (pxr::UsdGeomGetStageUpAxis(stage) != pxr::UsdGeomTokens->z ||
        pxr::UsdGeomGetStageMetersPerUnit(stage) != pxr::UsdGeomLinearUnits::meters)
    {
        return fail("the reopened stage does not have the required Z-up metre contract");
    }
    const pxr::TfToken format = stage->GetRootLayer()->GetFileFormat()->GetFormatId();
    if (format != pxr::TfToken("usdc"))
    {
        return fail("the persisted root layer is not USDC");
    }

    pxr::TfToken kind;
    if (!pxr::UsdModelAPI(defaultPrim).GetKind(&kind) || kind != pxr::KindTokens->component)
    {
        return fail("the default prim is not a component model");
    }
    if (!sameVec3d(usdex::core::getLocalTransform(defaultPrim).GetTranslation(), kOrigin))
    {
        return fail("the reopened double-precision tile origin changed");
    }

    const pxr::UsdGeomPoints reopenedPoints(stage->GetPrimAtPath(kPointPrimPath));
    if (!reopenedPoints)
    {
        return fail("the named point cloud is absent after reopening");
    }
    pxr::VtVec3fArray reopenedPointValues;
    pxr::VtInt64Array reopenedIds;
    pxr::VtVec3fArray reopenedExtent;
    if (!reopenedPoints.GetPointsAttr().Get(&reopenedPointValues) || reopenedPointValues != points)
    {
        return fail("point values changed across USDC persistence");
    }
    if (!reopenedPoints.GetIdsAttr().Get(&reopenedIds) || reopenedIds != ids)
    {
        return fail("point IDs changed across USDC persistence");
    }
    if (!reopenedPoints.GetExtentAttr().Get(&reopenedExtent) || reopenedExtent.size() != 2 ||
        reopenedExtent[0] != pxr::GfVec3f(-10.0f, -5.0f, 0.0f) ||
        reopenedExtent[1] != pxr::GfVec3f(10.0f, 12.0f, 3.0f))
    {
        return fail("the authored point-cloud extent is missing or incorrect");
    }
    if (stage->GetPrimAtPath(pxr::SdfPath("/CRS")))
    {
        return fail("the no-CRS U0 lane unexpectedly authored a CRS prim");
    }

    std::cout << "cugeo_proj_version=" << cugeo_proj_version() << '\n'
              << "cugeo_proj_abi=" << cugeo_proj_abi_version() << '\n'
              << "usdex_version=" << usdexVersion << '\n'
              << "openusd_version=" << PXR_MAJOR_VERSION << '.' << PXR_MINOR_VERSION << '.'
              << PXR_PATCH_VERSION << '\n'
              << "crs_schema=disabled\n"
              << "asset=" << outputPath << '\n';
    return 0;
}
