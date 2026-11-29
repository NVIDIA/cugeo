// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/InstancerAuthoring.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <array>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

constexpr const char* kAuthoringMetadata =
    "cugeo-proj-usd point-instancer authoring CPU fixture";

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void requireRejected(Function&& function, const char* message)
{
    try
    {
        function();
    }
    catch (const std::exception&)
    {
        return;
    }
    throw std::runtime_error(message);
}

void createPrototype(
    const std::filesystem::path& path,
    const char* rootName,
    bool sphere
)
{
    const pxr::TfToken name = usdex::core::getValidPrimName(rootName);
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        path.string(),
        name.GetString(),
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        kAuthoringMetadata
    );
    require(static_cast<bool>(stage), "could not create prototype stage");
    const pxr::SdfPath rootPath =
        pxr::SdfPath::AbsoluteRootPath().AppendChild(name);
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    require(static_cast<bool>(root), "could not create prototype root");
    if (sphere)
    {
        const pxr::UsdGeomSphere shape = pxr::UsdGeomSphere::Define(
            stage, rootPath.AppendChild(pxr::TfToken("Geometry"))
        );
        require(shape && shape.CreateRadiusAttr().Set(0.5), "could not author sphere prototype");
    }
    else
    {
        const pxr::UsdGeomCube shape = pxr::UsdGeomCube::Define(
            stage, rootPath.AppendChild(pxr::TfToken("Geometry"))
        );
        require(shape && shape.CreateSizeAttr().Set(2.0), "could not author cube prototype");
    }
    require(
        usdex::core::configureComponentHierarchy(root.GetPrim()),
        "could not configure prototype component hierarchy"
    );
    usdex::core::saveStage(stage, kAuthoringMetadata, "point-instancer prototype");
}

cugeo_proj_usd::HostPointInstancerData validSource(
    const std::filesystem::path& cubePath,
    const std::filesystem::path& spherePath
)
{
    cugeo_proj_usd::HostPointInstancerData source;
    source.prototypes = {
        { "Cube", cubePath.filename().string(), "/CubePrototype" },
        { "Sphere", spherePath.filename().string(), "/SpherePrototype" },
    };
    source.prototypeIndices = { 0, 1, 0, 1 };
    source.targetUsdOrientations = {
        std::array<float, 4>{ 1.0f, 0.0f, 0.0f, 0.0f },
        std::array<float, 4>{ 0.70710677f, 0.0f, 0.0f, 0.70710677f },
        std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 1.0f },
        std::array<float, 4>{ 1.0f, 0.0f, 0.0f, 0.0f },
    };
    source.targetUsdScales = {
        std::array<float, 3>{ 1.0f, 1.0f, 1.0f },
        std::array<float, 3>{ 2.0f, 2.0f, 2.0f },
        std::array<float, 3>{ 0.5f, 1.0f, 2.0f },
        std::array<float, 3>{ 1.0f, 3.0f, 1.0f },
    };
    return source;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: point_instancer_authoring OUTPUT.usdc\n";
        return 2;
    }
    try
    {
        const std::filesystem::path output = std::filesystem::absolute(argv[1]);
        const std::filesystem::path cubePath = output.parent_path() /
            "cugeo-proj-usd-point-instancer-cube.usdc";
        const std::filesystem::path spherePath = output.parent_path() /
            "cugeo-proj-usd-point-instancer-sphere.usdc";
        std::error_code ignored;
        std::filesystem::remove(output, ignored);
        std::filesystem::remove(cubePath, ignored);
        std::filesystem::remove(spherePath, ignored);
        createPrototype(cubePath, "CubePrototype", false);
        createPrototype(spherePath, "SpherePrototype", true);

        const auto source = validSource(cubePath, spherePath);
        const auto prepared = cugeo_proj_usd::detail::preparePointInstancerData(
            source, 4
        );
        const pxr::VtVec3fArray positions{
            pxr::GfVec3f(-4.0f, 0.0f, 0.0f),
            pxr::GfVec3f(0.0f, 0.0f, 0.0f),
            pxr::GfVec3f(4.0f, 0.0f, 1.0f),
            pxr::GfVec3f(0.0f, 5.0f, 0.0f),
        };
        const pxr::VtInt64Array ids{ 1001, 1002, 1003, 1004 };

        pxr::TfErrorMark errors;
        const pxr::TfToken defaultPrimName = usdex::core::getValidPrimName("World");
        pxr::UsdStageRefPtr stage = usdex::core::createStage(
            output.string(),
            defaultPrimName.GetString(),
            pxr::UsdGeomTokens->z,
            pxr::UsdGeomLinearUnits::meters,
            kAuthoringMetadata
        );
        require(static_cast<bool>(stage), "could not create PointInstancer fixture stage");
        const pxr::SdfPath rootPath =
            pxr::SdfPath::AbsoluteRootPath().AppendChild(defaultPrimName);
        const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
        require(static_cast<bool>(root), "could not create PointInstancer fixture root");

        usdex::core::NameCache names;
        const pxr::TfToken instancerName = names.getPrimName(
            root.GetPrim(), "Instances"
        );
        const auto geometry = cugeo_proj_usd::detail::authorPointInstancerGeometry(
            root.GetPrim(),
            instancerName.GetString(),
            prepared,
            positions,
            ids,
            names
        );
        require(
            static_cast<bool>(geometry.instancer),
            "PointInstancer helper returned an invalid prim"
        );
        require(
            geometry.localBounds.size() == 2 &&
                geometry.localBounds[0][0] < positions[0][0] &&
                geometry.localBounds[1][1] > positions[3][1],
            "prototype-aware extent did not expand beyond instance positions"
        );
        require(
            usdex::core::configureComponentHierarchy(root.GetPrim()),
            "could not configure PointInstancer component hierarchy"
        );
        usdex::core::saveStage(
            stage,
            kAuthoringMetadata,
            "point instancer with two external prototypes and stable IDs"
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an unexpected instancer authoring error");

        stage = pxr::UsdStage::Open(output.string());
        cugeo_proj_usd::detail::verifyPointInstancerGeometry(
            stage,
            rootPath.AppendChild(instancerName),
            prepared,
            positions,
            ids,
            geometry.prototypePaths
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an unexpected instancer reopen error");

        auto invalid = source;
        invalid.prototypes.clear();
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "empty prototype catalog was accepted"
        );
        invalid = source;
        invalid.prototypeIndices.pop_back();
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "mismatched prototype-index count was accepted"
        );
        invalid = source;
        invalid.prototypeIndices[0] = 2;
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "out-of-range prototype index was accepted"
        );
        invalid = source;
        invalid.prototypes[1].name = invalid.prototypes[0].name;
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "duplicate prototype name was accepted"
        );
        invalid = source;
        invalid.prototypes[0].primPath = "Relative";
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "relative prototype prim path was accepted"
        );
        invalid = source;
        invalid.targetUsdOrientations[0][0] = 2.0f;
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "non-unit orientation was accepted"
        );
        invalid = source;
        invalid.targetUsdOrientations[0][0] =
            std::numeric_limits<float>::quiet_NaN();
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "non-finite orientation was accepted"
        );
        invalid = source;
        invalid.targetUsdScales[0][2] = 0.0f;
        requireRejected(
            [&invalid]() {
                cugeo_proj_usd::detail::preparePointInstancerData(invalid, 4);
            },
            "nonpositive scale was accepted"
        );

        stage = pxr::UsdStage::Open(output.string());
        const pxr::UsdGeomXform reopenedRoot(stage->GetDefaultPrim());
        usdex::core::NameCache failureNames;
        const pxr::TfToken duplicateName = failureNames.getPrimName(
            reopenedRoot.GetPrim(), "DuplicateIds"
        );
        const pxr::VtInt64Array duplicateIds{ 1001, 1002, 1003, 1003 };
        requireRejected(
            [&]() {
                cugeo_proj_usd::detail::authorPointInstancerGeometry(
                    reopenedRoot.GetPrim(),
                    duplicateName.GetString(),
                    prepared,
                    positions,
                    duplicateIds,
                    failureNames
                );
            },
            "duplicate stable PointInstancer IDs were accepted"
        );

        std::cout << "point-instancer authoring fixture passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
