// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/CurveAuthoring.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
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
    "cugeo-proj-usd curve authoring CPU fixture";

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

cugeo_proj_usd::HostCurveTopology linearTopology()
{
    cugeo_proj_usd::HostCurveTopology topology;
    topology.curveVertexCounts = { 3, 3 };
    topology.type = cugeo_proj_usd::CurveType::linear;
    topology.basis = cugeo_proj_usd::CurveBasis::none;
    topology.wrap = cugeo_proj_usd::CurveWrap::nonperiodic;
    topology.widths.interpolation =
        cugeo_proj_usd::CurvePrimvarInterpolation::varying;
    topology.widths.metres = { 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f };
    topology.ribbonNormals.interpolation =
        cugeo_proj_usd::CurvePrimvarInterpolation::uniform;
    topology.ribbonNormals.targetUsdNormals = {
        std::array<float, 3>{ 0.0f, 0.0f, 1.0f },
        std::array<float, 3>{ 0.0f, 0.0f, 1.0f },
    };
    topology.sourceFeatures.elementFeatureIds = { 9001, 9002 };
    topology.sourceFeatures.catalog = {
        cugeo_proj_usd::SourceFeature{
            9001, { { "highway", "primary" }, { "name", "First" } }
        },
        cugeo_proj_usd::SourceFeature{
            9002, { { "highway", "service" }, { "name", "Second" } }
        },
    };
    return topology;
}

cugeo_proj_usd::HostCurveTopology bezierTopology()
{
    cugeo_proj_usd::HostCurveTopology topology;
    topology.curveVertexCounts = { 7 };
    topology.type = cugeo_proj_usd::CurveType::cubic;
    topology.basis = cugeo_proj_usd::CurveBasis::bezier;
    topology.wrap = cugeo_proj_usd::CurveWrap::nonperiodic;
    topology.widths.interpolation =
        cugeo_proj_usd::CurvePrimvarInterpolation::varying;
    topology.widths.metres = { 0.1f, 0.2f, 0.1f };
    topology.ribbonNormals.interpolation =
        cugeo_proj_usd::CurvePrimvarInterpolation::vertex;
    topology.ribbonNormals.targetUsdNormals.assign(
        7, std::array<float, 3>{ 0.0f, 0.0f, 1.0f }
    );
    topology.sourceFeatures.elementFeatureIds = { 9100 };
    topology.sourceFeatures.catalog = {
        cugeo_proj_usd::SourceFeature{
            9100, { { "railway", "tram" }, { "name", "Bezier line" } }
        },
    };
    return topology;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: curve_authoring OUTPUT.usdc\n";
        return 2;
    }
    try
    {
        const std::filesystem::path output = std::filesystem::absolute(argv[1]);
        std::error_code ignored;
        std::filesystem::remove(output, ignored);

        const auto linearSource = linearTopology();
        const auto linear = cugeo_proj_usd::detail::prepareCurveTopology(
            linearSource, 6
        );
        require(
            linear.sourceFeatures.elementFeatureIds ==
                    pxr::VtInt64Array({ 9001, 9002 }) &&
                linear.sourceFeatures.catalogIds ==
                    pxr::VtInt64Array({ 9001, 9002 }) &&
                linear.sourceFeatures.tagCounts == pxr::VtIntArray({ 2, 2 }) &&
                linear.sourceFeatures.tagKeys == pxr::VtStringArray({
                    "highway", "name", "highway", "name"
                }) &&
                linear.sourceFeatures.tagValues == pxr::VtStringArray({
                    "primary", "First", "service", "Second"
                }),
            "curve source feature catalog was not prepared exactly"
        );
        const pxr::VtVec3fArray linearPoints{
            pxr::GfVec3f(-2.0f, 0.0f, 0.0f),
            pxr::GfVec3f(-1.0f, 1.0f, 0.0f),
            pxr::GfVec3f(0.0f, 0.0f, 0.0f),
            pxr::GfVec3f(0.0f, 2.0f, 0.0f),
            pxr::GfVec3f(1.0f, 3.0f, 0.0f),
            pxr::GfVec3f(2.0f, 2.0f, 0.0f),
        };
        const pxr::VtInt64Array linearIds{ 100, 101, 102, 103, 104, 105 };

        const auto bezierSource = bezierTopology();
        const auto bezier = cugeo_proj_usd::detail::prepareCurveTopology(
            bezierSource, 7
        );
        const pxr::VtVec3fArray bezierPoints{
            pxr::GfVec3f(-3.0f, -2.0f, 0.0f),
            pxr::GfVec3f(-2.0f, -1.0f, 0.0f),
            pxr::GfVec3f(-1.0f, -3.0f, 0.0f),
            pxr::GfVec3f(0.0f, -2.0f, 0.0f),
            pxr::GfVec3f(1.0f, -1.0f, 0.0f),
            pxr::GfVec3f(2.0f, -3.0f, 0.0f),
            pxr::GfVec3f(3.0f, -2.0f, 0.0f),
        };
        const pxr::VtInt64Array bezierIds{ 200, 201, 202, 203, 204, 205, 206 };

        cugeo_proj_usd::HostCurveTopology pinnedSource;
        pinnedSource.curveVertexCounts = { 3 };
        pinnedSource.type = cugeo_proj_usd::CurveType::cubic;
        pinnedSource.basis = cugeo_proj_usd::CurveBasis::bspline;
        pinnedSource.wrap = cugeo_proj_usd::CurveWrap::pinned;
        const auto pinned = cugeo_proj_usd::detail::prepareCurveTopology(
            pinnedSource, 3
        );
        const pxr::VtVec3fArray pinnedPoints{
            pxr::GfVec3f(-1.0f, 4.0f, 0.0f),
            pxr::GfVec3f(0.0f, 5.0f, 0.0f),
            pxr::GfVec3f(1.0f, 4.0f, 0.0f),
        };
        const pxr::VtInt64Array pinnedIds{ 300, 301, 302 };

        pxr::TfErrorMark errors;
        const pxr::TfToken defaultPrimName = usdex::core::getValidPrimName("World");
        pxr::UsdStageRefPtr stage = usdex::core::createStage(
            output.string(),
            defaultPrimName.GetString(),
            pxr::UsdGeomTokens->z,
            pxr::UsdGeomLinearUnits::meters,
            kAuthoringMetadata
        );
        require(static_cast<bool>(stage), "could not create curve fixture stage");
        const pxr::SdfPath rootPath =
            pxr::SdfPath::AbsoluteRootPath().AppendChild(defaultPrimName);
        const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
        require(static_cast<bool>(root), "could not create curve fixture root");

        usdex::core::NameCache names;
        const pxr::TfToken linearName = names.getPrimName(
            root.GetPrim(), "LinearRibbons"
        );
        const auto linearGeometry = cugeo_proj_usd::detail::authorCurveGeometry(
            root.GetPrim(), linearName.GetString(), linear, linearPoints, linearIds, names
        );
        const pxr::TfToken bezierName = names.getPrimName(
            root.GetPrim(), "BezierRibbons"
        );
        const auto bezierGeometry = cugeo_proj_usd::detail::authorCurveGeometry(
            root.GetPrim(), bezierName.GetString(), bezier, bezierPoints, bezierIds, names
        );
        const pxr::TfToken pinnedName = names.getPrimName(
            root.GetPrim(), "PinnedBsplineTube"
        );
        const auto pinnedGeometry = cugeo_proj_usd::detail::authorCurveGeometry(
            root.GetPrim(), pinnedName.GetString(), pinned, pinnedPoints, pinnedIds, names
        );
        require(
            linearGeometry.curves && bezierGeometry.curves && pinnedGeometry.curves,
            "curve helper returned an invalid prim"
        );
        require(
            usdex::core::configureComponentHierarchy(root.GetPrim()),
            "could not configure curve fixture component hierarchy"
        );
        usdex::core::saveStage(
            stage,
            kAuthoringMetadata,
            "linear, Bezier, and pinned B-spline curves with stable IDs"
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an unexpected curve authoring error");

        stage = pxr::UsdStage::Open(output.string());
        cugeo_proj_usd::detail::verifyCurveGeometry(
            stage, rootPath.AppendChild(linearName), linear, linearPoints, linearIds
        );
        cugeo_proj_usd::detail::verifyCurveGeometry(
            stage, rootPath.AppendChild(bezierName), bezier, bezierPoints, bezierIds
        );
        cugeo_proj_usd::detail::verifyCurveGeometry(
            stage, rootPath.AppendChild(pinnedName), pinned, pinnedPoints, pinnedIds
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an unexpected curve reopen error");

        auto invalid = linearTopology();
        invalid.curveVertexCounts = { 3, 2 };
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 6); },
            "curve count sum mismatch was accepted"
        );
        invalid = linearTopology();
        invalid.basis = cugeo_proj_usd::CurveBasis::bezier;
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 6); },
            "linear curve with a basis was accepted"
        );
        invalid = linearTopology();
        invalid.sourceFeatures.catalog.clear();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 6); },
            "curve source feature IDs without a catalog were accepted"
        );
        invalid = linearTopology();
        invalid.sourceFeatures.elementFeatureIds.clear();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 6); },
            "curve source feature catalog without IDs was accepted"
        );
        invalid = bezierTopology();
        invalid.wrap = cugeo_proj_usd::CurveWrap::pinned;
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 7); },
            "pinned Bezier curve was accepted"
        );
        invalid = bezierTopology();
        invalid.widths.metres.pop_back();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 7); },
            "incorrect varying width count was accepted"
        );
        invalid = bezierTopology();
        invalid.ribbonNormals.interpolation =
            cugeo_proj_usd::CurvePrimvarInterpolation::constant;
        invalid.ribbonNormals.targetUsdNormals.resize(1);
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 7); },
            "constant ribbon normal was accepted"
        );
        invalid = bezierTopology();
        invalid.ribbonNormals.targetUsdNormals[0] = { 0.0f, 0.0f, 2.0f };
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 7); },
            "non-unit ribbon normal was accepted"
        );
        invalid = bezierTopology();
        invalid.ribbonNormals.targetUsdNormals[0][0] =
            std::numeric_limits<float>::quiet_NaN();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 7); },
            "non-finite ribbon normal was accepted"
        );
        invalid = bezierTopology();
        invalid.widths.metres[0] = -0.01f;
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareCurveTopology(invalid, 7); },
            "negative curve width was accepted"
        );
        auto pinnedVarying = pinnedSource;
        pinnedVarying.widths.interpolation =
            cugeo_proj_usd::CurvePrimvarInterpolation::varying;
        pinnedVarying.widths.metres = { 0.1f, 0.1f };
        requireRejected(
            [&pinnedVarying]() {
                cugeo_proj_usd::detail::prepareCurveTopology(pinnedVarying, 3);
            },
            "varying primvar on a pinned curve was accepted"
        );

        stage = pxr::UsdStage::Open(output.string());
        const pxr::UsdGeomXform reopenedRoot(stage->GetDefaultPrim());
        usdex::core::NameCache failureNames;
        const pxr::TfToken duplicateName = failureNames.getPrimName(
            reopenedRoot.GetPrim(), "DuplicateIds"
        );
        const pxr::VtInt64Array duplicateIds{ 200, 201, 202, 203, 204, 204, 206 };
        requireRejected(
            [&]() {
                cugeo_proj_usd::detail::authorCurveGeometry(
                    reopenedRoot.GetPrim(),
                    duplicateName.GetString(),
                    bezier,
                    bezierPoints,
                    duplicateIds,
                    failureNames
                );
            },
            "duplicate stable curve control-point IDs were accepted"
        );

        std::cout << "curve authoring fixture passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
