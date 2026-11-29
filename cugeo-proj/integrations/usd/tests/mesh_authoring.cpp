// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/MeshAuthoring.h"
#include "OverlayPresentation.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/MaterialAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/scope.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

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

cugeo_proj_usd::HostMeshTopology sourceTopology()
{
    cugeo_proj_usd::HostMeshTopology topology;
    topology.faceVertexCounts = { 3, 3 };
    topology.faceVertexIndices = { 0, 1, 2, 0, 2, 3 };
    topology.sourceOrientation = cugeo_proj_usd::MeshSourceOrientation::leftHanded;
    topology.normalInterpolation = cugeo_proj_usd::MeshNormalInterpolation::vertex;
    topology.uvInterpolation = cugeo_proj_usd::MeshUvInterpolation::faceVarying;
    topology.textureCoordinates = {
        std::array<float, 2>{ 0.0f, 0.0f },
        std::array<float, 2>{ 1.0f, 0.0f },
        std::array<float, 2>{ 1.0f, 1.0f },
        std::array<float, 2>{ 0.0f, 0.0f },
        std::array<float, 2>{ 1.0f, 1.0f },
        std::array<float, 2>{ 0.0f, 1.0f },
    };
    topology.materialSubsets = {
        cugeo_proj_usd::MeshFaceSubset{
            "Paving", { 0 }, { 0.2f, 0.25f, 0.3f }, 1.0f, 0.8f, 0.0f,
            cugeo_proj_usd::MeshMaterialSource::inlineOpenPbr, {}, {}
        },
        cugeo_proj_usd::MeshFaceSubset{
            "Roof", { 1 }, { 0.4f, 0.1f, 0.05f }, 0.9f, 0.35f, 0.2f,
            cugeo_proj_usd::MeshMaterialSource::inlineOpenPbr, {}, {}
        },
    };
    topology.sourceFeatures.elementFeatureIds = { 8001, 8001 };
    topology.sourceFeatures.catalog = {
        cugeo_proj_usd::SourceFeature{
            8001, { { "building", "yes" }, { "name", "CPU fixture" } }
        },
    };
    return topology;
}

void authorSeamMetadata(
    const pxr::UsdPrim& root,
    const cugeo_proj_usd::OverlayPresentation& presentation,
    const cugeo_proj_usd::detail::PreparedFeatureMetadata& features = {}
)
{
    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(
        std::string("cugeo.proj.usd.mesh-metadata.v1")
    );
    metadata["seamGroup"] = pxr::VtValue(std::string("cpu-seam-fixture"));
    metadata["seamPolicy"] = pxr::VtValue(
        std::string("shared-explicit-origin-exact-local-point")
    );
    cugeo_proj_usd::detail::addOverlayPresentationMetadata(
        metadata, presentation
    );
    cugeo_proj_usd::detail::addFeatureMetadata(
        metadata, features, "cugeo_proj:sourceFeatureId"
    );
    root.SetCustomDataByKey(pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata));
}

bool containsAssetPath(
    const pxr::UsdPrim& root,
    const std::string& expected
)
{
    for (const pxr::UsdPrim& prim : pxr::UsdPrimRange(root))
    {
        for (const pxr::UsdAttribute& attribute : prim.GetAttributes())
        {
            pxr::SdfAssetPath value;
            if (attribute.Get(&value) && value.GetAssetPath() == expected)
            {
                return true;
            }
        }
    }
    return false;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: mesh_authoring OUTPUT.usdc\n";
        return 2;
    }
    try
    {
        const std::filesystem::path output = std::filesystem::absolute(argv[1]);
        std::error_code ignored;
        std::filesystem::remove(output, ignored);
        cugeo_proj_usd::OverlayPresentation overlay;
        overlay.policy =
            cugeo_proj_usd::OverlayPresentationPolicy::consumerDefinedDepthBias;
        overlay.consumer = "omniverse-hydra-test-contract";
        overlay.constantFactor = 1.0;
        overlay.slopeScaleFactor = 0.25;

        const std::filesystem::path materialLibrary =
            output.parent_path() / (output.stem().string() + "-materials.usdc");
        const std::filesystem::path texture =
            output.parent_path() / (output.stem().string() + "-albedo.ppm");
        std::filesystem::remove(materialLibrary, ignored);
        std::filesystem::remove(texture, ignored);
        {
            std::ofstream image(texture, std::ios::binary | std::ios::trunc);
            image << "P6\n1 1\n255\n";
            const std::array<unsigned char, 3> pixel{ 64, 128, 192 };
            image.write(
                reinterpret_cast<const char*>(pixel.data()),
                static_cast<std::streamsize>(pixel.size())
            );
            require(static_cast<bool>(image), "could not create material texture fixture");
        }
        pxr::UsdStageRefPtr materialStage = pxr::UsdStage::CreateNew(
            materialLibrary.string()
        );
        require(static_cast<bool>(materialStage), "could not create material library");
        const pxr::UsdGeomScope materialScope = pxr::UsdGeomScope::Define(
            materialStage, pxr::SdfPath("/Materials")
        );
        pxr::UsdShadeMaterial sharedMaterial = usdex::core::definePbrMaterial(
            materialScope.GetPrim(),
            "Paving",
            pxr::GfVec3f(0.2f, 0.25f, 0.3f),
            1.0f,
            0.8f,
            0.0f
        );
        require(
            static_cast<bool>(sharedMaterial) &&
                usdex::core::addColorTextureToPbrMaterial(
                    sharedMaterial,
                    pxr::SdfAssetPath(texture.filename().string())
                ),
            "could not create textured external material"
        );
        require(
            materialStage->GetRootLayer()->Save(),
            "could not save external material library"
        );
        materialStage.Reset();

        cugeo_proj_usd::HostMeshTopology source = sourceTopology();
        source.materialSubsets[0].materialSource =
            cugeo_proj_usd::MeshMaterialSource::externalReference;
        source.materialSubsets[0].externalMaterialAssetPath =
            materialLibrary.filename().string();
        source.materialSubsets[0].externalMaterialPrimPath =
            "/Materials/Paving";
        const cugeo_proj_usd::detail::PreparedMeshTopology topology =
            cugeo_proj_usd::detail::prepareMeshTopology(source, 4);
        require(topology.windingReversed, "left-handed topology was not reversed");
        require(
            topology.faceVertexIndices == pxr::VtIntArray({ 2, 1, 0, 3, 2, 0 }),
            "face winding reversal was not deterministic"
        );
        require(
            topology.textureCoordinates == pxr::VtVec2fArray({
                pxr::GfVec2f(1.0f, 1.0f),
                pxr::GfVec2f(1.0f, 0.0f),
                pxr::GfVec2f(0.0f, 0.0f),
                pxr::GfVec2f(0.0f, 1.0f),
                pxr::GfVec2f(1.0f, 1.0f),
                pxr::GfVec2f(0.0f, 0.0f),
            }),
            "face-varying UVs did not follow winding reversal"
        );
        require(
            topology.sourceFeatures.elementFeatureIds ==
                    pxr::VtInt64Array({ 8001, 8001 }) &&
                topology.sourceFeatures.catalogIds ==
                    pxr::VtInt64Array({ 8001 }) &&
                topology.sourceFeatures.tagCounts == pxr::VtIntArray({ 2 }) &&
                topology.sourceFeatures.tagKeys ==
                    pxr::VtStringArray({ "building", "name" }) &&
                topology.sourceFeatures.tagValues ==
                    pxr::VtStringArray({ "yes", "CPU fixture" }),
            "mesh source feature catalog was not prepared exactly"
        );

        const pxr::VtVec3fArray points{
            pxr::GfVec3f(0.0f, 0.0f, 0.0f),
            pxr::GfVec3f(2.0f, 0.0f, 0.0f),
            pxr::GfVec3f(2.0f, 2.0f, 0.0f),
            pxr::GfVec3f(0.0f, 2.0f, 0.0f),
        };
        const pxr::VtInt64Array ids{ 100, 101, 102, 103 };

        pxr::TfErrorMark errors;
        pxr::UsdStageRefPtr stage = usdex::core::createStage(
            output.string(),
            "World",
            pxr::UsdGeomTokens->z,
            pxr::UsdGeomLinearUnits::meters,
            "cugeo-proj-usd mesh authoring CPU fixture"
        );
        require(static_cast<bool>(stage), "could not create mesh fixture stage");
        const pxr::UsdGeomXform root = usdex::core::defineXform(
            stage, pxr::SdfPath("/World")
        );
        require(static_cast<bool>(root), "could not create mesh fixture root");
        usdex::core::NameCache names;
        const pxr::TfToken surfaceName = names.getPrimName(
            root.GetPrim(), "Surface"
        );
        const auto geometry = cugeo_proj_usd::detail::authorMeshGeometry(
            root.GetPrim(), surfaceName.GetString(), topology, points, ids, names
        );
        require(static_cast<bool>(geometry.mesh), "mesh helper returned an invalid mesh");
        require(
            cugeo_proj_usd::detail::meshMaterialModelName(topology) ==
                std::string("mixed-inline-and-external-library") &&
                geometry.externalMaterialAssetPaths.size() == 2 &&
                !geometry.externalMaterialAssetPaths[0].empty() &&
                geometry.externalMaterialAssetPaths[1].empty(),
            "mesh helper did not preserve mixed material-library provenance"
        );
        pxr::VtDictionary materialMetadata;
        cugeo_proj_usd::detail::addMeshMaterialMetadata(
            materialMetadata, topology, geometry
        );
        require(
            materialMetadata["materialModel"] == pxr::VtValue(
                std::string("mixed-inline-and-external-library")
            ) &&
                materialMetadata["externalMaterialReferenceCount"] ==
                    pxr::VtValue(std::int64_t{ 1 }) &&
                materialMetadata["externalMaterialAssetPaths"].IsHolding<
                    pxr::VtStringArray>() &&
                materialMetadata["externalMaterialPrimPaths"].IsHolding<
                    pxr::VtStringArray>(),
            "mesh material metadata did not preserve external references"
        );
        const pxr::VtStringArray& metadataAssets =
            materialMetadata["externalMaterialAssetPaths"]
                .UncheckedGet<pxr::VtStringArray>();
        const pxr::VtStringArray& metadataPrims =
            materialMetadata["externalMaterialPrimPaths"]
                .UncheckedGet<pxr::VtStringArray>();
        require(
            metadataAssets.size() == 1 && metadataPrims.size() == 1 &&
                metadataAssets.front() ==
                    geometry.externalMaterialAssetPaths.front() &&
                metadataPrims.front() == "/Materials/Paving",
            "mesh material metadata source arrays changed their exact values"
        );
        require(
            usdex::core::configureComponentHierarchy(root.GetPrim()),
            "could not configure mesh fixture component hierarchy"
        );
        authorSeamMetadata(root.GetPrim(), overlay, topology.sourceFeatures);
        usdex::core::saveStage(
            stage,
            "cugeo-proj-usd mesh authoring CPU fixture",
            "right-handed projected mesh with stable vertex IDs"
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an unexpected mesh authoring error");

        stage = pxr::UsdStage::Open(output.string());
        cugeo_proj_usd::detail::verifyMeshGeometry(
            stage,
            pxr::SdfPath("/World/Surface"),
            topology,
            points,
            ids,
            geometry
        );
        cugeo_proj_usd::detail::verifyOverlayPresentationMetadata(
            stage->GetPrimAtPath(pxr::SdfPath("/World")), overlay
        );
        cugeo_proj_usd::detail::verifyFeatureMetadata(
            stage->GetPrimAtPath(pxr::SdfPath("/World")),
            topology.sourceFeatures,
            "cugeo_proj:sourceFeatureId"
        );
        require(
            containsAssetPath(
                stage->GetPrimAtPath(geometry.materialPaths[0]),
                texture.filename().string()
            ),
            "external material reference did not preserve its texture network"
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an unexpected mesh reopen error");

        const std::filesystem::path neighbour =
            output.parent_path() / (output.stem().string() + "-neighbour.usdc");
        std::filesystem::remove(neighbour, ignored);
        cugeo_proj_usd::HostMeshTopology neighbourSource;
        neighbourSource.faceVertexCounts = { 3 };
        neighbourSource.faceVertexIndices = { 0, 1, 2 };
        neighbourSource.normalInterpolation = cugeo_proj_usd::MeshNormalInterpolation::uniform;
        const auto neighbourTopology = cugeo_proj_usd::detail::prepareMeshTopology(
            neighbourSource, 3
        );
        const pxr::VtVec3fArray neighbourPoints{
            points[1], points[2], pxr::GfVec3f(3.0f, 2.0f, 0.0f)
        };
        const pxr::VtInt64Array neighbourIds{ 101, 102, 104 };
        stage = usdex::core::createStage(
            neighbour.string(),
            "World",
            pxr::UsdGeomTokens->z,
            pxr::UsdGeomLinearUnits::meters,
            "cugeo-proj-usd mesh seam CPU fixture"
        );
        const pxr::UsdGeomXform neighbourRoot = usdex::core::defineXform(
            stage, pxr::SdfPath("/World")
        );
        usdex::core::NameCache neighbourNames;
        const pxr::TfToken neighbourSurfaceName = neighbourNames.getPrimName(
            neighbourRoot.GetPrim(), "Surface"
        );
        const auto neighbourGeometry = cugeo_proj_usd::detail::authorMeshGeometry(
            neighbourRoot.GetPrim(),
            neighbourSurfaceName.GetString(),
            neighbourTopology,
            neighbourPoints,
            neighbourIds,
            neighbourNames
        );
        require(
            usdex::core::configureComponentHierarchy(neighbourRoot.GetPrim()),
            "could not configure neighbouring component hierarchy"
        );
        authorSeamMetadata(neighbourRoot.GetPrim(), overlay);
        usdex::core::saveStage(
            stage,
            "cugeo-proj-usd mesh seam CPU fixture",
            "mesh sharing two stable boundary vertices"
        );
        stage.Reset();
        stage = pxr::UsdStage::Open(neighbour.string());
        cugeo_proj_usd::detail::verifyMeshGeometry(
            stage,
            pxr::SdfPath("/World/Surface"),
            neighbourTopology,
            neighbourPoints,
            neighbourIds,
            neighbourGeometry
        );
        stage.Reset();
        const cugeo_proj_usd::MeshSeamValidationResult seam =
            cugeo_proj_usd::validateMeshTileSeams({ output.string(), neighbour.string() });
        require(
            seam.assetCount == 2 && seam.sharedVertexIdCount == 2 &&
                seam.seamGroup == "cpu-seam-fixture",
            "mesh seam validator did not identify the exact shared boundary"
        );

        stage = pxr::UsdStage::Open(neighbour.string());
        pxr::UsdGeomMesh neighbourMesh(stage->GetPrimAtPath(pxr::SdfPath("/World/Surface")));
        pxr::VtVec3fArray contradictoryPoints;
        require(
            neighbourMesh.GetPointsAttr().Get(&contradictoryPoints),
            "could not inspect neighbouring seam points"
        );
        contradictoryPoints[0][0] += 0.25f;
        neighbourMesh.GetPointsAttr().Set(contradictoryPoints);
        stage->GetRootLayer()->Save();
        stage.Reset();
        requireRejected(
            [&]() {
                cugeo_proj_usd::validateMeshTileSeams({ output.string(), neighbour.string() });
            },
            "contradictory shared seam vertex was accepted"
        );

        cugeo_proj_usd::HostMeshTopology invalid = sourceTopology();
        invalid.faceVertexIndices.back() = 7;
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "out-of-range mesh topology was accepted"
        );
        invalid = sourceTopology();
        invalid.materialSubsets[1].faceIndices.clear();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "empty material subset was accepted"
        );
        invalid = sourceTopology();
        invalid.textureCoordinates.pop_back();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "incorrect face-varying UV count was accepted"
        );
        invalid = sourceTopology();
        invalid.sourceFeatures.elementFeatureIds.pop_back();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "mesh source feature count mismatch was accepted"
        );
        invalid = sourceTopology();
        invalid.sourceFeatures.catalog = {
            cugeo_proj_usd::SourceFeature{ 8002, {} },
            cugeo_proj_usd::SourceFeature{ 8001, {} },
        };
        invalid.sourceFeatures.elementFeatureIds = { 8002, 8001 };
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "unsorted mesh source feature catalog was accepted"
        );
        invalid = sourceTopology();
        invalid.sourceFeatures.elementFeatureIds[0] = 9999;
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "mesh source feature ID absent from its catalog was accepted"
        );
        invalid = sourceTopology();
        invalid.sourceFeatures.catalog.push_back(
            cugeo_proj_usd::SourceFeature{ 8002, { { "unused", "yes" } } }
        );
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "unused mesh source feature catalog entry was accepted"
        );
        invalid = sourceTopology();
        invalid.sourceFeatures.catalog[0].tags = { { "", "bad" } };
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "empty mesh source feature tag key was accepted"
        );
        invalid = sourceTopology();
        invalid.sourceFeatures.catalog[0].tags = {
            { "name", std::string("bad\0value", 9) }
        };
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "embedded-NUL mesh source feature tag value was accepted"
        );
        invalid = sourceTopology();
        invalid.materialSubsets[0].opacity =
            std::numeric_limits<float>::quiet_NaN();
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "non-finite mesh material input was accepted"
        );
        invalid = sourceTopology();
        invalid.materialSubsets[0].metallic = 1.01f;
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "out-of-range mesh material input was accepted"
        );
        invalid = sourceTopology();
        invalid.materialSubsets[0].externalMaterialAssetPath = "materials.usdc";
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "inline material with an external source was accepted"
        );
        invalid = sourceTopology();
        invalid.materialSubsets[0].materialSource =
            cugeo_proj_usd::MeshMaterialSource::externalReference;
        invalid.materialSubsets[0].externalMaterialAssetPath = "materials.usdc";
        invalid.materialSubsets[0].externalMaterialPrimPath = "Materials/Paving";
        requireRejected(
            [&invalid]() { cugeo_proj_usd::detail::prepareMeshTopology(invalid, 4); },
            "external material with a relative prim path was accepted"
        );
        cugeo_proj_usd::OverlayPresentation invalidOverlay;
        invalidOverlay.consumer = "unexpected-consumer";
        requireRejected(
            [&invalidOverlay]() {
                cugeo_proj_usd::detail::validateOverlayPresentation(invalidOverlay);
            },
            "disabled overlay presentation accepted a consumer"
        );
        invalidOverlay.policy =
            cugeo_proj_usd::OverlayPresentationPolicy::consumerDefinedDepthBias;
        invalidOverlay.consumer.clear();
        invalidOverlay.constantFactor = 1.0;
        requireRejected(
            [&invalidOverlay]() {
                cugeo_proj_usd::detail::validateOverlayPresentation(invalidOverlay);
            },
            "depth-bias presentation accepted a missing consumer"
        );
        invalidOverlay.consumer = "test";
        invalidOverlay.constantFactor =
            std::numeric_limits<double>::quiet_NaN();
        requireRejected(
            [&invalidOverlay]() {
                cugeo_proj_usd::detail::validateOverlayPresentation(invalidOverlay);
            },
            "depth-bias presentation accepted a non-finite factor"
        );

        pxr::UsdStageRefPtr failureStage = pxr::UsdStage::CreateInMemory();
        const pxr::UsdGeomXform failureRoot = pxr::UsdGeomXform::Define(
            failureStage, pxr::SdfPath("/World")
        );
        const pxr::VtVec3fArray degenerate{
            pxr::GfVec3f(0.0f), pxr::GfVec3f(1.0f, 0.0f, 0.0f),
            pxr::GfVec3f(2.0f, 0.0f, 0.0f), pxr::GfVec3f(3.0f, 0.0f, 0.0f),
        };
        usdex::core::NameCache failureNames;
        requireRejected(
            [&]() {
                cugeo_proj_usd::detail::authorMeshGeometry(
                    failureRoot.GetPrim(),
                    "Degenerate",
                    topology,
                    degenerate,
                    ids,
                    failureNames
                );
            },
            "float32-degenerate mesh was accepted"
        );
        const pxr::VtInt64Array duplicateIds{ 100, 101, 101, 103 };
        requireRejected(
            [&]() {
                cugeo_proj_usd::detail::authorMeshGeometry(
                    failureRoot.GetPrim(),
                    "DuplicateIds",
                    topology,
                    points,
                    duplicateIds,
                    failureNames
                );
            },
            "duplicate stable mesh vertex IDs were accepted"
        );

        std::cout << "mesh authoring fixture passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
