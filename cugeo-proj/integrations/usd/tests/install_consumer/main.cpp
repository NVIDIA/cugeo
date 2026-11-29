// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/curve_tile_exporter.h>
#include <cugeo_proj_usd/ellipsoid_patch_exporter.h>
#include <cugeo_proj_usd/feature_metadata.h>
#include <cugeo_proj_usd/mesh_tile_exporter.h>
#include <cugeo_proj_usd/overlay_presentation.h>
#include <cugeo_proj_usd/point_asset_assembler.h>
#include <cugeo_proj_usd/point_instancer_tile_exporter.h>
#include <cugeo_proj_usd/point_tile_exporter.h>
#include <cugeo_proj_usd/point_tile_pipeline.h>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/points.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

void requirePoints(
    const pxr::UsdStageRefPtr& stage,
    const char* path,
    const pxr::VtVec3fArray& expected
)
{
    const pxr::UsdGeomPoints points(stage->GetPrimAtPath(pxr::SdfPath(path)));
    pxr::VtVec3fArray values;
    if (!points || !points.GetPointsAttr().Get(&values) || values != expected)
    {
        throw std::runtime_error(std::string("unexpected payload points at ") + path);
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        std::cerr << "expected output root and two tile paths\n";
        return 2;
    }
    try
    {
        const cugeo_proj_usd::PointTileExportTicket emptyTicket;
        if (emptyTicket.valid())
        {
            throw std::runtime_error("default pipeline ticket unexpectedly has state");
        }
        const cugeo_proj_usd::HostCurveTopology curveDefaults;
        const cugeo_proj_usd::HostFeatureMetadata featureDefaults;
        const cugeo_proj_usd::CurveTileOptions curveOptions;
        if (curveDefaults.type != cugeo_proj_usd::CurveType::linear ||
            curveDefaults.basis != cugeo_proj_usd::CurveBasis::none ||
            curveDefaults.wrap != cugeo_proj_usd::CurveWrap::nonperiodic ||
            !featureDefaults.elementFeatureIds.empty() ||
            !featureDefaults.catalog.empty() ||
            curveOptions.overlayPresentation.policy !=
                cugeo_proj_usd::OverlayPresentationPolicy::none)
        {
            throw std::runtime_error("installed curve API has unexpected defaults");
        }
        const cugeo_proj_usd::MeshTileOptions meshOptions;
        if (meshOptions.meshPrimName != "Mesh" ||
            meshOptions.overlayPresentation.policy !=
                cugeo_proj_usd::OverlayPresentationPolicy::none ||
            !meshOptions.overlayPresentation.consumer.empty() ||
            meshOptions.overlayPresentation.constantFactor != 0.0 ||
            meshOptions.overlayPresentation.slopeScaleFactor != 0.0)
        {
            throw std::runtime_error("installed mesh/overlay API has unexpected defaults");
        }
        const cugeo_proj_usd::HostPointInstancerData instancerDefaults;
        const cugeo_proj_usd::PointInstancerTileOptions instancerOptions;
        if (!instancerDefaults.prototypes.empty() ||
            !instancerDefaults.prototypeIndices.empty() ||
            instancerOptions.instancerPrimName != "Instances")
        {
            throw std::runtime_error("installed PointInstancer API has unexpected defaults");
        }
        const cugeo_proj_usd::EllipsoidPatchOptions ellipsoidDefaults;
        if (ellipsoidDefaults.meshPrimName != "EllipsoidPatch" ||
            ellipsoidDefaults.originPolicy != cugeo_proj_usd::OriginPolicy::boundsCentre ||
            ellipsoidDefaults.maximumChordErrorMetres != 1.0 ||
            ellipsoidDefaults.maximumQuantizationErrorMetres != 0.01)
        {
            throw std::runtime_error("installed ellipsoid patch API has unexpected defaults");
        }
        cugeo_proj_usd::PointAssetOptions options;
        options.outputPath = argv[1];
        options.defaultPrimName = "World";
        options.sourceLabel = "clean-install-consumer";
        options.publicationDurability =
            cugeo_proj_usd::PublicationDurability::dataAndDirectory;
        const cugeo_proj_usd::PointAssetResult result =
            cugeo_proj_usd::assemblePointTiles(options, { argv[2], argv[3] });
        const std::array<double, 6> expectedBounds = {
            -5.0, 200.0, -2.0, 110.0, 320.0, 10.0
        };
        if (result.tileCount != 2 || result.sourceCount != 7 ||
            result.authoredCount != 6 || result.failedCount != 1 ||
            result.droppedCount != 1 || result.worldBoundsMetres != expectedBounds ||
            result.semanticFingerprint != "sha256:u3-compatible-operation" ||
            !result.rootPublicationDurable)
        {
            throw std::runtime_error("assembled result does not reproduce the tile contract");
        }

        const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(
            result.outputPath, pxr::UsdStage::LoadAll
        );
        if (!stage || stage->GetDefaultPrim().GetPath() != pxr::SdfPath("/World"))
        {
            throw std::runtime_error("external consumer output did not reopen");
        }
        requirePoints(stage, "/World/TileA/PointsA", pxr::VtVec3fArray{
            pxr::GfVec3f(0.0f, 0.0f, 0.0f), pxr::GfVec3f(10.0f, 10.0f, 3.0f)
        });
        requirePoints(stage, "/World/TileB/PointsB", pxr::VtVec3fArray{
            pxr::GfVec3f(0.0f, 0.0f, 0.0f),
            pxr::GfVec3f(10.0f / 3.0f, 20.0f / 3.0f, 4.0f),
            pxr::GfVec3f(20.0f / 3.0f, 40.0f / 3.0f, 8.0f),
            pxr::GfVec3f(10.0f, 20.0f, 12.0f),
        });

        std::cout << "cugeo-proj-usd/" << cugeo_proj_usd::version()
                  << " asset=" << result.outputPath << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
