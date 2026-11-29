// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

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

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace cugeo_proj_usd_test
{

[[noreturn]] inline void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

inline void createTile(
    const std::filesystem::path& path,
    const std::string& rootName,
    const std::string& pointName,
    const std::string& fingerprint,
    std::int64_t sourceCount,
    std::int64_t authoredCount,
    std::int64_t droppedCount,
    const std::array<double, 6>& bounds,
    const std::string& explainSchema = "cugeo.proj.explain.v3",
    const std::string& heightPolicy = "zero",
    const std::string& invalidRowPolicy = "drop",
    bool localEnu = false
)
{
    pxr::TfErrorMark errorMark;
    const std::string authoringMetadata = "cugeo-proj-usd U3 synthetic tile";
    const pxr::TfToken defaultPrimName = usdex::core::getValidPrimName(rootName);
    pxr::UsdStageRefPtr stage = usdex::core::createStage(
        path.string(),
        defaultPrimName.GetString(),
        pxr::UsdGeomTokens->z,
        pxr::UsdGeomLinearUnits::meters,
        authoringMetadata
    );
    if (!stage)
    {
        fail("could not create synthetic tile " + path.string());
    }
    const pxr::SdfPath rootPath =
        pxr::SdfPath::AbsoluteRootPath().AppendChild(defaultPrimName);
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        fail("could not define synthetic tile root");
    }
    const cugeo_proj_usd::Wgs84EnuFrame enuFrame = localEnu
        ? cugeo_proj_usd::makeWgs84EnuFrame({ 0.0, 0.0, 0.0 })
        : cugeo_proj_usd::Wgs84EnuFrame{};
    const pxr::GfVec3d rootOrigin = localEnu
        ? pxr::GfVec3d(
              enuFrame.ecefOriginMetres[0],
              enuFrame.ecefOriginMetres[1],
              enuFrame.ecefOriginMetres[2]
          )
        : pxr::GfVec3d(bounds[0], bounds[1], bounds[2]);
    const std::array<double, 9> localAxes = localEnu
        ? enuFrame.localAxisEcefRows
        : std::array<double, 9>{
              1.0, 0.0, 0.0,
              0.0, 1.0, 0.0,
              0.0, 0.0, 1.0,
          };
    const pxr::GfMatrix4d rootTransform(
        localAxes[0], localAxes[1], localAxes[2], 0.0,
        localAxes[3], localAxes[4], localAxes[5], 0.0,
        localAxes[6], localAxes[7], localAxes[8], 0.0,
        rootOrigin[0], rootOrigin[1], rootOrigin[2], 1.0
    );
    if (!usdex::core::setLocalTransform(root, rootTransform))
    {
        fail("could not author synthetic tile origin");
    }
    pxr::VtVec3fArray points;
    pxr::VtInt64Array ids;
    points.reserve(static_cast<std::size_t>(authoredCount));
    ids.reserve(static_cast<std::size_t>(authoredCount));
    for (std::int64_t index = 0; index < authoredCount; ++index)
    {
        const double fraction = authoredCount == 1
            ? 0.0
            : static_cast<double>(index) / static_cast<double>(authoredCount - 1);
        const pxr::GfVec3d world(
            bounds[0] + (bounds[3] - bounds[0]) * fraction,
            bounds[1] + (bounds[4] - bounds[1]) * fraction,
            bounds[2] + (bounds[5] - bounds[2]) * fraction
        );
        const pxr::GfVec3d delta = world - rootOrigin;
        points.push_back(pxr::GfVec3f(
            static_cast<float>(
                localAxes[0] * delta[0] + localAxes[1] * delta[1] +
                localAxes[2] * delta[2]
            ),
            static_cast<float>(
                localAxes[3] * delta[0] + localAxes[4] * delta[1] +
                localAxes[5] * delta[2]
            ),
            static_cast<float>(
                localAxes[6] * delta[0] + localAxes[7] * delta[1] +
                localAxes[8] * delta[2]
            )
        ));
        ids.push_back(index + 1);
    }
    usdex::core::NameCache names;
    const pxr::TfToken validPointName = names.getPrimName(root.GetPrim(), pointName);
    if (!usdex::core::definePointCloud(
            root.GetPrim(), validPointName.GetString(), points, ids
        ) ||
        !usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        fail("could not author synthetic tile geometry");
    }

    const bool geocentric = explainSchema == "cugeo.proj.geocentric-plan.v1";
    const std::string explain =
        "{\"schema\":\"" + explainSchema + "\",\"semantic_fingerprint\":\"" +
        fingerprint + "\",\"source_crs\":\"EPSG:4326\",\"target_crs\":\"" +
        (geocentric ? "EPSG:4978" : "EPSG:32631") +
        "\",\"target_coordinate_kind\":\"" +
        (geocentric ? "geocentric" : "projected-linear") + "\"}";
    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(std::string("cugeo.proj.usd.metadata.v1"));
    metadata["adapterVersion"] = pxr::VtValue(std::string("0.1.0"));
    metadata["cugeoProjVersion"] = pxr::VtValue(std::string("0.1.0"));
    metadata["cugeoProjAbi"] = pxr::VtValue(std::int64_t{ 1 });
    metadata["planExplain"] = pxr::VtValue(explain);
    metadata["preparedExplain"] = pxr::VtValue(
        std::string("{\"schema\":\"cugeo.proj.prepared-explain.v1\",") +
        "\"semantic_fingerprint\":\"" + fingerprint +
        "\",\"artifact_fingerprint\":\"sha256:u3-synthetic-artifact\"}"
    );
    metadata["exportMode"] = pxr::VtValue(std::string("bake-to-target"));
    metadata["crsSchemaMode"] = pxr::VtValue(std::string("disabled"));
    metadata["axisMapping"] = pxr::VtValue(
        std::string(localEnu ? "ECEF X,Y,Z -> local East,North,Up"
                            : geocentric ? "ECEF X,Y,Z -> USD X,Y,Z"
                               : "easting,northing,height -> USD X,Y,Z")
    );
    metadata["targetXUnitToMetre"] = pxr::VtValue(1.0);
    metadata["targetYUnitToMetre"] = pxr::VtValue(1.0);
    metadata["heightPolicy"] = pxr::VtValue(heightPolicy);
    metadata["invalidRowPolicy"] = pxr::VtValue(invalidRowPolicy);
    metadata["originPolicy"] = pxr::VtValue(
        std::string(localEnu ? "geodetic-anchor" : "bounds-centre")
    );
    metadata["geocentricLocalFramePolicy"] = pxr::VtValue(
        std::string(localEnu ? "east-north-up" : "ecef-axes")
    );
    if (localEnu)
    {
        metadata["enuAnchorGeodeticDegreesMetres"] = pxr::VtValue(
            pxr::GfVec3d(0.0, 0.0, 0.0)
        );
        metadata["localAxisEcefRows"] = pxr::VtValue(pxr::VtVec3dArray{
            pxr::GfVec3d(localAxes[0], localAxes[1], localAxes[2]),
            pxr::GfVec3d(localAxes[3], localAxes[4], localAxes[5]),
            pxr::GfVec3d(localAxes[6], localAxes[7], localAxes[8]),
        });
    }
    metadata["hostArrayStorage"] = pxr::VtValue(
        std::string("pinned-foreign-vtarray")
    );
    metadata["requestedQuantizationErrorMetres"] = pxr::VtValue(0.001);
    metadata["observedHorizontalQuantizationErrorMetres"] = pxr::VtValue(0.0005);
    metadata["observedVerticalQuantizationErrorMetres"] = pxr::VtValue(0.00025);
    metadata["sourceCount"] = pxr::VtValue(sourceCount);
    metadata["authoredCount"] = pxr::VtValue(authoredCount);
    metadata["failedCount"] = pxr::VtValue(droppedCount);
    metadata["droppedCount"] = pxr::VtValue(droppedCount);
    metadata["idsAuthored"] = pxr::VtValue(true);
    metadata["sourceIdSummaryKind"] = pxr::VtValue(std::string("authored-id-min-max"));
    metadata["sourceIdMinimum"] = pxr::VtValue(std::int64_t{ 1 });
    metadata["sourceIdMaximum"] = pxr::VtValue(authoredCount);
    metadata["sourceLabel"] = pxr::VtValue(std::string("u3-synthetic-tile"));
    metadata["tileOriginMetres"] = pxr::VtValue(rootOrigin);
    pxr::VtVec3fArray localBounds;
    if (!pxr::UsdGeomPoints(root.GetPrim().GetChild(validPointName))
             .GetExtentAttr()
             .Get(&localBounds))
    {
        fail("could not read synthetic tile local bounds");
    }
    metadata["localBoundsMetres"] = pxr::VtValue(localBounds);
    metadata["worldBoundsMetres"] = pxr::VtValue(pxr::VtVec3dArray{
        pxr::GfVec3d(bounds[0], bounds[1], bounds[2]),
        pxr::GfVec3d(bounds[3], bounds[4], bounds[5]),
    });
    root.GetPrim().SetCustomDataByKey(pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata));
    usdex::core::saveStage(stage, authoringMetadata, "assembly fixture");
    if (!errorMark.IsClean())
    {
        fail("OpenUSD diagnosed an error while writing a synthetic tile");
    }
    stage.Reset();
    if (!pxr::UsdStage::Open(path.string()))
    {
        fail("synthetic tile could not be reopened");
    }
}

inline void replaceTileMetadata(
    const std::filesystem::path& path,
    const std::string& name,
    const pxr::VtValue& replacement
)
{
    pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(path.string());
    if (!stage || !stage->GetDefaultPrim())
    {
        fail("could not reopen synthetic tile for metadata mutation");
    }
    const pxr::VtValue metadataValue =
        stage->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("synthetic tile has no metadata to mutate");
    }
    pxr::VtDictionary metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
    metadata[name] = replacement;
    stage->GetDefaultPrim().SetCustomDataByKey(
        pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata)
    );
    if (!stage->GetRootLayer()->Save())
    {
        fail("could not persist synthetic tile metadata mutation");
    }
}

inline std::int64_t requireCount(const pxr::VtDictionary& metadata, const std::string& name)
{
    const auto value = metadata.find(name);
    if (value == metadata.end() || !value->second.IsHolding<std::int64_t>())
    {
        fail("root metadata is missing int64 field " + name);
    }
    return value->second.UncheckedGet<std::int64_t>();
}

} // namespace cugeo_proj_usd_test
