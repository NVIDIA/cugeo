// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_export_support.h"

#include <cugeo_proj_usd/geocentric_local_frame.h>
#include <cugeo_proj_usd/point_tile_exporter.h>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/geocentric.hpp>
#include <cugeo/proj/geocentric.h>

#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/points.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace cugeo_proj_usd_test;

struct GeocentricHandles
{
    cugeo::proj::detail::geocentric_prepared_handle prepared;
    cugeo::proj::detail::geocentric_workspace_handle workspace;
};

void runGeocentricCases(CUcontext context, const char* outputArgument)
{
    const std::filesystem::path outputDirectory = std::filesystem::absolute(outputArgument);
    const std::size_t count = 4;
    cugeo_proj_error error{ sizeof(error), 0, {} };
    DeviceStorage deviceStorage;
    allocateDeviceStorage(deviceStorage, count);
    cugeo_proj_usd::PointTileExporter exporter(
        reinterpret_cast<std::uintptr_t>(context), count
    );

    const std::vector<double> geocentricLongitude = {
        2.2945, 2.2946, 2.2947, 2.2948
    };
    const std::vector<double> geocentricLatitude = {
        48.8584, 48.8585, 48.8586, 48.8587
    };
    const std::vector<double> ellipsoidalHeight = { 33.0, 34.0, 35.0, 36.0 };
    std::array<std::vector<double>, 3> ecefReference = {
        std::vector<double>(count),
        std::vector<double>(count),
        std::vector<double>(count),
    };
    std::vector<std::uint8_t> geocentricStatus(count);
    cugeo_proj_geocentric_plan_options_v1 geocentricPlanOptions{
        sizeof(geocentricPlanOptions),
        CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1,
        CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
        3,
        1,
        0,
        0,
        0,
    };
    cugeo_proj_geocentric_plan_v1 geocentricPlan{};
    checkCugeoProj(
        cugeo_proj_geocentric_plan_create_v1(
            &geocentricPlanOptions, &geocentricPlan, &error
        ),
        error,
        "cugeo_proj_geocentric_plan_create_v1"
    );
    cugeo_proj_geocentric_io_v1 geocentricHostIo{};
    geocentricHostIo.abi_size = sizeof(geocentricHostIo);
    geocentricHostIo.x = buffer(const_cast<double*>(geocentricLongitude.data()), count);
    geocentricHostIo.y = buffer(const_cast<double*>(geocentricLatitude.data()), count);
    geocentricHostIo.z = buffer(const_cast<double*>(ellipsoidalHeight.data()), count);
    geocentricHostIo.out_x = buffer(ecefReference[0].data(), count);
    geocentricHostIo.out_y = buffer(ecefReference[1].data(), count);
    geocentricHostIo.out_z = buffer(ecefReference[2].data(), count);
    geocentricHostIo.status = statuses(geocentricStatus.data(), count);
    checkCugeoProj(
        cugeo_proj_geocentric_transform_host_v1(
            &geocentricPlan, &geocentricHostIo, &error
        ),
        error,
        "cugeo_proj_geocentric_transform_host_v1"
    );
    if (!std::all_of(
            geocentricStatus.begin(),
            geocentricStatus.end(),
            [](std::uint8_t value) { return value == CUGEO_PROJ_ROW_OK; }
        ))
    {
        fail("host oracle unexpectedly rejected the geocentric USD fixture");
    }

    if (deviceStorage.z == nullptr)
    {
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&deviceStorage.z), count * sizeof(double)),
            "cudaMalloc(z)"
        );
    }
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.x,
            geocentricLongitude.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(geocentric longitude)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.y,
            geocentricLatitude.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(geocentric latitude)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.z,
            ellipsoidalHeight.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(ellipsoidal height)"
    );

    GeocentricHandles geocentricHandles;
    checkCugeoProj(
        cugeo_proj_geocentric_prepare_cuda(
            &geocentricPlan,
            reinterpret_cast<std::uintptr_t>(context), nullptr,
            geocentricHandles.prepared.output(),
            &error
        ),
        error,
        "cugeo_proj_geocentric_prepare_cuda"
    );
    checkCugeoProj(
        cugeo_proj_geocentric_workspace_create_for_count_v1(
            geocentricHandles.prepared,
            count,
            geocentricHandles.workspace.output(),
            &error
        ),
        error,
        "cugeo_proj_geocentric_workspace_create_for_count_v1"
    );
    cugeo_proj_usd::DevicePointTile geocentricInput;
    geocentricInput.x = buffer(deviceStorage.x, count);
    geocentricInput.y = buffer(deviceStorage.y, count);
    const cugeo_proj_buffer geocentricZ = buffer(deviceStorage.z, count);
    geocentricInput.z = &geocentricZ;
    cugeo_proj_usd::PointTileOptions geocentricOptions;
    geocentricOptions.outputPath = (
        outputDirectory /
        "cugeo-proj-usd-g0-ecef.usdc"
    ).string();
    geocentricOptions.defaultPrimName = "EcefTile";
    geocentricOptions.pointPrimName = "EarthFixedPoints";
    geocentricOptions.sourceLabel = "g0-wgs84-geographic3d-to-ecef-fixture";
    geocentricOptions.heightPolicy = cugeo_proj_usd::HeightPolicy::ellipsoidalToEcef;
    geocentricOptions.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
    geocentricOptions.maximumQuantizationErrorMetres = 0.001;
    geocentricOptions.collectTimings = true;
    prepareOutput(geocentricOptions.outputPath);

    std::vector<double> nonFiniteHeight = ellipsoidalHeight;
    nonFiniteHeight[0] = std::numeric_limits<double>::quiet_NaN();
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.z,
            nonFiniteHeight.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(non-finite ellipsoidal height)"
    );
    cugeo_proj_usd::PointTileOptions nonFiniteHeightOptions = geocentricOptions;
    nonFiniteHeightOptions.outputPath = (
        outputDirectory / "cugeo-proj-usd-g0-nonfinite-z-rejected.usdc"
    ).string();
    nonFiniteHeightOptions.defaultPrimName = "NonFiniteHeightTile";
    prepareOutput(nonFiniteHeightOptions.outputPath);
    bool rejectedNonFiniteHeight = false;
    try
    {
        (void)exporter.exportGeocentricTile(
            geocentricPlan,
            geocentricHandles.prepared,
            geocentricHandles.workspace,
            geocentricInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            nonFiniteHeightOptions
        );
    }
    catch (const std::runtime_error&)
    {
        rejectedNonFiniteHeight = true;
    }
    if (!rejectedNonFiniteHeight)
    {
        fail("geocentric point export accepted a non-finite Z value");
    }
    requireNoPointTileArtifacts(
        nonFiniteHeightOptions.outputPath,
        "non-finite-Z rejection"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.z,
            ellipsoidalHeight.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(restored ellipsoidal height)"
    );

    const cugeo_proj_usd::PointTileResult geocentricResult =
        exporter.exportGeocentricTile(
            geocentricPlan,
            geocentricHandles.prepared,
            geocentricHandles.workspace,
            geocentricInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            geocentricOptions
        );
    requireTimings(geocentricResult, "G0 explicit-height ECEF result");
    if (geocentricResult.sourceCount != count ||
        geocentricResult.authoredCount != count || geocentricResult.failedCount != 0 ||
        geocentricResult.maximumHorizontalQuantizationErrorMetres >
            geocentricOptions.maximumQuantizationErrorMetres ||
        geocentricResult.maximumVerticalQuantizationErrorMetres >
            geocentricOptions.maximumQuantizationErrorMetres)
    {
        fail("direct geocentric USD export violates its all-valid representation contract");
    }

    const pxr::UsdStageRefPtr geocentricStage = pxr::UsdStage::Open(
        geocentricResult.outputPath
    );
    const pxr::UsdGeomPoints geocentricPoints(
        geocentricStage
            ? geocentricStage->GetPrimAtPath(
                  pxr::SdfPath("/EcefTile/EarthFixedPoints")
              )
            : pxr::UsdPrim()
    );
    pxr::VtVec3fArray geocentricLocalPoints;
    if (!geocentricStage || !geocentricPoints ||
        !geocentricPoints.GetPointsAttr().Get(&geocentricLocalPoints) ||
        geocentricLocalPoints.size() != count)
    {
        fail("the reopened direct geocentric USD asset is incomplete");
    }
    const pxr::UsdPrim geocentricRoot = geocentricStage->GetDefaultPrim();
    const pxr::GfVec3d geocentricOrigin =
        usdex::core::getLocalTransform(geocentricRoot).GetTranslation();
    for (std::size_t index = 0; index < count; ++index)
    {
        const double deltaX = geocentricOrigin[0] + geocentricLocalPoints[index][0] -
            ecefReference[0][index];
        const double deltaY = geocentricOrigin[1] + geocentricLocalPoints[index][1] -
            ecefReference[1][index];
        const double deltaZ = geocentricOrigin[2] + geocentricLocalPoints[index][2] -
            ecefReference[2][index];
        if (std::hypot(std::hypot(deltaX, deltaY), deltaZ) >
            geocentricOptions.maximumQuantizationErrorMetres)
        {
            fail("reopened ECEF USD coordinates exceed the representation bound");
        }
    }
    const pxr::VtValue geocentricMetadataValue =
        geocentricRoot.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!geocentricMetadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("the direct geocentric USD asset has no canonical metadata");
    }
    const pxr::VtDictionary& geocentricMetadata =
        geocentricMetadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto geocentricExplain = geocentricMetadata.find("planExplain");
    const auto geocentricPrepared = geocentricMetadata.find("preparedExplain");
    const auto geocentricHeight = geocentricMetadata.find("heightPolicy");
    const auto geocentricAxes = geocentricMetadata.find("axisMapping");
    if (geocentricExplain == geocentricMetadata.end() ||
        !geocentricExplain->second.IsHolding<std::string>() ||
        geocentricExplain->second.UncheckedGet<std::string>().find("EPSG:4978") ==
            std::string::npos ||
        geocentricPrepared == geocentricMetadata.end() ||
        !geocentricPrepared->second.IsHolding<std::string>() ||
        geocentricPrepared->second.UncheckedGet<std::string>().find(
            "cuda-c-geocentric-fp64-v1"
        ) == std::string::npos ||
        geocentricHeight == geocentricMetadata.end() ||
        !geocentricHeight->second.IsHolding<std::string>() ||
        geocentricHeight->second.UncheckedGet<std::string>() !=
            "ellipsoidal-to-ecef" ||
        geocentricAxes == geocentricMetadata.end() ||
        !geocentricAxes->second.IsHolding<std::string>() ||
        geocentricAxes->second.UncheckedGet<std::string>().find("ECEF X,Y,Z") ==
            std::string::npos)
    {
        fail("the direct geocentric USD metadata is incomplete or ambiguous");
    }

    cugeo_proj_usd::PointTileOptions enuOptions = geocentricOptions;
    enuOptions.outputPath = (
        outputDirectory /
        "cugeo-proj-usd-g0-local-enu.usdc"
    ).string();
    enuOptions.defaultPrimName = "EnuTile";
    enuOptions.pointPrimName = "LocalEarthPoints";
    enuOptions.sourceLabel = "g0-wgs84-geographic3d-to-local-enu-fixture";
    enuOptions.originPolicy = cugeo_proj_usd::OriginPolicy::geodeticAnchor;
    enuOptions.geocentricLocalFramePolicy =
        cugeo_proj_usd::GeocentricLocalFramePolicy::eastNorthUp;
    enuOptions.enuAnchor = { 2.2945, 48.8584, 33.0 };
    prepareOutput(enuOptions.outputPath);

    const cugeo_proj_usd::PointTileResult enuResult =
        exporter.exportGeocentricTile(
            geocentricPlan,
            geocentricHandles.prepared,
            geocentricHandles.workspace,
            geocentricInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            enuOptions
        );
    requireTimings(enuResult, "G0 local ENU result");
    const cugeo_proj_usd::Wgs84EnuFrame expectedEnu =
        cugeo_proj_usd::makeWgs84EnuFrame(enuOptions.enuAnchor);
    if (enuResult.sourceCount != count || enuResult.authoredCount != count ||
        enuResult.failedCount != 0 ||
        enuResult.geocentricLocalFramePolicy !=
            cugeo_proj_usd::GeocentricLocalFramePolicy::eastNorthUp ||
        enuResult.originMetres != expectedEnu.ecefOriginMetres ||
        enuResult.localAxisEcefRows != expectedEnu.localAxisEcefRows ||
        enuResult.maximumHorizontalQuantizationErrorMetres >
            enuOptions.maximumQuantizationErrorMetres ||
        enuResult.maximumVerticalQuantizationErrorMetres >
            enuOptions.maximumQuantizationErrorMetres)
    {
        fail("local ENU result violates its explicit representation contract");
    }

    const pxr::UsdStageRefPtr enuStage = pxr::UsdStage::Open(enuResult.outputPath);
    const pxr::UsdPrim enuRoot = enuStage
        ? enuStage->GetDefaultPrim()
        : pxr::UsdPrim();
    const pxr::UsdGeomPoints enuPoints(
        enuStage
            ? enuStage->GetPrimAtPath(
                  pxr::SdfPath("/EnuTile/LocalEarthPoints")
              )
            : pxr::UsdPrim()
    );
    pxr::VtVec3fArray enuLocalPoints;
    const pxr::GfMatrix4d expectedEnuTransform(
        expectedEnu.localAxisEcefRows[0],
        expectedEnu.localAxisEcefRows[1],
        expectedEnu.localAxisEcefRows[2],
        0.0,
        expectedEnu.localAxisEcefRows[3],
        expectedEnu.localAxisEcefRows[4],
        expectedEnu.localAxisEcefRows[5],
        0.0,
        expectedEnu.localAxisEcefRows[6],
        expectedEnu.localAxisEcefRows[7],
        expectedEnu.localAxisEcefRows[8],
        0.0,
        expectedEnu.ecefOriginMetres[0],
        expectedEnu.ecefOriginMetres[1],
        expectedEnu.ecefOriginMetres[2],
        1.0
    );
    if (!enuRoot || !enuPoints ||
        !enuPoints.GetPointsAttr().Get(&enuLocalPoints) ||
        enuLocalPoints.size() != count ||
        usdex::core::getLocalTransformMatrix(enuRoot) != expectedEnuTransform)
    {
        fail("the reopened local ENU asset lost its fp64 local-to-ECEF frame");
    }
    const double enuReconstructionBudget = std::hypot(
        enuOptions.maximumQuantizationErrorMetres,
        enuOptions.maximumQuantizationErrorMetres
    );
    for (std::size_t index = 0; index < count; ++index)
    {
        const pxr::GfVec3d reconstructed = expectedEnuTransform.Transform(
            pxr::GfVec3d(enuLocalPoints[index])
        );
        const double errorX = reconstructed[0] - ecefReference[0][index];
        const double errorY = reconstructed[1] - ecefReference[1][index];
        const double errorZ = reconstructed[2] - ecefReference[2][index];
        if (std::hypot(std::hypot(errorX, errorY), errorZ) >
            enuReconstructionBudget)
        {
            fail("reopened local ENU points exceed their ECEF reconstruction bound");
        }
    }
    const pxr::VtValue enuMetadataValue =
        enuRoot.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!enuMetadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("the local ENU asset has no canonical metadata");
    }
    const pxr::VtDictionary& enuMetadata =
        enuMetadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto enuPolicy = enuMetadata.find("geocentricLocalFramePolicy");
    const auto enuOriginPolicy = enuMetadata.find("originPolicy");
    const auto enuAnchor = enuMetadata.find("enuAnchorGeodeticDegreesMetres");
    const auto enuBasis = enuMetadata.find("localAxisEcefRows");
    const auto enuAxes = enuMetadata.find("axisMapping");
    const pxr::VtVec3dArray expectedBasis{
        pxr::GfVec3d(
            expectedEnu.localAxisEcefRows[0],
            expectedEnu.localAxisEcefRows[1],
            expectedEnu.localAxisEcefRows[2]
        ),
        pxr::GfVec3d(
            expectedEnu.localAxisEcefRows[3],
            expectedEnu.localAxisEcefRows[4],
            expectedEnu.localAxisEcefRows[5]
        ),
        pxr::GfVec3d(
            expectedEnu.localAxisEcefRows[6],
            expectedEnu.localAxisEcefRows[7],
            expectedEnu.localAxisEcefRows[8]
        ),
    };
    if (enuPolicy == enuMetadata.end() ||
        !enuPolicy->second.IsHolding<std::string>() ||
        enuPolicy->second.UncheckedGet<std::string>() != "east-north-up" ||
        enuOriginPolicy == enuMetadata.end() ||
        !enuOriginPolicy->second.IsHolding<std::string>() ||
        enuOriginPolicy->second.UncheckedGet<std::string>() != "geodetic-anchor" ||
        enuAnchor == enuMetadata.end() ||
        !enuAnchor->second.IsHolding<pxr::GfVec3d>() ||
        enuAnchor->second.UncheckedGet<pxr::GfVec3d>() !=
            pxr::GfVec3d(2.2945, 48.8584, 33.0) ||
        enuBasis == enuMetadata.end() ||
        !enuBasis->second.IsHolding<pxr::VtVec3dArray>() ||
        enuBasis->second.UncheckedGet<pxr::VtVec3dArray>() != expectedBasis ||
        enuAxes == enuMetadata.end() ||
        !enuAxes->second.IsHolding<std::string>() ||
        enuAxes->second.UncheckedGet<std::string>().find("East,North,Up") ==
            std::string::npos)
    {
        fail("local ENU metadata is incomplete or contradicts its transform");
    }

    cugeo_proj_usd::PointTileOptions invalidEnuOptions = enuOptions;
    invalidEnuOptions.outputPath = (
        outputDirectory /
        "cugeo-proj-usd-g0-invalid-local-enu.usdc"
    ).string();
    invalidEnuOptions.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
    prepareOutput(invalidEnuOptions.outputPath);
    bool rejectedImplicitEnuOrigin = false;
    try
    {
        (void)exporter.exportGeocentricTile(
            geocentricPlan,
            geocentricHandles.prepared,
            geocentricHandles.workspace,
            geocentricInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            invalidEnuOptions
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedImplicitEnuOrigin = true;
    }
    if (!rejectedImplicitEnuOrigin ||
        std::filesystem::exists(invalidEnuOptions.outputPath))
    {
        fail("local ENU export accepted an implicit bounds-derived origin");
    }

    std::array<std::vector<double>, 3> zeroHeightReference = {
        std::vector<double>(count),
        std::vector<double>(count),
        std::vector<double>(count),
    };
    cugeo_proj_geocentric_plan_options_v1 promotionPlanOptions{
        sizeof(promotionPlanOptions),
        CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1,
        CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
        2,
        1,
        0,
        0,
        0,
    };
    cugeo_proj_geocentric_plan_v1 promotionPlan{};
    checkCugeoProj(
        cugeo_proj_geocentric_plan_create_v1(
            &promotionPlanOptions, &promotionPlan, &error
        ),
        error,
        "cugeo_proj_geocentric_plan_create_v1(height-zero promotion)"
    );
    std::fill(geocentricStatus.begin(), geocentricStatus.end(), 255);
    cugeo_proj_geocentric_io_v1 promotionHostIo = geocentricHostIo;
    promotionHostIo.z = unusedBuffer();
    promotionHostIo.out_x = buffer(zeroHeightReference[0].data(), count);
    promotionHostIo.out_y = buffer(zeroHeightReference[1].data(), count);
    promotionHostIo.out_z = buffer(zeroHeightReference[2].data(), count);
    promotionHostIo.status = statuses(geocentricStatus.data(), count);
    checkCugeoProj(
        cugeo_proj_geocentric_transform_host_v1(
            &promotionPlan, &promotionHostIo, &error
        ),
        error,
        "cugeo_proj_geocentric_transform_host_v1(constant-height oracle)"
    );

    cugeo_proj_usd::DevicePointTile heightlessInput;
    heightlessInput.x = buffer(deviceStorage.x, count);
    heightlessInput.y = buffer(deviceStorage.y, count);
    cugeo_proj_usd::PointTileOptions heightlessOptions = geocentricOptions;
    heightlessOptions.outputPath = (
        outputDirectory /
        "cugeo-proj-usd-g0-heightless-ecef.usdc"
    ).string();
    heightlessOptions.defaultPrimName = "HeightlessEcefTile";
    heightlessOptions.sourceLabel = "g0-epsg4326-plus-constant-height-to-ecef-fixture";
    heightlessOptions.heightPolicy =
        cugeo_proj_usd::HeightPolicy::constantEllipsoidalHeightToEcef;
    heightlessOptions.constantEllipsoidalHeightMetres = 0.0;
    prepareOutput(heightlessOptions.outputPath);
    GeocentricHandles promotionHandles;
    checkCugeoProj(
        cugeo_proj_geocentric_prepare_cuda(
            &promotionPlan,
            reinterpret_cast<std::uintptr_t>(context), nullptr,
            promotionHandles.prepared.output(),
            &error
        ),
        error,
        "cugeo_proj_geocentric_prepare_cuda(height-zero promotion)"
    );
    checkCugeoProj(
        cugeo_proj_geocentric_workspace_create_for_count_v1(
            promotionHandles.prepared, count, promotionHandles.workspace.output(), &error
        ),
        error,
        "cugeo_proj_geocentric_workspace_create_for_count_v1(height-zero promotion)"
    );
    const cugeo_proj_usd::PointTileResult heightlessResult =
        exporter.exportGeocentricTile(
            promotionPlan,
            promotionHandles.prepared,
            promotionHandles.workspace,
            heightlessInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            heightlessOptions
        );
    requireTimings(heightlessResult, "G0 fixed-height ECEF result");
    const pxr::UsdStageRefPtr heightlessStage = pxr::UsdStage::Open(
        heightlessResult.outputPath
    );
    const pxr::UsdPrim heightlessRoot = heightlessStage
        ? heightlessStage->GetDefaultPrim()
        : pxr::UsdPrim();
    const pxr::UsdGeomPoints heightlessPoints(
        heightlessStage
            ? heightlessStage->GetPrimAtPath(
                  pxr::SdfPath("/HeightlessEcefTile/EarthFixedPoints")
              )
            : pxr::UsdPrim()
    );
    pxr::VtVec3fArray heightlessLocalPoints;
    if (!heightlessRoot || !heightlessPoints ||
        !heightlessPoints.GetPointsAttr().Get(&heightlessLocalPoints) ||
        heightlessLocalPoints.size() != count)
    {
        fail("the reopened constant-height ECEF asset is incomplete");
    }
    const pxr::GfVec3d heightlessOrigin =
        usdex::core::getLocalTransform(heightlessRoot).GetTranslation();
    for (std::size_t index = 0; index < count; ++index)
    {
        const double deltaX = heightlessOrigin[0] + heightlessLocalPoints[index][0] -
            zeroHeightReference[0][index];
        const double deltaY = heightlessOrigin[1] + heightlessLocalPoints[index][1] -
            zeroHeightReference[1][index];
        const double deltaZ = heightlessOrigin[2] + heightlessLocalPoints[index][2] -
            zeroHeightReference[2][index];
        if (std::hypot(std::hypot(deltaX, deltaY), deltaZ) >
            heightlessOptions.maximumQuantizationErrorMetres)
        {
            fail("constant-height ECEF USD coordinates exceed the representation bound");
        }
    }
    const pxr::VtValue heightlessMetadataValue =
        heightlessRoot.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!heightlessMetadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("the constant-height ECEF asset has no canonical metadata");
    }
    const pxr::VtDictionary& heightlessMetadata =
        heightlessMetadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto heightlessPolicy = heightlessMetadata.find("heightPolicy");
    const auto heightlessValue = heightlessMetadata.find(
        "constantEllipsoidalHeightMetres"
    );
    if (heightlessPolicy == heightlessMetadata.end() ||
        !heightlessPolicy->second.IsHolding<std::string>() ||
        heightlessPolicy->second.UncheckedGet<std::string>() !=
            "constant-ellipsoidal-height-to-ecef" ||
        heightlessValue == heightlessMetadata.end() ||
        !heightlessValue->second.IsHolding<double>() ||
        heightlessValue->second.UncheckedGet<double>() != 0.0)
    {
        fail("the constant-height promotion is not explicit in USD metadata");
    }

    auto exportProjectedHeightZero = [&](
        std::uint32_t profile,
        const std::vector<double>& sourceX,
        const std::vector<double>& sourceY,
        const std::string& sourceCrs,
        const std::string& method,
        const std::string& componentArtifact,
        const std::string& fileName,
        const std::string& rootName,
        const std::string& sourceLabel
    ) {
        std::array<std::vector<double>, 3> reference = {
            std::vector<double>(count),
            std::vector<double>(count),
            std::vector<double>(count),
        };
        cugeo_proj_geocentric_plan_options_v1 planOptions{
            sizeof(planOptions),
            profile,
            CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
            2,
            1,
            0,
            0,
            0,
        };
        cugeo_proj_geocentric_plan_v1 plan{};
        checkCugeoProj(
            cugeo_proj_geocentric_plan_create_v1(&planOptions, &plan, &error),
            error,
            "cugeo_proj_geocentric_plan_create_v1(projected height-zero promotion)"
        );
        std::fill(geocentricStatus.begin(), geocentricStatus.end(), 255);
        cugeo_proj_geocentric_io_v1 hostIo = geocentricHostIo;
        hostIo.x = buffer(const_cast<double*>(sourceX.data()), count);
        hostIo.y = buffer(const_cast<double*>(sourceY.data()), count);
        hostIo.z = unusedBuffer();
        hostIo.out_x = buffer(reference[0].data(), count);
        hostIo.out_y = buffer(reference[1].data(), count);
        hostIo.out_z = buffer(reference[2].data(), count);
        hostIo.status = statuses(geocentricStatus.data(), count);
        checkCugeoProj(
            cugeo_proj_geocentric_transform_host_v1(&plan, &hostIo, &error),
            error,
            "cugeo_proj_geocentric_transform_host_v1(projected height-zero oracle)"
        );
        if (!std::all_of(
                geocentricStatus.begin(),
                geocentricStatus.end(),
                [](std::uint8_t value) { return value == CUGEO_PROJ_ROW_OK; }
            ))
        {
            fail("host oracle unexpectedly rejected a projected ECEF fixture");
        }
        checkCuda(
            cudaMemcpyAsync(
                deviceStorage.x,
                sourceX.data(),
                count * sizeof(double),
                cudaMemcpyHostToDevice,
                deviceStorage.stream
            ),
            "cudaMemcpyAsync(projected ECEF easting)"
        );
        checkCuda(
            cudaMemcpyAsync(
                deviceStorage.y,
                sourceY.data(),
                count * sizeof(double),
                cudaMemcpyHostToDevice,
                deviceStorage.stream
            ),
            "cudaMemcpyAsync(projected ECEF northing)"
        );

        GeocentricHandles handles;
        checkCugeoProj(
            cugeo_proj_geocentric_prepare_cuda(
                &plan,
                reinterpret_cast<std::uintptr_t>(context), nullptr,
                handles.prepared.output(),
                &error
            ),
            error,
            "cugeo_proj_geocentric_prepare_cuda(projected height-zero promotion)"
        );
        checkCugeoProj(
            cugeo_proj_geocentric_workspace_create_for_count_v1(
                handles.prepared, count, handles.workspace.output(), &error
            ),
            error,
            "cugeo_proj_geocentric_workspace_create_for_count_v1(projected height-zero promotion)"
        );
        cugeo_proj_usd::PointTileOptions tileOptions = heightlessOptions;
        tileOptions.outputPath = (
            outputDirectory / fileName
        ).string();
        tileOptions.defaultPrimName = rootName;
        tileOptions.sourceLabel = sourceLabel;
        prepareOutput(tileOptions.outputPath);
        const cugeo_proj_usd::PointTileResult tileResult = exporter.exportGeocentricTile(
            plan,
            handles.prepared,
            handles.workspace,
            heightlessInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            tileOptions
        );
        requireTimings(tileResult, "G0 projected fixed-height ECEF result");
        if (tileResult.sourceCount != count || tileResult.authoredCount != count ||
            tileResult.failedCount != 0 ||
            tileResult.maximumHorizontalQuantizationErrorMetres >
                tileOptions.maximumQuantizationErrorMetres ||
            tileResult.maximumVerticalQuantizationErrorMetres >
                tileOptions.maximumQuantizationErrorMetres)
        {
            fail("direct projected ECEF export violates its representation contract");
        }

        const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(tileResult.outputPath);
        const pxr::UsdPrim root = stage ? stage->GetDefaultPrim() : pxr::UsdPrim();
        const pxr::UsdGeomPoints points(
            stage
                ? stage->GetPrimAtPath(
                      pxr::SdfPath("/" + rootName + "/" + tileOptions.pointPrimName)
                  )
                : pxr::UsdPrim()
        );
        pxr::VtVec3fArray localPoints;
        if (!root || !points || !points.GetPointsAttr().Get(&localPoints) ||
            localPoints.size() != count)
        {
            fail("the reopened projected constant-height ECEF asset is incomplete");
        }
        const pxr::GfVec3d origin =
            usdex::core::getLocalTransform(root).GetTranslation();
        for (std::size_t index = 0; index < count; ++index)
        {
            const double deltaX = origin[0] + localPoints[index][0] - reference[0][index];
            const double deltaY = origin[1] + localPoints[index][1] - reference[1][index];
            const double deltaZ = origin[2] + localPoints[index][2] - reference[2][index];
            if (std::hypot(std::hypot(deltaX, deltaY), deltaZ) >
                tileOptions.maximumQuantizationErrorMetres)
            {
                fail("projected ECEF USD coordinates exceed the representation bound");
            }
        }
        const pxr::VtValue metadataValue =
            root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
        if (!metadataValue.IsHolding<pxr::VtDictionary>())
        {
            fail("the projected constant-height ECEF asset has no canonical metadata");
        }
        const pxr::VtDictionary& metadata =
            metadataValue.UncheckedGet<pxr::VtDictionary>();
        const auto explain = metadata.find("planExplain");
        const auto preparedExplain = metadata.find("preparedExplain");
        const auto axes = metadata.find("axisMapping");
        const auto policy = metadata.find("heightPolicy");
        const auto value = metadata.find("constantEllipsoidalHeightMetres");
        if (explain == metadata.end() ||
            !explain->second.IsHolding<std::string>() ||
            explain->second.UncheckedGet<std::string>().find(sourceCrs) ==
                std::string::npos ||
            explain->second.UncheckedGet<std::string>().find(method) ==
                std::string::npos ||
            preparedExplain == metadata.end() ||
            !preparedExplain->second.IsHolding<std::string>() ||
            preparedExplain->second.UncheckedGet<std::string>().find(componentArtifact) ==
                std::string::npos ||
            preparedExplain->second.UncheckedGet<std::string>().find(
                "cuda-c-geocentric-fp64-v1"
            ) == std::string::npos ||
            axes == metadata.end() || !axes->second.IsHolding<std::string>() ||
            axes->second.UncheckedGet<std::string>().find(sourceCrs) ==
                std::string::npos ||
            axes->second.UncheckedGet<std::string>().find("EPSG:4326") ==
                std::string::npos ||
            policy == metadata.end() || !policy->second.IsHolding<std::string>() ||
            policy->second.UncheckedGet<std::string>() !=
                "constant-ellipsoidal-height-to-ecef" ||
            value == metadata.end() || !value->second.IsHolding<double>() ||
            value->second.UncheckedGet<double>() != 0.0)
        {
            fail("the projected ECEF metadata is incomplete or ambiguous");
        }
        return tileResult;
    };

    constexpr double webMercatorSemiMajorMetres = 6378137.0;
    constexpr double radiansPerDegree =
        0.017453292519943295769236907684886127;
    std::vector<double> webMercatorEasting(count);
    std::vector<double> webMercatorNorthing(count);
    for (std::size_t index = 0; index < count; ++index)
    {
        const double latitudeRadians = geocentricLatitude[index] * radiansPerDegree;
        webMercatorEasting[index] =
            webMercatorSemiMajorMetres * geocentricLongitude[index] * radiansPerDegree;
        webMercatorNorthing[index] = webMercatorSemiMajorMetres *
            std::log(std::tan(0.25 * std::acos(-1.0) + 0.5 * latitudeRadians));
    }
    const cugeo_proj_usd::PointTileResult projectedHeightlessResult =
        exportProjectedHeightZero(
            CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1,
            webMercatorEasting,
            webMercatorNorthing,
            "EPSG:3857",
            "INVERSE(EPSG):1024",
            "cuda-c-cylindrical-fp64-v1",
            "cugeo-proj-usd-g0-webmerc-heightless-ecef.usdc",
            "WebMercatorHeightlessEcefTile",
            "g0-epsg3857-plus-constant-height-to-ecef-fixture"
        );
    const std::vector<double> utm31nEasting = {
        448252.0013753649, 448259.4393359438, 448266.877267477, 448274.31516996433
    };
    const std::vector<double> utm31nNorthing = {
        5411954.909947274, 5411965.9580715075, 5411977.006205637, 5411988.054349664
    };
    const cugeo_proj_usd::PointTileResult utm31nHeightlessResult =
        exportProjectedHeightZero(
            CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1,
            utm31nEasting,
            utm31nNorthing,
            "EPSG:32631",
            "INVERSE(EPSG):9807",
            "cuda-c-poder-engsager6-v2",
            "cugeo-proj-usd-g0-utm31n-heightless-ecef.usdc",
            "Utm31nHeightlessEcefTile",
            "g0-epsg32631-plus-constant-height-to-ecef-fixture"
        );

    requireNoTemporaryPointAssets(outputDirectory);
    std::cout << "cugeo_proj_usd_version=" << cugeo_proj_usd::version() << '\n'
              << "ecef_points=" << geocentricResult.authoredCount << '\n'
              << "heightless_ecef_points=" << heightlessResult.authoredCount << '\n'
              << "webmerc_heightless_ecef_points="
              << projectedHeightlessResult.authoredCount << '\n'
              << "utm31n_heightless_ecef_points="
              << utm31nHeightlessResult.authoredCount << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    return runDeviceExportTest(
        argc, argv, "expected one output directory", "geocentric device export", runGeocentricCases
    );
}
