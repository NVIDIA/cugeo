// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_export_support.h"

#include <cugeo_proj_usd/point_tile_exporter.h>

#include <cugeo/proj/proj.h>
#include <cugeo/proj/transform.hpp>

#include <usdex/core/XformAlgo.h>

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

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace cugeo_proj_usd_test;

void runDropPolicyCases(CUcontext context, const char* outputArgument)
{
    const std::filesystem::path outputDirectory = std::filesystem::absolute(outputArgument);
    const std::size_t count = 4;
    CuprojHandles handles;
    cugeo_proj_error error{ sizeof(error), 0, {} };
    cugeo_proj_plan_options planOptions{
        sizeof(planOptions), 4326, 32631, 2, 1, 0, 0, 0
    };
    checkCugeoProj(
        cugeo_proj_plan_create(&planOptions, 0, 0, nullptr,  handles.plan.output(), &error), error, "cugeo_proj_plan_create"
    );
    DeviceStorage deviceStorage;
    allocateDeviceStorage(deviceStorage, count);
    checkCugeoProj(
        cugeo_proj_prepare_cuda(
            handles.plan, reinterpret_cast<std::uintptr_t>(context), nullptr, 0, 0, nullptr,  handles.prepared.output(), &error
        ),
        error,
        "cugeo_proj_prepare_cuda"
    );
    checkCugeoProj(
        cugeo_proj_workspace_create(handles.prepared, 0, 0, nullptr,  handles.workspace.output(), &error),
        error,
        "cugeo_proj_workspace_create"
    );
    cugeo_proj_usd::PointTileExporter exporter(
        reinterpret_cast<std::uintptr_t>(context), count
    );

    const std::vector<double> dropLongitude = { 2.999, 3.0, 3.001, 10.0 };
    const std::vector<double> dropLatitude = { 0.0, 0.001, 0.002, 0.003 };
    const std::array<std::uint8_t, 1> dropValidity = { 0b00001101 };
    const std::array<std::int64_t, 4> dropIds = { 101, 102, 103, 104 };
    checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceStorage.validity), dropValidity.size()
        ),
        "cudaMalloc(validity)"
    );
    checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceStorage.ids), dropIds.size() * sizeof(std::int64_t)
        ),
        "cudaMalloc(ids)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.x,
            dropLongitude.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(drop x)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.y,
            dropLatitude.data(),
            count * sizeof(double),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(drop y)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.validity,
            dropValidity.data(),
            dropValidity.size(),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(validity)"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.ids,
            dropIds.data(),
            dropIds.size() * sizeof(std::int64_t),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(ids)"
    );

    std::vector<double> dropReferenceX(count);
    std::vector<double> dropReferenceY(count);
    std::vector<std::uint8_t> dropReferenceStatus(count);
    cugeo_proj_bitmap hostValidity{
        sizeof(cugeo_proj_bitmap),
        0,
        const_cast<std::uint8_t*>(dropValidity.data()),
        dropValidity.size(),
        0,
        count,
    };
    cugeo_proj_transform_io dropHostIo{};
    dropHostIo.abi_size = sizeof(dropHostIo);
    dropHostIo.x = buffer(const_cast<double*>(dropLongitude.data()), count);
    dropHostIo.y = buffer(const_cast<double*>(dropLatitude.data()), count);
    dropHostIo.out_x = buffer(dropReferenceX.data(), count);
    dropHostIo.out_y = buffer(dropReferenceY.data(), count);
    dropHostIo.input_validity = &hostValidity;
    dropHostIo.status = statuses(dropReferenceStatus.data(), count);
    checkCugeoProj(
        cugeo_proj_transform_host(handles.plan, &dropHostIo, 0, 0, nullptr,  &error),
        error,
        "cugeo_proj_transform_host(drop oracle)"
    );
    const std::array<std::size_t, 2> retainedRows = { 0, 2 };
    if (dropReferenceStatus[0] != CUGEO_PROJ_ROW_OK ||
        dropReferenceStatus[1] != CUGEO_PROJ_ROW_NULL_INPUT ||
        dropReferenceStatus[2] != CUGEO_PROJ_ROW_OK ||
        dropReferenceStatus[3] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN)
    {
        fail("drop fixture does not have the expected independent row classes");
    }

    cugeo_proj_bitmap deviceValidity{
        sizeof(cugeo_proj_bitmap),
        0,
        deviceStorage.validity,
        dropValidity.size(),
        0,
        count,
    };
    cugeo_proj_buffer deviceIds = buffer(deviceStorage.ids, count);
    cugeo_proj_usd::DevicePointTile dropInput;
    dropInput.x = buffer(deviceStorage.x, count);
    dropInput.y = buffer(deviceStorage.y, count);
    dropInput.inputValidity = &deviceValidity;
    dropInput.ids = &deviceIds;
    cugeo_proj_usd::PointTileOptions dropOptions;
    dropOptions.outputPath = (
        outputDirectory /
        "cugeo-proj-usd-u2-drop.usdc"
    ).string();
    dropOptions.defaultPrimName = "CompactedTile";
    dropOptions.pointPrimName = "RetainedPoints";
    dropOptions.sourceLabel = "u2-mixed-validity-stable-id-fixture";
    dropOptions.invalidRowPolicy = cugeo_proj_usd::InvalidRowPolicy::drop;
    dropOptions.originPolicy = cugeo_proj_usd::OriginPolicy::boundsCentre;
    dropOptions.maximumQuantizationErrorMetres = 0.001;
    dropOptions.collectTimings = true;
    prepareOutput(dropOptions.outputPath);

    const std::array<std::uint8_t, 1> allInvalidValidity = { 0 };
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.validity,
            allInvalidValidity.data(),
            allInvalidValidity.size(),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(all-invalid validity)"
    );
    cugeo_proj_usd::PointTileOptions allInvalidOptions = dropOptions;
    allInvalidOptions.outputPath = (
        outputDirectory / "cugeo-proj-usd-u2-all-invalid-rejected.usdc"
    ).string();
    allInvalidOptions.defaultPrimName = "AllInvalidTile";
    prepareOutput(allInvalidOptions.outputPath);
    bool rejectedAllInvalid = false;
    try
    {
        (void)exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            dropInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            allInvalidOptions
        );
    }
    catch (const std::runtime_error&)
    {
        rejectedAllInvalid = true;
    }
    if (!rejectedAllInvalid)
    {
        fail("point tile drop policy accepted an all-invalid input");
    }
    requireNoPointTileArtifacts(
        allInvalidOptions.outputPath,
        "all-invalid rejection"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.validity,
            dropValidity.data(),
            dropValidity.size(),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(restored mixed validity)"
    );

    const std::array<std::int64_t, 4> duplicateDropIds = {
        101, 102, 101, 104
    };
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.ids,
            duplicateDropIds.data(),
            duplicateDropIds.size() * sizeof(std::int64_t),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(duplicate IDs)"
    );
    cugeo_proj_usd::PointTileOptions duplicateIdOptions = dropOptions;
    duplicateIdOptions.outputPath = (
        outputDirectory / "cugeo-proj-usd-u2-duplicate-ids-rejected.usdc"
    ).string();
    duplicateIdOptions.defaultPrimName = "DuplicateIdTile";
    prepareOutput(duplicateIdOptions.outputPath);
    bool rejectedDuplicateIds = false;
    try
    {
        (void)exporter.exportTile(
            handles.plan,
            handles.prepared,
            handles.workspace,
            dropInput,
            reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
            duplicateIdOptions
        );
    }
    catch (const std::invalid_argument&)
    {
        rejectedDuplicateIds = true;
    }
    if (!rejectedDuplicateIds)
    {
        fail("point tile export accepted duplicate authored stable IDs");
    }
    requireNoPointTileArtifacts(
        duplicateIdOptions.outputPath,
        "duplicate-ID rejection"
    );
    checkCuda(
        cudaMemcpyAsync(
            deviceStorage.ids,
            dropIds.data(),
            dropIds.size() * sizeof(std::int64_t),
            cudaMemcpyHostToDevice,
            deviceStorage.stream
        ),
        "cudaMemcpyAsync(restored unique IDs)"
    );

    const cugeo_proj_usd::PointTileResult dropResult = exporter.exportTile(
        handles.plan,
        handles.prepared,
        handles.workspace,
        dropInput,
        reinterpret_cast<std::uintptr_t>(deviceStorage.stream),
        dropOptions
    );
    requireTimings(dropResult, "U2 compacted result");
    if (dropResult.sourceCount != count || dropResult.authoredCount != retainedRows.size() ||
        dropResult.failedCount != 2 || dropResult.droppedCount != 2 ||
        !dropResult.idsAuthored)
    {
        fail("U2 drop result does not preserve the expected counts and ID contract");
    }

    pxr::UsdStageRefPtr dropStage = pxr::UsdStage::Open(dropResult.outputPath);
    if (!dropStage)
    {
        fail("the compacted U2 asset could not be reopened");
    }
    const pxr::UsdGeomPoints dropPoints(dropStage->GetPrimAtPath(
        pxr::SdfPath("/CompactedTile/RetainedPoints")
    ));
    pxr::VtVec3fArray compactedPoints;
    pxr::VtInt64Array compactedIds;
    if (!dropPoints ||
        !dropPoints.GetPointsAttr().Get(&compactedPoints) ||
        !dropPoints.GetIdsAttr().Get(&compactedIds) ||
        compactedPoints.size() != retainedRows.size() ||
        compactedIds.size() != retainedRows.size())
    {
        fail("the reopened compacted point cloud is incomplete");
    }
    const pxr::GfVec3d dropOrigin =
        usdex::core::getLocalTransform(dropStage->GetDefaultPrim()).GetTranslation();
    for (std::size_t outputIndex = 0; outputIndex < retainedRows.size(); ++outputIndex)
    {
        const std::size_t sourceIndex = retainedRows[outputIndex];
        if (compactedIds[outputIndex] != dropIds[sourceIndex])
        {
            fail("stable source IDs were not preserved through GPU compaction");
        }
        const double reconstructedX = dropOrigin[0] + compactedPoints[outputIndex][0];
        const double reconstructedY = dropOrigin[1] + compactedPoints[outputIndex][1];
        if (std::hypot(
                reconstructedX - dropReferenceX[sourceIndex],
                reconstructedY - dropReferenceY[sourceIndex]
            ) > dropOptions.maximumQuantizationErrorMetres)
        {
            fail("compacted USD coordinates exceed the representation bound");
        }
    }
    const pxr::VtValue dropMetadataValue =
        dropStage->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!dropMetadataValue.IsHolding<pxr::VtDictionary>())
    {
        fail("the compacted asset has no canonical metadata");
    }
    const pxr::VtDictionary& dropMetadata =
        dropMetadataValue.UncheckedGet<pxr::VtDictionary>();
    const auto dropPolicy = dropMetadata.find("invalidRowPolicy");
    const auto droppedCount = dropMetadata.find("droppedCount");
    const auto idsAuthored = dropMetadata.find("idsAuthored");
    if (dropPolicy == dropMetadata.end() ||
        !dropPolicy->second.IsHolding<std::string>() ||
        dropPolicy->second.UncheckedGet<std::string>() != "drop" ||
        droppedCount == dropMetadata.end() ||
        !droppedCount->second.IsHolding<std::int64_t>() ||
        droppedCount->second.UncheckedGet<std::int64_t>() != 2 ||
        idsAuthored == dropMetadata.end() ||
        !idsAuthored->second.IsHolding<bool>() ||
        !idsAuthored->second.UncheckedGet<bool>())
    {
        fail("the compacted asset metadata does not describe its drop/ID policy");
    }

    requireNoTemporaryPointAssets(outputDirectory);
    std::cout << "cugeo_proj_usd_version=" << cugeo_proj_usd::version() << '\n'
              << "compacted_points=" << dropResult.authoredCount << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    return runDeviceExportTest(
        argc, argv, "expected one output directory", "drop-policy device export", runDropPolicyCases
    );
}
