// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "PointTileExporterImpl.h"

#include "publication/AuthoringPublication.h"

#include <cugeo/proj/geocentric.hpp>
#include <cugeo/proj/transform.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo_proj_usd
{
namespace
{

detail::PackLocalFrame enuPackLocalFrame(const Wgs84EnuFrame& frame)
{
    detail::PackLocalFrame result{};
    result.rotateFromWorld = 1;
    std::copy(
        frame.localAxisEcefRows.begin(),
        frame.localAxisEcefRows.end(),
        result.localAxisWorldRows
    );
    return result;
}

} // namespace

PointTileResult PointTileExporter::Impl::exportGeocentricTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointTile& input,
    std::uintptr_t streamValue,
    const PointTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete,
    std::shared_ptr<const void> lifetimeOwner
)
{
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    validateGeocentric(prepared, workspace, input, streamValue, options);
    detail::OperationEvidence evidence = detail::inspectGeocentricOperation(
        plan, prepared, options.heightPolicy
    );
    if (options.geocentricLocalFramePolicy ==
        GeocentricLocalFramePolicy::eastNorthUp)
    {
        evidence.axisMapping +=
            "; USD local X,Y,Z are East,North,Up about the explicit WGS 84 anchor";
    }
    PointTileResult result = stageGeocentricTile(
        prepared,
        workspace,
        input,
        streamValue,
        options,
        evidence,
        onDeviceCopyComplete,
        std::move(lifetimeOwner)
    );
    if (input.ids != nullptr)
    {
        requireUniqueAuthoredPointIds(stagingPool->ids()->data, result.authoredCount);
    }
    result.reusedExisting = author(result, options, evidence);
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        result.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return result;
}

PointTileResult PointTileExporter::Impl::stageGeocentricTile(
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointTile& input,
    std::uintptr_t streamValue,
    const PointTileOptions& options,
    detail::OperationEvidence& evidence,
    const std::function<void()>& onDeviceCopyComplete,
    std::shared_ptr<const void> lifetimeOwner
)
{
    const std::size_t count = input.x.count;
    const auto stream = reinterpret_cast<cudaStream_t>(streamValue);
    recordTimingEvent(
        deviceStart, stream, options.collectTimings, "cudaEventRecord(device start)"
    );
    initializeSummary(stream);
    recordTimingEvent(
        projectionStart,
        stream,
        options.collectTimings,
        "cudaEventRecord(projection start)"
    );

    const auto projectedXBuffer = contiguousBuffer(projectedX, count);
    const auto projectedYBuffer = contiguousBuffer(projectedY, count);
    const auto projectedZBuffer = contiguousBuffer(projectedZ, count);
    const auto statusBuffer = contiguousStatuses(count);
    const cugeo::proj::device_input_buffer z =
        options.heightPolicy == HeightPolicy::constantEllipsoidalHeightToEcef
        ? cugeo::proj::device_input_buffer{}
        : cugeo::proj::device_input_buffer(
              static_cast<const double*>(input.z->data),
              input.z->extent_bytes,
              input.z->offset_bytes,
              input.z->stride_bytes,
              input.z->count
          );
    if (z.present())
    {
        evidence.heightPolicy = "ellipsoidal-to-ecef";
    }
    const cugeo::proj::input_validity inputValidity = input.inputValidity == nullptr
        ? cugeo::proj::input_validity{}
        : cugeo::proj::input_validity(
              input.inputValidity->data,
              input.inputValidity->extent_bytes,
              input.inputValidity->bit_offset,
              input.inputValidity->count
          );
    const cugeo::proj::device_geocentric_io io{
        cugeo::proj::device_input_buffer(
            static_cast<const double*>(input.x.data),
            input.x.extent_bytes,
            input.x.offset_bytes,
            input.x.stride_bytes,
            input.x.count
        ),
        cugeo::proj::device_input_buffer(
            static_cast<const double*>(input.y.data),
            input.y.extent_bytes,
            input.y.offset_bytes,
            input.y.stride_bytes,
            input.y.count
        ),
        z,
        cugeo::proj::device_output_buffer(
            static_cast<double*>(projectedXBuffer.data),
            projectedXBuffer.extent_bytes,
            projectedXBuffer.offset_bytes,
            projectedXBuffer.stride_bytes,
            projectedXBuffer.count
        ),
        cugeo::proj::device_output_buffer(
            static_cast<double*>(projectedYBuffer.data),
            projectedYBuffer.extent_bytes,
            projectedYBuffer.offset_bytes,
            projectedYBuffer.stride_bytes,
            projectedYBuffer.count
        ),
        cugeo::proj::device_output_buffer(
            static_cast<double*>(projectedZBuffer.data),
            projectedZBuffer.extent_bytes,
            projectedZBuffer.offset_bytes,
            projectedZBuffer.stride_bytes,
            projectedZBuffer.count
        ),
        inputValidity,
        {},
        cugeo::proj::status_buffer(
            reinterpret_cast<cugeo::proj::row_status*>(statusBuffer.data),
            statusBuffer.extent_bytes,
            statusBuffer.offset_bytes,
            statusBuffer.stride_bytes,
            statusBuffer.count
        ),
    };
    cugeo::proj::resource_lease lease;
    lease.retain(stagingPool);
    if (lifetimeOwner)
    {
        lease.retain(std::move(lifetimeOwner));
    }
    auto execution = cugeo::proj::geocentric_prepared_transform_ref(prepared).enqueue(
        cugeo::proj::geocentric_workspace_ref(workspace),
        io,
        cugeo::proj::cuda_stream_ref(streamValue),
        std::move(lease)
    );
    recordTimingEvent(
        projectionComplete,
        stream,
        options.collectTimings,
        "cudaEventRecord(projection complete)"
    );

    const cugeo_proj_buffer ecefZ = contiguousBuffer(projectedZ, count);
    PointTileResult result = finishProjected(
        input,
        &ecefZ,
        evidence,
        stream,
        options
    );
    execution.wait();
    onDeviceCopyComplete();
    return result;
}

void PointTileExporter::Impl::initializeSummary(cudaStream_t stream)
{
    stagingPool->requireAvailable();
    *hostSummary = {};
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        hostSummary->worldMin[axis] = std::numeric_limits<double>::infinity();
        hostSummary->worldMax[axis] = -std::numeric_limits<double>::infinity();
    }
    checkCuda(
        cudaMemcpyAsync(
            deviceSummary,
            hostSummary,
            sizeof(detail::PackSummary),
            cudaMemcpyHostToDevice,
            stream
        ),
        "cudaMemcpyAsync(summary host-to-device)"
    );
}

PointTileResult PointTileExporter::Impl::finishProjected(
    const DevicePointTile& input,
    const cugeo_proj_buffer* worldZ,
    const detail::OperationEvidence& evidence,
    cudaStream_t stream,
    const PointTileOptions& options
)
{
    const std::size_t count = input.x.count;
    detail::PackLocalFrame packLocalFrame = identityPackLocalFrame();
    Wgs84EnuFrame enuFrame;
    checkCuda(
        detail::launchBounds(
            projectedX,
            projectedY,
            statuses,
            worldZ,
            true,
            evidence.xUnitToMetre,
            evidence.yUnitToMetre,
            validFlags,
            deviceSummary,
            count,
            stream
        ),
        "cugeo-proj-usd bounds launch"
    );
    if (options.geocentricLocalFramePolicy ==
        GeocentricLocalFramePolicy::eastNorthUp)
    {
        enuFrame = makeWgs84EnuFrame(options.enuAnchor);
        std::copy(
            enuFrame.ecefOriginMetres.begin(),
            enuFrame.ecefOriginMetres.end(),
            hostOrigin
        );
        checkCuda(
            cudaMemcpyAsync(
                deviceOrigin,
                hostOrigin,
                3 * sizeof(double),
                cudaMemcpyHostToDevice,
                stream
            ),
            "cudaMemcpyAsync(ENU anchor origin host-to-device)"
        );
        packLocalFrame = enuPackLocalFrame(enuFrame);
    }
    else if (options.originPolicy == OriginPolicy::boundsCentre)
    {
        checkCuda(
            detail::launchBoundsCentreOrigin(deviceSummary, deviceOrigin, stream),
            "cugeo-proj-usd bounds-centre origin launch"
        );
    }
    else
    {
        std::copy(options.originMetres.begin(), options.originMetres.end(), hostOrigin);
        checkCuda(
            cudaMemcpyAsync(
                deviceOrigin,
                hostOrigin,
                3 * sizeof(double),
                cudaMemcpyHostToDevice,
                stream
            ),
            "cudaMemcpyAsync(explicit origin host-to-device)"
        );
    }
    const bool compact = options.invalidRowPolicy == InvalidRowPolicy::drop;
    if (compact)
    {
        checkCuda(
            detail::launchExclusiveOffsets(
                validFlags,
                compactionOffsets,
                count,
                compactionScratch,
                compactionScratchSize,
                stream
            ),
            "cugeo-proj-usd stable compaction scan launch"
        );
    }
    const bool writeIds = compact || input.ids != nullptr;
    checkCuda(
        detail::launchPack(
            projectedX,
            projectedY,
            worldZ,
            true,
            evidence.xUnitToMetre,
            evidence.yUnitToMetre,
            deviceOrigin,
            packLocalFrame,
            validFlags,
            compactionOffsets,
            compact,
            input.ids,
            packedPoints,
            writeIds ? packedIds : nullptr,
            deviceSummary,
            count,
            stream
        ),
        "cugeo-proj-usd rebase/pack launch"
    );
    recordTimingEvent(
        representationComplete,
        stream,
        options.collectTimings,
        "cudaEventRecord(representation complete)"
    );
    if (writeIds)
    {
        checkCuda(
            cudaMemcpyAsync(
                stagingPool->ids()->data,
                packedIds,
                count * sizeof(std::int64_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "cudaMemcpyAsync(ids device-to-host)"
        );
    }
    checkCuda(
        cudaMemcpyAsync(
            stagingPool->points()->data,
            packedPoints,
            count * 3 * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "cudaMemcpyAsync(points device-to-host)"
    );
    checkCuda(
        cudaMemcpyAsync(
            hostSummary,
            deviceSummary,
            sizeof(detail::PackSummary),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "cudaMemcpyAsync(summary device-to-host)"
    );
    checkCuda(
        cudaMemcpyAsync(
            hostOrigin,
            deviceOrigin,
            3 * sizeof(double),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "cudaMemcpyAsync(origin device-to-host)"
    );
    recordTimingEvent(
        copyTimingComplete,
        stream,
        options.collectTimings,
        "cudaEventRecord(copy timing complete)"
    );
    checkCuda(cudaEventRecord(copyComplete, stream), "cudaEventRecord(copy complete)");
    checkCuda(cudaEventSynchronize(copyComplete), "cudaEventSynchronize(copy complete)");

    if (hostSummary->representationFailures != 0)
    {
        throw std::runtime_error("local float32 packing produced a non-finite value");
    }
    if (options.invalidRowPolicy == InvalidRowPolicy::reject && hostSummary->failedRows != 0)
    {
        throw std::runtime_error(
            "reject policy refused a tile with " +
            std::to_string(hostSummary->failedRows) + " failed or invalid rows"
        );
    }
    if (hostSummary->successfulRows == 0)
    {
        throw std::runtime_error("point tile contains no successful rows to author");
    }
    if (hostSummary->maximumHorizontalError > options.maximumQuantizationErrorMetres ||
        hostSummary->maximumVerticalError > options.maximumQuantizationErrorMetres)
    {
        throw std::runtime_error(
            "local float32 representation exceeds maximumQuantizationErrorMetres"
        );
    }

    PointTileResult result;
    result.outputPath = std::filesystem::absolute(options.outputPath).string();
    result.sourceCount = count;
    result.authoredCount = static_cast<std::size_t>(hostSummary->successfulRows);
    result.failedCount = static_cast<std::size_t>(hostSummary->failedRows);
    result.droppedCount = compact ? result.failedCount : 0;
    result.idsAuthored = writeIds;
    result.originMetres = { hostOrigin[0], hostOrigin[1], hostOrigin[2] };
    result.geocentricLocalFramePolicy = options.geocentricLocalFramePolicy;
    if (options.geocentricLocalFramePolicy ==
        GeocentricLocalFramePolicy::eastNorthUp)
    {
        result.enuAnchor = enuFrame.anchor;
        result.localAxisEcefRows = enuFrame.localAxisEcefRows;
    }
    result.worldBoundsMetres = {
        hostSummary->worldMin[0],
        hostSummary->worldMin[1],
        hostSummary->worldMin[2],
        hostSummary->worldMax[0],
        hostSummary->worldMax[1],
        hostSummary->worldMax[2],
    };
    result.maximumHorizontalQuantizationErrorMetres =
        hostSummary->maximumHorizontalError;
    result.maximumVerticalQuantizationErrorMetres =
        hostSummary->maximumVerticalError;
    if (options.collectTimings)
    {
        populateDeviceTimings(result);
    }
    return result;
}

} // namespace cugeo_proj_usd
