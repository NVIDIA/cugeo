// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "PointTileExporterImpl.h"

#include <cugeo_proj_usd/Version.h>

#include "authoring/PointAuthoring.h"
#include "device/PinnedArraySource.h"
#include "publication/AuthoringPublication.h"
#include "publication/OwnershipMarker.h"
#include "publication/TemporaryAsset.h"

#include <cugeo/proj/transform.hpp>

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/xform.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cugeo_proj_usd
{
namespace
{

constexpr const char* kVersion = CUGEO_PROJ_USD_VERSION;
constexpr const char* kMetadataSchema = "cugeo.proj.usd.metadata.v1";

[[noreturn]] void throwCuda(const char* operation, cudaError_t error)
{
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(error)
    );
}

pxr::GfMatrix4d localToEcefMatrix(const PointTileResult& result)
{
    const auto& rows = result.localAxisEcefRows;
    const auto& origin = result.originMetres;
    return pxr::GfMatrix4d(
        rows[0], rows[1], rows[2], 0.0,
        rows[3], rows[4], rows[5], 0.0,
        rows[6], rows[7], rows[8], 0.0,
        origin[0], origin[1], origin[2], 1.0
    );
}

} // namespace

void PointTileExporter::Impl::checkCuda(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess)
    {
        throwCuda(operation, error);
    }
}

void PointTileExporter::Impl::requireUniqueAuthoredPointIds(
    const std::int64_t* ids,
    std::size_t count
)
{
    std::vector<std::int64_t> sorted(ids, ids + count);
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    {
        throw std::invalid_argument("point tile stable IDs must be unique");
    }
}

detail::PackLocalFrame PointTileExporter::Impl::identityPackLocalFrame()
{
    detail::PackLocalFrame frame{};
    frame.localAxisWorldRows[0] = 1.0;
    frame.localAxisWorldRows[4] = 1.0;
    frame.localAxisWorldRows[8] = 1.0;
    return frame;
}

PointTileExporter::Impl::Impl(std::uintptr_t cudaContext, std::size_t maximumRows)
    : context(reinterpret_cast<CUcontext>(cudaContext)), maximumRows(maximumRows)
{
    if (context == nullptr || maximumRows == 0 ||
        maximumRows > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument(
            "PointTileExporter requires a CUDA context and capacity in [1, UINT32_MAX]"
        );
    }
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
    {
        throw std::invalid_argument("PointTileExporter CUDA context must be current during construction");
    }
    try
    {
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&projectedX), maximumRows * sizeof(double)),
            "cudaMalloc(projectedX)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&projectedY), maximumRows * sizeof(double)),
            "cudaMalloc(projectedY)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&projectedZ), maximumRows * sizeof(double)),
            "cudaMalloc(projectedZ)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&statuses), maximumRows * sizeof(std::uint8_t)),
            "cudaMalloc(statuses)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&packedPoints), maximumRows * 3 * sizeof(float)),
            "cudaMalloc(packedPoints)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&packedIds), maximumRows * sizeof(std::int64_t)),
            "cudaMalloc(packedIds)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&validFlags), maximumRows * sizeof(std::uint32_t)),
            "cudaMalloc(validFlags)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&compactionOffsets), maximumRows * sizeof(std::uint32_t)),
            "cudaMalloc(compactionOffsets)"
        );
        compactionScratchSize = detail::compactionScratchBytes(maximumRows);
        if (compactionScratchSize != 0)
        {
            checkCuda(cudaMalloc(&compactionScratch, compactionScratchSize), "cudaMalloc(compactionScratch)");
        }
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&deviceSummary), sizeof(detail::PackSummary)),
            "cudaMalloc(summary)"
        );
        checkCuda(
            cudaMalloc(reinterpret_cast<void**>(&deviceOrigin), 3 * sizeof(double)),
            "cudaMalloc(origin)"
        );
        stagingPool = std::make_shared<detail::StagingPool>(maximumRows);
        checkCuda(
            cudaHostAlloc(
                reinterpret_cast<void**>(&hostSummary),
                sizeof(detail::PackSummary),
                cudaHostAllocPortable
            ),
            "cudaHostAlloc(summary)"
        );
        checkCuda(
            cudaHostAlloc(
                reinterpret_cast<void**>(&hostOrigin),
                3 * sizeof(double),
                cudaHostAllocPortable
            ),
            "cudaHostAlloc(origin)"
        );
        checkCuda(cudaEventCreate(&deviceStart), "cudaEventCreate(device start)");
        checkCuda(cudaEventCreate(&projectionStart), "cudaEventCreate(projection start)");
        checkCuda(cudaEventCreate(&projectionComplete), "cudaEventCreate(projection complete)");
        checkCuda(
            cudaEventCreate(&representationComplete),
            "cudaEventCreate(representation complete)"
        );
        checkCuda(cudaEventCreate(&copyTimingComplete), "cudaEventCreate(copy timing complete)");
        checkCuda(
            cudaEventCreateWithFlags(&copyComplete, cudaEventDisableTiming),
            "cudaEventCreateWithFlags(copy complete)"
        );
    }
    catch (...)
    {
        releaseAllocations();
        throw;
    }
}

PointTileExporter::Impl::~Impl()
{
    CUcontext current = nullptr;
    bool pushed = false;
    if (context != nullptr && cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != context)
    {
        pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
    }
    if (current == context || pushed)
    {
        releaseAllocations();
    }
    if (pushed)
    {
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
    }
}

PointTileResult PointTileExporter::Impl::exportTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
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
    validate(plan, prepared, workspace, input, streamValue, options);
    const detail::OperationEvidence evidence = detail::inspectOperation(plan, prepared);
    PointTileResult result = stageLinearTile(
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

PointTileResult PointTileExporter::Impl::stageLinearTile(
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointTile& input,
    std::uintptr_t streamValue,
    const PointTileOptions& options,
    const detail::OperationEvidence& evidence,
    const std::function<void()>& onDeviceCopyComplete,
    std::shared_ptr<const void> lifetimeOwner
)
{
    const std::size_t count = input.x.count;
    const auto stream = reinterpret_cast<cudaStream_t>(streamValue);
    stagingPool->requireAvailable();

    recordTimingEvent(
        deviceStart, stream, options.collectTimings, "cudaEventRecord(device start)"
    );
    *hostSummary = {};
    hostSummary->worldMin[0] = std::numeric_limits<double>::infinity();
    hostSummary->worldMin[1] = std::numeric_limits<double>::infinity();
    hostSummary->worldMin[2] = std::numeric_limits<double>::infinity();
    hostSummary->worldMax[0] = -std::numeric_limits<double>::infinity();
    hostSummary->worldMax[1] = -std::numeric_limits<double>::infinity();
    hostSummary->worldMax[2] = -std::numeric_limits<double>::infinity();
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
    recordTimingEvent(
        projectionStart,
        stream,
        options.collectTimings,
        "cudaEventRecord(projection start)"
    );

    const auto projectedXBuffer = contiguousBuffer(projectedX, count);
    const auto projectedYBuffer = contiguousBuffer(projectedY, count);
    const auto statusBuffer = contiguousStatuses(count);
    const cugeo::proj::input_validity inputValidity = input.inputValidity == nullptr
        ? cugeo::proj::input_validity{}
        : cugeo::proj::input_validity(
              input.inputValidity->data,
              input.inputValidity->extent_bytes,
              input.inputValidity->bit_offset,
              input.inputValidity->count
          );
    const cugeo::proj::device_transform_io io{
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
        inputValidity,
        {},
        cugeo::proj::status_buffer(
            reinterpret_cast<cugeo::proj::row_status*>(statusBuffer.data),
            statusBuffer.extent_bytes,
            statusBuffer.offset_bytes,
            statusBuffer.stride_bytes,
            statusBuffer.count
        ),
        {},
    };
    cugeo::proj::resource_lease lease;
    lease.retain(stagingPool);
    if (lifetimeOwner)
    {
        lease.retain(std::move(lifetimeOwner));
    }
    auto execution = cugeo::proj::prepared_transform_ref(prepared).enqueue(
        cugeo::proj::workspace_ref(workspace),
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

    const bool useZ = options.heightPolicy == HeightPolicy::passthroughMetres;
    checkCuda(
        detail::launchBounds(
            projectedX,
            projectedY,
            statuses,
            input.z,
            useZ,
            evidence.xUnitToMetre,
            evidence.yUnitToMetre,
            validFlags,
            deviceSummary,
            count,
            stream
        ),
        "cugeo-proj-usd bounds launch"
    );
    if (options.originPolicy == OriginPolicy::boundsCentre)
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
            input.z,
            useZ,
            evidence.xUnitToMetre,
            evidence.yUnitToMetre,
            deviceOrigin,
            identityPackLocalFrame(),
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
    execution.wait();
    onDeviceCopyComplete();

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

cugeo_proj_buffer PointTileExporter::Impl::contiguousBuffer(double* pointer, std::size_t count)
{
    return cugeo_proj_buffer{
        sizeof(cugeo_proj_buffer),
        0,
        pointer,
        count * sizeof(double),
        0,
        sizeof(double),
        count,
    };
}

cugeo_proj_status_buffer PointTileExporter::Impl::contiguousStatuses(std::size_t count) const
{
    return cugeo_proj_status_buffer{
        sizeof(cugeo_proj_status_buffer),
        0,
        statuses,
        count,
        0,
        sizeof(std::uint8_t),
        count,
    };
}

double PointTileExporter::Impl::eventMilliseconds(cudaEvent_t start, cudaEvent_t end)
{
    float milliseconds = 0.0f;
    checkCuda(
        cudaEventElapsedTime(&milliseconds, start, end),
        "cudaEventElapsedTime(point tile stage)"
    );
    return static_cast<double>(milliseconds);
}

void PointTileExporter::Impl::recordTimingEvent(
    cudaEvent_t event,
    cudaStream_t stream,
    bool enabled,
    const char* operation
)
{
    if (enabled)
    {
        checkCuda(cudaEventRecord(event, stream), operation);
    }
}

void PointTileExporter::Impl::populateDeviceTimings(PointTileResult& result) const
{
    result.timings.deviceSetupMilliseconds = eventMilliseconds(
        deviceStart, projectionStart
    );
    result.timings.projectionMilliseconds = eventMilliseconds(
        projectionStart, projectionComplete
    );
    result.timings.representationMilliseconds = eventMilliseconds(
        projectionComplete, representationComplete
    );
    result.timings.deviceToHostMilliseconds = eventMilliseconds(
        representationComplete, copyTimingComplete
    );
}

void PointTileExporter::Impl::verifyPinnedStorageReleased() const
{
    stagingPool->verifyReleased();
}

bool PointTileExporter::Impl::author(
    PointTileResult& result,
    const PointTileOptions& options,
    const detail::OperationEvidence& evidence
) const
{
    detail::AuthoringPublication publication(
        result,
        { options.collectTimings, options.publicationDurability, options.existingAssetPolicy },
        "point tile"
    );
    const pxr::TfToken defaultPrimName =
        usdex::core::getValidPrimName(options.defaultPrimName);
    pxr::UsdStageRefPtr stage = publication.createStage(defaultPrimName, "output stage");
    const pxr::SdfPath rootPath = pxr::SdfPath::AbsoluteRootPath().AppendChild(
        defaultPrimName
    );
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        throw std::runtime_error("failed to define the tile root Xform");
    }
    const pxr::GfMatrix4d transform = localToEcefMatrix(result);
    if (!usdex::core::setLocalTransform(root, transform))
    {
        throw std::runtime_error("failed to author the fp64 tile origin");
    }

    static_assert(sizeof(pxr::GfVec3f) == sizeof(float) * 3);
    static_assert(alignof(pxr::GfVec3f) <= alignof(std::max_align_t));
    auto* pointSource = new detail::PinnedPointArraySource(stagingPool->points());
    pxr::VtVec3fArray points(
        pointSource,
        reinterpret_cast<pxr::GfVec3f*>(stagingPool->points()->data),
        result.authoredCount
    );
    pxr::VtInt64Array ids;
    if (result.idsAuthored)
    {
        auto* idSource = new detail::PinnedIdArraySource(stagingPool->ids());
        ids = pxr::VtInt64Array(idSource, stagingPool->ids()->data, result.authoredCount);
    }
    usdex::core::NameCache names;
    const detail::AuthoredPointGeometry authored = detail::authorPointGeometry(
        root.GetPrim(), options.pointPrimName, points, ids, result.idsAuthored, names
    );
    const pxr::VtVec3fArray& localBounds = authored.localBounds;
    std::int64_t sourceIdMinimum = 0;
    std::int64_t sourceIdMaximum = static_cast<std::int64_t>(result.sourceCount - 1);
    const char* sourceIdSummaryKind = "implicit-zero-based-row-range";
    if (result.idsAuthored)
    {
        sourceIdMinimum = stagingPool->ids()->data[0];
        sourceIdMaximum = stagingPool->ids()->data[0];
        for (std::size_t index = 1; index < result.authoredCount; ++index)
        {
            sourceIdMinimum = std::min(sourceIdMinimum, stagingPool->ids()->data[index]);
            sourceIdMaximum = std::max(sourceIdMaximum, stagingPool->ids()->data[index]);
        }
        sourceIdSummaryKind = "authored-id-min-max";
    }
    if (!usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        throw std::runtime_error("failed to configure the point-tile component hierarchy");
    }

    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(std::string(kMetadataSchema));
    metadata["adapterVersion"] = pxr::VtValue(std::string(kVersion));
    metadata["cugeoProjVersion"] = pxr::VtValue(std::string(cugeo_proj_version()));
    metadata["cugeoProjAbi"] = pxr::VtValue(static_cast<std::int64_t>(cugeo_proj_abi_version()));
    metadata["planExplain"] = pxr::VtValue(evidence.plan);
    metadata["preparedExplain"] = pxr::VtValue(evidence.prepared);
    metadata["exportMode"] = pxr::VtValue(std::string("bake-to-target"));
    metadata["crsSchemaMode"] = pxr::VtValue(std::string("disabled"));
    metadata["axisMapping"] = pxr::VtValue(evidence.axisMapping);
    metadata["targetXUnitToMetre"] = pxr::VtValue(evidence.xUnitToMetre);
    metadata["targetYUnitToMetre"] = pxr::VtValue(evidence.yUnitToMetre);
    metadata["heightPolicy"] = pxr::VtValue(
        evidence.heightPolicy.empty() ? detail::heightPolicyName(options.heightPolicy)
                                      : evidence.heightPolicy
    );
    if (options.heightPolicy == HeightPolicy::constantEllipsoidalHeightToEcef)
    {
        metadata["constantEllipsoidalHeightMetres"] =
            pxr::VtValue(options.constantEllipsoidalHeightMetres);
    }
    metadata["invalidRowPolicy"] = pxr::VtValue(
        options.invalidRowPolicy == InvalidRowPolicy::reject ? std::string("reject")
                                                             : std::string("drop")
    );
    metadata["originPolicy"] = pxr::VtValue(detail::originPolicyName(options.originPolicy));
    metadata["geocentricLocalFramePolicy"] = pxr::VtValue(
        detail::geocentricLocalFramePolicyName(result.geocentricLocalFramePolicy)
    );
    if (result.geocentricLocalFramePolicy ==
        GeocentricLocalFramePolicy::eastNorthUp)
    {
        metadata["enuAnchorGeodeticDegreesMetres"] = pxr::VtValue(pxr::GfVec3d(
            result.enuAnchor.longitudeDegrees,
            result.enuAnchor.latitudeDegrees,
            result.enuAnchor.ellipsoidalHeightMetres
        ));
        metadata["localAxisEcefRows"] = pxr::VtValue(pxr::VtVec3dArray{
            pxr::GfVec3d(
                result.localAxisEcefRows[0],
                result.localAxisEcefRows[1],
                result.localAxisEcefRows[2]
            ),
            pxr::GfVec3d(
                result.localAxisEcefRows[3],
                result.localAxisEcefRows[4],
                result.localAxisEcefRows[5]
            ),
            pxr::GfVec3d(
                result.localAxisEcefRows[6],
                result.localAxisEcefRows[7],
                result.localAxisEcefRows[8]
            ),
        });
    }
    metadata["hostArrayStorage"] = pxr::VtValue(std::string("pinned-foreign-vtarray"));
    metadata["requestedQuantizationErrorMetres"] =
        pxr::VtValue(options.maximumQuantizationErrorMetres);
    metadata["observedHorizontalQuantizationErrorMetres"] =
        pxr::VtValue(result.maximumHorizontalQuantizationErrorMetres);
    metadata["observedVerticalQuantizationErrorMetres"] =
        pxr::VtValue(result.maximumVerticalQuantizationErrorMetres);
    metadata["sourceCount"] = pxr::VtValue(static_cast<std::int64_t>(result.sourceCount));
    metadata["authoredCount"] = pxr::VtValue(static_cast<std::int64_t>(result.authoredCount));
    metadata["failedCount"] = pxr::VtValue(static_cast<std::int64_t>(result.failedCount));
    metadata["droppedCount"] = pxr::VtValue(static_cast<std::int64_t>(result.droppedCount));
    metadata["idsAuthored"] = pxr::VtValue(result.idsAuthored);
    metadata["sourceIdSummaryKind"] = pxr::VtValue(
        std::string(sourceIdSummaryKind)
    );
    metadata["sourceIdMinimum"] = pxr::VtValue(sourceIdMinimum);
    metadata["sourceIdMaximum"] = pxr::VtValue(sourceIdMaximum);
    metadata["sourceLabel"] = pxr::VtValue(options.sourceLabel);
    metadata["tileOriginMetres"] = pxr::VtValue(pxr::GfVec3d(
        result.originMetres[0], result.originMetres[1], result.originMetres[2]
    ));
    metadata["localBoundsMetres"] = pxr::VtValue(localBounds);
    metadata["worldBoundsMetres"] = pxr::VtValue(pxr::VtVec3dArray{
        pxr::GfVec3d(result.worldBoundsMetres[0], result.worldBoundsMetres[1], result.worldBoundsMetres[2]),
        pxr::GfVec3d(result.worldBoundsMetres[3], result.worldBoundsMetres[4], result.worldBoundsMetres[5]),
    });
    root.GetPrim().SetCustomDataByKey(pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata));

    publication.save(
        stage, "cugeo-proj projected point tile exported through OpenUSD Exchange SDK"
    );
    stage.Reset();
    if (!std::filesystem::is_regular_file(publication.temporaryPath()) ||
        !pxr::UsdStage::Open(publication.temporaryPath().string()))
    {
        throw std::runtime_error("the persisted point tile could not be reopened");
    }
    publication.requireCleanReopen();
    return publication.publish();
}

void PointTileExporter::Impl::releaseAllocations() noexcept
{
    if (copyComplete != nullptr)
    {
        cudaEventDestroy(copyComplete);
        copyComplete = nullptr;
    }
    if (copyTimingComplete != nullptr)
    {
        cudaEventDestroy(copyTimingComplete);
        copyTimingComplete = nullptr;
    }
    if (representationComplete != nullptr)
    {
        cudaEventDestroy(representationComplete);
        representationComplete = nullptr;
    }
    if (projectionComplete != nullptr)
    {
        cudaEventDestroy(projectionComplete);
        projectionComplete = nullptr;
    }
    if (projectionStart != nullptr)
    {
        cudaEventDestroy(projectionStart);
        projectionStart = nullptr;
    }
    if (deviceStart != nullptr)
    {
        cudaEventDestroy(deviceStart);
        deviceStart = nullptr;
    }
    if (hostSummary != nullptr)
    {
        cudaFreeHost(hostSummary);
        hostSummary = nullptr;
    }
    if (hostOrigin != nullptr)
    {
        cudaFreeHost(hostOrigin);
        hostOrigin = nullptr;
    }
    stagingPool.reset();
    cudaFree(deviceSummary);
    cudaFree(deviceOrigin);
    cudaFree(compactionScratch);
    cudaFree(compactionOffsets);
    cudaFree(validFlags);
    cudaFree(packedIds);
    cudaFree(packedPoints);
    cudaFree(statuses);
    cudaFree(projectedZ);
    cudaFree(projectedY);
    cudaFree(projectedX);
    deviceSummary = nullptr;
    deviceOrigin = nullptr;
    compactionScratch = nullptr;
    compactionOffsets = nullptr;
    validFlags = nullptr;
    packedIds = nullptr;
    packedPoints = nullptr;
    statuses = nullptr;
    projectedZ = nullptr;
    projectedY = nullptr;
    projectedX = nullptr;
}

PointTileExporter::PointTileExporter(std::uintptr_t cudaContext, std::size_t maximumRows)
    : m_impl(std::make_unique<Impl>(cudaContext, maximumRows))
{
}

PointTileExporter::~PointTileExporter() = default;
PointTileExporter::PointTileExporter(PointTileExporter&&) noexcept = default;
PointTileExporter& PointTileExporter::operator=(PointTileExporter&&) noexcept = default;

PointTileResult PointTileExporter::exportTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointTile& input,
    std::uintptr_t stream,
    const PointTileOptions& options
)
{
    return exportTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
}

PointTileResult PointTileExporter::exportTileWithCallbacks(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointTile& input,
    std::uintptr_t stream,
    const PointTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete,
    std::shared_ptr<const void> lifetimeOwner
)
{
    if (!m_impl)
    {
        throw std::logic_error("cannot use a moved-from PointTileExporter");
    }
    if (!onDeviceCopyComplete)
    {
        throw std::invalid_argument("device-copy completion callback is required");
    }
    return m_impl->exportTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete,
        std::move(lifetimeOwner)
    );
}

PointTileResult PointTileExporter::exportGeocentricTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointTile& input,
    std::uintptr_t stream,
    const PointTileOptions& options
)
{
    return exportGeocentricTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
}

PointTileResult PointTileExporter::exportGeocentricTileWithCallbacks(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointTile& input,
    std::uintptr_t stream,
    const PointTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete,
    std::shared_ptr<const void> lifetimeOwner
)
{
    if (!m_impl)
    {
        throw std::logic_error("cannot use a moved-from PointTileExporter");
    }
    if (!onDeviceCopyComplete)
    {
        throw std::invalid_argument("device-copy completion callback is required");
    }
    return m_impl->exportGeocentricTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete,
        std::move(lifetimeOwner)
    );
}

std::size_t PointTileExporter::capacity() const noexcept
{
    return m_impl ? m_impl->capacity() : 0;
}

bool cleanupPointTileTemporary(const std::string& outputPath)
{
    if (outputPath.empty() || std::filesystem::path(outputPath).extension() != ".usdc")
    {
        throw std::invalid_argument("tile output path must name a .usdc file");
    }
    const std::filesystem::path output = std::filesystem::weakly_canonical(
        std::filesystem::absolute(outputPath)
    );
    if (!std::filesystem::is_directory(output.parent_path()))
    {
        throw std::invalid_argument("tile output parent directory does not exist");
    }
    const std::filesystem::path temporary = detail::tileTemporarySibling(output);
    const std::filesystem::path marker = detail::ownershipMarkerPath(temporary);
    const bool temporaryExists = std::filesystem::exists(temporary);
    const bool markerExists = std::filesystem::exists(marker);
    if (!temporaryExists && !markerExists)
    {
        return false;
    }
    if (!temporaryExists || !markerExists ||
        !std::filesystem::is_regular_file(temporary) ||
        !std::filesystem::is_regular_file(marker) ||
        !detail::ownershipMarkerMatches(marker, output, detail::kTileTemporaryMarkerSchema))
    {
        throw std::runtime_error(
            "refusing to remove unrecognized tile temporary state for " + output.string()
        );
    }
    std::error_code error;
    if (!std::filesystem::remove(temporary, error) || error)
    {
        throw std::runtime_error("could not remove temporary tile: " + error.message());
    }
    if (!std::filesystem::remove(marker, error) || error)
    {
        throw std::runtime_error("could not remove tile ownership marker: " + error.message());
    }
    return true;
}

const char* version() noexcept
{
    return kVersion;
}

} // namespace cugeo_proj_usd
