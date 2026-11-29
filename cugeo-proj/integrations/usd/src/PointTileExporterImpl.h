// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/curve_tile_exporter.h>
#include <cugeo_proj_usd/ellipsoid_patch_exporter.h>
#include <cugeo_proj_usd/mesh_tile_exporter.h>
#include <cugeo_proj_usd/point_instancer_tile_exporter.h>
#include <cugeo_proj_usd/point_tile_exporter.h>

#include "OperationInspection.h"
#include "device/StagingPool.h"
#include "geometry/CurvePacking.h"
#include "geometry/EllipsoidPatchTessellation.h"
#include "geometry/InstancerPacking.h"
#include "geometry/MeshPacking.h"
#include "geometry/PointPacking.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace cugeo_proj_usd
{

// Device scratch, pinned staging and events of one PointTileExporter. The
// linear and geocentric staging paths fill the pinned staging pool; each
// geometry's author function publishes one tile layer from it. Definitions:
// PointTileExporter.cpp (resources, linear staging, points),
// GeocentricTileStaging.cpp, TileInputValidation.cpp and the mesh, curve and
// point-instancer exporter sources.
class PointTileExporter::Impl
{
public:
    Impl(std::uintptr_t cudaContext, std::size_t maximumRows);
    ~Impl();

    PointTileResult exportTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t streamValue,
        const PointTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete,
        std::shared_ptr<const void> lifetimeOwner = {}
    );

    PointTileResult stageLinearTile(
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t streamValue,
        const PointTileOptions& options,
        const detail::OperationEvidence& evidence,
        const std::function<void()>& onDeviceCopyComplete,
        std::shared_ptr<const void> lifetimeOwner = {}
    );

    PointTileResult exportGeocentricTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t streamValue,
        const PointTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete,
        std::shared_ptr<const void> lifetimeOwner
    );

    PointTileResult stageGeocentricTile(
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t streamValue,
        const PointTileOptions& options,
        detail::OperationEvidence& evidence,
        const std::function<void()>& onDeviceCopyComplete,
        std::shared_ptr<const void> lifetimeOwner = {}
    );

    MeshTileResult exportMeshTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t streamValue,
        const MeshTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    MeshTileResult exportGeocentricMeshTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t streamValue,
        const MeshTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    EllipsoidPatchResult exportGeocentricEllipsoidPatch(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t streamValue,
        const MeshTileOptions& options,
        detail::EllipsoidPatchMetadata patch,
        const std::function<void()>& beforeDeviceExecution,
        const std::function<void()>& onDeviceCopyComplete
    );

    CurveTileResult exportCurveTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DeviceCurveTile& input,
        std::uintptr_t streamValue,
        const CurveTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    CurveTileResult exportGeocentricCurveTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceCurveTile& input,
        std::uintptr_t streamValue,
        const CurveTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    PointInstancerTileResult exportPointInstancerTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointInstancerTile& input,
        std::uintptr_t streamValue,
        const PointInstancerTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    PointInstancerTileResult exportGeocentricPointInstancerTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointInstancerTile& input,
        std::uintptr_t streamValue,
        const PointInstancerTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    std::size_t capacity() const noexcept
    {
        return maximumRows;
    }

private:
    static void checkCuda(cudaError_t error, const char* operation);
    static void requireUniqueAuthoredPointIds(const std::int64_t* ids, std::size_t count);
    static detail::PackLocalFrame identityPackLocalFrame();
    static cugeo_proj_buffer contiguousBuffer(double* pointer, std::size_t count);
    cugeo_proj_status_buffer contiguousStatuses(std::size_t count) const;
    void initializeSummary(cudaStream_t stream);

    PointTileResult finishProjected(
        const DevicePointTile& input,
        const cugeo_proj_buffer* worldZ,
        const detail::OperationEvidence& evidence,
        cudaStream_t stream,
        const PointTileOptions& options
    );

    static double eventMilliseconds(cudaEvent_t start, cudaEvent_t end);
    static void recordTimingEvent(
        cudaEvent_t event,
        cudaStream_t stream,
        bool enabled,
        const char* operation
    );
    void populateDeviceTimings(PointTileResult& result) const;
    void verifyPinnedStorageReleased() const;

    void validate(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t streamValue,
        const PointTileOptions& options
    ) const;

    void validateGeocentric(
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t streamValue,
        const PointTileOptions& options
    ) const;

    bool author(
        PointTileResult& result,
        const PointTileOptions& options,
        const detail::OperationEvidence& evidence
    ) const;

    bool authorMesh(
        PointTileResult& result,
        const MeshTileOptions& options,
        const detail::OperationEvidence& evidence,
        const detail::PreparedMeshTopology& topology,
        const detail::EllipsoidPatchMetadata* patch
    ) const;

    bool authorCurves(
        PointTileResult& result,
        const CurveTileOptions& options,
        const detail::OperationEvidence& evidence,
        const detail::PreparedCurveTopology& topology
    ) const;

    bool authorPointInstancer(
        PointTileResult& result,
        const PointInstancerTileOptions& options,
        const detail::OperationEvidence& evidence,
        const detail::PreparedPointInstancerData& data,
        std::array<double, 6>& instancedWorldBounds
    ) const;

    void releaseAllocations() noexcept;

    CUcontext context = nullptr;
    std::size_t maximumRows = 0;
    double* projectedX = nullptr;
    double* projectedY = nullptr;
    double* projectedZ = nullptr;
    std::uint8_t* statuses = nullptr;
    float* packedPoints = nullptr;
    std::int64_t* packedIds = nullptr;
    std::uint32_t* validFlags = nullptr;
    std::uint32_t* compactionOffsets = nullptr;
    void* compactionScratch = nullptr;
    std::size_t compactionScratchSize = 0;
    detail::PackSummary* deviceSummary = nullptr;
    double* deviceOrigin = nullptr;
    std::shared_ptr<detail::StagingPool> stagingPool;
    detail::PackSummary* hostSummary = nullptr;
    double* hostOrigin = nullptr;
    cudaEvent_t deviceStart = nullptr;
    cudaEvent_t projectionStart = nullptr;
    cudaEvent_t projectionComplete = nullptr;
    cudaEvent_t representationComplete = nullptr;
    cudaEvent_t copyTimingComplete = nullptr;
    cudaEvent_t copyComplete = nullptr;
};

} // namespace cugeo_proj_usd
