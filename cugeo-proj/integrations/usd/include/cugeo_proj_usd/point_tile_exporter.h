// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/proj.h>
#include <cugeo/proj/geocentric.h>
#include <cugeo_proj_usd/existing_asset_policy.h>
#include <cugeo_proj_usd/geocentric_local_frame.h>
#include <cugeo_proj_usd/publication_durability.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace cugeo_proj_usd
{

class PointTilePipeline;
class MeshTileExporter;
class CurveTileExporter;
class PointInstancerTileExporter;
class EllipsoidPatchExporter;
struct DeviceMeshTile;
struct MeshTileOptions;
struct MeshTileResult;
struct DeviceCurveTile;
struct CurveTileOptions;
struct CurveTileResult;
struct DevicePointInstancerTile;
struct PointInstancerTileOptions;
struct PointInstancerTileResult;
struct EllipsoidPatchResult;
namespace detail
{
struct EllipsoidPatchMetadata;
}

enum class HeightPolicy
{
    zero,
    passthroughMetres,
    ellipsoidalToEcef,
    constantEllipsoidalHeightToEcef,
};

enum class InvalidRowPolicy
{
    reject,
    drop,
};

enum class OriginPolicy
{
    explicitOrigin,
    boundsCentre,
    // Derive the ECEF origin from enuAnchor. Valid only for geocentric export
    // with an eastNorthUp local representation.
    geodeticAnchor,
};

struct DevicePointTile
{
    cugeo_proj_buffer x{};
    cugeo_proj_buffer y{};
    const cugeo_proj_bitmap* inputValidity = nullptr;
    const cugeo_proj_buffer* z = nullptr;
    const cugeo_proj_buffer* ids = nullptr;
};

struct PointTileOptions
{
    std::string outputPath;
    std::string defaultPrimName = "World";
    std::string pointPrimName = "Points";
    std::string sourceLabel;
    HeightPolicy heightPolicy = HeightPolicy::zero;
    InvalidRowPolicy invalidRowPolicy = InvalidRowPolicy::reject;
    OriginPolicy originPolicy = OriginPolicy::explicitOrigin;
    std::array<double, 3> originMetres{};
    GeocentricLocalFramePolicy geocentricLocalFramePolicy =
        GeocentricLocalFramePolicy::ecefAxes;
    Wgs84EnuAnchor enuAnchor{};
    double constantEllipsoidalHeightMetres = 0.0;
    double maximumQuantizationErrorMetres = 0.001;
    bool collectTimings = false;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
    PublicationDurability publicationDurability = PublicationDurability::none;
};

struct PointTileResult
{
    std::string outputPath;
    std::size_t sourceCount = 0;
    std::size_t authoredCount = 0;
    std::size_t failedCount = 0;
    std::size_t droppedCount = 0;
    bool idsAuthored = false;
    std::array<double, 3> originMetres{};
    GeocentricLocalFramePolicy geocentricLocalFramePolicy =
        GeocentricLocalFramePolicy::ecefAxes;
    Wgs84EnuAnchor enuAnchor{};
    std::array<double, 9> localAxisEcefRows{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    std::array<double, 6> worldBoundsMetres{};
    double maximumHorizontalQuantizationErrorMetres = 0.0;
    double maximumVerticalQuantizationErrorMetres = 0.0;
    bool reusedExisting = false;
    // True only when the requested data-and-directory flush sequence completed.
    bool publicationDurable = false;

    struct Timings
    {
        double deviceSetupMilliseconds = 0.0;
        double projectionMilliseconds = 0.0;
        double representationMilliseconds = 0.0;
        double deviceToHostMilliseconds = 0.0;
        double authoringQueueWaitMilliseconds = 0.0;
        double usdAuthoringMilliseconds = 0.0;
        double usdcSaveMilliseconds = 0.0;
        double publicationMilliseconds = 0.0;
        // Sum of explicit file/directory flush calls; zero when durability is disabled.
        double durabilityMilliseconds = 0.0;
        double totalMilliseconds = 0.0;
    } timings;
};

// A context-bound, capacity-bounded U1 exporter. Device scratch and pinned host
// storage are allocated during construction. The CUDA context must remain alive
// until destruction. Each export uses the supplied caller stream and cugeo-proj
// workspace and blocks only when the packed host payload is required for USD
// authoring and persistence.
class PointTileExporter
{
public:
    PointTileExporter(std::uintptr_t cudaContext, std::size_t maximumRows);
    ~PointTileExporter();

    PointTileExporter(PointTileExporter&&) noexcept;
    PointTileExporter& operator=(PointTileExporter&&) noexcept;
    PointTileExporter(const PointTileExporter&) = delete;
    PointTileExporter& operator=(const PointTileExporter&) = delete;

    PointTileResult exportTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options
    );

    // Projects an exact registered geographic or projected WGS 84 surface
    // profile to EPSG:4978 ECEF and authors the rebased metre coordinates as
    // USD X/Y/Z. The options height policy must either supply an ellipsoidal-
    // height device buffer to profile 1 or explicitly select a forward-only
    // profile's fixed zero-metre ellipsoidal-height promotion for 2D input.
    PointTileResult exportGeocentricTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options
    );

    std::size_t capacity() const noexcept;

private:
    friend class PointTilePipeline;
    friend class MeshTileExporter;
    friend class CurveTileExporter;
    friend class PointInstancerTileExporter;
    friend class EllipsoidPatchExporter;

    PointTileResult exportTileWithCallbacks(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete,
        std::shared_ptr<const void> lifetimeOwner = {}
    );

    PointTileResult exportGeocentricTileWithCallbacks(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointTile& input,
        std::uintptr_t stream,
        const PointTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete,
        std::shared_ptr<const void> lifetimeOwner = {}
    );

    MeshTileResult exportMeshTileWithCallbacks(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t stream,
        const MeshTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    MeshTileResult exportGeocentricMeshTileWithCallbacks(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t stream,
        const MeshTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    CurveTileResult exportCurveTileWithCallbacks(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DeviceCurveTile& input,
        std::uintptr_t stream,
        const CurveTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    CurveTileResult exportGeocentricCurveTileWithCallbacks(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceCurveTile& input,
        std::uintptr_t stream,
        const CurveTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    PointInstancerTileResult exportPointInstancerTileWithCallbacks(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointInstancerTile& input,
        std::uintptr_t stream,
        const PointInstancerTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    PointInstancerTileResult exportGeocentricPointInstancerTileWithCallbacks(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointInstancerTile& input,
        std::uintptr_t stream,
        const PointInstancerTileOptions& options,
        const std::function<void()>& onDeviceCopyComplete
    );

    EllipsoidPatchResult exportGeocentricEllipsoidPatchWithCallbacks(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t stream,
        const MeshTileOptions& options,
        detail::EllipsoidPatchMetadata patch,
        const std::function<void()>& beforeDeviceExecution,
        const std::function<void()>& onDeviceCopyComplete
    );

    class Impl;
    std::unique_ptr<Impl> m_impl;
};

const char* version() noexcept;

// Remove only the deterministic temporary tile and ownership marker bound to
// outputPath. Call under application-level exclusion after an interrupted
// export. A published tile is never removed.
bool cleanupPointTileTemporary(const std::string& outputPath);

} // namespace cugeo_proj_usd
