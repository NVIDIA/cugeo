// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/existing_asset_policy.h>
#include <cugeo_proj_usd/point_tile_exporter.h>
#include <cugeo_proj_usd/publication_durability.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cugeo_proj_usd
{

// One externally-authored prototype. assetPath is authored unchanged so a
// relative path remains relative to the output tile. primPath must identify an
// absolute prim in that asset. Prototype roots are composed below the
// PointInstancer, following the organization recommended by OpenUSD.
struct PointInstancerPrototype
{
    std::string name;
    std::string assetPath;
    std::string primPath;
};

struct HostPointInstancerData
{
    std::vector<PointInstancerPrototype> prototypes;
    // One zero-based index into prototypes for each instance position.
    std::vector<int> prototypeIndices;
    // Optional per-instance unit quaternions in (real, i, j, k) order. These
    // are already expressed in target USD X/Y/Z. The adapter does not silently
    // transform source-frame orientations through a nonlinear CRS operation.
    std::vector<std::array<float, 4>> targetUsdOrientations;
    // Optional per-instance positive finite scale in target USD X/Y/Z.
    std::vector<std::array<float, 3>> targetUsdScales;
};

struct DevicePointInstancerTile
{
    // positions.ids is mandatory and is authored as the standard PointInstancer
    // ids attribute. Positions use the shared projection/rebase/packing path.
    DevicePointTile positions;
    HostPointInstancerData instances;
};

struct PointInstancerTileOptions
{
    std::string outputPath;
    std::string defaultPrimName = "World";
    std::string instancerPrimName = "Instances";
    std::string sourceLabel;
    HeightPolicy heightPolicy = HeightPolicy::zero;
    OriginPolicy originPolicy = OriginPolicy::explicitOrigin;
    std::array<double, 3> originMetres{};
    double constantEllipsoidalHeightMetres = 0.0;
    double maximumQuantizationErrorMetres = 0.001;
    bool collectTimings = false;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
    PublicationDurability publicationDurability = PublicationDurability::none;
};

struct PointInstancerTileResult
{
    PointTileResult positions;
    std::size_t prototypeCount = 0;
    bool orientationsAuthored = false;
    bool scalesAuthored = false;
    // Full prototype-aware world bounds. PointTileResult::worldBoundsMetres
    // remains the bounds of instance positions used for quantization checks.
    std::array<double, 6> instancedWorldBoundsMetres{};
};

// Capacity-bounded point-instancer exporter. It reuses PointTileExporter's
// exact fp64 cugeo-proj -> bounds/rebase/float3 pack -> pinned-host path and is
// synchronous through save/reopen. Failed positions reject the complete tile;
// instance topology is never compacted or repaired.
class PointInstancerTileExporter
{
public:
    PointInstancerTileExporter(
        std::uintptr_t cudaContext,
        std::size_t maximumInstances
    );
    ~PointInstancerTileExporter();

    PointInstancerTileExporter(PointInstancerTileExporter&&) noexcept;
    PointInstancerTileExporter& operator=(PointInstancerTileExporter&&) noexcept;
    PointInstancerTileExporter(const PointInstancerTileExporter&) = delete;
    PointInstancerTileExporter& operator=(const PointInstancerTileExporter&) = delete;

    PointInstancerTileResult exportTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DevicePointInstancerTile& input,
        std::uintptr_t stream,
        const PointInstancerTileOptions& options
    );

    PointInstancerTileResult exportGeocentricTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DevicePointInstancerTile& input,
        std::uintptr_t stream,
        const PointInstancerTileOptions& options
    );

    std::size_t capacity() const noexcept;

private:
    PointTileExporter m_positionExporter;
};

bool cleanupPointInstancerTileTemporary(const std::string& outputPath);

} // namespace cugeo_proj_usd
