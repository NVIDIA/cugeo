// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/existing_asset_policy.h>
#include <cugeo_proj_usd/feature_metadata.h>
#include <cugeo_proj_usd/overlay_presentation.h>
#include <cugeo_proj_usd/point_tile_exporter.h>
#include <cugeo_proj_usd/publication_durability.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cugeo_proj_usd
{

enum class CurveType
{
    linear,
    cubic,
};

// Linear curves require none. Cubic curves require one of the other values.
enum class CurveBasis
{
    none,
    bezier,
    bspline,
    catmullRom,
};

enum class CurveWrap
{
    nonperiodic,
    periodic,
    pinned,
};

enum class CurvePrimvarInterpolation
{
    constant,
    uniform,
    varying,
    vertex,
};

struct CurveWidths
{
    CurvePrimvarInterpolation interpolation = CurvePrimvarInterpolation::constant;
    // Widths are diameters in stage units. cugeo-proj-usd stages are metre stages,
    // so these values are explicitly metres. An empty vector means absent.
    std::vector<float> metres;
};

struct CurveRibbonNormals
{
    CurvePrimvarInterpolation interpolation = CurvePrimvarInterpolation::vertex;
    // Optional unit normals already expressed in target USD X/Y/Z. The adapter
    // does not silently transform source-space normals through a nonlinear CRS
    // operation. Authoring these values changes tubes into oriented ribbons.
    std::vector<std::array<float, 3>> targetUsdNormals;
};

struct HostCurveTopology
{
    std::vector<int> curveVertexCounts;
    CurveType type = CurveType::linear;
    CurveBasis basis = CurveBasis::none;
    CurveWrap wrap = CurveWrap::nonperiodic;
    CurveWidths widths;
    CurveRibbonNormals ribbonNormals;
    // Optional source-feature identity. elementFeatureIds is uniform over
    // curves, so one source feature may own one or more curve elements.
    HostFeatureMetadata sourceFeatures;
};

struct DeviceCurveTile
{
    // controlPoints.ids is mandatory and is authored as the vertex primvar
    // "cugeo_proj:sourceControlPointId".
    DevicePointTile controlPoints;
    HostCurveTopology topology;
};

struct CurveTileOptions
{
    std::string outputPath;
    std::string defaultPrimName = "World";
    std::string curvePrimName = "Curves";
    std::string sourceLabel;
    HeightPolicy heightPolicy = HeightPolicy::zero;
    OriginPolicy originPolicy = OriginPolicy::explicitOrigin;
    std::array<double, 3> originMetres{};
    OverlayPresentation overlayPresentation;
    double constantEllipsoidalHeightMetres = 0.0;
    double maximumQuantizationErrorMetres = 0.001;
    bool collectTimings = false;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
    PublicationDurability publicationDurability = PublicationDurability::none;
};

struct CurveTileResult
{
    PointTileResult controlPoints;
    std::size_t curveCount = 0;
    std::string curveType;
    std::string basis;
    std::string wrap;
    std::string widthsInterpolation;
    std::string ribbonNormalsInterpolation;
    std::size_t sourceFeatureCount = 0;
};

// Capacity-bounded curve exporter. It reuses PointTileExporter's exact fp64
// cugeo-proj -> GPU bounds/rebase/float3 pack -> pinned-host path. Curve export is
// synchronous through save/reopen and permits reject semantics only; failed
// control points never trigger curve topology repair.
class CurveTileExporter
{
public:
    CurveTileExporter(std::uintptr_t cudaContext, std::size_t maximumControlPoints);
    ~CurveTileExporter();

    CurveTileExporter(CurveTileExporter&&) noexcept;
    CurveTileExporter& operator=(CurveTileExporter&&) noexcept;
    CurveTileExporter(const CurveTileExporter&) = delete;
    CurveTileExporter& operator=(const CurveTileExporter&) = delete;

    CurveTileResult exportTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DeviceCurveTile& input,
        std::uintptr_t stream,
        const CurveTileOptions& options
    );

    CurveTileResult exportGeocentricTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceCurveTile& input,
        std::uintptr_t stream,
        const CurveTileOptions& options
    );

    std::size_t capacity() const noexcept;

private:
    PointTileExporter m_controlPointExporter;
};

bool cleanupCurveTileTemporary(const std::string& outputPath);

} // namespace cugeo_proj_usd
