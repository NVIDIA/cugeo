// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/existing_asset_policy.h>
#include <cugeo_proj_usd/mesh_tile_exporter.h>
#include <cugeo_proj_usd/publication_durability.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace cugeo_proj_usd
{

// A geographic rectangle on the WGS 84 ellipsoid. Longitudes and latitudes
// are degrees in the registered EPSG:4326 always_xy order. Antimeridian
// crossing is explicit: when true, east must be numerically less than west.
struct EllipsoidPatchRegion
{
    double westLongitudeDegrees = 0.0;
    double southLatitudeDegrees = 0.0;
    double eastLongitudeDegrees = 0.0;
    double northLatitudeDegrees = 0.0;
    bool crossesAntimeridian = false;
};

struct EllipsoidPatchOptions
{
    std::string outputPath;
    std::string defaultPrimName = "World";
    std::string meshPrimName = "EllipsoidPatch";
    std::string sourceLabel;
    // Adjacent patches use a common nonempty seamGroup, identical explicit
    // origin, stableIdNamespace, chord tolerance, and parameter interval along
    // their shared edge.
    std::string seamGroup;
    OriginPolicy originPolicy = OriginPolicy::boundsCentre;
    std::array<double, 3> originMetres{};
    // Maximum conservative deviation between the exact height-zero WGS 84
    // surface and each authored chordal triangle.
    double maximumChordErrorMetres = 1.0;
    // Enforced independently on horizontal and vertical local-float error.
    double maximumQuantizationErrorMetres = 0.01;
    // Salt for deterministic coordinate-derived stable vertex IDs. Use the
    // same value wherever independently authored patches may share a seam.
    std::uint64_t stableIdNamespace = 0;
    bool collectTimings = false;
    ExistingAssetPolicy existingAssetPolicy = ExistingAssetPolicy::fail;
    PublicationDurability publicationDurability = PublicationDurability::none;
};

struct EllipsoidPatchResult
{
    MeshTileResult mesh;
    std::size_t longitudeSegmentCount = 0;
    std::size_t latitudeSegmentCount = 0;
    double requestedChordErrorMetres = 0.0;
    double conservativeChordErrorBoundMetres = 0.0;
    double coordinateOperationErrorBudgetMetres = 1.0e-6;
    // A conservative 3D upper bound formed from the separately measured
    // horizontal and vertical local-float reconstruction maxima.
    double conservativeFloatReconstructionBoundMetres = 0.0;
};

// Generates a coordinate-only chordal mesh over the height-zero WGS 84
// ellipsoid and exports it through the registered
// EPSG:4326+height-zero -> EPSG:4978 profile. Device input and pinned host
// staging are capacity-bounded and allocated at construction. UVs, textures,
// raster geolocation, and elevation sampling are intentionally absent. One
// exporter instance is used serially; concurrent callers need external
// synchronization.
class EllipsoidPatchExporter
{
public:
    EllipsoidPatchExporter(std::uintptr_t cudaContext, std::size_t maximumVertices);
    ~EllipsoidPatchExporter();

    EllipsoidPatchExporter(EllipsoidPatchExporter&&) noexcept;
    EllipsoidPatchExporter& operator=(EllipsoidPatchExporter&&) noexcept;
    EllipsoidPatchExporter(const EllipsoidPatchExporter&) = delete;
    EllipsoidPatchExporter& operator=(const EllipsoidPatchExporter&) = delete;

    EllipsoidPatchResult exportPatch(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const EllipsoidPatchRegion& region,
        std::uintptr_t stream,
        const EllipsoidPatchOptions& options
    );

    std::size_t capacity() const noexcept;

private:
    PointTileExporter m_vertexExporter;
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

bool cleanupEllipsoidPatchTemporary(const std::string& outputPath);

} // namespace cugeo_proj_usd
