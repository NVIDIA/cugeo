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

// OpenUSD Exchange authors right-handed meshes. A left-handed source has each
// face (and matching face-varying data) reversed before normal computation.
enum class MeshSourceOrientation
{
    rightHanded,
    leftHanded,
};

enum class MeshNormalInterpolation
{
    uniform,
    vertex,
    faceVarying,
};

enum class MeshUvInterpolation
{
    none,
    vertex,
    faceVarying,
};

enum class MeshMaterialSource
{
    inlineOpenPbr,
    externalReference,
};

struct MeshFaceSubset
{
    std::string name;
    std::vector<int> faceIndices;
    // Linear-light OpenPBR material inputs. The exporter authors one
    // dual-context OpenPBR/UsdPreviewSurface material per subset and binds it
    // directly to the materialBind face partition when materialSource is
    // inlineOpenPbr.
    std::array<float, 3> baseColor{ 0.18f, 0.18f, 0.18f };
    float opacity = 1.0f;
    float roughness = 0.3f;
    float metallic = 0.0f;
    MeshMaterialSource materialSource = MeshMaterialSource::inlineOpenPbr;
    // externalReference creates a local material prim beneath Looks whose
    // composition reference targets this exact material-library prim. The
    // asset identifier may be relative to the output layer. Both fields must
    // be nonempty and externalMaterialPrimPath must be absolute. The adapter
    // preserves the referenced shader/texture network; it does not author or
    // geolocate raster imagery.
    std::string externalMaterialAssetPath;
    std::string externalMaterialPrimPath;
};

// Topology and companion arrays are copied before OpenUSD authoring. When
// material subsets are supplied they must form a complete, disjoint partition
// of the mesh faces. Every subset gets a local material under the tile's
// standard Looks scope and a direct all-purpose material binding. That local
// material is either authored inline or references an exact external material
// library prim. Styling and tag interpretation remain caller responsibilities.
struct HostMeshTopology
{
    std::vector<int> faceVertexCounts;
    std::vector<int> faceVertexIndices;
    MeshSourceOrientation sourceOrientation = MeshSourceOrientation::rightHanded;
    MeshNormalInterpolation normalInterpolation = MeshNormalInterpolation::vertex;
    MeshUvInterpolation uvInterpolation = MeshUvInterpolation::none;
    std::vector<std::array<float, 2>> textureCoordinates;
    std::vector<MeshFaceSubset> materialSubsets;
    // Optional source-feature identity. elementFeatureIds is uniform over
    // faces; one catalog feature may own several triangulated faces.
    HostFeatureMetadata sourceFeatures;
};

struct DeviceMeshTile
{
    // vertices.ids is mandatory. It is authored as the vertex-interpolated
    // primvar "cugeo_proj:sourceVertexId" and provides seam identity.
    DevicePointTile vertices;
    HostMeshTopology topology;
};

struct MeshTileOptions
{
    std::string outputPath;
    std::string defaultPrimName = "World";
    std::string meshPrimName = "Mesh";
    std::string sourceLabel;
    // A nonempty seam group requires explicitOrigin. Tiles in one group must
    // use the identical origin; validateMeshTileSeams then requires shared
    // stable IDs to have bit-identical local float positions.
    std::string seamGroup;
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

struct MeshTileResult
{
    PointTileResult vertices;
    std::size_t faceCount = 0;
    std::size_t faceVertexCount = 0;
    std::size_t materialSubsetCount = 0;
    std::size_t sourceFeatureCount = 0;
    bool sourceWindingReversed = false;
    std::string normalInterpolation;
    std::string uvInterpolation;
};

struct MeshSeamValidationResult
{
    std::size_t assetCount = 0;
    std::size_t sharedVertexIdCount = 0;
    std::string seamGroup;
    std::array<double, 3> commonOriginMetres{};
};

// Capacity-bounded mesh exporter. Its vertex path is the exact same fp64
// cugeo-proj -> GPU bounds/rebase/float3 pack -> pinned-host path used by
// PointTileExporter. Mesh export is synchronous through save/reopen and permits
// reject semantics only; failed vertices never trigger topology repair.
class MeshTileExporter
{
public:
    MeshTileExporter(std::uintptr_t cudaContext, std::size_t maximumVertices);
    ~MeshTileExporter();

    MeshTileExporter(MeshTileExporter&&) noexcept;
    MeshTileExporter& operator=(MeshTileExporter&&) noexcept;
    MeshTileExporter(const MeshTileExporter&) = delete;
    MeshTileExporter& operator=(const MeshTileExporter&) = delete;

    MeshTileResult exportTile(
        const cugeo_proj_plan* plan,
        const cugeo_proj_prepared* prepared,
        cugeo_proj_workspace* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t stream,
        const MeshTileOptions& options
    );

    MeshTileResult exportGeocentricTile(
        const cugeo_proj_geocentric_plan_v1& plan,
        const cugeo_proj_geocentric_prepared_v1* prepared,
        cugeo_proj_geocentric_workspace_v1* workspace,
        const DeviceMeshTile& input,
        std::uintptr_t stream,
        const MeshTileOptions& options
    );

    std::size_t capacity() const noexcept;

private:
    PointTileExporter m_vertexExporter;
};

bool cleanupMeshTileTemporary(const std::string& outputPath);

// Reopens already-published mesh tiles. Every tile must declare the same
// nonempty seam group and exact double origin. Any repeated stable vertex ID
// must resolve to an identical local point. At least one shared ID is required.
MeshSeamValidationResult validateMeshTileSeams(
    const std::vector<std::string>& assetPaths
);

} // namespace cugeo_proj_usd
