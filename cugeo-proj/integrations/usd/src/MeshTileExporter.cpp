// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/mesh_tile_exporter.h>

#include "PointTileExporterImpl.h"

#include "authoring/MeshAuthoring.h"
#include "authoring/MetadataAuthoring.h"
#include "device/PinnedArraySource.h"
#include "geometry/EllipsoidPatchTessellation.h"
#include "OverlayPresentation.h"
#include "publication/AuthoringPublication.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/transform.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/xform.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo_proj_usd
{
namespace
{

constexpr const char* kMeshMetadataSchema = "cugeo.proj.usd.mesh-metadata.v1";

PointTileOptions pointOptionsForMesh(const MeshTileOptions& options)
{
    if (!options.seamGroup.empty() && options.originPolicy != OriginPolicy::explicitOrigin)
    {
        throw std::invalid_argument(
            "a mesh seam group requires one caller-supplied explicit origin"
        );
    }
    PointTileOptions result;
    result.outputPath = options.outputPath;
    result.defaultPrimName = options.defaultPrimName;
    result.pointPrimName = options.meshPrimName;
    result.sourceLabel = options.sourceLabel;
    result.heightPolicy = options.heightPolicy;
    result.invalidRowPolicy = InvalidRowPolicy::reject;
    result.originPolicy = options.originPolicy;
    result.originMetres = options.originMetres;
    result.constantEllipsoidalHeightMetres = options.constantEllipsoidalHeightMetres;
    result.maximumQuantizationErrorMetres = options.maximumQuantizationErrorMetres;
    result.collectTimings = options.collectTimings;
    result.existingAssetPolicy = options.existingAssetPolicy;
    result.publicationDurability = options.publicationDurability;
    return result;
}

MeshTileResult makeMeshResult(
    const PointTileResult& vertices,
    const HostMeshTopology& source,
    const detail::PreparedMeshTopology& topology
)
{
    MeshTileResult result;
    result.vertices = vertices;
    result.faceCount = topology.faceVertexCounts.size();
    result.faceVertexCount = topology.faceVertexIndices.size();
    result.materialSubsetCount = topology.subsetNames.size();
    result.sourceWindingReversed = topology.windingReversed;
    result.normalInterpolation = detail::meshNormalInterpolationName(
        source.normalInterpolation
    );
    result.uvInterpolation = detail::meshUvInterpolationName(source.uvInterpolation);
    return result;
}

} // namespace

MeshTileResult PointTileExporter::Impl::exportMeshTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t streamValue,
    const MeshTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
)
{
    detail::validateOverlayPresentation(options.overlayPresentation);
    const PointTileOptions pointOptions = pointOptionsForMesh(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.vertices.ids == nullptr)
    {
        throw std::invalid_argument("mesh export requires stable device vertex IDs");
    }
    validate(plan, prepared, workspace, input.vertices, streamValue, pointOptions);
    const detail::PreparedMeshTopology topology = detail::prepareMeshTopology(
        input.topology, input.vertices.x.count
    );
    const detail::OperationEvidence evidence = detail::inspectOperation(plan, prepared);
    PointTileResult vertices = stageLinearTile(
        prepared,
        workspace,
        input.vertices,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    vertices.reusedExisting = authorMesh(
        vertices, options, evidence, topology, nullptr
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        vertices.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return makeMeshResult(vertices, input.topology, topology);
}

MeshTileResult PointTileExporter::Impl::exportGeocentricMeshTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t streamValue,
    const MeshTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
)
{
    detail::validateOverlayPresentation(options.overlayPresentation);
    const PointTileOptions pointOptions = pointOptionsForMesh(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.vertices.ids == nullptr)
    {
        throw std::invalid_argument("mesh export requires stable device vertex IDs");
    }
    validateGeocentric(
        prepared, workspace, input.vertices, streamValue, pointOptions
    );
    const detail::PreparedMeshTopology topology = detail::prepareMeshTopology(
        input.topology, input.vertices.x.count
    );
    detail::OperationEvidence evidence = detail::inspectGeocentricOperation(
        plan, prepared, options.heightPolicy
    );
    PointTileResult vertices = stageGeocentricTile(
        prepared,
        workspace,
        input.vertices,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    vertices.reusedExisting = authorMesh(
        vertices, options, evidence, topology, nullptr
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        vertices.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return makeMeshResult(vertices, input.topology, topology);
}

EllipsoidPatchResult PointTileExporter::Impl::exportGeocentricEllipsoidPatch(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t streamValue,
    const MeshTileOptions& options,
    detail::EllipsoidPatchMetadata patch,
    const std::function<void()>& beforeDeviceExecution,
    const std::function<void()>& onDeviceCopyComplete
)
{
    detail::validateOverlayPresentation(options.overlayPresentation);
    const PointTileOptions pointOptions = pointOptionsForMesh(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.vertices.ids == nullptr)
    {
        throw std::invalid_argument(
            "ellipsoid patch export requires stable device vertex IDs"
        );
    }
    validateGeocentric(
        prepared, workspace, input.vertices, streamValue, pointOptions
    );
    const detail::PreparedMeshTopology topology = detail::prepareMeshTopology(
        input.topology, input.vertices.x.count
    );
    detail::OperationEvidence evidence = detail::inspectGeocentricOperation(
        plan, prepared, options.heightPolicy
    );
    beforeDeviceExecution();
    PointTileResult vertices = stageGeocentricTile(
        prepared,
        workspace,
        input.vertices,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    patch.conservativeFloatReconstructionBoundMetres = std::hypot(
        vertices.maximumHorizontalQuantizationErrorMetres,
        vertices.maximumVerticalQuantizationErrorMetres
    );
    vertices.reusedExisting = authorMesh(
        vertices, options, evidence, topology, &patch
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        vertices.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    EllipsoidPatchResult result;
    result.mesh = makeMeshResult(vertices, input.topology, topology);
    result.longitudeSegmentCount = patch.longitudeSegmentCount;
    result.latitudeSegmentCount = patch.latitudeSegmentCount;
    result.requestedChordErrorMetres = patch.requestedChordErrorMetres;
    result.conservativeChordErrorBoundMetres =
        patch.conservativeChordErrorBoundMetres;
    result.coordinateOperationErrorBudgetMetres =
        patch.coordinateOperationErrorBudgetMetres;
    result.conservativeFloatReconstructionBoundMetres =
        patch.conservativeFloatReconstructionBoundMetres;
    return result;
}

bool PointTileExporter::Impl::authorMesh(
    PointTileResult& result,
    const MeshTileOptions& options,
    const detail::OperationEvidence& evidence,
    const detail::PreparedMeshTopology& topology,
    const detail::EllipsoidPatchMetadata* patch
) const
{
    detail::AuthoringPublication publication(
        result,
        { options.collectTimings, options.publicationDurability, options.existingAssetPolicy },
        "mesh tile"
    );
    const pxr::TfToken defaultPrimName =
        usdex::core::getValidPrimName(options.defaultPrimName);
    pxr::UsdStageRefPtr stage = publication.createStage(defaultPrimName, "mesh stage");
    const pxr::SdfPath rootPath = pxr::SdfPath::AbsoluteRootPath().AppendChild(
        defaultPrimName
    );
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        throw std::runtime_error("failed to define the mesh-tile root Xform");
    }
    pxr::GfTransform transform;
    transform.SetTranslation(pxr::GfVec3d(
        result.originMetres[0], result.originMetres[1], result.originMetres[2]
    ));
    if (!usdex::core::setLocalTransform(root, transform))
    {
        throw std::runtime_error("failed to author the fp64 mesh-tile origin");
    }

    static_assert(sizeof(pxr::GfVec3f) == sizeof(float) * 3);
    auto* pointSource = new detail::PinnedPointArraySource(stagingPool->points());
    const pxr::VtVec3fArray points(
        pointSource,
        reinterpret_cast<pxr::GfVec3f*>(stagingPool->points()->data),
        result.authoredCount
    );
    auto* idSource = new detail::PinnedIdArraySource(stagingPool->ids());
    const pxr::VtInt64Array ids(
        idSource, stagingPool->ids()->data, result.authoredCount
    );
    usdex::core::NameCache names;
    const pxr::TfToken meshName = names.getPrimName(
        root.GetPrim(), options.meshPrimName
    );
    const detail::AuthoredMeshGeometry geometry = detail::authorMeshGeometry(
        root.GetPrim(), meshName.GetString(), topology, points, ids, names
    );
    if (!usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        throw std::runtime_error("failed to configure the mesh-tile component hierarchy");
    }

    std::int64_t sourceIdMinimum = stagingPool->ids()->data[0];
    std::int64_t sourceIdMaximum = stagingPool->ids()->data[0];
    for (std::size_t index = 1; index < result.authoredCount; ++index)
    {
        sourceIdMinimum = std::min(sourceIdMinimum, stagingPool->ids()->data[index]);
        sourceIdMaximum = std::max(sourceIdMaximum, stagingPool->ids()->data[index]);
    }
    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(std::string(kMeshMetadataSchema));
    metadata["geometryMode"] = pxr::VtValue(std::string("mesh"));
    metadata["adapterVersion"] = pxr::VtValue(std::string(version()));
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
    metadata["invalidRowPolicy"] = pxr::VtValue(std::string("reject"));
    metadata["originPolicy"] = pxr::VtValue(detail::originPolicyName(options.originPolicy));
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
    metadata["idsAuthored"] = pxr::VtValue(true);
    metadata["stableVertexIdPrimvar"] =
        pxr::VtValue(std::string("primvars:cugeo_proj:sourceVertexId"));
    metadata["sourceIdSummaryKind"] =
        pxr::VtValue(std::string("authored-id-min-max"));
    metadata["sourceIdMinimum"] = pxr::VtValue(sourceIdMinimum);
    metadata["sourceIdMaximum"] = pxr::VtValue(sourceIdMaximum);
    metadata["sourceLabel"] = pxr::VtValue(options.sourceLabel);
    metadata["tileOriginMetres"] = pxr::VtValue(transform.GetTranslation());
    metadata["localBoundsMetres"] = pxr::VtValue(geometry.localBounds);
    metadata["worldBoundsMetres"] = pxr::VtValue(pxr::VtVec3dArray{
        pxr::GfVec3d(result.worldBoundsMetres[0], result.worldBoundsMetres[1], result.worldBoundsMetres[2]),
        pxr::GfVec3d(result.worldBoundsMetres[3], result.worldBoundsMetres[4], result.worldBoundsMetres[5]),
    });
    metadata["faceCount"] = pxr::VtValue(
        static_cast<std::int64_t>(topology.faceVertexCounts.size())
    );
    metadata["faceVertexCount"] = pxr::VtValue(
        static_cast<std::int64_t>(topology.faceVertexIndices.size())
    );
    metadata["sourceOrientation"] = pxr::VtValue(std::string(
        topology.windingReversed ? "leftHanded" : "rightHanded"
    ));
    metadata["authoredOrientation"] = pxr::VtValue(std::string("rightHanded"));
    metadata["sourceWindingReversed"] = pxr::VtValue(topology.windingReversed);
    metadata["normalPolicy"] =
        pxr::VtValue(std::string("recomputed-from-final-local-points"));
    metadata["normalInterpolation"] =
        pxr::VtValue(topology.normalInterpolation.GetString());
    metadata["uvInterpolation"] = pxr::VtValue(
        topology.uvInterpolation.IsEmpty()
            ? std::string("none")
            : topology.uvInterpolation.GetString()
    );
    detail::addMeshMaterialMetadata(metadata, topology, geometry);
    detail::addFeatureMetadata(
        metadata, topology.sourceFeatures, "cugeo_proj:sourceFeatureId"
    );
    metadata["seamGroup"] = pxr::VtValue(options.seamGroup);
    metadata["seamPolicy"] = pxr::VtValue(
        options.seamGroup.empty()
            ? std::string("none")
            : std::string("shared-explicit-origin-exact-local-point")
    );
    detail::addOverlayPresentationMetadata(
        metadata, options.overlayPresentation
    );
    if (patch != nullptr)
    {
        detail::addEllipsoidPatchMetadata(metadata, *patch);
    }
    root.GetPrim().SetCustomDataByKey(pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata));

    publication.save(
        stage,
        patch == nullptr
            ? "cugeo-proj projected polygon mesh exported through OpenUSD Exchange SDK"
            : "cugeo-proj coordinate-only WGS 84 ellipsoid patch exported through OpenUSD Exchange SDK"
    );
    const pxr::SdfPath meshPath = rootPath.AppendChild(meshName);
    stage.Reset();
    pxr::UsdStageRefPtr reopened = pxr::UsdStage::Open(publication.temporaryPath().string());
    detail::verifyMeshGeometry(
        reopened, meshPath, topology, points, ids, geometry
    );
    detail::verifyFeatureMetadata(
        reopened->GetPrimAtPath(rootPath),
        topology.sourceFeatures,
        "cugeo_proj:sourceFeatureId"
    );
    detail::verifyOverlayPresentationMetadata(
        reopened->GetPrimAtPath(rootPath), options.overlayPresentation
    );
    if (patch != nullptr)
    {
        detail::verifyEllipsoidPatchMetadata(
            reopened->GetPrimAtPath(rootPath), *patch
        );
    }
    reopened.Reset();
    publication.requireCleanReopen();
    return publication.publish();
}

MeshTileResult PointTileExporter::exportMeshTileWithCallbacks(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t stream,
    const MeshTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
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
    return m_impl->exportMeshTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete
    );
}

MeshTileResult PointTileExporter::exportGeocentricMeshTileWithCallbacks(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t stream,
    const MeshTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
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
    return m_impl->exportGeocentricMeshTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete
    );
}

EllipsoidPatchResult PointTileExporter::exportGeocentricEllipsoidPatchWithCallbacks(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t stream,
    const MeshTileOptions& options,
    detail::EllipsoidPatchMetadata patch,
    const std::function<void()>& beforeDeviceExecution,
    const std::function<void()>& onDeviceCopyComplete
)
{
    if (!m_impl)
    {
        throw std::logic_error("cannot use a moved-from PointTileExporter");
    }
    if (!beforeDeviceExecution || !onDeviceCopyComplete)
    {
        throw std::invalid_argument(
            "ellipsoid patch device callbacks are required"
        );
    }
    return m_impl->exportGeocentricEllipsoidPatch(
        plan,
        prepared,
        workspace,
        input,
        stream,
        options,
        std::move(patch),
        beforeDeviceExecution,
        onDeviceCopyComplete
    );
}

MeshTileExporter::MeshTileExporter(
    std::uintptr_t cudaContext,
    std::size_t maximumVertices
)
    : m_vertexExporter(cudaContext, maximumVertices)
{
}

MeshTileExporter::~MeshTileExporter() = default;
MeshTileExporter::MeshTileExporter(MeshTileExporter&&) noexcept = default;
MeshTileExporter& MeshTileExporter::operator=(MeshTileExporter&&) noexcept = default;

MeshTileResult MeshTileExporter::exportTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t stream,
    const MeshTileOptions& options
)
{
    MeshTileResult result = m_vertexExporter.exportMeshTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
    result.sourceFeatureCount = input.topology.sourceFeatures.catalog.size();
    return result;
}

MeshTileResult MeshTileExporter::exportGeocentricTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceMeshTile& input,
    std::uintptr_t stream,
    const MeshTileOptions& options
)
{
    MeshTileResult result = m_vertexExporter.exportGeocentricMeshTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
    result.sourceFeatureCount = input.topology.sourceFeatures.catalog.size();
    return result;
}

std::size_t MeshTileExporter::capacity() const noexcept
{
    return m_vertexExporter.capacity();
}

bool cleanupMeshTileTemporary(const std::string& outputPath)
{
    return cleanupPointTileTemporary(outputPath);
}

} // namespace cugeo_proj_usd
