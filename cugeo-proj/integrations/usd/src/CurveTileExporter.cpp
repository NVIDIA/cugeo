// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/curve_tile_exporter.h>

#include "PointTileExporterImpl.h"

#include "authoring/CurveAuthoring.h"
#include "authoring/MetadataAuthoring.h"
#include "device/PinnedArraySource.h"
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

constexpr const char* kCurveMetadataSchema = "cugeo.proj.usd.curve-metadata.v1";

PointTileOptions pointOptionsForCurve(const CurveTileOptions& options)
{
    PointTileOptions result;
    result.outputPath = options.outputPath;
    result.defaultPrimName = options.defaultPrimName;
    result.pointPrimName = options.curvePrimName;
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

CurveTileResult makeCurveResult(
    const PointTileResult& controlPoints,
    const HostCurveTopology& source,
    const detail::PreparedCurveTopology& topology
)
{
    CurveTileResult result;
    result.controlPoints = controlPoints;
    result.curveCount = topology.curveVertexCounts.size();
    result.curveType = detail::curveTypeName(source.type);
    result.basis = detail::curveBasisName(source.basis);
    result.wrap = detail::curveWrapName(source.wrap);
    result.widthsInterpolation = topology.widthsMetres.empty()
        ? "none"
        : detail::curvePrimvarInterpolationName(source.widths.interpolation);
    result.ribbonNormalsInterpolation = topology.ribbonNormals.empty()
        ? "none"
        : detail::curvePrimvarInterpolationName(
            source.ribbonNormals.interpolation
        );
    return result;
}

} // namespace

CurveTileResult PointTileExporter::Impl::exportCurveTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DeviceCurveTile& input,
    std::uintptr_t streamValue,
    const CurveTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
)
{
    detail::validateOverlayPresentation(options.overlayPresentation);
    const PointTileOptions pointOptions = pointOptionsForCurve(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.controlPoints.ids == nullptr)
    {
        throw std::invalid_argument(
            "curve export requires stable device control-point IDs"
        );
    }
    validate(
        plan, prepared, workspace, input.controlPoints, streamValue, pointOptions
    );
    const detail::PreparedCurveTopology topology = detail::prepareCurveTopology(
        input.topology, input.controlPoints.x.count
    );
    const detail::OperationEvidence evidence = detail::inspectOperation(plan, prepared);
    PointTileResult controlPoints = stageLinearTile(
        prepared,
        workspace,
        input.controlPoints,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    controlPoints.reusedExisting = authorCurves(
        controlPoints, options, evidence, topology
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        controlPoints.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return makeCurveResult(controlPoints, input.topology, topology);
}

CurveTileResult PointTileExporter::Impl::exportGeocentricCurveTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceCurveTile& input,
    std::uintptr_t streamValue,
    const CurveTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
)
{
    detail::validateOverlayPresentation(options.overlayPresentation);
    const PointTileOptions pointOptions = pointOptionsForCurve(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.controlPoints.ids == nullptr)
    {
        throw std::invalid_argument(
            "curve export requires stable device control-point IDs"
        );
    }
    validateGeocentric(
        prepared, workspace, input.controlPoints, streamValue, pointOptions
    );
    const detail::PreparedCurveTopology topology = detail::prepareCurveTopology(
        input.topology, input.controlPoints.x.count
    );
    detail::OperationEvidence evidence = detail::inspectGeocentricOperation(
        plan, prepared, options.heightPolicy
    );
    PointTileResult controlPoints = stageGeocentricTile(
        prepared,
        workspace,
        input.controlPoints,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    controlPoints.reusedExisting = authorCurves(
        controlPoints, options, evidence, topology
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        controlPoints.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return makeCurveResult(controlPoints, input.topology, topology);
}

bool PointTileExporter::Impl::authorCurves(
    PointTileResult& result,
    const CurveTileOptions& options,
    const detail::OperationEvidence& evidence,
    const detail::PreparedCurveTopology& topology
) const
{
    detail::AuthoringPublication publication(
        result,
        { options.collectTimings, options.publicationDurability, options.existingAssetPolicy },
        "curve tile"
    );
    const pxr::TfToken defaultPrimName =
        usdex::core::getValidPrimName(options.defaultPrimName);
    pxr::UsdStageRefPtr stage = publication.createStage(defaultPrimName, "curve stage");
    const pxr::SdfPath rootPath = pxr::SdfPath::AbsoluteRootPath().AppendChild(
        defaultPrimName
    );
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        throw std::runtime_error("failed to define the curve-tile root Xform");
    }
    pxr::GfTransform transform;
    transform.SetTranslation(pxr::GfVec3d(
        result.originMetres[0], result.originMetres[1], result.originMetres[2]
    ));
    if (!usdex::core::setLocalTransform(root, transform))
    {
        throw std::runtime_error("failed to author the fp64 curve-tile origin");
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
    const pxr::TfToken curveName = names.getPrimName(
        root.GetPrim(), options.curvePrimName
    );
    const detail::AuthoredCurveGeometry geometry = detail::authorCurveGeometry(
        root.GetPrim(), curveName.GetString(), topology, points, ids, names
    );
    if (!usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        throw std::runtime_error("failed to configure the curve-tile component hierarchy");
    }

    std::int64_t sourceIdMinimum = stagingPool->ids()->data[0];
    std::int64_t sourceIdMaximum = stagingPool->ids()->data[0];
    for (std::size_t index = 1; index < result.authoredCount; ++index)
    {
        sourceIdMinimum = std::min(sourceIdMinimum, stagingPool->ids()->data[index]);
        sourceIdMaximum = std::max(sourceIdMaximum, stagingPool->ids()->data[index]);
    }
    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(std::string(kCurveMetadataSchema));
    metadata["geometryMode"] = pxr::VtValue(std::string("basis-curves"));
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
    metadata["stableControlPointIdPrimvar"] =
        pxr::VtValue(std::string("primvars:cugeo_proj:sourceControlPointId"));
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
    metadata["curveCount"] = pxr::VtValue(
        static_cast<std::int64_t>(topology.curveVertexCounts.size())
    );
    metadata["controlPointCount"] = pxr::VtValue(
        static_cast<std::int64_t>(result.authoredCount)
    );
    metadata["curveType"] = pxr::VtValue(topology.type.GetString());
    metadata["basis"] = pxr::VtValue(
        topology.basis.IsEmpty() ? std::string("none") : topology.basis.GetString()
    );
    metadata["wrap"] = pxr::VtValue(topology.wrap.GetString());
    metadata["widthsPolicy"] = pxr::VtValue(
        topology.widthsMetres.empty()
            ? std::string("none")
            : std::string("caller-supplied-metres")
    );
    metadata["widthsInterpolation"] = pxr::VtValue(
        topology.widthsInterpolation.IsEmpty()
            ? std::string("none")
            : topology.widthsInterpolation.GetString()
    );
    metadata["ribbonNormalsPolicy"] = pxr::VtValue(
        topology.ribbonNormals.empty()
            ? std::string("none")
            : std::string("caller-supplied-target-usd-frame")
    );
    metadata["ribbonNormalsInterpolation"] = pxr::VtValue(
        topology.ribbonNormalsInterpolation.IsEmpty()
            ? std::string("none")
            : topology.ribbonNormalsInterpolation.GetString()
    );
    metadata["curveRepresentation"] = pxr::VtValue(
        topology.ribbonNormals.empty()
            ? std::string("tube")
            : std::string("oriented-ribbon")
    );
    detail::addFeatureMetadata(
        metadata, topology.sourceFeatures, "cugeo_proj:sourceFeatureId"
    );
    detail::addOverlayPresentationMetadata(
        metadata, options.overlayPresentation
    );
    root.GetPrim().SetCustomDataByKey(
        pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata)
    );

    publication.save(
        stage,
        "cugeo-proj projected basis curves exported through OpenUSD Exchange SDK"
    );
    const pxr::SdfPath curvePath = rootPath.AppendChild(curveName);
    stage.Reset();
    pxr::UsdStageRefPtr reopened = pxr::UsdStage::Open(publication.temporaryPath().string());
    detail::verifyCurveGeometry(reopened, curvePath, topology, points, ids);
    detail::verifyFeatureMetadata(
        reopened->GetPrimAtPath(rootPath),
        topology.sourceFeatures,
        "cugeo_proj:sourceFeatureId"
    );
    detail::verifyOverlayPresentationMetadata(
        reopened->GetPrimAtPath(rootPath), options.overlayPresentation
    );
    reopened.Reset();
    publication.requireCleanReopen();
    return publication.publish();
}

CurveTileResult PointTileExporter::exportCurveTileWithCallbacks(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DeviceCurveTile& input,
    std::uintptr_t stream,
    const CurveTileOptions& options,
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
    return m_impl->exportCurveTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete
    );
}

CurveTileResult PointTileExporter::exportGeocentricCurveTileWithCallbacks(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceCurveTile& input,
    std::uintptr_t stream,
    const CurveTileOptions& options,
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
    return m_impl->exportGeocentricCurveTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete
    );
}

CurveTileExporter::CurveTileExporter(
    std::uintptr_t cudaContext,
    std::size_t maximumControlPoints
)
    : m_controlPointExporter(cudaContext, maximumControlPoints)
{
}

CurveTileExporter::~CurveTileExporter() = default;
CurveTileExporter::CurveTileExporter(CurveTileExporter&&) noexcept = default;
CurveTileExporter& CurveTileExporter::operator=(CurveTileExporter&&) noexcept = default;

CurveTileResult CurveTileExporter::exportTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DeviceCurveTile& input,
    std::uintptr_t stream,
    const CurveTileOptions& options
)
{
    CurveTileResult result = m_controlPointExporter.exportCurveTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
    result.sourceFeatureCount = input.topology.sourceFeatures.catalog.size();
    return result;
}

CurveTileResult CurveTileExporter::exportGeocentricTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DeviceCurveTile& input,
    std::uintptr_t stream,
    const CurveTileOptions& options
)
{
    CurveTileResult result = m_controlPointExporter.exportGeocentricCurveTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
    result.sourceFeatureCount = input.topology.sourceFeatures.catalog.size();
    return result;
}

std::size_t CurveTileExporter::capacity() const noexcept
{
    return m_controlPointExporter.capacity();
}

bool cleanupCurveTileTemporary(const std::string& outputPath)
{
    return cleanupPointTileTemporary(outputPath);
}

} // namespace cugeo_proj_usd
