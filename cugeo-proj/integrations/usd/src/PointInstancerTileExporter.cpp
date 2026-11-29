// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/point_instancer_tile_exporter.h>

#include "PointTileExporterImpl.h"

#include "authoring/InstancerAuthoring.h"
#include "device/PinnedArraySource.h"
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

constexpr const char* kPointInstancerMetadataSchema =
    "cugeo.proj.usd.point-instancer-metadata.v1";

PointTileOptions pointOptionsForPointInstancer(
    const PointInstancerTileOptions& options
)
{
    PointTileOptions result;
    result.outputPath = options.outputPath;
    result.defaultPrimName = options.defaultPrimName;
    result.pointPrimName = options.instancerPrimName;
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

PointInstancerTileResult makePointInstancerResult(
    const PointTileResult& positions,
    const detail::PreparedPointInstancerData& data,
    const std::array<double, 6>& instancedWorldBounds
)
{
    PointInstancerTileResult result;
    result.positions = positions;
    result.prototypeCount = data.prototypes.size();
    result.orientationsAuthored = !data.orientations.empty();
    result.scalesAuthored = !data.scales.empty();
    result.instancedWorldBoundsMetres = instancedWorldBounds;
    return result;
}

} // namespace

PointInstancerTileResult PointTileExporter::Impl::exportPointInstancerTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointInstancerTile& input,
    std::uintptr_t streamValue,
    const PointInstancerTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
)
{
    const PointTileOptions pointOptions = pointOptionsForPointInstancer(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.positions.ids == nullptr)
    {
        throw std::invalid_argument(
            "point-instancer export requires stable device instance IDs"
        );
    }
    validate(plan, prepared, workspace, input.positions, streamValue, pointOptions);
    const detail::PreparedPointInstancerData data =
        detail::preparePointInstancerData(
            input.instances, input.positions.x.count
        );
    const detail::OperationEvidence evidence = detail::inspectOperation(plan, prepared);
    PointTileResult positions = stageLinearTile(
        prepared,
        workspace,
        input.positions,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    std::array<double, 6> instancedWorldBounds{};
    positions.reusedExisting = authorPointInstancer(
        positions, options, evidence, data, instancedWorldBounds
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        positions.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return makePointInstancerResult(positions, data, instancedWorldBounds);
}

PointInstancerTileResult PointTileExporter::Impl::exportGeocentricPointInstancerTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointInstancerTile& input,
    std::uintptr_t streamValue,
    const PointInstancerTileOptions& options,
    const std::function<void()>& onDeviceCopyComplete
)
{
    const PointTileOptions pointOptions = pointOptionsForPointInstancer(options);
    const auto exportStart = options.collectTimings
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    if (input.positions.ids == nullptr)
    {
        throw std::invalid_argument(
            "point-instancer export requires stable device instance IDs"
        );
    }
    validateGeocentric(
        prepared, workspace, input.positions, streamValue, pointOptions
    );
    const detail::PreparedPointInstancerData data =
        detail::preparePointInstancerData(
            input.instances, input.positions.x.count
        );
    detail::OperationEvidence evidence = detail::inspectGeocentricOperation(
        plan, prepared, options.heightPolicy
    );
    PointTileResult positions = stageGeocentricTile(
        prepared,
        workspace,
        input.positions,
        streamValue,
        pointOptions,
        evidence,
        onDeviceCopyComplete
    );
    std::array<double, 6> instancedWorldBounds{};
    positions.reusedExisting = authorPointInstancer(
        positions, options, evidence, data, instancedWorldBounds
    );
    verifyPinnedStorageReleased();
    if (options.collectTimings)
    {
        positions.timings.totalMilliseconds = detail::elapsedMilliseconds(exportStart);
    }
    return makePointInstancerResult(positions, data, instancedWorldBounds);
}

bool PointTileExporter::Impl::authorPointInstancer(
    PointTileResult& result,
    const PointInstancerTileOptions& options,
    const detail::OperationEvidence& evidence,
    const detail::PreparedPointInstancerData& data,
    std::array<double, 6>& instancedWorldBounds
) const
{
    detail::AuthoringPublication publication(
        result,
        { options.collectTimings, options.publicationDurability, options.existingAssetPolicy },
        "point-instancer tile"
    );
    const pxr::TfToken defaultPrimName =
        usdex::core::getValidPrimName(options.defaultPrimName);
    pxr::UsdStageRefPtr stage = publication.createStage(defaultPrimName, "point-instancer stage");
    const pxr::SdfPath rootPath = pxr::SdfPath::AbsoluteRootPath().AppendChild(
        defaultPrimName
    );
    const pxr::UsdGeomXform root = usdex::core::defineXform(stage, rootPath);
    if (!root)
    {
        throw std::runtime_error(
            "failed to define the point-instancer tile root Xform"
        );
    }
    pxr::GfTransform transform;
    transform.SetTranslation(pxr::GfVec3d(
        result.originMetres[0], result.originMetres[1], result.originMetres[2]
    ));
    if (!usdex::core::setLocalTransform(root, transform))
    {
        throw std::runtime_error(
            "failed to author the fp64 point-instancer tile origin"
        );
    }

    static_assert(sizeof(pxr::GfVec3f) == sizeof(float) * 3);
    auto* pointSource = new detail::PinnedPointArraySource(stagingPool->points());
    const pxr::VtVec3fArray positions(
        pointSource,
        reinterpret_cast<pxr::GfVec3f*>(stagingPool->points()->data),
        result.authoredCount
    );
    auto* idSource = new detail::PinnedIdArraySource(stagingPool->ids());
    const pxr::VtInt64Array ids(
        idSource, stagingPool->ids()->data, result.authoredCount
    );
    usdex::core::NameCache names;
    const pxr::TfToken instancerName = names.getPrimName(
        root.GetPrim(), options.instancerPrimName
    );
    const detail::AuthoredPointInstancerGeometry geometry =
        detail::authorPointInstancerGeometry(
            root.GetPrim(), instancerName.GetString(), data, positions, ids, names
        );
    if (!usdex::core::configureComponentHierarchy(root.GetPrim()))
    {
        throw std::runtime_error(
            "failed to configure the point-instancer tile component hierarchy"
        );
    }

    instancedWorldBounds = {
        result.originMetres[0] + geometry.localBounds[0][0],
        result.originMetres[1] + geometry.localBounds[0][1],
        result.originMetres[2] + geometry.localBounds[0][2],
        result.originMetres[0] + geometry.localBounds[1][0],
        result.originMetres[1] + geometry.localBounds[1][1],
        result.originMetres[2] + geometry.localBounds[1][2],
    };

    std::int64_t sourceIdMinimum = stagingPool->ids()->data[0];
    std::int64_t sourceIdMaximum = stagingPool->ids()->data[0];
    for (std::size_t index = 1; index < result.authoredCount; ++index)
    {
        sourceIdMinimum = std::min(sourceIdMinimum, stagingPool->ids()->data[index]);
        sourceIdMaximum = std::max(sourceIdMaximum, stagingPool->ids()->data[index]);
    }
    pxr::VtStringArray prototypeNames;
    pxr::VtStringArray prototypeAssetPaths;
    pxr::VtStringArray prototypePrimPaths;
    prototypeNames.reserve(data.prototypes.size());
    prototypeAssetPaths.reserve(data.prototypes.size());
    prototypePrimPaths.reserve(data.prototypes.size());
    for (const PointInstancerPrototype& prototype : data.prototypes)
    {
        prototypeNames.push_back(prototype.name);
        prototypeAssetPaths.push_back(prototype.assetPath);
        prototypePrimPaths.push_back(prototype.primPath);
    }

    pxr::VtDictionary metadata;
    metadata["schema"] = pxr::VtValue(std::string(kPointInstancerMetadataSchema));
    metadata["geometryMode"] = pxr::VtValue(std::string("point-instancer"));
    metadata["adapterVersion"] = pxr::VtValue(std::string(version()));
    metadata["cugeoProjVersion"] = pxr::VtValue(std::string(cugeo_proj_version()));
    metadata["cugeoProjAbi"] = pxr::VtValue(
        static_cast<std::int64_t>(cugeo_proj_abi_version())
    );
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
    metadata["hostArrayStorage"] = pxr::VtValue(
        std::string("pinned-foreign-vtarray")
    );
    metadata["requestedQuantizationErrorMetres"] =
        pxr::VtValue(options.maximumQuantizationErrorMetres);
    metadata["observedHorizontalQuantizationErrorMetres"] =
        pxr::VtValue(result.maximumHorizontalQuantizationErrorMetres);
    metadata["observedVerticalQuantizationErrorMetres"] =
        pxr::VtValue(result.maximumVerticalQuantizationErrorMetres);
    metadata["sourceCount"] = pxr::VtValue(
        static_cast<std::int64_t>(result.sourceCount)
    );
    metadata["authoredCount"] = pxr::VtValue(
        static_cast<std::int64_t>(result.authoredCount)
    );
    metadata["failedCount"] = pxr::VtValue(
        static_cast<std::int64_t>(result.failedCount)
    );
    metadata["droppedCount"] = pxr::VtValue(
        static_cast<std::int64_t>(result.droppedCount)
    );
    metadata["idsAuthored"] = pxr::VtValue(true);
    metadata["stableInstanceIdAttribute"] = pxr::VtValue(std::string("ids"));
    metadata["sourceIdSummaryKind"] = pxr::VtValue(
        std::string("authored-id-min-max")
    );
    metadata["sourceIdMinimum"] = pxr::VtValue(sourceIdMinimum);
    metadata["sourceIdMaximum"] = pxr::VtValue(sourceIdMaximum);
    metadata["sourceLabel"] = pxr::VtValue(options.sourceLabel);
    metadata["tileOriginMetres"] = pxr::VtValue(transform.GetTranslation());
    metadata["positionWorldBoundsMetres"] = pxr::VtValue(pxr::VtVec3dArray{
        pxr::GfVec3d(
            result.worldBoundsMetres[0], result.worldBoundsMetres[1],
            result.worldBoundsMetres[2]
        ),
        pxr::GfVec3d(
            result.worldBoundsMetres[3], result.worldBoundsMetres[4],
            result.worldBoundsMetres[5]
        ),
    });
    metadata["localBoundsMetres"] = pxr::VtValue(geometry.localBounds);
    metadata["worldBoundsMetres"] = pxr::VtValue(pxr::VtVec3dArray{
        pxr::GfVec3d(
            instancedWorldBounds[0], instancedWorldBounds[1],
            instancedWorldBounds[2]
        ),
        pxr::GfVec3d(
            instancedWorldBounds[3], instancedWorldBounds[4],
            instancedWorldBounds[5]
        ),
    });
    metadata["instanceCount"] = pxr::VtValue(
        static_cast<std::int64_t>(result.authoredCount)
    );
    metadata["prototypeCount"] = pxr::VtValue(
        static_cast<std::int64_t>(data.prototypes.size())
    );
    metadata["prototypePolicy"] = pxr::VtValue(
        std::string("external-references-below-instancer")
    );
    metadata["prototypeIndexPolicy"] = pxr::VtValue(
        std::string("caller-supplied")
    );
    metadata["prototypeNames"] = pxr::VtValue(prototypeNames);
    metadata["prototypeAssetPaths"] = pxr::VtValue(prototypeAssetPaths);
    metadata["prototypePrimPaths"] = pxr::VtValue(prototypePrimPaths);
    metadata["orientationPolicy"] = pxr::VtValue(
        data.orientations.empty()
            ? std::string("none")
            : std::string("caller-supplied-target-usd-frame-unit-quatf")
    );
    metadata["scalePolicy"] = pxr::VtValue(
        data.scales.empty()
            ? std::string("none")
            : std::string("caller-supplied-positive-target-usd-frame")
    );
    root.GetPrim().SetCustomDataByKey(
        pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata)
    );

    publication.save(
        stage,
        "cugeo-proj projected point instancer exported through OpenUSD Exchange SDK"
    );
    const pxr::SdfPath instancerPath = rootPath.AppendChild(instancerName);
    stage.Reset();
    pxr::UsdStageRefPtr reopened = pxr::UsdStage::Open(publication.temporaryPath().string());
    detail::verifyPointInstancerGeometry(
        reopened,
        instancerPath,
        data,
        positions,
        ids,
        geometry.prototypePaths
    );
    reopened.Reset();
    publication.requireCleanReopen();
    return publication.publish();
}

PointInstancerTileResult PointTileExporter::exportPointInstancerTileWithCallbacks(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointInstancerTile& input,
    std::uintptr_t stream,
    const PointInstancerTileOptions& options,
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
    return m_impl->exportPointInstancerTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete
    );
}

PointInstancerTileResult
PointTileExporter::exportGeocentricPointInstancerTileWithCallbacks(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointInstancerTile& input,
    std::uintptr_t stream,
    const PointInstancerTileOptions& options,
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
    return m_impl->exportGeocentricPointInstancerTile(
        plan, prepared, workspace, input, stream, options, onDeviceCopyComplete
    );
}

PointInstancerTileExporter::PointInstancerTileExporter(
    std::uintptr_t cudaContext,
    std::size_t maximumInstances
)
    : m_positionExporter(cudaContext, maximumInstances)
{
}

PointInstancerTileExporter::~PointInstancerTileExporter() = default;
PointInstancerTileExporter::PointInstancerTileExporter(
    PointInstancerTileExporter&&
) noexcept = default;
PointInstancerTileExporter& PointInstancerTileExporter::operator=(
    PointInstancerTileExporter&&
) noexcept = default;

PointInstancerTileResult PointInstancerTileExporter::exportTile(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace,
    const DevicePointInstancerTile& input,
    std::uintptr_t stream,
    const PointInstancerTileOptions& options
)
{
    return m_positionExporter.exportPointInstancerTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
}

PointInstancerTileResult PointInstancerTileExporter::exportGeocentricTile(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    cugeo_proj_geocentric_workspace_v1* workspace,
    const DevicePointInstancerTile& input,
    std::uintptr_t stream,
    const PointInstancerTileOptions& options
)
{
    return m_positionExporter.exportGeocentricPointInstancerTileWithCallbacks(
        plan, prepared, workspace, input, stream, options, [] {}
    );
}

std::size_t PointInstancerTileExporter::capacity() const noexcept
{
    return m_positionExporter.capacity();
}

bool cleanupPointInstancerTileTemporary(const std::string& outputPath)
{
    return cleanupPointTileTemporary(outputPath);
}

} // namespace cugeo_proj_usd
