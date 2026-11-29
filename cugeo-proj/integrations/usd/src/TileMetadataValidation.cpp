// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "TileMetadataValidation.h"

#include <cugeo_proj_usd/geocentric_local_frame.h>

#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/js/json.h>
#include <pxr/base/js/value.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/kind/registry.h>
#include <pxr/usd/sdf/fileFormat.h>
#include <pxr/usd/usd/modelAPI.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xform.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr const char* kTileMetadataSchema = "cugeo.proj.usd.metadata.v1";

bool metadataBool(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<bool>())
    {
        throw std::runtime_error("tile metadata '" + name + "' is not a bool");
    }
    return value.UncheckedGet<bool>();
}

pxr::GfVec3d metadataVec3d(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<pxr::GfVec3d>())
    {
        throw std::runtime_error("tile metadata '" + name + "' is not a double3");
    }
    const pxr::GfVec3d result = value.UncheckedGet<pxr::GfVec3d>();
    if (!std::all_of(result.data(), result.data() + 3, [](double component) {
            return std::isfinite(component);
        }))
    {
        throw std::runtime_error("tile metadata '" + name + "' is not finite");
    }
    return result;
}

std::array<double, 9> metadataMatrix3Rows(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<pxr::VtVec3dArray>())
    {
        throw std::runtime_error("tile metadata '" + name + "' is not a double3 array");
    }
    const pxr::VtVec3dArray& rows = value.UncheckedGet<pxr::VtVec3dArray>();
    if (rows.size() != 3)
    {
        throw std::runtime_error("tile metadata '" + name + "' does not contain three rows");
    }
    std::array<double, 9> result{};
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            const double component = rows[row][column];
            if (!std::isfinite(component))
            {
                throw std::runtime_error("tile metadata '" + name + "' is not finite");
            }
            result[row * 3 + column] = component;
        }
    }
    return result;
}

pxr::GfMatrix4d localToWorldMatrix(
    const std::array<double, 9>& rows,
    const pxr::GfVec3d& origin
)
{
    return pxr::GfMatrix4d(
        rows[0], rows[1], rows[2], 0.0,
        rows[3], rows[4], rows[5], 0.0,
        rows[6], rows[7], rows[8], 0.0,
        origin[0], origin[1], origin[2], 1.0
    );
}

std::int64_t metadataInt64(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<std::int64_t>())
    {
        throw std::runtime_error("tile metadata '" + name + "' is not an int64");
    }
    return value.UncheckedGet<std::int64_t>();
}

struct PlanIdentity
{
    std::string fingerprint;
    std::string sourceCrs;
    std::string targetCrs;
};

PlanIdentity planIdentity(const std::string& explain, const std::filesystem::path& path)
{
    pxr::JsParseError error;
    const pxr::JsValue parsed = pxr::JsParseString(explain, &error);
    if (!parsed.IsObject())
    {
        throw std::runtime_error(
            "tile " + path.string() + " has invalid plan explain JSON: " + error.reason
        );
    }
    const pxr::JsObject& object = parsed.GetJsObject();
    const auto schema = object.find("schema");
    const auto value = object.find("semantic_fingerprint");
    const auto source = object.find("source_crs");
    const auto target = object.find("target_crs");
    if (schema == object.end() || !schema->second.IsString() ||
        (schema->second.GetString() != "cugeo.proj.explain.v3" &&
         schema->second.GetString() != "cugeo.proj.geocentric-plan.v1") ||
        value == object.end() ||
        !value->second.IsString() || value->second.GetString().empty() ||
        source == object.end() || !source->second.IsString() ||
        source->second.GetString().empty() || target == object.end() ||
        !target->second.IsString() || target->second.GetString().empty())
    {
        throw std::runtime_error(
            "tile plan explain lacks a supported operation identity or CRS pair"
        );
    }
    return PlanIdentity{
        value->second.GetString(), source->second.GetString(), target->second.GetString()
    };
}

void validatePreparedExplain(
    const std::string& explain,
    const std::filesystem::path& path,
    const std::string& expectedFingerprint
)
{
    pxr::JsParseError error;
    const pxr::JsValue parsed = pxr::JsParseString(explain, &error);
    if (!parsed.IsObject())
    {
        throw std::runtime_error(
            "tile " + path.string() + " has invalid prepared explain JSON: " + error.reason
        );
    }
    const pxr::JsObject& object = parsed.GetJsObject();
    const auto schema = object.find("schema");
    const auto fingerprint = object.find("semantic_fingerprint");
    const auto artifact = object.find("artifact_fingerprint");
    if (schema == object.end() || !schema->second.IsString() ||
        schema->second.GetString() != "cugeo.proj.prepared-explain.v1" ||
        fingerprint == object.end() || !fingerprint->second.IsString() ||
        fingerprint->second.GetString() != expectedFingerprint ||
        artifact == object.end() || !artifact->second.IsString() ||
        artifact->second.GetString().empty())
    {
        throw std::runtime_error(
            "tile prepared explain contradicts its operation metadata"
        );
    }
}

} // namespace

const pxr::VtValue& requiredMetadata(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const auto value = metadata.find(name);
    if (value == metadata.end())
    {
        throw std::runtime_error(
            "tile " + path.string() + " is missing cugeo_proj metadata '" + name + "'"
        );
    }
    return value->second;
}

double metadataNonnegativeDouble(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path,
    bool requirePositive
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<double>())
    {
        throw std::runtime_error("tile metadata '" + name + "' is not a double");
    }
    const double result = value.UncheckedGet<double>();
    if (!std::isfinite(result) || result < 0.0 || (requirePositive && result == 0.0))
    {
        throw std::runtime_error("tile metadata '" + name + "' is not finite and in range");
    }
    return result;
}

std::string metadataString(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<std::string>())
    {
        throw std::runtime_error("tile metadata '" + name + "' is not a string");
    }
    return value.UncheckedGet<std::string>();
}

std::size_t metadataCount(
    const pxr::VtDictionary& metadata,
    const std::string& name,
    const std::filesystem::path& path
)
{
    const pxr::VtValue& value = requiredMetadata(metadata, name, path);
    if (!value.IsHolding<std::int64_t>() || value.UncheckedGet<std::int64_t>() < 0)
    {
        throw std::runtime_error("tile metadata '" + name + "' is not a non-negative int64");
    }
    return static_cast<std::size_t>(value.UncheckedGet<std::int64_t>());
}

TileRecord inspectTile(const std::string& input)
{
    TileRecord record;
    record.path = std::filesystem::absolute(input);
    if (!std::filesystem::is_regular_file(record.path) || record.path.extension() != ".usdc")
    {
        throw std::invalid_argument("every tile path must name an existing .usdc file");
    }
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(record.path.string());
    if (!stage || !stage->GetDefaultPrim())
    {
        throw std::runtime_error("tile has no reopenable stage/default prim: " + record.path.string());
    }
    record.defaultPrimName = stage->GetDefaultPrim().GetName().GetString();
    const pxr::VtValue metadataValue =
        stage->GetDefaultPrim().GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!metadataValue.IsHolding<pxr::VtDictionary>())
    {
        throw std::runtime_error("tile has no cugeo_proj metadata dictionary: " + record.path.string());
    }
    const pxr::VtDictionary& metadata = metadataValue.UncheckedGet<pxr::VtDictionary>();
    if (metadataString(metadata, "schema", record.path) != kTileMetadataSchema)
    {
        throw std::runtime_error("tile uses an unsupported cugeo_proj metadata schema");
    }
    record.adapterVersion = metadataString(metadata, "adapterVersion", record.path);
    record.cugeoProjVersion = metadataString(metadata, "cugeoProjVersion", record.path);
    record.cugeoProjAbi = metadataCount(metadata, "cugeoProjAbi", record.path);
    record.preparedExplain = metadataString(metadata, "preparedExplain", record.path);
    if (record.adapterVersion.empty() || record.cugeoProjVersion.empty() ||
        record.cugeoProjAbi == 0 || record.preparedExplain.empty() ||
        metadataString(metadata, "exportMode", record.path) != "bake-to-target" ||
        metadataString(metadata, "crsSchemaMode", record.path) != "disabled")
    {
        throw std::runtime_error("tile metadata does not match the supported adapter contract");
    }
    record.planExplain = metadataString(metadata, "planExplain", record.path);
    const PlanIdentity identity = planIdentity(record.planExplain, record.path);
    record.semanticFingerprint = identity.fingerprint;
    record.sourceCrs = identity.sourceCrs;
    record.targetCrs = identity.targetCrs;
    validatePreparedExplain(
        record.preparedExplain,
        record.path,
        record.semanticFingerprint
    );
    record.axisMapping = metadataString(metadata, "axisMapping", record.path);
    record.targetXUnitToMetre = metadataNonnegativeDouble(
        metadata, "targetXUnitToMetre", record.path, true
    );
    record.targetYUnitToMetre = metadataNonnegativeDouble(
        metadata, "targetYUnitToMetre", record.path, true
    );
    record.heightPolicy = metadataString(metadata, "heightPolicy", record.path);
    record.invalidRowPolicy = metadataString(metadata, "invalidRowPolicy", record.path);
    record.originPolicy = metadataString(metadata, "originPolicy", record.path);
    record.geocentricLocalFramePolicy = metadataString(
        metadata, "geocentricLocalFramePolicy", record.path
    );
    record.hostArrayStorage = metadataString(metadata, "hostArrayStorage", record.path);
    record.idsAuthored = metadataBool(metadata, "idsAuthored", record.path);
    const std::string sourceIdSummaryKind = metadataString(
        metadata, "sourceIdSummaryKind", record.path
    );
    const std::int64_t sourceIdMinimum = metadataInt64(
        metadata, "sourceIdMinimum", record.path
    );
    const std::int64_t sourceIdMaximum = metadataInt64(
        metadata, "sourceIdMaximum", record.path
    );
    const pxr::GfVec3d origin = metadataVec3d(metadata, "tileOriginMetres", record.path);
    std::copy(origin.data(), origin.data() + 3, record.origin.begin());
    (void)metadataString(metadata, "sourceLabel", record.path);
    record.requestedQuantizationErrorMetres = metadataNonnegativeDouble(
        metadata, "requestedQuantizationErrorMetres", record.path
    );
    record.observedHorizontalQuantizationErrorMetres = metadataNonnegativeDouble(
        metadata, "observedHorizontalQuantizationErrorMetres", record.path
    );
    record.observedVerticalQuantizationErrorMetres = metadataNonnegativeDouble(
        metadata, "observedVerticalQuantizationErrorMetres", record.path
    );
    if (record.axisMapping.empty() ||
        (record.heightPolicy != "zero" &&
         record.heightPolicy != "passthrough-metres" &&
         record.heightPolicy != "ellipsoidal-to-ecef" &&
         record.heightPolicy != "constant-ellipsoidal-height-to-ecef") ||
        (record.invalidRowPolicy != "reject" && record.invalidRowPolicy != "drop") ||
        (record.originPolicy != "explicit" && record.originPolicy != "bounds-centre" &&
         record.originPolicy != "geodetic-anchor") ||
        (record.geocentricLocalFramePolicy != "ecef-axes" &&
         record.geocentricLocalFramePolicy != "east-north-up") ||
        record.hostArrayStorage != "pinned-foreign-vtarray" ||
        record.observedHorizontalQuantizationErrorMetres >
            record.requestedQuantizationErrorMetres ||
        record.observedVerticalQuantizationErrorMetres >
            record.requestedQuantizationErrorMetres)
    {
        throw std::runtime_error("tile representation metadata is invalid or contradictory");
    }
    record.sourceCount = metadataCount(metadata, "sourceCount", record.path);
    record.authoredCount = metadataCount(metadata, "authoredCount", record.path);
    record.failedCount = metadataCount(metadata, "failedCount", record.path);
    record.droppedCount = metadataCount(metadata, "droppedCount", record.path);
    const pxr::VtValue boundsValue = requiredMetadata(
        metadata, "worldBoundsMetres", record.path
    );
    if (!boundsValue.IsHolding<pxr::VtVec3dArray>())
    {
        throw std::runtime_error("tile worldBoundsMetres is not a Vec3d array");
    }
    const pxr::VtVec3dArray& bounds = boundsValue.UncheckedGet<pxr::VtVec3dArray>();
    if (bounds.size() != 2)
    {
        throw std::runtime_error("tile worldBoundsMetres must contain minimum and maximum");
    }
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const double minimum = bounds[0][axis];
        const double maximum = bounds[1][axis];
        if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum > maximum)
        {
            throw std::runtime_error("tile worldBoundsMetres is not finite and ordered");
        }
        record.bounds[axis] = minimum;
        record.bounds[axis + 3] = maximum;
    }
    if (record.authoredCount == 0 || record.authoredCount > record.sourceCount ||
        record.droppedCount > record.sourceCount - record.authoredCount ||
        record.authoredCount + record.droppedCount != record.sourceCount ||
        record.failedCount != record.droppedCount)
    {
        throw std::runtime_error("tile point counts are internally inconsistent");
    }
    if ((record.invalidRowPolicy == "reject" && record.failedCount != 0) ||
        (record.droppedCount != 0 && !record.idsAuthored))
    {
        throw std::runtime_error("tile failure policy contradicts its counts or stable IDs");
    }
    const auto constantHeight = metadata.find("constantEllipsoidalHeightMetres");
    if (record.heightPolicy == "constant-ellipsoidal-height-to-ecef")
    {
        if (constantHeight == metadata.end() || !constantHeight->second.IsHolding<double>() ||
            constantHeight->second.UncheckedGet<double>() != 0.0)
        {
            throw std::runtime_error("tile height-zero profile lacks its exact zero metadata");
        }
    }
    else if (constantHeight != metadata.end())
    {
        throw std::runtime_error("tile has constant height metadata for another height policy");
    }

    const auto enuAnchorMetadata = metadata.find("enuAnchorGeodeticDegreesMetres");
    const auto localAxisMetadata = metadata.find("localAxisEcefRows");
    const std::array<double, 9> identityRows{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    std::array<double, 9> localAxisRows = identityRows;
    if (record.geocentricLocalFramePolicy == "east-north-up")
    {
        if (record.originPolicy != "geodetic-anchor" || record.targetCrs != "EPSG:4978" ||
            (record.heightPolicy != "ellipsoidal-to-ecef" &&
             record.heightPolicy != "constant-ellipsoidal-height-to-ecef") ||
            enuAnchorMetadata == metadata.end() || localAxisMetadata == metadata.end())
        {
            throw std::runtime_error(
                "local ENU tile lacks an exact geocentric anchor contract"
            );
        }
        const pxr::GfVec3d anchor = metadataVec3d(
            metadata, "enuAnchorGeodeticDegreesMetres", record.path
        );
        localAxisRows = metadataMatrix3Rows(metadata, "localAxisEcefRows", record.path);
        const Wgs84EnuFrame expectedFrame = makeWgs84EnuFrame({
            anchor[0], anchor[1], anchor[2]
        });
        if (expectedFrame.ecefOriginMetres != record.origin ||
            expectedFrame.localAxisEcefRows != localAxisRows)
        {
            throw std::runtime_error(
                "local ENU metadata does not reproduce its WGS 84 anchor frame"
            );
        }
    }
    else if (record.originPolicy == "geodetic-anchor" ||
             enuAnchorMetadata != metadata.end() || localAxisMetadata != metadata.end())
    {
        throw std::runtime_error(
            "ECEF-axis tile contains metadata reserved for local ENU representation"
        );
    }

    const pxr::UsdPrim defaultPrim = stage->GetDefaultPrim();
    if (!defaultPrim.IsA<pxr::UsdGeomXform>() ||
        pxr::UsdGeomGetStageUpAxis(stage) != pxr::UsdGeomTokens->z ||
        pxr::UsdGeomGetStageMetersPerUnit(stage) != pxr::UsdGeomLinearUnits::meters ||
        stage->GetRootLayer()->GetFileFormat()->GetFormatId() != pxr::TfToken("usdc"))
    {
        throw std::runtime_error("tile stage does not match the USDC Z-up metre contract");
    }
    pxr::TfToken kind;
    if (!pxr::UsdModelAPI(defaultPrim).GetKind(&kind) || kind != pxr::KindTokens->component)
    {
        throw std::runtime_error("tile default prim is not a component model");
    }
    const pxr::GfMatrix4d expectedTransform = localToWorldMatrix(localAxisRows, origin);
    const pxr::GfMatrix4d localTransform =
        usdex::core::getLocalTransformMatrix(defaultPrim);
    if (localTransform != expectedTransform)
    {
        throw std::runtime_error(
            "tile transform does not match its declared fp64 local-to-world frame"
        );
    }
    std::vector<pxr::UsdPrim> children;
    for (const pxr::UsdPrim& child : defaultPrim.GetChildren())
    {
        children.push_back(child);
    }
    if (children.size() != 1 || !children.front().IsA<pxr::UsdGeomPoints>())
    {
        throw std::runtime_error("point tile must contain exactly one direct UsdGeomPoints child");
    }
    const pxr::UsdGeomPoints pointsPrim(children.front());
    pxr::VtVec3fArray points;
    pxr::VtVec3fArray extent;
    if (!pointsPrim.GetPointsAttr().Get(&points) || points.size() != record.authoredCount ||
        !pointsPrim.GetExtentAttr().Get(&extent) || extent.size() != 2)
    {
        throw std::runtime_error("point tile geometry count or extent contradicts metadata");
    }
    pxr::VtInt64Array ids;
    const bool hasIds = pointsPrim.GetIdsAttr().HasAuthoredValueOpinion();
    if (record.idsAuthored)
    {
        if (!hasIds || !pointsPrim.GetIdsAttr().Get(&ids) || ids.size() != points.size() ||
            std::set<std::int64_t>(ids.begin(), ids.end()).size() != ids.size())
        {
            throw std::runtime_error("point tile stable IDs are absent, duplicated, or mis-sized");
        }
        const auto actual = std::minmax_element(ids.begin(), ids.end());
        if (sourceIdSummaryKind != "authored-id-min-max" ||
            sourceIdMinimum != *actual.first || sourceIdMaximum != *actual.second)
        {
            throw std::runtime_error("point tile authored-ID summary contradicts its IDs");
        }
    }
    else if (hasIds || sourceIdSummaryKind != "implicit-zero-based-row-range" ||
             sourceIdMinimum != 0 ||
             sourceIdMaximum != static_cast<std::int64_t>(record.sourceCount - 1))
    {
        throw std::runtime_error("point tile implicit source-row summary is inconsistent");
    }

    const pxr::VtValue localBoundsValue = requiredMetadata(
        metadata, "localBoundsMetres", record.path
    );
    if (!localBoundsValue.IsHolding<pxr::VtVec3fArray>() ||
        localBoundsValue.UncheckedGet<pxr::VtVec3fArray>() != extent)
    {
        throw std::runtime_error("point tile local-bounds metadata contradicts its extent");
    }

    std::array<double, 6> reconstructed{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    std::array<float, 6> localBounds{
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (const pxr::GfVec3f& point : points)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if (!std::isfinite(point[axis]))
            {
                throw std::runtime_error("point tile contains a non-finite authored position");
            }
            localBounds[axis] = std::min(localBounds[axis], point[axis]);
            localBounds[axis + 3] = std::max(localBounds[axis + 3], point[axis]);
        }
        const pxr::GfVec3d world = expectedTransform.Transform(pxr::GfVec3d(point));
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            reconstructed[axis] = std::min(reconstructed[axis], world[axis]);
            reconstructed[axis + 3] = std::max(reconstructed[axis + 3], world[axis]);
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        if (extent[0][axis] != localBounds[axis] ||
            extent[1][axis] != localBounds[axis + 3])
        {
            throw std::runtime_error("point tile authored extent does not bound its points exactly");
        }
        const double tolerance = record.geocentricLocalFramePolicy == "east-north-up"
            ? std::hypot(
                  record.observedHorizontalQuantizationErrorMetres,
                  record.observedVerticalQuantizationErrorMetres
              )
            : axis == 2
            ? record.observedVerticalQuantizationErrorMetres
            : record.observedHorizontalQuantizationErrorMetres;
        for (std::size_t endpoint : { std::size_t{ 0 }, std::size_t{ 3 } })
        {
            const std::size_t index = axis + endpoint;
            const double roundoff = 8.0 * std::numeric_limits<double>::epsilon() *
                std::max(std::abs(record.bounds[index]), 1.0);
            if (std::abs(reconstructed[index] - record.bounds[index]) >
                tolerance + roundoff)
            {
                throw std::runtime_error(
                    "point tile reconstructed bounds exceed its quantization evidence"
                );
            }
        }
    }
    return record;
}

} // namespace cugeo_proj_usd::detail
