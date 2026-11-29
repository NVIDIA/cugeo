// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "OperationInspection.h"

#include <pxr/base/js/json.h>
#include <pxr/base/js/value.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace cugeo_proj_usd::detail
{
namespace
{

void checkCugeoProj(cugeo_proj_error_code code, const cugeo_proj_error& error, const char* operation)
{
    if (code != CUGEO_PROJ_SUCCESS)
    {
        throw std::runtime_error(
            std::string(operation) + ": " +
            (error.message[0] == '\0' ? "cugeo-proj error without diagnostic" : error.message)
        );
    }
}

template <typename Handle, typename ExplainFunction>
std::string explainRecord(const Handle* handle, ExplainFunction function, const char* operation)
{
    cugeo_proj_error error{ sizeof(error), 0, {} };
    std::size_t required = 0;
    checkCugeoProj(
        function(handle, nullptr, 0, &required, &error),
        error,
        operation
    );
    std::vector<char> value(required);
    checkCugeoProj(
        function(handle, value.data(), value.size(), &required, &error),
        error,
        operation
    );
    return std::string(value.data());
}

const pxr::JsValue& requiredMember(
    const pxr::JsObject& object,
    const std::string& name,
    const char* recordName
)
{
    const auto member = object.find(name);
    if (member == object.end())
    {
        throw std::runtime_error(std::string(recordName) + " is missing '" + name + "'");
    }
    return member->second;
}

pxr::JsObject parseExplain(const std::string& record, const char* recordName)
{
    pxr::JsParseError parseError;
    const pxr::JsValue parsed = pxr::JsParseString(record, &parseError);
    if (!parsed.IsObject())
    {
        throw std::runtime_error(
            std::string(recordName) + " is not valid JSON: " + parseError.reason
        );
    }
    return parsed.GetJsObject();
}

std::string requiredString(
    const pxr::JsObject& object,
    const std::string& name,
    const char* recordName
)
{
    const pxr::JsValue& value = requiredMember(object, name, recordName);
    if (!value.IsString())
    {
        throw std::runtime_error(std::string(recordName) + " member '" + name + "' is not a string");
    }
    return value.GetString();
}

bool requiredBool(
    const pxr::JsObject& object,
    const std::string& name,
    const char* recordName
)
{
    const pxr::JsValue& value = requiredMember(object, name, recordName);
    if (!value.IsBool())
    {
        throw std::runtime_error(std::string(recordName) + " member '" + name + "' is not a boolean");
    }
    return value.GetBool();
}

double requiredNumber(
    const pxr::JsObject& object,
    const std::string& name,
    const char* recordName
)
{
    const pxr::JsValue& value = requiredMember(object, name, recordName);
    if (value.IsReal())
    {
        return value.GetReal();
    }
    if (value.IsInt())
    {
        return static_cast<double>(value.GetInt());
    }
    throw std::runtime_error(std::string(recordName) + " member '" + name + "' is not a number");
}

} // namespace

OperationEvidence inspectOperation(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared
)
{
    OperationEvidence evidence;
    evidence.plan = explainRecord(plan, cugeo_proj_plan_explain, "cugeo_proj_plan_explain");
    evidence.prepared = explainRecord(
        prepared, cugeo_proj_prepared_explain, "cugeo_proj_prepared_explain"
    );
    const pxr::JsObject planObject = parseExplain(evidence.plan, "logical plan explain");
    const pxr::JsObject preparedObject = parseExplain(
        evidence.prepared, "prepared transform explain"
    );
    if (requiredString(planObject, "schema", "logical plan explain") != "cugeo.proj.explain.v3" ||
        requiredString(preparedObject, "schema", "prepared transform explain") !=
            "cugeo.proj.prepared-explain.v1")
    {
        throw std::runtime_error("unsupported cugeo-proj explain schema");
    }
    const std::string planFingerprint = requiredString(
        planObject, "semantic_fingerprint", "logical plan explain"
    );
    const std::string preparedFingerprint = requiredString(
        preparedObject, "semantic_fingerprint", "prepared transform explain"
    );
    if (planFingerprint != preparedFingerprint)
    {
        throw std::invalid_argument("logical plan and prepared transform fingerprints differ");
    }

    const pxr::JsValue dimensions = requiredMember(
        planObject, "dimensions", "logical plan explain"
    );
    if (!dimensions.IsInt() || dimensions.GetInt() != 2 ||
        !requiredBool(planObject, "always_xy", "logical plan explain") ||
        requiredString(planObject, "target_coordinate_kind", "logical plan explain") !=
            "projected-linear" ||
        requiredString(planObject, "target_axis_order", "logical plan explain") != "x-y")
    {
        throw std::invalid_argument(
            "point export requires a two-dimensional always_xy plan with linear projected output"
        );
    }
    evidence.xUnitToMetre = requiredNumber(
        planObject, "target_x_unit_to_metre", "logical plan explain"
    );
    evidence.yUnitToMetre = requiredNumber(
        planObject, "target_y_unit_to_metre", "logical plan explain"
    );
    evidence.axisMapping = "always_xy easting,northing,height -> USD X,Y,Z";
    evidence.heightPolicy = "";
    if (!std::isfinite(evidence.xUnitToMetre) || evidence.xUnitToMetre <= 0.0 ||
        !std::isfinite(evidence.yUnitToMetre) || evidence.yUnitToMetre <= 0.0)
    {
        throw std::runtime_error("cugeo-proj plan reports invalid projected unit-to-metre factors");
    }
    return evidence;
}

OperationEvidence inspectGeocentricOperation(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    HeightPolicy heightPolicy
)
{
    if (prepared == nullptr)
    {
        throw std::invalid_argument("geocentric prepared transform is required");
    }
    OperationEvidence evidence;
    evidence.plan = explainRecord(
        &plan, cugeo_proj_geocentric_plan_explain_v1, "cugeo_proj_geocentric_plan_explain_v1"
    );
    evidence.prepared = explainRecord(
        prepared,
        cugeo_proj_geocentric_prepared_explain_v1,
        "cugeo_proj_geocentric_prepared_explain_v1"
    );
    const pxr::JsObject planObject = parseExplain(evidence.plan, "geocentric plan explain");
    const pxr::JsObject preparedObject = parseExplain(
        evidence.prepared, "geocentric prepared transform explain"
    );
    if (requiredString(planObject, "schema", "geocentric plan explain") !=
            "cugeo.proj.geocentric-plan.v1" ||
        requiredString(preparedObject, "schema", "geocentric prepared transform explain") !=
            "cugeo.proj.prepared-explain.v1")
    {
        throw std::runtime_error("unsupported cugeo-proj geocentric explain schema");
    }
    if (requiredString(planObject, "semantic_fingerprint", "geocentric plan explain") !=
        requiredString(
            preparedObject,
            "semantic_fingerprint",
            "geocentric prepared transform explain"
        ))
    {
        throw std::invalid_argument(
            "geocentric logical plan and prepared transform fingerprints differ"
        );
    }
    const bool promotion =
        heightPolicy == HeightPolicy::constantEllipsoidalHeightToEcef;
    const bool webMercatorPromotion =
        promotion &&
        plan.profile ==
            CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1;
    const bool utm31nPromotion =
        promotion &&
        plan.profile == CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1;
    const bool projectedPromotion = webMercatorPromotion || utm31nPromotion;
    const bool recognizedPromotion =
        promotion &&
        (plan.profile == CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1 ||
         projectedPromotion);
    const bool profileMatchesHeightPolicy = promotion
        ? recognizedPromotion
        : plan.profile == CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1;
    const std::uint32_t expectedDimensions = promotion ? 2 : 3;
    const std::uint32_t expectedSource = webMercatorPromotion
        ? 3857
        : (utm31nPromotion ? 32631 : (promotion ? 4326 : 4979));
    const std::string expectedSourceCrs = webMercatorPromotion
        ? "EPSG:3857"
        : (utm31nPromotion ? "EPSG:32631" : (promotion ? "EPSG:4326" : "EPSG:4979"));
    if (plan.argument_layout_version != CUGEO_PROJ_GEOCENTRIC_ARGUMENT_LAYOUT_VERSION ||
        !profileMatchesHeightPolicy ||
        plan.direction != CUGEO_PROJ_GEOCENTRIC_FORWARD_V1 ||
        plan.dimensions != expectedDimensions || plan.source_epsg != expectedSource ||
        plan.target_epsg != 4978 || plan.method_code != 9602 ||
        plan.always_xy != 1 ||
        requiredString(planObject, "source_crs", "geocentric plan explain") != expectedSourceCrs ||
        requiredString(planObject, "target_crs", "geocentric plan explain") != "EPSG:4978" ||
        requiredString(planObject, "direction", "geocentric plan explain") != "forward")
    {
        throw std::invalid_argument(
            "geocentric point export requires the exact forward profile matching its height policy"
        );
    }
    evidence.axisMapping = webMercatorPromotion
        ? "EPSG:3857 always_xy easting,northing + explicit ellipsoidal-height zero -> EPSG:4326 longitude,latitude -> ECEF X,Y,Z metres -> USD X,Y,Z"
        : utm31nPromotion
        ? "EPSG:32631 always_xy easting,northing + explicit ellipsoidal-height zero -> EPSG:4326 longitude,latitude -> ECEF X,Y,Z metres -> USD X,Y,Z"
        : promotion
        ? "EPSG:4326 always_xy longitude,latitude + explicit ellipsoidal-height zero -> ECEF X,Y,Z metres -> USD X,Y,Z"
        : "always_xy longitude,latitude,ellipsoidal-height -> ECEF X,Y,Z metres -> USD X,Y,Z";
    evidence.heightPolicy = promotion ? "constant-ellipsoidal-height-to-ecef"
                                      : "ellipsoidal-to-ecef";
    evidence.xUnitToMetre = 1.0;
    evidence.yUnitToMetre = 1.0;
    return evidence;
}

std::string heightPolicyName(HeightPolicy policy)
{
    switch (policy)
    {
        case HeightPolicy::zero:
            return "zero";
        case HeightPolicy::passthroughMetres:
            return "passthrough-metres";
        case HeightPolicy::ellipsoidalToEcef:
            return "ellipsoidal-to-ecef";
        case HeightPolicy::constantEllipsoidalHeightToEcef:
            return "constant-ellipsoidal-height-to-ecef";
    }
    throw std::invalid_argument("unknown height policy");
}

std::string originPolicyName(OriginPolicy policy)
{
    switch (policy)
    {
        case OriginPolicy::explicitOrigin:
            return "explicit";
        case OriginPolicy::boundsCentre:
            return "bounds-centre";
        case OriginPolicy::geodeticAnchor:
            return "geodetic-anchor";
    }
    throw std::invalid_argument("unknown origin policy");
}

std::string geocentricLocalFramePolicyName(GeocentricLocalFramePolicy policy)
{
    switch (policy)
    {
        case GeocentricLocalFramePolicy::ecefAxes:
            return "ecef-axes";
        case GeocentricLocalFramePolicy::eastNorthUp:
            return "east-north-up";
    }
    throw std::invalid_argument("unknown geocentric local-frame policy");
}

} // namespace cugeo_proj_usd::detail
