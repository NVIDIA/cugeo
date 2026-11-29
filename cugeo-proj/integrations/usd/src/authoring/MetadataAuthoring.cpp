// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/MetadataAuthoring.h"

#include <usdex/core/PrimvarData.h>

#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr const char* kFeaturePolicy = "uniform-element-id-with-root-tag-catalog";
constexpr const char* kNoFeaturePolicy = "none";
constexpr const char* kTagPolicy = "opaque-caller-supplied-no-parsing-or-styling";

void requireMetadataString(const std::string& value, const char* label, bool mayBeEmpty)
{
    if (!mayBeEmpty && value.empty())
    {
        throw std::invalid_argument(
            std::string("source feature ") + label + " must not be empty"
        );
    }
    if (value.find('\0') != std::string::npos)
    {
        throw std::invalid_argument(
            std::string("source feature ") + label +
            " must not contain an embedded NUL"
        );
    }
}

std::string fullPropertyName(const char* propertyName)
{
    return std::string("primvars:") + propertyName;
}

pxr::VtDictionary featureDictionary(const pxr::UsdPrim& root)
{
    if (!root)
    {
        throw std::runtime_error("persisted feature metadata root is invalid");
    }
    const pxr::VtValue value = root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"));
    if (!value.IsHolding<pxr::VtDictionary>())
    {
        throw std::runtime_error("persisted feature metadata dictionary is absent");
    }
    return value.UncheckedGet<pxr::VtDictionary>();
}

void requireMetadataValue(
    const pxr::VtDictionary& metadata,
    const char* key,
    const pxr::VtValue& expected
)
{
    const auto found = metadata.find(key);
    if (found == metadata.end() || found->second != expected)
    {
        throw std::runtime_error(
            std::string("persisted source feature metadata field is inconsistent: ") + key
        );
    }
}

} // namespace

PreparedFeatureMetadata prepareFeatureMetadata(
    const HostFeatureMetadata& source,
    std::size_t elementCount,
    const char* elementName
)
{
    if (source.elementFeatureIds.empty() && source.catalog.empty())
    {
        return {};
    }
    if (source.elementFeatureIds.size() != elementCount || source.catalog.empty())
    {
        throw std::invalid_argument(
            std::string("source feature metadata requires one ID per ") + elementName +
            " and a nonempty catalog"
        );
    }

    PreparedFeatureMetadata result;
    result.elementFeatureIds.assign(
        source.elementFeatureIds.begin(), source.elementFeatureIds.end()
    );
    result.catalogIds.reserve(source.catalog.size());
    result.tagCounts.reserve(source.catalog.size());
    std::unordered_set<std::int64_t> catalogIds;
    catalogIds.reserve(source.catalog.size());
    for (std::size_t index = 0; index < source.catalog.size(); ++index)
    {
        const SourceFeature& feature = source.catalog[index];
        if (index != 0 && source.catalog[index - 1].id >= feature.id)
        {
            throw std::invalid_argument(
                "source feature catalog IDs must be strictly increasing"
            );
        }
        if (feature.tags.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw std::invalid_argument("source feature tag count exceeds INT_MAX");
        }
        result.catalogIds.push_back(feature.id);
        result.tagCounts.push_back(static_cast<int>(feature.tags.size()));
        catalogIds.insert(feature.id);
        for (const auto& [key, value] : feature.tags)
        {
            requireMetadataString(key, "tag key", false);
            requireMetadataString(value, "tag value", true);
            result.tagKeys.push_back(key);
            result.tagValues.push_back(value);
        }
    }

    std::unordered_set<std::int64_t> usedIds;
    usedIds.reserve(source.elementFeatureIds.size());
    for (const std::int64_t id : source.elementFeatureIds)
    {
        if (catalogIds.find(id) == catalogIds.end())
        {
            throw std::invalid_argument(
                "source element feature ID is absent from the feature catalog"
            );
        }
        usedIds.insert(id);
    }
    if (usedIds.size() != catalogIds.size())
    {
        throw std::invalid_argument(
            "source feature catalog contains an ID unused by the geometry"
        );
    }
    return result;
}

void authorFeatureIdPrimvar(
    const pxr::UsdPrim& geometry,
    const PreparedFeatureMetadata& features,
    const char* propertyName,
    usdex::core::NameCache& names
)
{
    if (!features.enabled())
    {
        return;
    }
    const pxr::TfToken name = names.getPropertyName(geometry, propertyName);
    if (name != pxr::TfToken(propertyName))
    {
        throw std::runtime_error("source feature ID property name was unavailable");
    }
    const usdex::core::Int64PrimvarData data(
        pxr::UsdGeomTokens->uniform, features.elementFeatureIds
    );
    if (!data.createPrimvar(geometry, name.GetString()))
    {
        throw std::runtime_error("failed to author source feature IDs");
    }
}

void verifyFeatureIdPrimvar(
    const pxr::UsdPrim& geometry,
    const PreparedFeatureMetadata& features,
    const char* propertyName
)
{
    const pxr::UsdGeomPrimvar primvar =
        pxr::UsdGeomPrimvarsAPI(geometry).GetPrimvar(pxr::TfToken(propertyName));
    if (!features.enabled())
    {
        if (primvar && primvar.HasAuthoredValue())
        {
            throw std::runtime_error(
                "persisted geometry unexpectedly contains source feature IDs"
            );
        }
        return;
    }
    pxr::VtInt64Array values;
    if (!primvar || primvar.GetInterpolation() != pxr::UsdGeomTokens->uniform ||
        !primvar.Get(&values) || values != features.elementFeatureIds)
    {
        throw std::runtime_error("persisted source feature IDs are inconsistent");
    }
}

void addFeatureMetadata(
    pxr::VtDictionary& metadata,
    const PreparedFeatureMetadata& features,
    const char* propertyName
)
{
    metadata["sourceFeaturePolicy"] = pxr::VtValue(std::string(
        features.enabled() ? kFeaturePolicy : kNoFeaturePolicy
    ));
    metadata["sourceFeatureIdPrimvar"] = pxr::VtValue(
        features.enabled() ? fullPropertyName(propertyName) : std::string()
    );
    metadata["sourceFeatureCount"] = pxr::VtValue(
        static_cast<std::int64_t>(features.catalogIds.size())
    );
    metadata["sourceFeatureIds"] = pxr::VtValue(features.catalogIds);
    metadata["sourceFeatureTagCounts"] = pxr::VtValue(features.tagCounts);
    metadata["sourceFeatureTagKeys"] = pxr::VtValue(features.tagKeys);
    metadata["sourceFeatureTagValues"] = pxr::VtValue(features.tagValues);
    metadata["sourceFeatureTagPolicy"] = pxr::VtValue(std::string(kTagPolicy));
}

void verifyFeatureMetadata(
    const pxr::UsdPrim& root,
    const PreparedFeatureMetadata& features,
    const char* propertyName
)
{
    const pxr::VtDictionary metadata = featureDictionary(root);
    pxr::VtDictionary expected;
    addFeatureMetadata(expected, features, propertyName);
    for (const auto& [key, value] : expected)
    {
        requireMetadataValue(metadata, key.c_str(), value);
    }
}

} // namespace cugeo_proj_usd::detail
