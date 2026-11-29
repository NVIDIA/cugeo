// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/feature_metadata.h>

#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/usd/usd/prim.h>

#include <usdex/core/NameAlgo.h>

#include <cstddef>
#include <string>

namespace cugeo_proj_usd::detail
{

struct PreparedFeatureMetadata
{
    pxr::VtInt64Array elementFeatureIds;
    pxr::VtInt64Array catalogIds;
    pxr::VtIntArray tagCounts;
    pxr::VtStringArray tagKeys;
    pxr::VtStringArray tagValues;

    bool enabled() const noexcept
    {
        return !catalogIds.empty();
    }
};

PreparedFeatureMetadata prepareFeatureMetadata(
    const HostFeatureMetadata& source,
    std::size_t elementCount,
    const char* elementName
);

void authorFeatureIdPrimvar(
    const pxr::UsdPrim& geometry,
    const PreparedFeatureMetadata& features,
    const char* propertyName,
    usdex::core::NameCache& names
);

void verifyFeatureIdPrimvar(
    const pxr::UsdPrim& geometry,
    const PreparedFeatureMetadata& features,
    const char* propertyName
);

void addFeatureMetadata(
    pxr::VtDictionary& metadata,
    const PreparedFeatureMetadata& features,
    const char* propertyName
);

void verifyFeatureMetadata(
    const pxr::UsdPrim& root,
    const PreparedFeatureMetadata& features,
    const char* propertyName
);

} // namespace cugeo_proj_usd::detail
