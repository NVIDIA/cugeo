// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "OverlayPresentation.h"

#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace cugeo_proj_usd::detail
{
namespace
{

const char* policyName(OverlayPresentationPolicy policy)
{
    switch (policy)
    {
        case OverlayPresentationPolicy::none:
            return "none";
        case OverlayPresentationPolicy::consumerDefinedDepthBias:
            return "consumer-defined-depth-bias";
    }
    throw std::invalid_argument("unknown overlay presentation policy");
}

const pxr::VtValue& requireValue(
    const pxr::VtDictionary& metadata,
    const char* key
)
{
    const auto found = metadata.find(key);
    if (found == metadata.end())
    {
        throw std::runtime_error(
            std::string("missing overlay presentation metadata key: ") + key
        );
    }
    return found->second;
}

} // namespace

void validateOverlayPresentation(const OverlayPresentation& presentation)
{
    if (!std::isfinite(presentation.constantFactor) ||
        !std::isfinite(presentation.slopeScaleFactor))
    {
        throw std::invalid_argument(
            "overlay presentation depth-bias factors must be finite"
        );
    }
    switch (presentation.policy)
    {
        case OverlayPresentationPolicy::none:
            if (!presentation.consumer.empty() ||
                presentation.constantFactor != 0.0 ||
                presentation.slopeScaleFactor != 0.0)
            {
                throw std::invalid_argument(
                    "disabled overlay presentation must not carry a consumer or bias"
                );
            }
            return;
        case OverlayPresentationPolicy::consumerDefinedDepthBias:
            if (presentation.consumer.empty() ||
                (presentation.constantFactor == 0.0 &&
                 presentation.slopeScaleFactor == 0.0))
            {
                throw std::invalid_argument(
                    "consumer-defined depth bias requires a consumer and a nonzero factor"
                );
            }
            return;
    }
    throw std::invalid_argument("unknown overlay presentation policy");
}

void addOverlayPresentationMetadata(
    pxr::VtDictionary& metadata,
    const OverlayPresentation& presentation
)
{
    validateOverlayPresentation(presentation);
    metadata["overlayPresentationPolicy"] = pxr::VtValue(
        std::string(policyName(presentation.policy))
    );
    metadata["overlayPresentationConsumer"] = pxr::VtValue(
        presentation.consumer
    );
    metadata["overlayDepthBiasConstantFactor"] = pxr::VtValue(
        presentation.constantFactor
    );
    metadata["overlayDepthBiasSlopeScaleFactor"] = pxr::VtValue(
        presentation.slopeScaleFactor
    );
    metadata["overlayAffectsAuthoredGeometry"] = pxr::VtValue(false);
    metadata["overlayElevationSemantics"] = pxr::VtValue(std::string("none"));
}

void verifyOverlayPresentationMetadata(
    const pxr::UsdPrim& root,
    const OverlayPresentation& presentation
)
{
    validateOverlayPresentation(presentation);
    const pxr::VtValue value = root
        ? root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"))
        : pxr::VtValue{};
    if (!root || !value.IsHolding<pxr::VtDictionary>())
    {
        throw std::runtime_error(
            "reopened asset has no overlay presentation metadata"
        );
    }
    const pxr::VtDictionary& metadata =
        value.UncheckedGet<pxr::VtDictionary>();
    if (requireValue(metadata, "overlayPresentationPolicy") !=
            pxr::VtValue(std::string(policyName(presentation.policy))) ||
        requireValue(metadata, "overlayPresentationConsumer") !=
            pxr::VtValue(presentation.consumer) ||
        requireValue(metadata, "overlayDepthBiasConstantFactor") !=
            pxr::VtValue(presentation.constantFactor) ||
        requireValue(metadata, "overlayDepthBiasSlopeScaleFactor") !=
            pxr::VtValue(presentation.slopeScaleFactor) ||
        requireValue(metadata, "overlayAffectsAuthoredGeometry") !=
            pxr::VtValue(false) ||
        requireValue(metadata, "overlayElevationSemantics") !=
            pxr::VtValue(std::string("none")))
    {
        throw std::runtime_error(
            "reopened overlay presentation metadata changed"
        );
    }
}

} // namespace cugeo_proj_usd::detail
