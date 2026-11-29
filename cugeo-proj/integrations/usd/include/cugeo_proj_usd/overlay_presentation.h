// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

namespace cugeo_proj_usd
{

// OpenUSD has no renderer-independent mesh/curve depth-bias property. This
// descriptor therefore records an explicit consumer-owned presentation hint;
// it never modifies authored coordinates, height, or CRS semantics.
enum class OverlayPresentationPolicy
{
    none,
    consumerDefinedDepthBias,
};

struct OverlayPresentation
{
    OverlayPresentationPolicy policy = OverlayPresentationPolicy::none;
    // Required for consumerDefinedDepthBias and names the implementation that
    // defines the sign, scale, and application of the two factors.
    std::string consumer;
    double constantFactor = 0.0;
    double slopeScaleFactor = 0.0;
};

} // namespace cugeo_proj_usd
