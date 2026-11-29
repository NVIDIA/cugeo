// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/overlay_presentation.h>

#include <pxr/base/vt/dictionary.h>
#include <pxr/usd/usd/prim.h>

namespace cugeo_proj_usd::detail
{

void validateOverlayPresentation(const OverlayPresentation& presentation);

void addOverlayPresentationMetadata(
    pxr::VtDictionary& metadata,
    const OverlayPresentation& presentation
);

void verifyOverlayPresentationMetadata(
    const pxr::UsdPrim& root,
    const OverlayPresentation& presentation
);

} // namespace cugeo_proj_usd::detail
