// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>

namespace cugeo_proj_usd::detail
{

void writeOwnershipMarker(
    const std::filesystem::path& markerPath,
    const std::filesystem::path& output,
    const char* schema,
    const char* failureMessage
);

bool ownershipMarkerMatches(
    const std::filesystem::path& markerPath,
    const std::filesystem::path& output,
    const char* schema
);

} // namespace cugeo_proj_usd::detail
