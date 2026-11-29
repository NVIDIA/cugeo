// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/OwnershipMarker.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace cugeo_proj_usd::detail
{

void writeOwnershipMarker(
    const std::filesystem::path& markerPath,
    const std::filesystem::path& output,
    const char* schema,
    const char* failureMessage
)
{
    std::ofstream marker(markerPath, std::ios::binary | std::ios::trunc);
    marker << schema << '\n' << output.string() << '\n';
    marker.flush();
    if (!marker)
    {
        throw std::runtime_error(failureMessage);
    }
}

bool ownershipMarkerMatches(
    const std::filesystem::path& markerPath,
    const std::filesystem::path& output,
    const char* schema
)
{
    std::ifstream marker(markerPath, std::ios::binary);
    std::string actualSchema;
    std::string target;
    std::string trailing;
    return std::getline(marker, actualSchema) && std::getline(marker, target) &&
        !std::getline(marker, trailing) && actualSchema == schema && target == output.string();
}

} // namespace cugeo_proj_usd::detail
