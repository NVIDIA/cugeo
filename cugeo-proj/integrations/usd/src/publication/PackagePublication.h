// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace cugeo_proj_usd::detail
{

std::filesystem::path packageTemporaryPath(const std::filesystem::path& output);
std::filesystem::path packageMarkerPath(const std::filesystem::path& temporary);
std::string packageTileName(std::size_t index);
void renameDirectoryNoReplace(
    const std::filesystem::path& source,
    const std::filesystem::path& destination
);
void makePackageTreeDurable(
    const std::filesystem::path& directory,
    const std::filesystem::path& rootName,
    std::size_t tileCount
);

} // namespace cugeo_proj_usd::detail
