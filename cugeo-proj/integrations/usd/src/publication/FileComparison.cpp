// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/FileComparison.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>

namespace cugeo_proj_usd::detail
{

bool filesEqual(
    const std::filesystem::path& left,
    const std::filesystem::path& right,
    const FileComparisonDiagnostics& diagnostics
)
{
    std::error_code error;
    const auto leftSize = std::filesystem::file_size(left, error);
    if (error)
    {
        throw std::runtime_error(std::string(diagnostics.inspectLeft) + error.message());
    }
    const auto rightSize = std::filesystem::file_size(right, error);
    if (error)
    {
        throw std::runtime_error(std::string(diagnostics.inspectRight) + error.message());
    }
    if (leftSize != rightSize)
    {
        return false;
    }
    std::ifstream leftStream(left, std::ios::binary);
    std::ifstream rightStream(right, std::ios::binary);
    if (!leftStream || !rightStream)
    {
        throw std::runtime_error(diagnostics.open);
    }
    std::array<char, 64 * 1024> leftBytes{};
    std::array<char, 64 * 1024> rightBytes{};
    while (leftStream && rightStream)
    {
        leftStream.read(leftBytes.data(), static_cast<std::streamsize>(leftBytes.size()));
        rightStream.read(rightBytes.data(), static_cast<std::streamsize>(rightBytes.size()));
        const std::streamsize leftCount = leftStream.gcount();
        const std::streamsize rightCount = rightStream.gcount();
        if (leftCount != rightCount ||
            !std::equal(leftBytes.begin(), leftBytes.begin() + leftCount, rightBytes.begin()))
        {
            return false;
        }
    }
    return leftStream.eof() && rightStream.eof();
}

} // namespace cugeo_proj_usd::detail
