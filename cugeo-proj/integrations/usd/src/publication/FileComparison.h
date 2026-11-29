// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>

namespace cugeo_proj_usd::detail
{

struct FileComparisonDiagnostics
{
    const char* inspectLeft;
    const char* inspectRight;
    const char* open;
};

bool filesEqual(
    const std::filesystem::path& left,
    const std::filesystem::path& right,
    const FileComparisonDiagnostics& diagnostics
);

} // namespace cugeo_proj_usd::detail
