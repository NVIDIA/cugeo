// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>

namespace cugeo_proj_usd::detail
{

inline constexpr const char* kTileTemporaryMarkerSchema = "cugeo.proj.usd.tile-temp.v1";

std::filesystem::path tileTemporarySibling(const std::filesystem::path& output);
std::filesystem::path ownershipMarkerPath(const std::filesystem::path& temporary);

class TemporaryAsset
{
public:
    explicit TemporaryAsset(const std::filesystem::path& output);
    ~TemporaryAsset();

    TemporaryAsset(const TemporaryAsset&) = delete;
    TemporaryAsset& operator=(const TemporaryAsset&) = delete;

    void published();

    std::filesystem::path path;
    std::filesystem::path markerPath;

private:
    bool armed = true;
};

class TemporaryFileGuard
{
public:
    explicit TemporaryFileGuard(std::filesystem::path value);
    ~TemporaryFileGuard();

    TemporaryFileGuard(const TemporaryFileGuard&) = delete;
    TemporaryFileGuard& operator=(const TemporaryFileGuard&) = delete;

    std::filesystem::path path;
    bool armed = true;
};

class TemporaryDirectoryGuard
{
public:
    TemporaryDirectoryGuard(
        std::filesystem::path value,
        std::filesystem::path markerValue
    );
    ~TemporaryDirectoryGuard();

    TemporaryDirectoryGuard(const TemporaryDirectoryGuard&) = delete;
    TemporaryDirectoryGuard& operator=(const TemporaryDirectoryGuard&) = delete;

    std::filesystem::path path;
    std::filesystem::path markerPath;
    bool armed = true;
};

} // namespace cugeo_proj_usd::detail
