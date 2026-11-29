// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/TemporaryAsset.h"

#include "publication/OwnershipMarker.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo_proj_usd::detail
{

std::filesystem::path tileTemporarySibling(const std::filesystem::path& output)
{
    return output.parent_path() /
        ("." + output.stem().string() + ".cugeo-proj-tile-tmp.usdc");
}

std::filesystem::path ownershipMarkerPath(const std::filesystem::path& temporary)
{
    return std::filesystem::path(temporary.string() + ".owner");
}

TemporaryAsset::TemporaryAsset(const std::filesystem::path& output)
    : path(tileTemporarySibling(output)), markerPath(ownershipMarkerPath(path))
{
    if (std::filesystem::exists(path) || std::filesystem::exists(markerPath))
    {
        throw std::runtime_error(
            "tile temporary state already exists; call cleanupPointTileTemporary "
            "under application-level exclusion"
        );
    }
    writeOwnershipMarker(
        markerPath,
        output,
        kTileTemporaryMarkerSchema,
        "could not persist the tile temporary ownership marker"
    );
}

TemporaryAsset::~TemporaryAsset()
{
    if (armed)
    {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        std::filesystem::remove(markerPath, ignored);
    }
}

void TemporaryAsset::published()
{
    std::error_code error;
    (void)std::filesystem::remove(path, error);
    if (error)
    {
        throw std::runtime_error(
            "point tile published but its temporary path could not be retired: " +
            error.message()
        );
    }
    if (!std::filesystem::remove(markerPath, error) || error)
    {
        throw std::runtime_error(
            "point tile published but its ownership marker could not be retired: " +
            error.message()
        );
    }
    armed = false;
}

TemporaryFileGuard::TemporaryFileGuard(std::filesystem::path value)
    : path(std::move(value))
{
}

TemporaryFileGuard::~TemporaryFileGuard()
{
    if (armed)
    {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
}

TemporaryDirectoryGuard::TemporaryDirectoryGuard(
    std::filesystem::path value,
    std::filesystem::path markerValue
)
    : path(std::move(value)), markerPath(std::move(markerValue))
{
}

TemporaryDirectoryGuard::~TemporaryDirectoryGuard()
{
    if (armed)
    {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
        std::filesystem::remove(markerPath, ignored);
    }
}

} // namespace cugeo_proj_usd::detail
