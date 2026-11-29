// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/PackagePublication.h"

#include "publication/AtomicPublication.h"
#include "publication/TemporaryAsset.h"

#include <cerrno>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <system_error>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace cugeo_proj_usd::detail
{

std::filesystem::path packageTemporaryPath(const std::filesystem::path& output)
{
    return output.parent_path() /
        ("." + output.filename().string() + ".cugeo-proj-package-tmp");
}

std::filesystem::path packageMarkerPath(const std::filesystem::path& temporary)
{
    return ownershipMarkerPath(temporary);
}

std::string packageTileName(std::size_t index)
{
    std::ostringstream name;
    name << std::setw(6) << std::setfill('0') << index << ".usdc";
    return name.str();
}

void renameDirectoryNoReplace(
    const std::filesystem::path& source,
    const std::filesystem::path& destination
)
{
#if defined(__linux__) && defined(SYS_renameat2)
    if (::syscall(
            SYS_renameat2,
            AT_FDCWD,
            source.c_str(),
            AT_FDCWD,
            destination.c_str(),
            RENAME_NOREPLACE
        ) != 0)
    {
        throw std::system_error(
            errno,
            std::generic_category(),
            "could not atomically publish point package without replacing an existing path"
        );
    }
#elif defined(_WIN32)
    std::error_code error;
    std::filesystem::rename(source, destination, error);
    if (error)
    {
        throw std::system_error(
            error,
            "could not atomically publish point package without replacing an existing path"
        );
    }
#else
    throw std::runtime_error(
        "atomic no-replace directory publication is unsupported on this platform"
    );
#endif
}

void makePackageTreeDurable(
    const std::filesystem::path& directory,
    const std::filesystem::path& rootName,
    std::size_t tileCount
)
{
    const std::filesystem::path tiles = directory / "tiles";
    for (std::size_t index = 0; index < tileCount; ++index)
    {
        makeFileDataDurable(tiles / packageTileName(index));
    }
    makeFileDataDurable(directory / rootName);
    makeDirectoryDurable(tiles);
    makeDirectoryDurable(directory);
}

} // namespace cugeo_proj_usd::detail
