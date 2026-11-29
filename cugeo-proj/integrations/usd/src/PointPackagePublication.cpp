// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/point_asset_assembler.h>

#include "publication/AtomicPublication.h"
#include "publication/AuthoringPublication.h"
#include "publication/FileComparison.h"
#include "publication/OwnershipMarker.h"
#include "publication/PackagePublication.h"
#include "publication/TemporaryAsset.h"

#include <pxr/usd/usd/stage.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace cugeo_proj_usd
{
namespace
{

constexpr const char* kPackageTemporaryMarker = "cugeo.proj.usd.package-temp.v1";
constexpr detail::FileComparisonDiagnostics kPackageComparisonDiagnostics{
    "could not inspect input tile size: ",
    "could not inspect packaged tile size: ",
    "could not open a tile for byte-for-byte package verification",
};

} // namespace

bool cleanupPointTilePackageTemporary(const std::string& outputDirectory)
{
    if (outputDirectory.empty())
    {
        throw std::invalid_argument("package output directory is required");
    }
    const std::filesystem::path output = std::filesystem::weakly_canonical(
        std::filesystem::absolute(outputDirectory)
    );
    if (!std::filesystem::is_directory(output.parent_path()))
    {
        throw std::invalid_argument("package output parent directory does not exist");
    }
    const std::filesystem::path temporary = detail::packageTemporaryPath(output);
    const std::filesystem::path marker = detail::packageMarkerPath(temporary);
    if (!std::filesystem::exists(temporary))
    {
        if (std::filesystem::exists(marker))
        {
            if (!std::filesystem::is_regular_file(marker) ||
                !detail::ownershipMarkerMatches(marker, output, kPackageTemporaryMarker))
            {
                throw std::runtime_error(
                    "refusing to remove an unrecognized package ownership marker: " +
                    marker.string()
                );
            }
            std::error_code markerError;
            if (!std::filesystem::remove(marker, markerError) || markerError)
            {
                throw std::runtime_error(
                    "could not retire completed package ownership marker: " +
                    markerError.message()
                );
            }
            return true;
        }
        return false;
    }
    if (!std::filesystem::is_directory(temporary) ||
        !std::filesystem::is_regular_file(marker) ||
        !detail::ownershipMarkerMatches(marker, output, kPackageTemporaryMarker))
    {
        throw std::runtime_error(
            "refusing to remove an unrecognized package temporary path: " + temporary.string()
        );
    }
    std::error_code error;
    const std::uintmax_t removed = std::filesystem::remove_all(temporary, error);
    if (error || removed == 0)
    {
        throw std::runtime_error("could not remove package temporary directory: " + error.message());
    }
    if (!std::filesystem::remove(marker, error) || error)
    {
        throw std::runtime_error("could not remove package ownership marker: " + error.message());
    }
    return true;
}

PointPackageResult publishPointTilePackage(
    const PointPackageOptions& options,
    const std::vector<std::string>& tilePaths
)
{
    detail::validatePublicationDurability(options.publicationDurability);
    if (options.outputDirectory.empty() || tilePaths.empty())
    {
        throw std::invalid_argument(
            "point package requires an output directory and at least one tile"
        );
    }
    const std::filesystem::path rootName(options.rootFileName);
    if (rootName.empty() || rootName != rootName.filename() || rootName.extension() != ".usdc" ||
        options.defaultPrimName.empty())
    {
        throw std::invalid_argument(
            "point package rootFileName must be one .usdc filename and default prim is required"
        );
    }
    if (!detail::isCanonicalPrimName(options.defaultPrimName))
    {
        throw std::invalid_argument("point package default prim name must already be canonical");
    }
    const std::filesystem::path output = std::filesystem::weakly_canonical(
        std::filesystem::absolute(options.outputDirectory)
    );
    if (!std::filesystem::is_directory(output.parent_path()) || output == output.parent_path())
    {
        throw std::invalid_argument("point package output must have an existing parent directory");
    }
    const std::filesystem::path temporary = detail::packageTemporaryPath(output);
    const std::filesystem::path temporaryMarker = detail::packageMarkerPath(temporary);
    if (std::filesystem::exists(temporary) || std::filesystem::exists(temporaryMarker))
    {
        throw std::runtime_error(
            "package temporary directory already exists; verify no publisher is active, then call "
            "cleanupPointTilePackageTemporary"
        );
    }

    std::vector<std::filesystem::path> inputs;
    inputs.reserve(tilePaths.size());
    std::set<std::filesystem::path> uniqueInputs;
    for (const std::string& value : tilePaths)
    {
        const std::filesystem::path input = std::filesystem::canonical(
            std::filesystem::absolute(value)
        );
        if (!std::filesystem::is_regular_file(input) || input.extension() != ".usdc")
        {
            throw std::invalid_argument("every point package input must be an existing .usdc file");
        }
        if (!uniqueInputs.insert(input).second)
        {
            throw std::invalid_argument("a point package input tile may appear only once");
        }
        inputs.push_back(input);
    }

    const auto packagedTilePaths = [&inputs](const std::filesystem::path& directory) {
        std::vector<std::string> values;
        values.reserve(inputs.size());
        for (std::size_t index = 0; index < inputs.size(); ++index)
        {
            values.push_back(
                (directory / "tiles" / detail::packageTileName(index)).string()
            );
        }
        return values;
    };

    if (std::filesystem::exists(output))
    {
        if (!std::filesystem::is_directory(output))
        {
            throw std::invalid_argument("point package output exists but is not a directory");
        }
        if (options.existingAssetPolicy == ExistingAssetPolicy::fail)
        {
            throw std::invalid_argument("point package output already exists and policy is fail");
        }
        if (options.existingAssetPolicy == ExistingAssetPolicy::replace)
        {
            throw std::invalid_argument(
                "atomic replacement of a nonempty point package directory is unsupported"
            );
        }
        const std::filesystem::path tilesDirectory = output / "tiles";
        const std::filesystem::path rootPath = output / rootName;
        if (!std::filesystem::is_directory(tilesDirectory) ||
            !std::filesystem::is_regular_file(rootPath))
        {
            throw std::runtime_error("existing point package structure is incomplete");
        }
        std::size_t entryCount = 0;
        for (const auto& entry : std::filesystem::directory_iterator(output))
        {
            const std::filesystem::path name = entry.path().filename();
            if (name != "tiles" && name != rootName)
            {
                throw std::runtime_error("existing point package contains an unexpected root entry");
            }
            ++entryCount;
        }
        if (entryCount != 2)
        {
            throw std::runtime_error("existing point package does not contain exactly root and tiles");
        }
        std::vector<std::filesystem::path> packagedEntries;
        for (const auto& entry : std::filesystem::directory_iterator(tilesDirectory))
        {
            packagedEntries.push_back(entry.path());
        }
        std::sort(packagedEntries.begin(), packagedEntries.end());
        if (packagedEntries.size() != inputs.size())
        {
            throw std::runtime_error("existing point package tile count does not match resume input");
        }
        for (std::size_t index = 0; index < packagedEntries.size(); ++index)
        {
            const std::filesystem::path& entry = packagedEntries[index];
            if (!std::filesystem::is_regular_file(entry) ||
                entry.filename() != detail::packageTileName(index) ||
                !detail::filesEqual(
                    inputs[index],
                    entry,
                    kPackageComparisonDiagnostics
                ))
            {
                throw std::runtime_error(
                    "existing point package tile order or content does not match resume input"
                );
            }
        }
        PointAssetOptions assemblyOptions;
        assemblyOptions.outputPath = rootPath.string();
        assemblyOptions.defaultPrimName = options.defaultPrimName;
        assemblyOptions.sourceLabel = options.sourceLabel;
        assemblyOptions.existingAssetPolicy = ExistingAssetPolicy::verifyAndReuse;
        assemblyOptions.tileScheme = PointTileScheme::packagedPayloads;
        PointPackageResult result;
        result.outputDirectory = output.string();
        result.rootPath = rootPath.string();
        result.assembly = assemblePointTiles(
            assemblyOptions, packagedTilePaths(output)
        );
        if (options.publicationDurability == PublicationDurability::dataAndDirectory)
        {
        detail::makePackageTreeDurable(output, rootName, inputs.size());
            detail::makeDirectoryDurable(output.parent_path());
            result.assembly.rootPublicationDurable = true;
            result.packagePublicationDurable = true;
        }
        result.reusedExisting = true;
        return result;
    }
    if (options.existingAssetPolicy == ExistingAssetPolicy::verifyAndReuse)
    {
        throw std::invalid_argument("verify-and-reuse requires an existing point package");
    }

    std::error_code createError;
    if (!std::filesystem::create_directory(temporary, createError) || createError)
    {
        throw std::runtime_error(
            "could not reserve point package temporary directory: " + createError.message()
        );
    }
    detail::TemporaryDirectoryGuard guard(temporary, temporaryMarker);
    detail::writeOwnershipMarker(
        temporaryMarker,
        output,
        kPackageTemporaryMarker,
        "could not persist the package temporary ownership marker"
    );
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        detail::makePublishedFileDurable(temporaryMarker);
    }
    const std::filesystem::path tilesDirectory = temporary / "tiles";
    if (!std::filesystem::create_directory(tilesDirectory, createError) || createError)
    {
        throw std::runtime_error("could not create point package tiles directory");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index)
    {
        const std::filesystem::path destination =
            tilesDirectory / detail::packageTileName(index);
        if (!std::filesystem::copy_file(
                inputs[index], destination, std::filesystem::copy_options::none, createError
            ) ||
            createError ||
            !detail::filesEqual(
                inputs[index],
                destination,
                kPackageComparisonDiagnostics
            ))
        {
            throw std::runtime_error(
                "could not copy and verify point package tile " + std::to_string(index)
            );
        }
    }

    PointAssetOptions assemblyOptions;
    assemblyOptions.outputPath = (temporary / rootName).string();
    assemblyOptions.defaultPrimName = options.defaultPrimName;
    assemblyOptions.sourceLabel = options.sourceLabel;
    assemblyOptions.existingAssetPolicy = ExistingAssetPolicy::fail;
    assemblyOptions.tileScheme = PointTileScheme::packagedPayloads;
    (void)assemblePointTiles(assemblyOptions, packagedTilePaths(temporary));
    if (!pxr::UsdStage::Open(assemblyOptions.outputPath, pxr::UsdStage::LoadAll))
    {
        throw std::runtime_error("complete temporary point package composition could not be opened");
    }
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        detail::makePackageTreeDurable(temporary, rootName, inputs.size());
    }
    detail::renameDirectoryNoReplace(temporary, output);
    guard.armed = false;
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        detail::makeDirectoryDurable(output.parent_path());
    }
    if (!std::filesystem::remove(temporaryMarker, createError) || createError)
    {
        throw std::runtime_error(
            "point package published but its ownership marker could not be retired: " +
            createError.message()
        );
    }
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        detail::makeDirectoryDurable(output.parent_path());
    }
    PointAssetOptions verifyOptions;
    verifyOptions.outputPath = (output / rootName).string();
    verifyOptions.defaultPrimName = options.defaultPrimName;
    verifyOptions.sourceLabel = options.sourceLabel;
    verifyOptions.existingAssetPolicy = ExistingAssetPolicy::verifyAndReuse;
    verifyOptions.tileScheme = PointTileScheme::packagedPayloads;
    PointPackageResult result;
    result.outputDirectory = output.string();
    result.rootPath = verifyOptions.outputPath;
    result.assembly = assemblePointTiles(verifyOptions, packagedTilePaths(output));
    if (options.publicationDurability == PublicationDurability::dataAndDirectory)
    {
        result.assembly.rootPublicationDurable = true;
        result.packagePublicationDurable = true;
    }
    result.reusedExisting = false;
    return result;
}

} // namespace cugeo_proj_usd
