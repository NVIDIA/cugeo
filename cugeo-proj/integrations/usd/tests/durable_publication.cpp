// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/AtomicPublication.h"

#include <cugeo_proj_usd/publication_durability.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: " << argv[0] << " TEST_DIRECTORY\n";
        return 2;
    }
    const std::filesystem::path directory =
        std::filesystem::absolute(argv[1]) / "durable-publication-fixture";
    try
    {
        std::error_code cleanupError;
        std::filesystem::remove_all(directory, cleanupError);
        if (cleanupError || !std::filesystem::create_directory(directory))
        {
            fail("could not create durability fixture directory");
        }
        const std::filesystem::path file = directory / "payload.bin";
        {
            std::ofstream output(file, std::ios::binary | std::ios::trunc);
            output << "complete-payload";
            output.flush();
            if (!output)
            {
                fail("could not write durability fixture file");
            }
        }

        cugeo_proj_usd::detail::validatePublicationDurability(
            cugeo_proj_usd::PublicationDurability::none
        );
        cugeo_proj_usd::detail::validatePublicationDurability(
            cugeo_proj_usd::PublicationDurability::dataAndDirectory
        );
        bool rejectedUnknown = false;
        try
        {
            cugeo_proj_usd::detail::validatePublicationDurability(
                static_cast<cugeo_proj_usd::PublicationDurability>(999)
            );
        }
        catch (const std::invalid_argument&)
        {
            rejectedUnknown = true;
        }
        if (!rejectedUnknown)
        {
            fail("unknown durability policy was accepted");
        }

        cugeo_proj_usd::detail::makeFileDataDurable(file);
        cugeo_proj_usd::detail::makeDirectoryDurable(directory);
        cugeo_proj_usd::detail::makePublishedFileDurable(file);

        bool rejectedDirectoryAsFile = false;
        try
        {
            cugeo_proj_usd::detail::makeFileDataDurable(directory);
        }
        catch (const std::invalid_argument&)
        {
            rejectedDirectoryAsFile = true;
        }
        if (!rejectedDirectoryAsFile)
        {
            fail("file durability accepted a directory");
        }

        if (std::filesystem::remove_all(directory, cleanupError) == 0 || cleanupError)
        {
            fail("could not clean durability fixture directory");
        }
        std::cout << "durable-publication=passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
        std::cerr << "durable publication fixture failed: " << error.what() << '\n';
        return 1;
    }
}
