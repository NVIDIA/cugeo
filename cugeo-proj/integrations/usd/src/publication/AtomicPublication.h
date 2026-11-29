// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/publication_durability.h>

#include <filesystem>

namespace cugeo_proj_usd::detail
{

void validatePublicationDurability(PublicationDurability policy);
void makeFileDataDurable(const std::filesystem::path& path);
void makeDirectoryDurable(const std::filesystem::path& path);
void makePublishedFileDurable(const std::filesystem::path& path);

} // namespace cugeo_proj_usd::detail
