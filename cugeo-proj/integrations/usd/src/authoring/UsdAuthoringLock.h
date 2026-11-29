// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mutex>

namespace cugeo_proj_usd::detail
{

// Serializes every OpenUSD authoring operation performed by this adapter
// library. It does not coordinate unrelated OpenUSD users in the process.
std::mutex& usdAuthoringMutex();

} // namespace cugeo_proj_usd::detail
