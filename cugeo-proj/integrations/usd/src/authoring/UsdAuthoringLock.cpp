// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "authoring/UsdAuthoringLock.h"

namespace cugeo_proj_usd::detail
{

std::mutex& usdAuthoringMutex()
{
    static std::mutex mutex;
    return mutex;
}

} // namespace cugeo_proj_usd::detail
