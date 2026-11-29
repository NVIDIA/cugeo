// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace cugeo_proj_usd
{

// Controls whether an atomic publication also crosses an operating-system
// durability boundary. `dataAndDirectory` flushes completed file contents
// before publication and the containing directory after the final name and
// cleanup state are installed. Unsupported platforms fail closed.
enum class PublicationDurability
{
    none,
    dataAndDirectory,
};

} // namespace cugeo_proj_usd
