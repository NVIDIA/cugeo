// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo_geometry_cuda::geometry {

inline constexpr uint64_t edge_block_size=32;
// A superblock is the union of 32 consecutive edge blocks (1,024 edges). The
// fixed range traversal tests it first, so a point far from a dense part's
// Y band skips a thousand edges per step instead of 32.
inline constexpr uint64_t edge_superblock_size=edge_block_size*32;

}
