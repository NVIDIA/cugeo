// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the nearest cursor's test hook (point_region_nearest_cursor.cpp) for
// tests that pin point_tile query tiles (tile counts, pages across tiles, a
// refusal in a later tile): it reports no resident lanes, so the tile stays
// point_tile. Include it in exactly one source of an executable registered
// with ENABLE_EXPORTS ON. sdk_point_region_nearest_lanes grades the widening.

#include <cstdint>

extern "C" uint64_t cugeo_geometry_cuda_test_nearest_resident_lanes(uint64_t) { return 0; }
