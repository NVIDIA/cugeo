// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../fragments/prepared_view.h"
#include "../geometry/proximity_morton.h"

#include <cstdint>

extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_ready();
extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_initialize(
    const cugeo_geometry_cuda_prepared_view*, cugeo_geometry_cuda::proximity_morton::Header*, void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_seed(
    const cugeo_geometry_cuda_prepared_view*, const uint8_t*,
    cugeo_geometry_cuda::proximity_morton::Header*, uint64_t*, uint64_t*, void*);
// After the (class, Morton) key sort: the class boundaries of `keys`.
extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_classes(
    cugeo_geometry_cuda::proximity_morton::Header*, const uint64_t*, uint64_t, void*);
