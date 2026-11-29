// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/api.h"
// Private device mapping descriptor. Indices point to the current tile; aligned
// and singleton broadcasts need no map allocation. Mode0 is the M5 adapter's
// implicit point row + explicit region map, never accepted in the public request.
struct cugeo_geometry_cuda_pair_domain {
    uint32_t mode,reserved;
    const uint64_t* point_indices;
    const uint64_t* region_indices;
};
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_cpp_pair_domain_validate(uint64_t,uint64_t,const cugeo_geometry_cuda_pairing_request*,const char**);

// Host logical occurrence domain, independent of physical geometry families.
struct cugeo_geometry_cuda_pair_span {
    uint32_t mode;
    uint64_t pair_count;
    const uint64_t* left_indices;
    const uint64_t* right_indices;
    uint64_t left_indices_bytes,right_indices_bytes;
};
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_cpp_pair_span_validate(uint64_t,uint64_t,const cugeo_geometry_cuda_pair_span*,const char**);
