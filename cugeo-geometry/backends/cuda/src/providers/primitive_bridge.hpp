// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The provider's calls into the private CUB primitive bridge
// (primitives/bridge.h): the bridge context of a provider context and the
// status class of a bridge result.
#include "cuda_cpp_internal.hpp"
#include "../primitives/bridge.h"

namespace cugeo_geometry_cuda::cuda_cpp {

// The bridge context for work on `c`'s device, CUDA context and stream.
inline cugeo_geometry_cuda_primitive_context primitive_context(Context* c) {
    return {sizeof(cugeo_geometry_cuda_primitive_context),CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER,
            c->options.device_ordinal,0,c->context,c->stream};
}

// Raises a nonzero bridge status with `message`: CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY as
// CUGEO_GEOMETRY_CUDA_CAPACITY, a resource limit; every other status as CUGEO_GEOMETRY_CUDA_DEVICE_ERROR.
inline void primitive_check(int status,
                            const char* message="CUB fragment primitive rejected request") {
    require(!status,status==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,message);
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
