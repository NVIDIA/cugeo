// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the reading of a primitive bridge status (src/primitives/bridge.h) as
// the CandidateStatus of the candidate-index build or batch query that made
// the call.

#include "../primitives/bridge.h"
#include "candidate_index.h"

namespace cugeo_geometry_cuda::index {

// CAPACITY (a count past the primitive's limits) is Capacity, a resource
// limit. INVALID and PROVIDER (a request, device, context, stream or provider
// the primitive does not accept: misuse or ownership) are BadView. CUDA (a
// failed CUDA call, a query of the current device, context or stream
// included) and any other status are DeviceError.
inline CandidateStatus primitive_status(int status) noexcept {
    switch (status) {
        case CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK:
            return CandidateStatus::Success;
        case CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY:
            return CandidateStatus::Capacity;
        case CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID:
        case CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER:
            return CandidateStatus::BadView;
        default:
            return CandidateStatus::DeviceError;
    }
}

}  // namespace cugeo_geometry_cuda::index
