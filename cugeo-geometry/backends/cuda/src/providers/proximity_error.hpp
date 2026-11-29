// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_cpp_internal.hpp"

namespace cugeo_geometry_cuda::cuda_cpp {
// Traversal error 3 denotes malformed geometry. Checked count and telemetry
// overflow use error 2 and retain their existing public capacity status.
inline void proximity_control_error(int error) {
    require(error!=3,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"malformed prepared DWithin ring extents");
    require(!error,CUGEO_GEOMETRY_CUDA_CAPACITY,"checked DWithin count or telemetry overflow");
}
}
