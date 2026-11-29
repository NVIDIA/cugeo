// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_cpp_internal.hpp"
#include "../device/geometry_functions.h"

namespace cugeo_geometry_cuda::cuda_cpp {
// Caller validates identity, waits for the producer and holds the context.
// Copies selected XY Point/polygonal boundaries into independently owned Point
// or WKB storage on the context stream, blocking before return or failure.
// NULL/suppressed rows remain NULL. Unsupported families/axes are UNSUPPORTED;
// unrepresentable WKB extents and device exhaustion are CAPACITY.
std::unique_ptr<Geometry> derive_boundary(Context*, const cugeo_geometry_cuda_cpp_function_source&,
    const cugeo_geometry_cuda_geometry_identity&, cugeo_geometry_cuda_stats*);
}
