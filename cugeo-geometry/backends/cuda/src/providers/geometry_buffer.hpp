// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the provider-internal entry of the BUFFER derivation
// (providers/geometry_buffer.cpp).
// Does not own: request validation (providers/geometry_functions.cpp).

#include "cuda_cpp_internal.hpp"

#include "../device/geometry_functions.h"

#include <memory>

namespace cugeo_geometry_cuda::cuda_cpp {

// Buffers every row of `source` (selection applied) on the context stream
// and returns the derived region geometry; a row the union cannot node is
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED. The caller has validated `in`, waited for the producer
// and opened the allocation plan.
std::unique_ptr<Geometry> derive_buffer(Context* c, const cugeo_geometry_cuda_cpp_function_source& source,
                                        const cugeo_geometry_cuda_cuda_geometry_derive_desc& in,
                                        cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
