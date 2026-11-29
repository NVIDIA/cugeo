// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the provider-internal entry of the CONVEX_HULL derivation
// (providers/geometry_hull.cpp).
// Does not own: request validation (providers/geometry_functions.cpp).

#include "cuda_cpp_internal.hpp"

#include "../device/geometry_functions.h"

#include <memory>

namespace cugeo_geometry_cuda::cuda_cpp {

// The convex hull of every row of `source` (selection applied) on the
// context stream, as a region geometry; `members` keeps an EMPTY row's
// ringless parts. A nonempty row with a Z ordinate is CUGEO_GEOMETRY_CUDA_UNSUPPORTED
// naming the lowest such row. The caller has validated `in`, waited for the
// producer and opened the allocation plan, and opened `temporaries` before
// normalizing the input into `operand` (null when `source` reads the input's
// own storage), which it releases after return: scratch_bytes counts the
// normalization and `operand`, and context_owned_device_bytes excludes the
// pages releasing `operand` unpins.
std::unique_ptr<Geometry> derive_convex_hull(Context* c, const cugeo_geometry_cuda_cpp_function_source& source,
                                             bool members,
                                             const cugeo_geometry_cuda_cuda_geometry_derive_desc& in,
                                             TemporaryScope& temporaries, const Buffer* operand,
                                             cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
