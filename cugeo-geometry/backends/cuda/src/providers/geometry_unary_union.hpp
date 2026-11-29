// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the provider-internal entry of the per-row areal unary union
// (providers/geometry_unary_union.cpp, contracts/areal-unary-union.md).
// Does not own: request validation or the producer wait
// (providers/geometry_functions.cpp, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION).

#include "cuda_cpp_internal.hpp"

#include "../device/geometry_functions.h"

#include <memory>

namespace cugeo_geometry_cuda::cuda_cpp {

// The unary union of every row of `source` on its own, selection applied,
// as an owned region geometry of source.rows rows with identity `output_identity`
// (contracts/areal-unary-union.md). A suppressed or NULL row is NULL; a
// selected present row outside XY Polygon/MultiPolygon fails the call with
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED; a selected row the scalar cascade fails to evaluate fails
// it with CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, naming the row; device memory
// exhaustion is CUGEO_GEOMETRY_CUDA_CAPACITY. Runs on the context stream and retires it
// before it returns or throws; on failure nothing is published and every
// buffer it allocated is released.
// The caller has validated the source and `output_identity` (assurance, SRID),
// waited for the producer, made the context current, serialized it, and
// initialized `stats` and opened the allocation plan. The source's storage
// stays valid and unchanged through return; the output does not refer to it.
std::unique_ptr<Geometry> derive_unary_union(Context* c, const cugeo_geometry_cuda_cpp_function_source& source,
                                             const cugeo_geometry_cuda_geometry_identity& output_identity,
                                             cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
