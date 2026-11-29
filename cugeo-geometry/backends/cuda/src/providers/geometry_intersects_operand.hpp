// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the provider-internal entry of CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND
// (providers/geometry_intersects_operand.cpp).
// Does not own: request validation or the producer wait
// (providers/geometry_functions.cpp), or the device passes
// (device/intersects_operand.h).

#include "cuda_cpp_internal.hpp"

#include <memory>

namespace cugeo_geometry_cuda::cuda_cpp {

// The Intersects operand of every row of `input`, selection applied, a row
// to image refused CUGEO_GEOMETRY_CUDA_UNSUPPORTED under CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS
// (`flags`), as an
// owned region geometry of input.rows rows with identity `output_identity`
// (geometry_operations.h); when a row is imaged, its zones carry each row's
// input family (source_families). A pending input is CUGEO_GEOMETRY_CUDA_UNSUPPORTED; device
// memory exhaustion is CUGEO_GEOMETRY_CUDA_CAPACITY. Runs on the context stream and
// retires it before it returns or throws; on failure nothing is published.
// The caller has validated `selected` and `output_identity`, waited for the
// producer, made the context current, serialized it, and initialized `stats`
// and opened the allocation plan. The output does not refer to the input.
std::unique_ptr<Geometry> derive_intersects_operand(Context* c, const Geometry& input,
                                                    const uint8_t* selected, uint32_t flags,
                                                    const cugeo_geometry_cuda_geometry_identity& output_identity,
                                                    cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
