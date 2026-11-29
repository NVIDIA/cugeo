// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Index group keys (cugeo_geometry_cuda_group_keys) for cugeo_geometry_cuda_index_prepare and
// cugeo_geometry_cuda_index_prepare_selected, over descriptors that passed
// group_keys::check (src/api/group_key_check.hpp): the device copy the index reads,
// the preparation hints proposed from the keys, and the key version the index
// publishes.
#include "cuda_cpp_internal.hpp"
#include "../preparation/group_domain.h"

#include <cstdint>

namespace cugeo_geometry_cuda::cuda_cpp {

// Writes validated keys to device `values` (rows int64) and `validity` (rows
// bytes) on the context stream: the caller's spans for VALUES; row i key i
// with every row valid for ROW_ORDINALS, which reads no host memory. Returns
// the host bytes copied. Both device spans are context storage that outlives
// the stream work.
uint64_t write_group_keys(Context* c, const cugeo_geometry_cuda_group_keys& keys,
                          int64_t* values, uint8_t* validity);

// The index's key version: the descriptor's for VALUES, the geometry's
// identity (hi, lo) for ROW_ORDINALS.
struct KeyVersion { uint64_t hi, lo; };
KeyVersion group_key_version(const cugeo_geometry_cuda_group_keys& keys,
                             const cugeo_geometry_cuda_rt_identity& geometry);

// Call-scoped proposals for whole-geometry preparation, read from the first
// cugeo_geometry_cuda_group_dictionary::sample_rows keys of validated keys; preparation
// checks both over the complete device key domain before using them.
struct KeyHints {
    bool increasing = true;
    bool sampled = false;
    cugeo_geometry_cuda_group_dictionary::Dictionary dictionary{};
};
KeyHints group_key_hints(const cugeo_geometry_cuda_group_keys& keys);

}  // namespace cugeo_geometry_cuda::cuda_cpp
