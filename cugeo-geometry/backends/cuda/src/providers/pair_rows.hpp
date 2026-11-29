// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Owns: the CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR of a device pair row map entry outside its
// geometry, from a pair_rows::bad_key failure key (device/pair_rows.cuh).
// Does not own: span validation, done by each entry before the maps are read.
#include "cuda_cpp_internal.hpp"
#include "../device/pair_rows.h"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
// Fails with the earliest failing pair `key` names, as "<pair> <position>
// names a <side> row outside the geometry extent"; no failure for all ones.
inline void pair_row_failure(unsigned long long key, const char* pair, const char* left,
                             const char* right) {
    if (key == ~0ull) return;
    char message[192]{};
    std::snprintf(message, sizeof(message), "%s %llu names a %s row outside the geometry extent",
                  pair, key >> 1, (key & 1) ? right : left);
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

// Checks every entry of both maps on the context stream before the caller
// evaluates any pair: one launch and one scalar read into `key`, 8 bytes of
// device scratch.
inline void require_pair_rows(Context* c, cugeo_geometry_cuda_cpp_pair_rows left, cugeo_geometry_cuda_cpp_pair_rows right,
                              uint64_t count, unsigned long long* key, const char* pair,
                              const char* left_side, const char* right_side, cugeo_geometry_cuda_stats* stats) {
    launched(cugeo_geometry_cuda_cpp_pair_rows_check(left, right, count, key, c->stream),
             "pair row range check launch failed");
    ++stats->kernel_launches;
    unsigned long long host = ~0ull;
    download(c, &host, key, sizeof(host));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    ++stats->scalar_reads;
    pair_row_failure(host, pair, left_side, right_side);
}
}  // namespace cugeo_geometry_cuda::cuda_cpp
