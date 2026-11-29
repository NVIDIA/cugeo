// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the STR order of items in groups (the leaf order of an STR-packed
// tree with node capacity 10) and its slice count, shared by the scalar
// cascade, the grouped union and the tolerance noder's chain priorities.
// Does not own: the keys (callers compute them) or what callers build from
// the order.

#include "workspace.h"

#include <stdint.h>

namespace cugeo_geometry_cuda::segments {

// Slices of an STR level over n items: the least s >= 1 with
// s * s >= ceil(n / 10), 0 for n = 0. Exact for every n.
__host__ __device__ inline uint64_t str_slices(uint64_t n) {
    const uint64_t parents = n / 10 + (n % 10 != 0);
    uint64_t s = uint64_t(::sqrt(double(parents)));
    while (s * s > parents) --s;
    while (s * s < parents) ++s;
    return s;
}

// STR order of each group's items. Group g holds items [first[g],
// first[g + 1]) (device, groups + 1 nondecreasing offsets from 0 to items;
// empty groups allowed); item i has binary64 keys x[i] and y[i]. Keys order
// by value: -0 equals +0, -Inf least, then numbers, +Inf, and every NaN
// (any sign or payload) equal to every other NaN and above +Inf.
// Writes order[j] = the item at position j: positions [first[g],
// first[g + 1]) hold g's n items, ordered by (slice, y, x, i), where
// slice = floor(rank / ceil(n / str_slices(n))) and rank is the item's
// position in g's items ordered by (x, i). Equal keys keep input order, so
// the result depends only on (first, x, y). Queued on workspace.stream;
// inputs live for the call; scratch is released before return, on every
// exit. Returns a cudaError_t; allocate() and fail() throw as the
// workspace states. O(items) scratch; O(items + groups) work besides two
// device-wide radix sorts.
int str_order(const double* x, const double* y, const uint64_t* first, uint64_t groups,
              uint64_t items, uint64_t* order, Workspace& workspace);

}  // namespace cugeo_geometry_cuda::segments
