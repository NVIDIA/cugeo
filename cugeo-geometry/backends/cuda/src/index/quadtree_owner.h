// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cuda_identity.h"
#include "quadtree.h"

#include <cstdint>

namespace cugeo_geometry_cuda::index::quadtree {

// What an owner publishes with a payload: the payload's address-stable
// descriptor, the one device allocation that holds both its code and row
// arrays, the original row count, and the CUDA context and device it was
// built on.
struct OwnerRecord {
    const Payload* payload;
    const void* retained;
    uint64_t retained_bytes;
    uint64_t rows;
    void* cuda_context;
    int32_t device;
};

namespace owner_detail {

// Whether `count` uint64_t entries at `data` lie in [base, base + bytes); an
// empty span holds nothing to read and always lies inside.
inline bool inside(const uint64_t* data, uint64_t count, const void* base, uint64_t bytes) {
    if (!count) return true;
    const auto at = reinterpret_cast<uintptr_t>(data);
    const auto begin = reinterpret_cast<uintptr_t>(base);
    if (!at || !begin || count > UINT64_MAX / sizeof(uint64_t) || bytes > UINTPTR_MAX - begin)
        return false;
    const uint64_t span = count * sizeof(uint64_t);
    return at >= begin && span <= bytes && at - begin <= bytes - span;
}

}  // namespace owner_detail

// The PayloadOwner::validate check against `record`: `payload` is the
// recorded descriptor; `original_rows` is the recorded row count; the code
// and row arrays, `original_rows` entries each, lie in the recorded
// allocation; and the current device and context, and `stream` when
// non-null, are the recorded ones (current_cuda_identity).
inline bool owner_matches(const OwnerRecord& record, const Payload* payload,
                          uint64_t original_rows, void* stream) noexcept {
    return payload && payload == record.payload && original_rows == record.rows &&
           owner_detail::inside(payload->codes, original_rows, record.retained,
                                record.retained_bytes) &&
           owner_detail::inside(payload->rows, original_rows, record.retained,
                                record.retained_bytes) &&
           current_cuda_identity(record.cuda_context, record.device, stream) ==
               CudaIdentity::matches;
}

}  // namespace cugeo_geometry_cuda::index::quadtree
