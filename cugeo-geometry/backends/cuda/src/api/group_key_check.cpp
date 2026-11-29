// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "group_key_check.hpp"

namespace cugeo_geometry_cuda::group_keys {

Check check(const cugeo_geometry_cuda_group_keys& keys, uint64_t rows) noexcept {
    const auto refuse=[](const char* message) { return Check{CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message}; };
    if (keys.reserved0) return refuse("nonzero group key reserved field");
    if (keys.rows!=rows) return refuse("group key span/extent mismatch");
    if (keys.form==CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS) {
        if (keys.values || keys.validity)
            return refuse("row-ordinal group keys take no values or validity");
        if (keys.version_hi || keys.version_lo) return refuse("row-ordinal group keys take no version");
        return {CUGEO_GEOMETRY_CUDA_SUCCESS,nullptr};
    }
    if (keys.form!=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_VALUES) return refuse("unknown group key form");
    if (keys.rows && (!keys.values || !keys.validity)) return refuse("group key span/extent mismatch");
    if (reinterpret_cast<uintptr_t>(keys.values)%8!=0) return refuse("misaligned group keys");
    for (uint64_t row=0;row<keys.rows;++row)
        if (keys.validity[row]>1) return refuse("invalid group key validity");
    return {CUGEO_GEOMETRY_CUDA_SUCCESS,nullptr};
}

}  // namespace cugeo_geometry_cuda::group_keys
