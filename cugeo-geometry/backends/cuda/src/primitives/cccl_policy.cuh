// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cub/version.cuh>

#include <cuda/atomic>

#include <climits>
#include <cstdint>

namespace cugeo_geometry_cuda::cccl {

// RAPIDS 26.12's RMM headers reject CCCL releases older than 3.3. Keep the
// standalone cugeo-geometry-cuda floor aligned with that dependency boundary so every
// primitive used here is also available in the composite cugeo-geometry-cudf build.
static_assert(CUB_VERSION >= 300300 && CUB_VERSION < 400000,
              "cugeo-geometry-cuda requires CCCL >=3.3,<4");

// Leave arithmetic headroom for all key/value double buffers and CUB's
// internal arrays/alignment. This is an allocation/addressability bound rather
// than a CUB algorithmic limit.
inline constexpr std::uint64_t wide_count_limit = UINT64_MAX / 64;

// DeviceScan currently represents its tile count as int. Use a deliberately
// conservative lower bound for items per tile instead of depending on an
// architecture-specific tuning policy. At 512 items/tile this still admits
// roughly 1.1e12 elements, beyond a practical single-GPU u64 allocation.
inline constexpr std::uint64_t scan_num_tiles_limit =
    std::uint64_t{INT_MAX} * 512;

template <typename T>
__device__ __forceinline__ cuda::atomic_ref<T, cuda::thread_scope_device>
atomic_ref(T* value) {
    static_assert(cuda::atomic_ref<T, cuda::thread_scope_device>::is_always_lock_free,
                  "cugeo-geometry-cuda device atomics must be lock-free");
    return cuda::atomic_ref<T, cuda::thread_scope_device>{*value};
}

}  // namespace cugeo_geometry_cuda::cccl
