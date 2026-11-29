// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda/atomic>
#include <cudf/types.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

// Sets the flag of `row`, in [0, count), in a cleared_row_flags buffer of
// `count` rows. Threads may flag one row together: plain stores of one byte
// from several threads are a data race under the CUDA memory model. The byte
// store may access the whole aligned 4-byte word holding the byte, which
// cleared_row_flags allocates.
__device__ inline void flag_row(std::uint8_t* flags, ::cudf::size_type row) {
  ::cuda::atomic_ref<std::uint8_t, ::cuda::thread_scope_device>{flags[row]}.store(
      1, ::cuda::memory_order_relaxed);
}

}  // namespace cugeo::geometry::cudf::detail::stage
