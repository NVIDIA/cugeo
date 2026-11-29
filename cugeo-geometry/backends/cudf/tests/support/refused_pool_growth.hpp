// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "support/profile_events.hpp"

#include <cuda.h>
#include <stdio.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace cugeo::geometry::cudf::test {

inline constexpr std::uint64_t kRefusedGrowthPartialBytes = std::uint64_t{64} << 20;

inline void require_refused_growth_setup(CUresult status, char const* call) {
  if (status != CUDA_SUCCESS) {
    ::dprintf(uncaptured_stderr, "FAIL the refused growth's %s: CUresult %d\n", call,
              static_cast<int>(status));
    std::exit(1);
  }
}

inline CUresult refused_after_growing(CUmemoryPool pool, CUstream stream, std::size_t,
                                      bool* allocated) {
  *allocated = false;
  CUdeviceptr pointer{};
  require_refused_growth_setup(
      cuMemAllocFromPoolAsync(&pointer, static_cast<std::size_t>(kRefusedGrowthPartialBytes),
                              pool, stream),
      "partial allocation");
  require_refused_growth_setup(cuMemFreeAsync(pointer, stream), "partial free");
  require_refused_growth_setup(cuStreamSynchronize(stream), "partial synchronize");
  return CUDA_ERROR_OUT_OF_MEMORY;
}

}
