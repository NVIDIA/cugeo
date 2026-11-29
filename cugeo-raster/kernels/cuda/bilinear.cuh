// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace cugeo_raster_sampling {

template <typename Coordinate>
__device__ bool bilinear_axis(Coordinate coordinate, size_t extent,
                              size_t &lower, size_t &upper,
                              Coordinate &weight) {
  if (!isfinite(coordinate) || coordinate < static_cast<Coordinate>(0) ||
      coordinate >= static_cast<Coordinate>(extent))
    return false;
  // Clipping center indices normalizes the surviving weights at image edges.
  const Coordinate index = fmin(
      fmax(coordinate - static_cast<Coordinate>(0.5),
           static_cast<Coordinate>(0)),
      static_cast<Coordinate>(extent - 1));
  lower = static_cast<size_t>(floor(index));
  weight = index - static_cast<Coordinate>(lower);
  upper = weight == static_cast<Coordinate>(0) ? lower : lower + 1;
  return true;
}

}  // namespace cugeo_raster_sampling
