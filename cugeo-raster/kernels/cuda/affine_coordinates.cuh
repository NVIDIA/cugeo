// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

namespace cugeo_raster {

__device__ inline double floor_coordinate(double coordinate) {
  return floor(coordinate);
}

// Coefficients and expression order match raster_grid::apply_transform.
__device__ inline void affine_coordinates(const double *map, double x, double y,
                                         double &column, double &row) {
  column = map[0] + map[1] * x + map[2] * y;
  row = map[3] + map[4] * x + map[5] * y;
}

}  // namespace cugeo_raster
