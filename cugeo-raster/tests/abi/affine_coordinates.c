// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge-tier analytic public C/C++ affine checks; pixel-contract exact floor. */
#include <cugeo/raster/raster.h>
#include <assert.h>
#include <math.h>
#ifdef __cplusplus
#include <cugeo/raster/warp.hpp>
#endif

int main(void) {
  const double transform[6] = {10, 2, 1, 20, -1, 3};
  const double rows[2] = {2.25, -2};
  const double cols[2] = {-3.5, 9};
  double xs[2] = {0}, ys[2] = {0}, row = 9, col = 9;
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  assert(cugeo_raster_affine_xy(transform, rows, cols, 2, .5, .5, xs, ys, &error) == 0);
  assert(xs[0] == 6.75 && ys[0] == 31.25 && xs[1] == 27.5 && ys[1] == 6);
  assert(cugeo_raster_affine_rowcol(transform, 6.5, 30.5, 0, &row, &col, &error) == 0);
  assert(fabs(row - 2.5) < 1e-12 && fabs(col + 3) < 1e-12);
  const double world_x[2] = {6.5, 10}, world_y[2] = {30.5, 20};
  double pixel_rows[2], pixel_cols[2];
  assert(cugeo_raster_affine_rowcol_batch(transform, world_x, world_y, 2, 0,
      pixel_rows, pixel_cols, &error) == 0);
  assert(fabs(pixel_rows[0] - 2.5) < 1e-12 && fabs(pixel_cols[0] + 3) < 1e-12);
  assert(fabs(pixel_rows[1]) < 1e-12 && fabs(pixel_cols[1]) < 1e-12);
  double bounds[4];
  assert(cugeo_raster_affine_bounds(transform, 3, 4, bounds, &error) == 0);
  assert(bounds[0] == 10 && bounds[1] == 16 && bounds[2] == 21 && bounds[3] == 29);
  const double identity[6] = {0, 1, 0, 0, 0, 1};
  for (int axis = 0; axis < 2; ++axis) {
    const double before = nextafter(-1.0, -INFINITY);
    assert(cugeo_raster_affine_rowcol(identity, axis == 0 ? before : 3,
        axis == 1 ? before : 3, 1, &row, &col, &error) == 0);
    assert((axis == 0 ? col : row) == -2);
    const double below_one = nextafter(1.0, 0.0);
    assert(cugeo_raster_affine_rowcol(identity, axis == 0 ? below_one : 3,
        axis == 1 ? below_one : 3, 1, &row, &col, &error) == 0);
    assert((axis == 0 ? col : row) == 0);
  }
  assert(cugeo_raster_affine_rowcol(identity, 0x1p70, -0x1p72, 1, &row, &col, &error) == 0);
  assert(row == -0x1p72 && col == 0x1p70);
  assert(cugeo_raster_affine_xy(identity, NULL, NULL, 0, 0, 0, NULL, NULL, &error) == 0);
  assert(cugeo_raster_affine_xy(NULL, rows, cols, 2, 0, 0, xs, ys, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_affine_xy(identity, NULL, cols, 2, 0, 0, xs, ys, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_affine_xy(identity, rows, cols, 2, INFINITY, 0, xs, ys, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_affine_xy(identity, rows, cols, SIZE_MAX, 0, 0, xs, ys, &error) == CUGEO_RASTER_BUFFER_ERROR);
  assert(cugeo_raster_affine_rowcol(identity, NAN, 0, 0, &row, &col, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(row == 0 && col == 0);
  assert(cugeo_raster_affine_rowcol(identity, 0, 0, 2, &row, &col, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_affine_rowcol(identity, 0, 0, 0, NULL, &col, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  const double tiny[6] = {0, 1e-320, 0, 0, 0, 1};
  assert(cugeo_raster_affine_xy(tiny, rows, cols, 2, 0, 0, xs, ys, &error) == 0);
  assert(cugeo_raster_affine_rowcol(tiny, 0, 0, 0, &row, &col, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(row == 0 && col == 0);
  assert(cugeo_raster_affine_rowcol_batch(identity, NULL, NULL, 0, 0, NULL, NULL, &error) == 0);
  assert(cugeo_raster_affine_rowcol_batch(identity, NULL, NULL, SIZE_MAX, 0, NULL, NULL, &error) == CUGEO_RASTER_BUFFER_ERROR);
  assert(cugeo_raster_affine_rowcol_batch(tiny, NULL, NULL, 0, 0, NULL, NULL, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
#ifdef __cplusplus
  const std::array<double, 6> native{10, 2, 1, 20, -1, 3};
  auto values = cugeo::raster::affine_xy(native, rows, cols);
  assert(values.first[0] == 6.75 && values.second[1] == 6);
  const auto continuous = cugeo::raster::affine_rowcol(native, 6.5, 30.5, false);
  assert(fabs(continuous.first - 2.5) < 1e-12 && fabs(continuous.second + 3) < 1e-12);
  bool refused = false;
  try { (void)cugeo::raster::affine_xy(native, std::span(rows).first(1), cols); }
  catch (const std::invalid_argument &) { refused = true; }
  assert(refused);
#endif
  return 0;
}
