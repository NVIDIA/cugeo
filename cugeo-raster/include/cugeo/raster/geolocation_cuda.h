// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstddef>
#include <cstdint>

struct alignas(16) BoundsCell {
  double nodes[4][2];
  double parameters[2][2];
};
struct alignas(16) BoundsResult {
  double bounds[2][2];
  uint32_t kind, reason, reserved[2];
};
struct alignas(16) BoundsSlot {
  double terms[27];
  uint32_t len, padding;
};
static_assert(sizeof(BoundsCell) == 96 && alignof(BoundsCell) == 16);
static_assert(offsetof(BoundsCell, nodes) == 0 && offsetof(BoundsCell, parameters) == 64);
static_assert(sizeof(BoundsResult) == 48 && alignof(BoundsResult) == 16);
static_assert(offsetof(BoundsResult, bounds) == 0 && offsetof(BoundsResult, kind) == 32);
static_assert(offsetof(BoundsResult, reason) == 36 && offsetof(BoundsResult, reserved[0]) == 40);
static_assert(offsetof(BoundsResult, reserved[1]) == 44);
static_assert(sizeof(BoundsSlot) == 224 && alignof(BoundsSlot) == 16);
static_assert(offsetof(BoundsSlot, terms) == 0 && offsetof(BoundsSlot, len) == 216);
static_assert(offsetof(BoundsSlot, padding) == 220);

extern "C" size_t cugeo_raster_geolocation_bounds_arena_bytes(size_t workers);
extern "C" void cugeo_raster_geolocation_bounds_layout(size_t *values);
extern "C" int cugeo_raster_geolocation_bounds_launch(
    const BoundsCell *cells, BoundsResult *results, size_t count, size_t workers,
    BoundsSlot *arena, uint32_t capacity, uintptr_t stream);

struct GeolocationField {
  const void *data;
  size_t row_stride, column_stride;
  uint32_t dtype, reserved;
};
struct GeolocationGrid {
  GeolocationField x, y;
  size_t node_width, node_height, source_width, source_height;
  double offsets[2], steps[2], x_nodata;
  uint32_t center, separable, has_x_nodata, reserved;
};
struct GeolocationDetail { uint32_t reason, classification; };
struct GeolocationWorkerReport { uint32_t exhausted, peak_slots; };
extern "C" size_t cugeo_raster_geolocation_inverse_worker_bytes();
extern "C" int cugeo_raster_geolocation_inverse_launch(
    const GeolocationGrid *grid, double *x, double *y, uint8_t *status,
    double *source_bounds, GeolocationDetail *details, size_t count, size_t workers,
    void *arena, GeolocationWorkerReport *reports, uint32_t interpolation,
    uintptr_t stream);

struct GeolocationResources {
  size_t local_bytes_per_thread;
  uint32_t registers, block_threads, multiprocessors, active_blocks_per_multiprocessor;
};
extern "C" int cugeo_raster_geolocation_inverse_resources(GeolocationResources *out);
extern "C" int cugeo_raster_geolocation_inverse_preload(size_t workers, uintptr_t stream);
extern "C" void cugeo_raster_geolocation_inverse_layout(size_t *values);

struct GeolocationPlanningInfo {
  double extrema[4][2], transform[6];
  size_t width, height;
  uint32_t geographic, reason;
};
extern "C" int cugeo_raster_geolocation_planning_layout(
    const GeolocationGrid *grid, size_t *blocks, size_t *scratch_bytes);
extern "C" int cugeo_raster_geolocation_planning_metadata(
    const GeolocationGrid *grid, GeolocationPlanningInfo *info, void *scratch,
    size_t blocks, uint32_t geographic, uintptr_t stream);
extern "C" int cugeo_raster_geolocation_planning_forward(
    const GeolocationGrid *grid, const GeolocationPlanningInfo *info,
    double *x, double *y, uint8_t *status,uint32_t *reasons, size_t count, uintptr_t stream);
extern "C" int cugeo_raster_geolocation_planning_axis(size_t count,double *values,size_t *offsets,
    size_t *lengths,size_t *capacity);
struct GeolocationLatticeSpan { size_t first, width, height, x, y; };
extern "C" int cugeo_raster_geolocation_planning_seed_bytes(size_t samples, size_t *bytes);
extern "C" int cugeo_raster_geolocation_planning_preload(size_t workers, size_t *launches, uintptr_t stream);
// Seed reports are zeroed on the selected stream before construction. Each
// worker retains exhaustion and maximum live slots across ordered waves.
extern "C" int cugeo_raster_geolocation_planning_seeds(
    const GeolocationGrid *grid, const GeolocationPlanningInfo *info, void *seeds, float *weights, size_t count,
    const double *axes, const GeolocationLatticeSpan *spans, size_t span_count,
    size_t first, size_t samples, void *scratch, size_t scratch_bytes,
    size_t workers, void *workspace, GeolocationWorkerReport *reports, size_t *submitted, uintptr_t stream);
extern "C" int cugeo_raster_geolocation_planning_seed_finish(
    void *seeds, float *weights, size_t count, bool initialize, uintptr_t stream);
extern "C" int cugeo_raster_geolocation_planning_inverse(
    const GeolocationGrid *grid,const GeolocationPlanningInfo *info,const void *seeds,
    double *x,double *y,uint8_t *status,uint32_t *reasons,size_t count,size_t workers,void *workspace,
    GeolocationWorkerReport *reports,uintptr_t stream);

extern "C" void cugeo_raster_geolocation_planning_wire_layout(size_t *values);

extern "C" int cugeo_raster_geolocation_planning_resources(GeolocationResources *seeds,GeolocationResources *inverse);
