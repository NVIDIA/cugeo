// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_CUDA_H
#define CUGEO_RASTER_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Internal CUDA sampler ABI; stable public declarations are in raster.h. */
typedef enum cugeo_raster_cuda_coordinate_status_mode {
  CUGEO_RASTER_CUDA_COORDINATE_STATUS_AS_COORDINATE_FAILURE = 0,
  CUGEO_RASTER_CUDA_COORDINATE_STATUS_PRESERVE = 1
} cugeo_raster_cuda_coordinate_status_mode;

typedef struct CugeoRasterCudaParams {
  const void *source;
  void *destination;
  const uint8_t *source_validity;
  uint8_t *destination_validity;
  uint8_t *status;
  size_t source_width;
  size_t source_height;
  size_t destination_width;
  size_t destination_height;
  size_t bands;
  size_t source_row_stride;
  size_t source_pixel_stride;
  size_t source_band_stride;
  size_t destination_row_stride;
  size_t destination_pixel_stride;
  size_t destination_band_stride;
  size_t destination_x;
  size_t destination_y;
  uint32_t dtype;
  uint32_t interpolation;
  uint32_t has_source_nodata;
  uint32_t coordinate_status_mode;
  uint32_t source_compute_route;
  double source_nodata;
  double output_fill;
  uint32_t nodata_policy;
  uint32_t invalid_output_policy;
  double destination_to_source[6];
  const double *coordinate_x;
  const double *coordinate_y;
  const uint8_t *coordinate_status;
  double coordinate_to_source_pixel[6];
  double source_origin[2];
  double source_bounds[4];
  uint32_t source_region;
} CugeoRasterCudaParams;

typedef struct CugeoRasterGridParams {
  double *x;
  double *y;
  size_t width;
  size_t height;
  size_t destination_x;
  size_t destination_y;
  double transform[6];
} CugeoRasterGridParams;

int cugeo_raster_cuda_generate_grid_coordinates(const CugeoRasterGridParams *params,
                                              uintptr_t stream);
int cugeo_raster_cuda_enqueue(const CugeoRasterCudaParams *params, uintptr_t stream,
                          void **event_out, uint32_t *backend_out);
int cugeo_raster_cuda_event_query(void *event, int *complete);
int cugeo_raster_cuda_event_wait(void *event);
void cugeo_raster_cuda_event_release(void *event);
const char *cugeo_raster_cuda_error_string(int code);

int cugeo_raster_cuda_prepare_source_pixel_map(uint32_t dtype, uint32_t interpolation, uintptr_t stream);

int cugeo_raster_cuda_enqueue_with_event(const CugeoRasterCudaParams *params,
                                       uintptr_t stream, void *event,
                                       uint32_t *backend);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif
