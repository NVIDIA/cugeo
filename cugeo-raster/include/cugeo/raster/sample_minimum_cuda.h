// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_SAMPLE_MINIMUM_CUDA_H
#define CUGEO_RASTER_SAMPLE_MINIMUM_CUDA_H

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

enum { CUGEO_RASTER_SAMPLE_MINIMUM_SCENES = 4 };

/* Internal CUDA launch ABI. The versioned public records and lifetime
 * boundary remain in cugeo/raster/raster.h. */
typedef struct CugeoRasterSampleMinimumParams {
  const uint16_t *sources[CUGEO_RASTER_SAMPLE_MINIMUM_SCENES];
  size_t source_widths[CUGEO_RASTER_SAMPLE_MINIMUM_SCENES];
  size_t source_heights[CUGEO_RASTER_SAMPLE_MINIMUM_SCENES];
  size_t source_row_strides[CUGEO_RASTER_SAMPLE_MINIMUM_SCENES];
  double destination_to_source[CUGEO_RASTER_SAMPLE_MINIMUM_SCENES][6];
  uint16_t *destination;
  size_t destination_width;
  size_t destination_height;
  size_t destination_row_stride;
  uint8_t *status;
  uint32_t interpolation;
} CugeoRasterSampleMinimumParams;

int cugeo_raster_sample_minimum_cuda_enqueue(
    const CugeoRasterSampleMinimumParams *params, uintptr_t stream,
    void **event_out);

#if defined(__cplusplus)
}
#endif

#endif
