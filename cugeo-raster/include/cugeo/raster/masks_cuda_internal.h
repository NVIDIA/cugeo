// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_MASKS_CUDA_INTERNAL_H
#define CUGEO_RASTER_MASKS_CUDA_INTERNAL_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Internal launch records. Rust validates spans, semantics and context. All
 * pointers borrow device memory through completion. Strides are positive bytes.
 * Each launch creates a completion event; failure drains the supplied stream. */
typedef struct CugeoRasterMaskSampleParams {
  const void *source;
  uint8_t *destination;
  size_t source_width, source_height, source_row_stride, source_pixel_stride;
  size_t destination_width, destination_height;
  size_t destination_x, destination_y;
  size_t destination_row_stride, destination_pixel_stride;
  size_t image_width, image_height;
  size_t storage_width, storage_height, source_x, source_y;
  double destination_to_source[6];
  double physical_bounds[4];
  double storage_scale[2];
  double nodata;
  uint32_t has_source, kind, dtype;
} CugeoRasterMaskSampleParams;

typedef struct CugeoRasterMaskCombineParams {
  const uint8_t *source;
  uint8_t *destination;
  size_t width, height, bands;
  size_t source_row_stride, source_pixel_stride, source_band_stride;
  size_t destination_row_stride, destination_pixel_stride;
} CugeoRasterMaskCombineParams;

typedef struct CugeoRasterMaskUnpackParams {
  const uint8_t *source;
  uint8_t *destination;
  size_t width, height, source_row_stride, source_bit_offset;
  size_t destination_row_stride, destination_pixel_stride;
  uint32_t fill_order;
} CugeoRasterMaskUnpackParams;

typedef struct CugeoRasterMaskPackParams {
  const uint8_t *source;
  uint8_t *destination;
  size_t width, height, source_row_stride, destination_row_stride;
} CugeoRasterMaskPackParams;

typedef struct CugeoRasterMaskFinishParams {
  const uint8_t *source, *mask, *coverage;
  uint8_t *destination;
  size_t width, height, source_row_stride, source_pixel_stride;
  size_t mask_row_stride, mask_pixel_stride;
  size_t coverage_row_stride, coverage_pixel_stride;
  size_t destination_row_stride, destination_pixel_stride;
  double fill;
  uint32_t mode, source_dtype, destination_dtype;
} CugeoRasterMaskFinishParams;

int cugeo_raster_masks_cuda_pack(const CugeoRasterMaskPackParams *, uintptr_t, void **);
int cugeo_raster_masks_cuda_finish_pixels(const CugeoRasterMaskFinishParams *, size_t, uintptr_t, void **);
int cugeo_raster_masks_cuda_sample(const CugeoRasterMaskSampleParams *, uintptr_t, void **);
int cugeo_raster_masks_cuda_combine(const CugeoRasterMaskCombineParams *, uintptr_t, void **);
int cugeo_raster_masks_cuda_unpack(const CugeoRasterMaskUnpackParams *, uintptr_t, void **);
/* Copy ready pinned bytes into device backing before unpack; both backings
 * remain live through the returned completion. No host bit expansion. */
int cugeo_raster_masks_cuda_unpack_uploaded(const CugeoRasterMaskUnpackParams *params,
    const uint8_t *host, uint8_t *device, size_t bytes, uintptr_t stream, void **event);

#ifdef __cplusplus
}
#endif
#endif
