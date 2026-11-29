// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_LAYOUT_CUDA_INTERNAL_H
#define CUGEO_RASTER_LAYOUT_CUDA_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CugeoRasterLayoutCudaParams {
  const void *source;
  void *destination;
  size_t width;
  size_t height;
  size_t source_bands;
  size_t output_bands;
  const uint32_t *band_map;
  size_t source_row_stride;
  size_t source_pixel_stride;
  size_t source_band_stride;
  size_t destination_row_stride;
  size_t destination_pixel_stride;
  size_t destination_band_stride;
  uint32_t dtype;
  uint32_t direction;
  uint32_t specialization;
  uint32_t reserved;
} CugeoRasterLayoutCudaParams;

typedef struct CugeoRasterJpeg2000BatchGatherParams {
  const void *tile_arena;
  void *destination;
  const uint32_t *tile_slots;
  const uint32_t *source_x;
  const uint32_t *source_y;
  const uint32_t *destination_requests;
  size_t request_count;
  size_t total_destination_requests;
  size_t chip_width;
  size_t chip_height;
  size_t source_bands;
  size_t output_bands;
  const uint32_t *band_map;
  size_t tile_width;
  size_t tile_height;
  size_t tile_slot_count;
  size_t tile_slot_stride;
  size_t tile_row_stride;
  size_t tile_pixel_stride;
  size_t tile_band_stride;
  size_t tile_arena_extent;
  size_t destination_batch_stride;
  size_t destination_row_stride;
  size_t destination_pixel_stride;
  size_t destination_band_stride;
  size_t destination_extent;
  uint32_t dtype;
  uint32_t destination_layout;
  uint32_t destination_dtype;
  uint32_t reserved[2];
} CugeoRasterJpeg2000BatchGatherParams;

enum {
  CUGEO_RASTER_LAYOUT_CUDA_DIRECT_BIP = 1,
  CUGEO_RASTER_LAYOUT_CUDA_DIRECT_BSQ = 2,
  CUGEO_RASTER_LAYOUT_CUDA_BIP_TO_BSQ = 3,
  CUGEO_RASTER_LAYOUT_CUDA_BSQ_TO_BIP = 4
};

int cugeo_raster_layout_cuda_enqueue_impl(const CugeoRasterLayoutCudaParams *params,
                                      uintptr_t stream, void **execution_out);
int cugeo_raster_layout_cuda_execution_query_impl(void *execution, int *complete);
int cugeo_raster_layout_cuda_execution_wait_impl(void *execution);
/* Enqueues the execution's recorded completion on stream without observing it
 * on the host. The execution remains owned by its caller until release. */
int cugeo_raster_layout_cuda_execution_order_on_impl(void *execution,
                                                  uintptr_t stream);
int cugeo_raster_layout_cuda_execution_time_ns_impl(void *execution,
                                                uint64_t *time_ns);
int cugeo_raster_layout_cuda_execution_release_impl(void *execution);
int cugeo_raster_layout_cuda_malloc_impl(size_t bytes, void **pointer_out);
int cugeo_raster_layout_cuda_free_impl(void *pointer);
int cugeo_raster_jpeg2000_batch_gather_enqueue_impl(
    const CugeoRasterJpeg2000BatchGatherParams *params, uintptr_t stream,
    const uint32_t *mapping_host, void *mapping_device, void **execution_out);
int cugeo_raster_jpeg2000_batch_gather_execution_query_impl(void *execution,
                                                        int *complete);
int cugeo_raster_jpeg2000_batch_gather_execution_wait_impl(void *execution);
int cugeo_raster_jpeg2000_batch_gather_execution_release_impl(void *execution);
void cugeo_raster_layout_cuda_test_inject_failures(unsigned start_destroy,
                                               unsigned end_destroy,
                                               unsigned free_count);
void cugeo_raster_layout_cuda_test_call_counts(uint64_t *start_destroy,
                                           uint64_t *end_destroy,
                                           uint64_t *free_count);
void cugeo_raster_layout_cuda_test_success_counts(uint64_t *start_destroy,
                                              uint64_t *end_destroy,
                                              uint64_t *free_count);
size_t cugeo_raster_layout_cuda_test_grid_blocks(size_t samples);
void cugeo_raster_layout_cuda_test_fail_order_after(int accepted);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif
